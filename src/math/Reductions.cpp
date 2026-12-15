#include "pycauset/math/DerivedAlgebra.hpp"
#include "pycauset/math/DerivedCache.hpp"
#include "pycauset/math/Reductions.hpp"

#if defined(_MSC_VER) && defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif
#include <algorithm>
#include <array>
#include <limits>
#include <cmath>
#include <atomic>
#include <memory>
#include <optional>
#include <bit>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/order/Families.hpp"
#include "pycauset/order/RelationMatrix.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "../compute/cpu/CpuKernelsCommon.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/matrix/BitClosureMatrix.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/vector/VectorBase.hpp"
#include "pycauset/core/Int128.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/compute/cpu/Blas.hpp"  // scipy-openblas64; never <cblas.h>
#include "pycauset/vector/DenseVector.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "ReduceFamily.hpp"

namespace pycauset {
namespace {


int128 checked_add(int128 a, int128 b) {
    int128 out;
    if (add_overflow(a, b, &out)) throw std::overflow_error("sum: integer result does not fit 128 bits");
    return out;
}

// Number of set bits of a bit triangle (strict or with diagonal): the order layer's counts family
// over its relation (order/Families.hpp, relation_count; stored bits out of core: explicit
// reads; RelationMatrix.hpp: the points of a causal matrix whose bits are not built).
int128 count_ones(const TriangularMatrix<bool>& c) {
    return static_cast<int128>(order::relation_count(*order::relation_of(c)));
}

// Sum of len stored integers, each scaled by k with NumPy's wrap. Small types with k == 1
// accumulate in int64 (|x| < 2^32 and len < 2^31: exact; it vectorizes), others in 128 bits.
template <typename T>
int128 chunk_sum_int(const T* __restrict p, uint64_t len, int64_t k) {
    if (k == 1 && sizeof(T) <= 4 && len < (uint64_t{1} << 31)) {
        int64_t a0 = 0, a1 = 0;
        uint64_t i = 0;
        for (; i + 2 <= len; i += 2) { a0 += static_cast<int64_t>(p[i]); a1 += static_cast<int64_t>(p[i + 1]); }
        if (i < len) a0 += static_cast<int64_t>(p[i]);
        return static_cast<int128>(a0) + a1;
    }
    int128 acc = 0;
    for (uint64_t i = 0; i < len; ++i) acc += k == 1 ? static_cast<int128>(p[i]) : scalar::wrap_scale<T>(p[i], k);
    return acc;  // len < 2^40 values below 2^64: no overflow
}

// NumPy's pairwise summation of get(i0) .. get(i0 + len - 1): blocks of at most 128 in eight
// accumulators (lanes a vectorizer keeps in registers), halves of longer ranges added. The order
// is fixed by the length alone (deterministic whatever the threads). The error grows with
// log(len), not len: four running accumulators summed 10,000 x 0.1 to 999.9999999999603, ~350
// ulps from NumPy's 999.9999999999999. Accumulators start at +0.0, as NumPy's sum
// (a column of -0.0 sums to +0.0).
template <typename Acc, typename Get>
static Acc pairwise_sum(const Get& get, uint64_t i0, uint64_t len) {
    if (len < 8) {
        Acc r{};
        for (uint64_t q = 0; q < len; ++q) r += get(i0 + q);
        return r;
    }
    if (len <= 128) {
        Acc r0{}, r1{}, r2{}, r3{}, r4{}, r5{}, r6{}, r7{};
        uint64_t q = 0;
        for (; q + 8 <= len; q += 8) {
            r0 += get(i0 + q); r1 += get(i0 + q + 1); r2 += get(i0 + q + 2); r3 += get(i0 + q + 3);
            r4 += get(i0 + q + 4); r5 += get(i0 + q + 5); r6 += get(i0 + q + 6); r7 += get(i0 + q + 7);
        }
        Acc res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
        for (; q < len; ++q) res += get(i0 + q);
        return res;
    }
    uint64_t h = len / 2;
    h -= h % 8;
    return pairwise_sum<Acc>(get, i0, h) + pairwise_sum<Acc>(get, i0 + h, len - h);
}

// Partial sums combined as a balanced tree (pairwise: the chunk sums of a long vector added
// one after another lost ~8 ulps at 10^6 elements). Fixed by the count alone.
template <typename Acc, typename Combine>
static Acc tree_combine(const std::vector<Acc>& p, size_t lo, size_t hi, const Combine& combine) {
    if (hi - lo == 0) return Acc{};
    if (hi - lo == 1) return combine(Acc{}, p[lo]);
    const size_t mid = lo + (hi - lo) / 2;
    return combine(tree_combine(p, lo, mid, combine), tree_combine(p, mid, hi, combine));
}

// Sum of len stored floats in double (pairwise).
template <typename T>
double chunk_sum_real(const T* __restrict p, uint64_t len) {
    return pairwise_sum<double>([p](uint64_t i) { return static_cast<double>(p[i]); }, 0, len);
}

// The same with each value times the view factor k first, as NumPy sums the scaled elements:
// k * sum would overflow where the elements do not and hide an inf - inf. Each value the view's:
// the product rounded to the storage's precision (float32: 1e300 * A of
// float32 would sum to 6e300 where its values are +-inf).
template <typename T>
double chunk_sum_real_scaled(const T* __restrict p, uint64_t len, double k) {
    return pairwise_sum<double>(
        [p, k](uint64_t i) { return detail::round_to_storage<T>(static_cast<double>(p[i]) * k); }, 0, len);
}

// Sum over every logical element of a dense / triangular / symmetric-family matrix of its
// stored values (view factor not applied): flat over the storage of a full dense matrix
// (element order is irrelevant to a sum: transposes too), else a tile of rows at a time through
// the bulk reader (math/RawRows.hpp). Chunk results combine in chunk order (deterministic).
// nullopt when the class has no bulk reader.
template <typename Acc, typename T, typename M, typename Chunk, typename Combine>
std::optional<Acc> bulk_sum(const M& typed, const MatrixBase& m, Chunk chunk, Combine combine) {
    if constexpr (!has_raw_rows_v<T, M>) {
        return std::nullopt;
    } else {
        const Structure st = m.get_structure();
        if (st == Structure::DIAGONAL || st == Structure::IDENTITY) return std::nullopt;
        const uint64_t rows = m.rows(), cols = m.cols();
        std::vector<Acc> part;
        if constexpr (std::is_same_v<M, DenseMatrix<T>>) {
            if (!m.is_subview() && rows * cols == m.base_rows() * m.base_cols()) {
                const T* p = typed.data();
                const uint64_t total = rows * cols;
                constexpr uint64_t B = uint64_t{1} << 14;
                part.assign((total + B - 1) / B, Acc{});
                ParallelFor(0, part.size(), [&](size_t c) {
                    const uint64_t b = c * B;
                    part[c] = chunk(p + b, std::min(total, b + B) - b);
                });
                return tree_combine(part, 0, part.size(), combine);
            }
        }
        const uint64_t tile = std::clamp<uint64_t>(rows / 32, 1, 32);
        part.assign((rows + tile - 1) / tile, Acc{});
        std::atomic<bool> ok{true};
        ParallelFor(0, part.size(), [&](size_t t) {
            const uint64_t r0 = t * tile, r1 = std::min(rows, r0 + tile);
            // A per-thread buffer kept between calls (this function's own: nothing nested shares
            // it): a fresh 256 KB tile each time came back as fresh pages, whose faults were most
            // of a float sum of a structured matrix (sum(2.5 C) 1.0 ms at n = 1024, NumPy 0.36).
            // Same tiles, same chunks: the same values.
            thread_local std::vector<T> raw;
            if (raw.size() < (r1 - r0) * cols) raw.resize((r1 - r0) * cols);
            if (!raw_rows<T>(typed, r0, r1, raw.data())) { ok = false; return; }
            part[t] = chunk(raw.data(), (r1 - r0) * cols);
        });
        if (!ok) return std::nullopt;
        return tree_combine(part, 0, part.size(), combine);
    }
}

}  // namespace

// Reductions of a pending product that never compute it. The kinds are the eager
// ones: Int for an integer product (exact), Real / Complex for float / complex (tier A).
static bool product_float(DataType d) {
    return d == DataType::FLOAT32 || d == DataType::FLOAT64 || d == DataType::COMPLEX_FLOAT32 ||
           d == DataType::COMPLEX_FLOAT64;
}

static bool product_counts(const ProductView& p, DataType dt) {  // C @ C': exact integer counts
    return is_int_dtype(dt) && p.left->get_data_type() == DataType::BIT && p.right->get_data_type() == DataType::BIT;
}

// A product's factor applied to a reduction of L @ R (the factor of a view of the product: s P,
// s P^T). Integer counts take an exact integer factor only (else nullopt: computed as usual).
static std::optional<ReductionValue> with_factor(ReductionValue v, std::complex<double> s) {
    if (s == std::complex<double>(1.0, 0.0)) return v;
    switch (v.kind) {
        case ReductionValue::Kind::Int:
            if (s.imag() != 0.0 || !scalar::is_exact_int_factor(s) || std::abs(s.real()) > 4294967296.0) return std::nullopt;
            v.i *= static_cast<int64_t>(s.real());
            return v;
        case ReductionValue::Kind::Real:
            if (s.imag() != 0.0) return std::nullopt;
            v.r *= s.real();
            return v;
        case ReductionValue::Kind::Complex:
            v.c *= s;
            return v;
    }
    return std::nullopt;
}

// sum(L @ R) = (1^T L)(R 1): L's column sums against R's row sums, two matrix-vector products.
static std::optional<ReductionValue> product_sum(const MatrixBase& m) {
    const auto pv = pending_product_view(m);
    const DataType dt = m.get_data_type();
    if (!pv || !(product_float(dt) || product_counts(*pv, dt))) return std::nullopt;
    const ProductView* p = &*pv;
    auto ones = [](uint64_t n) {
        auto v = std::make_unique<DenseVector<double>>(n, std::string());
        std::fill(v->data(), v->data() + n, 1.0);
        return v;
    };
    const auto col = vector_matrix_multiply(*ones(p->left->rows()), *p->left);  // 1^T L
    const auto row = matrix_vector_multiply(*p->right, *ones(p->right->cols()));  // R 1
    const uint64_t k = p->left->cols();
    ReductionValue out;
    if (product_counts(*p, dt)) {  // counts below 2^53: exact in float64, multiplied in 128 bits
        out.kind = ReductionValue::Kind::Int;
        for (uint64_t i = 0; i < k; ++i)
            out.i += static_cast<int128>(static_cast<int64_t>(col->get_element_as_double(i))) *
                     static_cast<int64_t>(row->get_element_as_double(i));
    } else if (is_complex_dtype(dt)) {
        out.kind = ReductionValue::Kind::Complex;
        for (uint64_t i = 0; i < k; ++i) out.c += col->get_element_as_complex(i) * row->get_element_as_complex(i);
    } else {
        out.kind = ReductionValue::Kind::Real;
        for (uint64_t i = 0; i < k; ++i) out.r += col->get_element_as_double(i) * row->get_element_as_double(i);
    }
    auto scaled = with_factor(out, p->factor);
    if (scaled) debug_trace::set_last("lazy.sum");
    return scaled;
}

static ReductionValue sum_compute(const MatrixBase& m);

ReductionValue sum(const MatrixBase& m) {
    return derived_algebra::scalar<ReductionValue>(m, derived_algebra::Rule::Linear, "sum", "", [&] { return sum_compute(m); });
}

static ReductionValue trace_eager(const MatrixBase& m);

static ReductionValue trace_compute(const MatrixBase& m) {
    // trace(A @ B) = sum(A * B^T) for a square pending product: O(n k), not O(n^2 k).
    if (const auto p = pending_product_view(m); p && m.rows() == m.cols() &&
                                                (product_float(m.get_data_type()) || product_counts(*p, m.get_data_type()))) {
        const auto rt = p->right->transpose();
        const auto had = elementwise_multiply(*p->left, *rt);
        ReductionValue out = sum(*had);
        if (product_counts(*p, m.get_data_type())) {
            out.kind = ReductionValue::Kind::Int;
        } else if (is_complex_dtype(m.get_data_type())) {
            if (out.kind == ReductionValue::Kind::Real) out.c = out.r;
            out.kind = ReductionValue::Kind::Complex;
        } else if (out.kind != ReductionValue::Kind::Real) {
            return trace_eager(m);
        }
        auto scaled = with_factor(out, p->factor);
        if (!scaled) return trace_eager(m);
        debug_trace::set_last("lazy.trace");
        return *scaled;
    }
    return trace_eager(m);
}

static ReductionValue trace_eager(const MatrixBase& m) {
    const uint64_t n = std::min(m.rows(), m.cols());
    const DataType dt = m.get_data_type();
    const std::complex<double> f = m.get_scalar();
    const bool int_like = dt != DataType::BIT && !is_real_float_dtype(dt) && !is_complex_dtype(dt);
    ReductionValue out;
    if ((int_like && scalar::is_exact_int_factor(f)) ||  // conj of an integer is a no-op
        (dt == DataType::BIT && f == std::complex<double>(1.0, 0.0))) {
        const int64_t k = int_like ? static_cast<int64_t>(f.real()) : 1;
        out.kind = ReductionValue::Kind::Int;
        // Signed / narrow storage: the typed diagonal reader (exact: integer storage times an
        // integer factor wraps in the storage type, as below) and a plain sum. Per-element get()
        // took 8 us at n = 1024 (NumPy 2.2). uint64 values do not fit its int64.
        if ((int_like && dt != DataType::UINT64) || dt == DataType::BIT) {  // bits: 0 / 1
            std::vector<int64_t> d(n);
            if (read_diagonal(m, d.data())) {
                const bool narrow = dt != DataType::INT64 && n < (uint64_t{1} << 31);  // no int64 overflow
                if (narrow) {
                    int64_t acc = 0;
                    for (const int64_t x : d) acc += x;
                    out.i = acc;
                } else {
                    int128 acc = 0;  // n values below 2^63 in magnitude: no int128 overflow
                    for (const int64_t x : d) acc += x;
                    out.i = acc;
                }
                return out;
            }
        }
        out.i = visit_matrix(m, [&](const auto& typed) -> int128 {
            using T = std::decay_t<decltype(typed.get(0, 0))>;
            if constexpr (!std::is_integral_v<T>) {
                throw std::logic_error("trace: integer path on a non-integer matrix");
            } else {
                int128 acc = 0;
                for (uint64_t i = 0; i < n; ++i) {
                    if constexpr (std::is_same_v<T, bool>) acc += typed.get(i, i) ? 1 : 0;
                    else acc = checked_add(acc, scalar::wrap_scale<T>(typed.get(i, i), k));
                }
                return acc;
            }
        });
        return out;
    }
    // Real or complex: the typed diagonal reader (the virtual accessor only where it cannot read).
    auto diag_sum = [&](auto zero, auto virt) {
        using W = decltype(zero);
        std::vector<W> d(n);
        W acc = zero;
        if (read_diagonal(m, d.data())) {
            // Four accumulators (one serialised on the add's latency: ~1.5 us of a 1024 trace).
            W a1 = zero, a2 = zero, a3 = zero;
            uint64_t i = 0;
            for (; i + 4 <= n; i += 4) { acc += d[i]; a1 += d[i + 1]; a2 += d[i + 2]; a3 += d[i + 3]; }
            for (; i < n; ++i) acc += d[i];
            acc = (acc + a1) + (a2 + a3);
        } else {
            for (uint64_t i = 0; i < n; ++i) acc += virt(i);
        }
        return acc;
    };
    if (is_complex_dtype(dt) || f.imag() != 0.0) {
        out.kind = ReductionValue::Kind::Complex;
        out.c = diag_sum(std::complex<double>(0.0, 0.0), [&](uint64_t i) { return m.get_element_as_complex(i, i); });
        return out;
    }
    out.kind = ReductionValue::Kind::Real;
    out.r = diag_sum(0.0, [&](uint64_t i) { return m.get_element_as_double(i, i); });
    return out;
}

ReductionValue trace(const MatrixBase& m) {
    return derived_algebra::scalar<ReductionValue>(m, derived_algebra::Rule::Linear, "trace", "", [&] { return trace_compute(m); });
}

ReductionValue sum(const VectorBase& v) {
    if (auto p = unit_reduction_proxy(v)) return sum(*p);
    auto row = as_row_matrix(v);
    return sum(*row);
}

// Entry: extremes (protocol: Adding Operations).
//   result:     the smallest and largest logical value, in the operand's kind (Int: exact,
//               uint64 included; Real; Complex)
//   rules:      an identity: its value and 0, O(1)
//   kernel:     the reduce family (ReduceFamily.hpp) with RealExt / ComplexExt below. Real: nan
//               if any element is nan; Complex: lexicographic, the first nan in row-major order.
namespace {

template <typename W>
struct Ext {
    W lo{}, hi{};
    bool any = false, nan = false;
};

template <typename W>
inline bool is_nan_value(const W& x) {
    if constexpr (std::is_same_v<W, double>) return x != x;
    else if constexpr (std::is_same_v<W, std::complex<double>>) return x.real() != x.real() || x.imag() != x.imag();
    else return false;
}

template <typename W>
inline bool less_than(const W& a, const W& b) {
    if constexpr (std::is_same_v<W, std::complex<double>>) return a.real() < b.real() || (a.real() == b.real() && a.imag() < b.imag());
    else return a < b;
}

template <typename W>
inline void take(Ext<W>& e, const W& x) {
    if (is_nan_value(x)) {
        if (!e.nan) { e.nan = true; e.lo = e.hi = x; }
        return;
    }
    if (e.nan) return;
    if (!e.any) { e.lo = e.hi = x; e.any = true; return; }
    if (less_than(x, e.lo)) e.lo = x;
    if (less_than(e.hi, x)) e.hi = x;
}

template <typename W>
inline void merge(Ext<W>& e, const Ext<W>& f) {
    if (f.nan) { if (!e.nan) { e.nan = true; e.lo = f.lo; e.hi = f.hi; } return; }
    if (f.any) { take(e, f.lo); take(e, f.hi); }
}

// The extremes of p[0, n) into lo / hi (seeded by the caller), nan set if one is nan. The loop
// vectorizes (min / max as selects; the nan test apart); the AVX2 version is the same loop (one
// body, minmax_body) compiled for AVX2 (GCC / Clang `target`, chosen at run time), as the matmul
// kernels' row updates. The baseline is SSE2: 16-byte lanes, no 32-bit-lane integer min.
template <typename T>
PYCAUSET_SCALAR_INLINE void minmax_body(const T* __restrict p, uint64_t n, T& olo, T& ohi, bool& onan) {
    T lo = olo, hi = ohi;
    bool nan = false;
    if constexpr (std::is_floating_point_v<T>) {
        // A sum of v - v is nan iff an element is nan or infinite: it vectorizes, a per-element
        // nan test did not (float64 max ran at 0.5x NumPy). Only then is the span searched for a nan.
        // The reductions are reordered (omp simd, as CpuSolver's dot): exact for min / max, and
        // `bad` only says whether a nan or an infinity was seen.
        T bad = 0;
#pragma omp simd reduction(min : lo) reduction(max : hi) reduction(+ : bad)
        for (uint64_t k = 0; k < n; ++k) {
            const T v = p[k];
            lo = v < lo ? v : lo;
            hi = hi < v ? v : hi;
            bad += v - v;
        }
        if (bad != bad)
            for (uint64_t k = 0; k < n && !nan; ++k) nan = p[k] != p[k];
    } else {
        for (uint64_t k = 0; k < n; ++k) {
            const T v = p[k];
            lo = v < lo ? v : lo;
            hi = hi < v ? v : hi;
        }
    }
    olo = lo;
    ohi = hi;
    onan = onan || nan;
}
template <typename T>
void minmax_span(const T* __restrict p, uint64_t n, T& olo, T& ohi, bool& onan) {
    minmax_body(p, n, olo, ohi, onan);
}
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#define PYCAUSET_HAS_AVX2_MINMAX 1
// minmax_body inlined into a function compiled for AVX2: the loop is vectorized with AVX2 lanes.
template <typename T>
__attribute__((target("avx2"))) void minmax_span_avx2(const T* __restrict p, uint64_t n, T& olo, T& ohi, bool& onan) {
    minmax_body(p, n, olo, ohi, onan);
}
#endif
#if defined(_MSC_VER) && !defined(__clang__) && defined(_M_X64)
#define PYCAUSET_HAS_LANE_MINMAX 1
// MSVC leaves the floating-point loop of minmax_span scalar (0.9 ns an element: float32 max of
// 2^20 elements 0.86 ms, NumPy 0.08), so there the same loop is written over SSE2 or AVX lanes
// (MSVC compiles AVX intrinsics without an /arch switch; chosen at run time). MINPS(v, lo) is
// `v < lo ? v : lo` and MAXPS(v, hi) is `v > hi ? v : hi`, lane by lane: the scalar loop's
// selects, nan handling included.
namespace minmax_lanes {
struct Sse2F {
    using T = float; using V = __m128; static constexpr uint64_t n = 4;
    static V load(const T* p) { return _mm_loadu_ps(p); }
    static void store(T* p, V a) { _mm_storeu_ps(p, a); }
    static V set(T x) { return _mm_set1_ps(x); }
    static V mn(V a, V b) { return _mm_min_ps(a, b); }
    static V mx(V a, V b) { return _mm_max_ps(a, b); }
    static V add(V a, V b) { return _mm_add_ps(a, b); }
    static V sub(V a, V b) { return _mm_sub_ps(a, b); }
};
struct Sse2D {
    using T = double; using V = __m128d; static constexpr uint64_t n = 2;
    static V load(const T* p) { return _mm_loadu_pd(p); }
    static void store(T* p, V a) { _mm_storeu_pd(p, a); }
    static V set(T x) { return _mm_set1_pd(x); }
    static V mn(V a, V b) { return _mm_min_pd(a, b); }
    static V mx(V a, V b) { return _mm_max_pd(a, b); }
    static V add(V a, V b) { return _mm_add_pd(a, b); }
    static V sub(V a, V b) { return _mm_sub_pd(a, b); }
};
struct AvxF {
    using T = float; using V = __m256; static constexpr uint64_t n = 8;
    static V load(const T* p) { return _mm256_loadu_ps(p); }
    static void store(T* p, V a) { _mm256_storeu_ps(p, a); }
    static V set(T x) { return _mm256_set1_ps(x); }
    static V mn(V a, V b) { return _mm256_min_ps(a, b); }
    static V mx(V a, V b) { return _mm256_max_ps(a, b); }
    static V add(V a, V b) { return _mm256_add_ps(a, b); }
    static V sub(V a, V b) { return _mm256_sub_ps(a, b); }
};
struct AvxD {
    using T = double; using V = __m256d; static constexpr uint64_t n = 4;
    static V load(const T* p) { return _mm256_loadu_pd(p); }
    static void store(T* p, V a) { _mm256_storeu_pd(p, a); }
    static V set(T x) { return _mm256_set1_pd(x); }
    static V mn(V a, V b) { return _mm256_min_pd(a, b); }
    static V mx(V a, V b) { return _mm256_max_pd(a, b); }
    static V add(V a, V b) { return _mm256_add_pd(a, b); }
    static V sub(V a, V b) { return _mm256_sub_pd(a, b); }
};
}  // namespace minmax_lanes

// minmax_span over the lanes of L, two accumulators of each kind; the tail and the lanes'
// merge in the scalar form.
template <typename L>
void minmax_span_lanes(const typename L::T* p, uint64_t n, typename L::T& olo, typename L::T& ohi, bool& onan) {
    using T = typename L::T;
    T lo = olo, hi = ohi, bad = 0;
    uint64_t k = 0;
    if (n >= 2 * L::n) {
        auto l0 = L::set(lo), l1 = l0, h0 = L::set(hi), h1 = h0, b0 = L::set(T(0)), b1 = b0;
        for (; k + 2 * L::n <= n; k += 2 * L::n) {
            const auto v0 = L::load(p + k), v1 = L::load(p + k + L::n);
            l0 = L::mn(v0, l0);
            l1 = L::mn(v1, l1);
            h0 = L::mx(v0, h0);
            h1 = L::mx(v1, h1);
            b0 = L::add(b0, L::sub(v0, v0));
            b1 = L::add(b1, L::sub(v1, v1));
        }
        T tl[8], th[8], tb[8];
        L::store(tl, L::mn(l0, l1));
        L::store(th, L::mx(h0, h1));
        L::store(tb, L::add(b0, b1));
        for (uint64_t j = 0; j < L::n; ++j) {
            lo = tl[j] < lo ? tl[j] : lo;
            hi = hi < th[j] ? th[j] : hi;
            bad += tb[j];
        }
    }
    for (; k < n; ++k) {
        const T v = p[k];
        lo = v < lo ? v : lo;
        hi = hi < v ? v : hi;
        bad += v - v;
    }
    bool nan = false;
    if (bad != bad)
        for (uint64_t j = 0; j < n && !nan; ++j) nan = p[j] != p[j];
    olo = lo;
    ohi = hi;
    onan = onan || nan;
}
#endif
template <typename T>
auto pick_minmax_span() -> void (*)(const T*, uint64_t, T&, T&, bool&) {
#ifdef PYCAUSET_HAS_AVX2_MINMAX
    if (cpu_detail::cpu_has_avx2()) return minmax_span_avx2<T>;
#endif
#ifdef PYCAUSET_HAS_LANE_MINMAX
    if constexpr (std::is_same_v<T, float>) {
        return cpu_detail::cpu_has_avx2() ? minmax_span_lanes<minmax_lanes::AvxF> : minmax_span_lanes<minmax_lanes::Sse2F>;
    } else if constexpr (std::is_same_v<T, double>) {
        return cpu_detail::cpu_has_avx2() ? minmax_span_lanes<minmax_lanes::AvxD> : minmax_span_lanes<minmax_lanes::Sse2D>;
    }
#endif
    return minmax_span<T>;
}

// Reductions on the reduce family (ReduceFamily.hpp): the accumulators. Each reads its operand in
// one compute type C (the reader's), the kind of the result fixed by the dtype and the view:
//   Int      integer storage under an exact integer factor (bits: a factor 1): exact, 128 bits;
//   Real     real storage otherwise (integers under a fractional factor: float64);
//   Complex  complex storage or a complex factor.
using reduce::Mirror;

ReductionValue::Kind value_kind(const MatrixBase& m) {
    const DataType dt = m.get_data_type();
    const std::complex<double> f = m.get_scalar();
    if (is_complex_dtype(dt) || f.imag() != 0.0) return ReductionValue::Kind::Complex;
    if (dt == DataType::BIT) return f == std::complex<double>(1.0, 0.0) ? ReductionValue::Kind::Int : ReductionValue::Kind::Real;
    if (is_int_dtype(dt) && scalar::is_exact_int_factor(f)) return ReductionValue::Kind::Int;
    return ReductionValue::Kind::Real;
}

// The type a reduction reads its operand in: integers as stored (bits as int8), floats in the
// narrowest compute type holding them (promotion's compare rule of the dtype with itself),
// float64 / complex128 where the kind is wider than the storage.
DataType reduce_compute(const MatrixBase& m, ReductionValue::Kind k) {
    const DataType dt = m.get_data_type();
    if (k == ReductionValue::Kind::Real && !is_real_float_dtype(dt)) return DataType::FLOAT64;
    if (k == ReductionValue::Kind::Complex && !is_complex_dtype(dt)) return DataType::COMPLEX_FLOAT64;
    if (k == ReductionValue::Kind::Int) return dt == DataType::BIT ? DataType::INT8 : dt;  // (read as stored)
    return promotion::resolve_compare(dt, dt);
}

// A matrix whose transposition does not change the reduction is read as stored (its rows are the
// storage's).
const MatrixBase& as_stored(const MatrixBase& m, std::unique_ptr<MatrixBase>& keep) {
    if (!m.is_transposed()) return m;
    keep = m.transposed_clone();
    return *keep;
}

// Sum of len stored integers, exact. Bytes: SSE2's sum of absolute differences against 0 (eight
// bytes to a 64-bit lane; a signed byte offset by 128 first); 16-bit ones in 32-bit blocks,
// 32-bit ones in 64 bits, 64-bit ones as their high and low halves (each summed in 64 bits). The
// loops vectorize (an int128 per element did not: int8 sum at n = 2048 1.2 ms, NumPy 0.3).
template <typename T>
int128 int_span_sum(const T* __restrict p, uint64_t len) {
    int128 total = 0;
    uint64_t q = 0;
    if constexpr (sizeof(T) == 1) {
#if defined(__SSE2__) || defined(_M_X64)
        const __m128i zero = _mm_setzero_si128(), flip = _mm_set1_epi8(static_cast<char>(0x80));
        __m128i a0 = zero, a1 = zero;
        for (; q + 32 <= len; q += 32) {
            __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + q));
            __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + q + 16));
            if constexpr (std::is_signed_v<T>) v0 = _mm_xor_si128(v0, flip), v1 = _mm_xor_si128(v1, flip);
            a0 = _mm_add_epi64(a0, _mm_sad_epu8(v0, zero));
            a1 = _mm_add_epi64(a1, _mm_sad_epu8(v1, zero));
        }
        alignas(16) uint64_t lane[2];
        _mm_store_si128(reinterpret_cast<__m128i*>(lane), _mm_add_epi64(a0, a1));
        total = static_cast<int128>(lane[0]) + lane[1];
        if constexpr (std::is_signed_v<T>) total -= static_cast<int128>(128) * q;
#endif
        for (; q < len; ++q) total += p[q];
    } else if constexpr (sizeof(T) == 2) {
        using A = std::conditional_t<std::is_signed_v<T>, int32_t, uint32_t>;  // 2^15 values below 2^16
        for (; q < len; q += 32768) {
            const uint64_t e = std::min(len, q + 32768);
            A s = 0;
            for (uint64_t k = q; k < e; ++k) s += static_cast<A>(p[k]);
            total += s;
        }
    } else if constexpr (sizeof(T) == 4) {
        using A = std::conditional_t<std::is_signed_v<T>, int64_t, uint64_t>;
        for (; q < len; q += uint64_t{1} << 30) {
            const uint64_t e = std::min(len, q + (uint64_t{1} << 30));
            A s = 0;
            for (uint64_t k = q; k < e; ++k) s += static_cast<A>(p[k]);
            total += s;
        }
    } else {
        for (; q < len; q += uint64_t{1} << 30) {
            const uint64_t e = std::min(len, q + (uint64_t{1} << 30));
            int64_t hi = 0;
            uint64_t lo = 0;
            for (uint64_t k = q; k < e; ++k) {
                hi += static_cast<int64_t>(p[k] >> 32);  // (arithmetic for int64)
                lo += static_cast<uint32_t>(p[k]);
            }
            total += static_cast<int128>(hi) * (int128{1} << 32) + static_cast<int128>(lo);
        }
    }
    return total;
}

template <typename C>
struct IntSum {
    static constexpr bool kCounts = true, kNegates = false;
    int128 s = 0;
    void values(const C* x, uint64_t len, Mirror m) {
        const int128 v = int_span_sum<C>(x, len);
        s = checked_add(s, m == Mirror::None ? v : 2 * v);
    }
    void repeat(C v, uint64_t count, Mirror m) {
        const int128 t = static_cast<int128>(v) * static_cast<int128>(count);
        s = checked_add(s, m == Mirror::None ? t : 2 * t);
    }
    void scaled(const C*, uint64_t, double, Mirror) {}
    bool covers(C) const { return false; }
    void merge(const IntSum& o) { s = checked_add(s, o.s); }
    bool done() const { return false; }
};

// Floats in double, each span pairwise (NumPy's order within a span); a mirrored span counts
// twice (exact).
template <typename C>
struct RealSum {
    static constexpr bool kCounts = true, kNegates = true;  // (x + -x: 0, or nan from an inf)
    double s = 0.0;
    void add(double v, Mirror m) { s += m == Mirror::None ? v : m == Mirror::Same ? 2 * v : v - v; }
    void values(const C* x, uint64_t len, Mirror m) { add(chunk_sum_real<C>(x, len), m); }
    void scaled(const C* x, uint64_t len, double k, Mirror m) { add(chunk_sum_real_scaled<C>(x, len, k), m); }
    void repeat(C v, uint64_t count, Mirror m) { add(static_cast<double>(count) * static_cast<double>(v), m); }
    bool covers(C) const { return false; }
    void merge(const RealSum& o) { s += o.s; }
    bool done() const { return false; }
};

// Pairwise sum of len complex values stored as interleaved real / imaginary parts (std::complex's
// layout): blocks of at most 256 values in sixteen double lanes, eight values at a time (32 to a
// lane, NumPy's pairwise accuracy).
// It vectorizes; a std::complex accumulator did not (complex64 sum at n = 2048: 1.3 ms, NumPy 0.9).
template <typename R>
static std::complex<double> complex_span_sum(const R* f, uint64_t len) {
    if (len <= 256) {
        double a[16] = {};
        uint64_t q = 0;
        for (; q + 8 <= len; q += 8)
            for (int l = 0; l < 16; ++l) a[l] += static_cast<double>(f[2 * q + l]);
        double re = ((a[0] + a[2]) + (a[4] + a[6])) + ((a[8] + a[10]) + (a[12] + a[14]));
        double im = ((a[1] + a[3]) + (a[5] + a[7])) + ((a[9] + a[11]) + (a[13] + a[15]));
        for (; q < len; ++q) re += static_cast<double>(f[2 * q]), im += static_cast<double>(f[2 * q + 1]);
        return {re, im};
    }
    uint64_t h = len / 2;
    h -= h % 8;
    return complex_span_sum(f, h) + complex_span_sum(f + 2 * h, len - h);
}

template <typename C>
struct ComplexSum {
    static constexpr bool kCounts = true, kNegates = false;
    std::complex<double> s{};
    void values(const C* x, uint64_t len, Mirror m) {
        const auto v = complex_span_sum(reinterpret_cast<const typename C::value_type*>(x), len);
        s += m == Mirror::None ? v : 2.0 * v;
    }
    void repeat(C v, uint64_t count, Mirror m) {
        const std::complex<double> t = static_cast<double>(count) * std::complex<double>(v);
        s += m == Mirror::None ? t : 2.0 * t;
    }
    void scaled(const C*, uint64_t, double, Mirror) {}
    bool covers(C) const { return false; }
    void merge(const ComplexSum& o) { s += o.s; }
    bool done() const { return false; }
};

// Sum of squares |x|^2 in double (the Frobenius norm). Double and float spans through BLAS ddot
// (its run-time AVX2 / FMA kernels; the engine is built for the baseline ISA) in blocks of at
// most 8,192 values: OpenBLAS runs a ddot that short on one thread, so the result is the same for
// any thread count. Single precision is widened to double first (OpenBLAS's dsdot adds in single
// precision: (3e19, 4e19, 0...) gave inf), in SSE2 lanes. Complex: the interleaved parts, re . re + im . im (zdotc
// mixes inf - inf into an infinite element's square). Bytes exactly in 32-bit blocks.
template <typename R>
static double real_squares(const R* x, uint64_t len) {
    constexpr uint64_t kBlock = 8192;
    double s = 0.0;
    if constexpr (std::is_same_v<R, double>) {
        for (uint64_t o = 0; o < len; o += kBlock) {
            const int c = static_cast<int>(std::min(kBlock, len - o));
            s += cblas_ddot(c, x + o, 1, x + o, 1);
        }
    } else if constexpr (std::is_same_v<R, float>) {
        uint64_t q = 0;
#if defined(__SSE2__) || defined(_M_X64)
        // Widened four at a time into eight double lanes (a widening copy and BLAS cost three
        // instructions a value).
        __m128d a0 = _mm_setzero_pd(), a1 = a0, a2 = a0, a3 = a0;
        for (; q + 8 <= len; q += 8) {
            const __m128 v0 = _mm_loadu_ps(x + q), v1 = _mm_loadu_ps(x + q + 4);
            const __m128d d0 = _mm_cvtps_pd(v0), d1 = _mm_cvtps_pd(_mm_movehl_ps(v0, v0));
            const __m128d d2 = _mm_cvtps_pd(v1), d3 = _mm_cvtps_pd(_mm_movehl_ps(v1, v1));
            a0 = _mm_add_pd(a0, _mm_mul_pd(d0, d0)), a1 = _mm_add_pd(a1, _mm_mul_pd(d1, d1));
            a2 = _mm_add_pd(a2, _mm_mul_pd(d2, d2)), a3 = _mm_add_pd(a3, _mm_mul_pd(d3, d3));
        }
        alignas(16) double lane[2];
        _mm_store_pd(lane, _mm_add_pd(_mm_add_pd(a0, a1), _mm_add_pd(a2, a3)));
        s = lane[0] + lane[1];
#endif
        for (; q < len; ++q) s += static_cast<double>(x[q]) * static_cast<double>(x[q]);
    } else if constexpr (sizeof(R) == 1) {
        for (uint64_t o = 0; o < len; o += 32768) {  // 32768 * 255^2 < 2^32
            const uint64_t e = std::min(len, o + 32768);
            uint32_t a = 0;
            for (uint64_t q = o; q < e; ++q) a += static_cast<uint32_t>(static_cast<int32_t>(x[q]) * static_cast<int32_t>(x[q]));
            s += static_cast<double>(a);
        }
    } else {
        double a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        uint64_t q = 0;
        for (; q + 4 <= len; q += 4) {
            const double v0 = static_cast<double>(x[q]), v1 = static_cast<double>(x[q + 1]);
            const double v2 = static_cast<double>(x[q + 2]), v3 = static_cast<double>(x[q + 3]);
            a0 += v0 * v0, a1 += v1 * v1, a2 += v2 * v2, a3 += v3 * v3;
        }
        for (; q < len; ++q) a0 += static_cast<double>(x[q]) * static_cast<double>(x[q]);
        s = (a0 + a1) + (a2 + a3);
    }
    return s;
}

template <typename C>
struct SquareSum {
    static constexpr bool kCounts = true, kNegates = true;  // (a mirror's square is its own)
    double s = 0.0;
    void add(double v, Mirror m) { s += m == Mirror::None ? v : 2 * v; }
    void values(const C* x, uint64_t len, Mirror m) {
        if constexpr (values::is_complex_v<C>) add(real_squares(reinterpret_cast<const typename C::value_type*>(x), 2 * len), m);
        else add(real_squares(x, len), m);
    }
    // The logical values C(double(x) * k) (the reader's rule), squared; four accumulators.
    void scaled(const C* x, uint64_t len, double k, Mirror m) {
        if constexpr (std::is_floating_point_v<C>) {
            double a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            auto sq = [k](C v) {
                const double y = static_cast<double>(detail::round_to_storage<C>(static_cast<double>(v) * k));
                return y * y;
            };
            uint64_t q = 0;
            for (; q + 4 <= len; q += 4) a0 += sq(x[q]), a1 += sq(x[q + 1]), a2 += sq(x[q + 2]), a3 += sq(x[q + 3]);
            for (; q < len; ++q) a0 += sq(x[q]);
            add((a0 + a1) + (a2 + a3), m);
        }
    }
    void repeat(C v, uint64_t count, Mirror m) {
        double q;
        if constexpr (values::is_complex_v<C>) q = std::norm(std::complex<double>(v));
        else q = static_cast<double>(v) * static_cast<double>(v);
        add(static_cast<double>(count) * q, m);
    }
    bool covers(C) const { return false; }
    void merge(const SquareSum& o) { s += o.s; }
    bool done() const { return false; }
};

// Real extremes (integers and floats): the span kernel (pick_minmax_span); a nan makes both nan.
// An antisymmetric span also stands for its negation (floats: integers would wrap at the minimum).
// Bits stop once a 0 and a 1 are seen (`top`: the largest value there can be).
template <typename C>
struct RealExt {
    static constexpr bool kCounts = false, kNegates = std::is_floating_point_v<C>;
    C lo{}, hi{};
    bool any = false, nan = false, bounded = false;
    void (*span)(const C*, uint64_t, C&, C&, bool&) = pick_minmax_span<C>();
    void take(C v) {
        if constexpr (std::is_floating_point_v<C>) {
            if (v != v) { nan = true; return; }
        }
        if (!any) { lo = hi = v; any = true; return; }
        lo = v < lo ? v : lo;
        hi = hi < v ? v : hi;
    }
    void values(const C* x, uint64_t len, Mirror m) {
        if (!len) return;
        C l = x[0], h = x[0];
        span(x, len, l, h, nan);
        if constexpr (std::is_floating_point_v<C>) {
            if (l != l) { nan = true; return; }
        }
        take(l), take(h);
        if constexpr (kNegates) {
            if (m == Mirror::Negated) take(-h), take(-l);
        }
    }
    // The view's x * k is monotone in x (k finite): the stored extremes' images.
    void scaled(const C* x, uint64_t len, double k, Mirror m) {
        if (!len) return;
        C l = x[0], h = x[0];
        span(x, len, l, h, nan);
        if constexpr (std::is_floating_point_v<C>) {
            if (l != l) { nan = true; return; }
        }
        repeat(static_cast<C>(static_cast<double>(l) * k), 1, m);
        repeat(static_cast<C>(static_cast<double>(h) * k), 1, m);
    }
    void repeat(C v, uint64_t, Mirror m) {
        take(v);
        if constexpr (kNegates) {
            if (m == Mirror::Negated) take(-v);
        }
    }
    bool covers(C v) const { return nan || (any && !(v < lo) && !(hi < v) && v == v); }
    void merge(const RealExt& o) {
        nan = nan || o.nan;
        if (o.any) take(o.lo), take(o.hi);
    }
    bool done() const { return nan || (bounded && any && lo <= C(0) && hi >= C(1)); }
};

// Complex extremes: lexicographic, the first nan in row-major order (parts merged in order; a
// mirrored reading meets every nan's upper element before its mirror).
template <typename C>
struct ComplexExt {
    static constexpr bool kCounts = false, kNegates = true;
    Ext<std::complex<double>> e;
    void values(const C* x, uint64_t len, Mirror m) {
        for (uint64_t q = 0; q < len; ++q) repeat(x[q], 1, m);
    }
    void repeat(C v, uint64_t, Mirror m) {
        const std::complex<double> z(v);
        take(e, z);
        if (m == Mirror::Negated) take(e, -z);
    }
    void scaled(const C*, uint64_t, double, Mirror) {}
    bool covers(C v) const {
        const std::complex<double> z(v);
        // (Not once a nan is in: an earlier part may hold the first one.)
        return e.any && !e.nan && !is_nan_value(z) && !less_than(z, e.lo) && !less_than(e.hi, z);
    }
    void merge(const ComplexExt& o) { pycauset::merge(e, o.e); }
    bool done() const { return false; }
};

// f(C{}) in the compute type of m's reduction of kind k.
template <typename F>
void with_reduce_compute(const MatrixBase& m, ReductionValue::Kind k, F&& f) {
    visit_dtype(reduce_compute(m, k), [&](auto ct) {
        using C = typename decltype(ct)::type;
        if constexpr (values::is_reader_v<C>) f(C{});
    });
}

Extremes reduce_extremes(const MatrixBase& m) {
    const ReductionValue::Kind k = value_kind(m);
    std::unique_ptr<MatrixBase> keep;
    // (Complex: a nan result is the first in row-major order, so a transpose is read as it is.)
    const MatrixBase& a = k == ReductionValue::Kind::Complex ? m : as_stored(m, keep);
    ReductionValue lo, hi;
    lo.kind = hi.kind = k;
    with_reduce_compute(m, k, [&](auto c) {
        using C = decltype(c);
        if constexpr (values::is_complex_v<C>) {
            const auto r = reduce::run<C>(a, ComplexExt<C>{});
            lo.c = r.e.lo, hi.c = r.e.hi;
        } else {
            RealExt<C> init;
            init.bounded = m.get_data_type() == DataType::BIT;
            const auto r = reduce::run<C>(a, init);
            if constexpr (std::is_integral_v<C>) {
                lo.i = static_cast<int128>(r.lo), hi.i = static_cast<int128>(r.hi);
            } else {
                const double q = std::numeric_limits<double>::quiet_NaN();
                lo.r = r.nan ? q : static_cast<double>(r.lo), hi.r = r.nan ? q : static_cast<double>(r.hi);
            }
        }
    });
    debug_trace::set_last("reduce.extremes");
    return {lo, hi};
}

}  // namespace

static ReductionValue sum_compute(const MatrixBase& m) {
    if (auto v = product_sum(m)) return *v;
    ReductionValue out;
    out.kind = value_kind(m);
    if (m.rows() == 0 || m.cols() == 0) return out;
    // Causal bits: the order layer's count (a relation held as lists answers without its bits).
    if (const auto* t = dynamic_cast<const TriangularMatrix<bool>*>(&m);
        t && out.kind == ReductionValue::Kind::Int && !m.is_subview()) {
        out.i = count_ones(*t);
        return out;
    }
    std::unique_ptr<MatrixBase> keep;
    const MatrixBase& a = as_stored(m, keep);
    with_reduce_compute(m, out.kind, [&](auto c) {
        using C = decltype(c);
        if constexpr (values::is_complex_v<C>) out.c = reduce::run<C>(a, ComplexSum<C>{}).s;
        else if constexpr (std::is_integral_v<C>) out.i = reduce::run<C>(a, IntSum<C>{}).s;
        else out.r = reduce::run<C>(a, RealSum<C>{}).s;
    });
    debug_trace::set_last("reduce.sum");
    return out;
}

namespace {
// Line sums (int128 / double / complex<double>) as a vector of the sum's dtype.
std::unique_ptr<VectorBase> int_sums_vector(const std::vector<int128>& v, bool is_signed, int axis) {
    bool fit64 = true, fitu = true;
    for (const int128 x : v) {
        fit64 = fit64 && x >= std::numeric_limits<int64_t>::min() && x <= std::numeric_limits<int64_t>::max();
        fitu = fitu && x >= 0 && x <= static_cast<int128>(std::numeric_limits<uint64_t>::max());
    }
    if (is_signed && fit64) {
        auto out = std::make_unique<DenseVector<int64_t>>(v.size(), std::string());
        for (size_t q = 0; q < v.size(); ++q) out->data()[q] = static_cast<int64_t>(v[q]);
        return out;
    }
    if (!fitu)
        throw std::overflow_error(std::string("sum: a ") + (axis == 1 ? "row" : "column") + " sum does not fit " +
                                  (is_signed ? "int64 / uint64" : "uint64") + " (PyCauset does not wrap; NumPy would)");
    auto out = std::make_unique<DenseVector<uint64_t>>(v.size(), std::string());
    for (size_t q = 0; q < v.size(); ++q) out->data()[q] = static_cast<uint64_t>(v[q]);
    return out;
}

template <typename W>
std::unique_ptr<VectorBase> float_sums_vector(const std::vector<W>& v, DataType dt) {
    std::unique_ptr<VectorBase> out;
    visit_dtype(dt, [&](auto tag) {
        using T = typename decltype(tag)::type;
        constexpr bool real = std::is_floating_point_v<T> || std::is_same_v<T, float16_t>;
        constexpr bool cplx = is_complex_storage_v<T>;
        if constexpr ((std::is_same_v<W, double> && real) || (std::is_same_v<W, std::complex<double>> && cplx)) {
            auto o = std::make_unique<DenseVector<T>>(v.size(), std::string());
            for (size_t q = 0; q < v.size(); ++q) o->data()[q] = T(v[q]);  // rounded once
            out = std::move(o);
        }
    });
    if (!out) throw std::logic_error("sum_axis: no result dtype");
    return out;
}
}  // namespace

std::unique_ptr<VectorBase> sum_axis(const MatrixBase& m, int axis) {
    if (pending_product_view(m)) return nullptr;
    const ReductionValue::Kind k = value_kind(m);
    const DataType dt = m.get_data_type();
    // A symmetric matrix's columns are its rows.
    const bool by_rows = axis == 1 || m.get_structure() == Structure::SYMMETRIC;
    std::unique_ptr<VectorBase> out;
    with_reduce_compute(m, k, [&](auto c) {
        using C = decltype(c);
        if constexpr (std::is_integral_v<C>) {
            std::vector<int128> v;
            if (by_rows) {
                const auto rs = reduce::each_row<C>(m, IntSum<C>{});
                if (!rs) return;
                for (const auto& r : *rs) v.push_back(r.s);
            } else {
                using W = std::conditional_t<sizeof(C) <= 4, int64_t, int128>;  // (fewer than 2^31 rows of 32 bits: exact)
                if (m.rows() >= (uint64_t{1} << 31) && sizeof(C) == 4) throw std::length_error("sum_axis: too many rows");
                const auto cs = reduce::column_sums<C, W>(m);
                if (!cs) return;
                v.assign(cs->begin(), cs->end());
            }
            out = int_sums_vector(v, dt == DataType::BIT || !is_unsigned_int_dtype(dt), axis);
        } else {
            using W = std::conditional_t<values::is_complex_v<C>, std::complex<double>, double>;
            std::vector<W> v;
            if (by_rows) {
                bool read = false;
                if constexpr (values::is_complex_v<C>) {
                    if (const auto rs = reduce::each_row<C>(m, ComplexSum<C>{}); (read = rs.has_value()))
                        for (const auto& r : *rs) v.push_back(r.s);
                } else {
                    if (const auto rs = reduce::each_row<C>(m, RealSum<C>{}); (read = rs.has_value()))
                        for (const auto& r : *rs) v.push_back(r.s);
                }
                if (!read) return;
            } else {
                auto cs = reduce::column_sums<C, W>(m);
                if (!cs) return;
                v = std::move(*cs);
            }
            const DataType rd = k == ReductionValue::Kind::Complex ? (is_complex_dtype(dt) ? dt : DataType::COMPLEX_FLOAT64)
                                                                    : (is_real_float_dtype(dt) ? dt : DataType::FLOAT64);
            out = float_sums_vector(v, rd);
        }
    });
    if (out) debug_trace::set_last(by_rows ? "reduce.sum_rows" : "reduce.sum_columns");
    return out;
}

// Entry: the Frobenius norm (NumPy's norm of a matrix; a vector's L2 norm through its 1 x n row).
//   result:  sqrt(sum |x|^2) over the view's logical values (rounded to a half / single view's
//            dtype; integers under an integer factor wrapped first), summed in double
//   kernel:  the reduce family with SquareSum: a mirror counts twice, bits by their counts, a
//            diagonal by its n values; transposition is read as stored
double frobenius_norm(const MatrixBase& m) {
    if (m.rows() == 0 || m.cols() == 0) return 0.0;
    const ReductionValue::Kind k = value_kind(m);
    std::unique_ptr<MatrixBase> keep;
    const MatrixBase& a = as_stored(m, keep);
    double s = 0.0;
    with_reduce_compute(m, k, [&](auto c) {
        using C = decltype(c);
        s = reduce::run<C>(a, SquareSum<C>{}).s;
    });
    debug_trace::set_last("reduce.norm");
    return std::sqrt(s);
}

namespace {

Extremes extremes_compute(const MatrixBase& m) {
    if (m.rows() == 0 || m.cols() == 0)
        throw std::invalid_argument("zero-size array to reduction operation maximum which has no identity");
    const DataType dt = m.get_data_type();
    const std::complex<double> f = m.get_scalar();
    debug_trace::set_last("extremes");
    if (m.get_structure() == Structure::IDENTITY && !m.is_subview()) {
        // O(1): the values are v (the diagonal) and 0 (off it). Read v as the typed readers do
        // (the scan read every diagonal entry: 2^40 of them for identity(2^40) * 2).
        std::complex<double> v{};
        ReductionValue x;
        visit_matrix(m, [&](const auto& t) {
            using T = std::decay_t<decltype(t.get(0, 0))>;
            const T raw = t.get(0, 0);
            if constexpr (std::is_same_v<T, bool>) {
                x.kind = ReductionValue::Kind::Int;
                x.i = raw ? 1 : 0;
                return;
            } else if constexpr (std::is_integral_v<T>) {
                if (scalar::is_exact_int_factor(f)) {
                    x.kind = ReductionValue::Kind::Int;
                    x.i = static_cast<int128>(scalar::wrap_scale(raw, static_cast<int64_t>(f.real())));
                    return;
                }
            }
            v = view_value(raw, f, m.is_conjugated());
        });
        if (x.kind != ReductionValue::Kind::Int) {
            if (is_complex_dtype(dt) || f.imag() != 0.0) { x.kind = ReductionValue::Kind::Complex; x.c = v; }
            else { x.kind = ReductionValue::Kind::Real; x.r = v.real(); }
        }
        if (m.rows() == 1 && m.cols() == 1) return {x, x};
        ReductionValue zero;
        zero.kind = x.kind;
        const bool neg = x.kind == ReductionValue::Kind::Int ? x.i < 0
                       : x.kind == ReductionValue::Kind::Real ? x.r < 0
                       : (x.c.real() < 0 || (x.c.real() == 0 && x.c.imag() < 0));
        const bool nan = x.kind == ReductionValue::Kind::Real ? x.r != x.r
                       : x.kind == ReductionValue::Kind::Complex && (x.c.real() != x.c.real() || x.c.imag() != x.c.imag());
        if (nan) return {x, x};
        return neg ? Extremes{x, zero} : Extremes{zero, x};
    }
    return reduce_extremes(m);
}

}  // namespace

Extremes extremes(const MatrixBase& m) {
    return cached_when<Extremes>(derived_cache::ranges_on(), m, "extremes", "", [&] { return extremes_compute(m); });
}

void record_extremes(const MatrixBase& m, const Extremes& e) {
    if (!derived_cache::ranges_on() || m.is_subview()) return;
    if (const auto* bv = dynamic_cast<const BitView*>(&m); bv && bv->is_materialized()) return;
    const auto mapper = m.shared_mapper();
    if (!mapper) return;
    mapper->cache_put(derived_cache::view_key(m, "extremes", ""), mapper->version(), std::any(e));
}

std::optional<Extremes> kept_extremes(const MatrixBase& m) {
    if (!derived_cache::ranges_on() || m.is_subview()) return std::nullopt;
    if (const auto* bv = dynamic_cast<const BitView*>(&m); bv && bv->is_materialized()) return std::nullopt;
    const auto mapper = m.shared_mapper();
    if (!mapper) return std::nullopt;
    std::any hit;
    if (!mapper->cache_get(derived_cache::view_key(m, "extremes", ""), hit)) return std::nullopt;
    if (const auto* e = std::any_cast<Extremes>(&hit)) return *e;
    return std::nullopt;
}

namespace {
inline void add_magnitude(StoredMagnitudes& acc, double x) {
    x = std::abs(x);
    if (!std::isfinite(x)) {
        acc.nonfinite = true;
    } else if (x != 0.0) {
        acc.hi = std::max(acc.hi, x);
        acc.lo = std::min(acc.lo, x);
    }
}
template <typename T>
inline void add_magnitude(StoredMagnitudes& acc, const T& v) {
    if constexpr (std::is_same_v<T, std::complex<double>> || std::is_same_v<T, std::complex<float>> ||
                  std::is_same_v<T, complex_half>) {
        add_magnitude(acc, static_cast<double>(v.real()));
        add_magnitude(acc, static_cast<double>(v.imag()));
    } else {
        add_magnitude(acc, static_cast<double>(v));
    }
}
inline StoredMagnitudes merge_magnitudes(const StoredMagnitudes& a, const StoredMagnitudes& b) {
    return {std::min(a.lo, b.lo), std::max(a.hi, b.hi), a.nonfinite || b.nonfinite};
}
// A bit view's values are its cells' (the closure's one, -one and zero; a cast view's one, zero,
// shift diagonal and structural zero): no storage scan.
template <typename T>
bool bit_view_magnitudes(const MatrixBase& m, StoredMagnitudes& out) {
    if (const auto* c = dynamic_cast<const BitClosure<T>*>(&m)) {
        add_magnitude(out, c->one());
        add_magnitude(out, c->zero());
        return true;
    }
    if constexpr (!std::is_same_v<T, std::complex<double>>) {
        if (const auto* b = dynamic_cast<const BitScaledMatrix<T>*>(&m)) {
            add_magnitude(out, b->one());
            add_magnitude(out, b->zero());
            if (b->diag()) add_magnitude(out, *b->diag());
            return true;
        }
    }
    return false;
}
}  // namespace

std::optional<StoredMagnitudes> stored_magnitudes(const MatrixBase& m, bool scan) {
    const DataType dt = m.get_data_type();
    if (m.is_subview() || !(is_real_float_dtype(dt) || is_complex_dtype(dt))) return std::nullopt;
    if (const auto* bv = dynamic_cast<const BitView*>(&m)) {
        if (bv->is_materialized()) return std::nullopt;
        StoredMagnitudes out;
        if (bit_view_magnitudes<double>(m, out) || bit_view_magnitudes<std::complex<double>>(m, out)) return out;
        return std::nullopt;
    }
    const auto mapper = m.shared_mapper();
    if (!mapper) return std::nullopt;
    // The storage's, whatever the view: the key names the stored values only.
    const std::string key = std::string("magnitudes|") + dtype_name(dt) + "|" +
                            std::to_string(static_cast<int>(m.get_structure()));
    std::any hit;
    if (mapper->cache_get(key, hit))
        if (const auto* e = std::any_cast<StoredMagnitudes>(&hit)) return *e;
    if (!scan) return std::nullopt;
    const uint64_t version = mapper->version();
    const auto r = visit_matrix(m, [&](const auto& typed) -> std::optional<StoredMagnitudes> {
        using M = std::decay_t<decltype(typed)>;
        using T = std::decay_t<decltype(typed.get(0, 0))>;
        if constexpr (std::is_same_v<T, double> || std::is_same_v<T, std::complex<double>> || std::is_same_v<T, float> ||
                      std::is_same_v<T, std::complex<float>> || std::is_same_v<T, float16_t> ||
                      std::is_same_v<T, complex_half>) {
            const Structure st = m.get_structure();
            const uint64_t rows = m.rows(), cols = m.cols();
            if (st == Structure::DIAGONAL || st == Structure::IDENTITY) {
                StoredMagnitudes acc;
                for (uint64_t i = 0; i < std::min(rows, cols); ++i) add_magnitude(acc, typed.get(i, i));
                return acc;
            }
            if (auto bulk = bulk_sum<StoredMagnitudes, T, M>(
                    typed, m,
                    [](const T* p, uint64_t len) {
                        StoredMagnitudes acc;
                        for (uint64_t q = 0; q < len; ++q) add_magnitude(acc, p[q]);
                        return acc;
                    },
                    merge_magnitudes))
                return bulk;
            StoredMagnitudes acc;
            for (uint64_t i = 0; i < rows; ++i)
                for (uint64_t j = 0; j < cols; ++j) add_magnitude(acc, typed.get(i, j));
            return acc;
        } else {
            return std::nullopt;
        }
    });
    if (r && derived_cache::ranges_on()) mapper->cache_put(key, version, std::any(*r));
    return r;
}

bool view_leaves_range(const MatrixBase& m) {
    const std::complex<double> f = m.is_conjugated() ? std::conj(m.get_scalar()) : m.get_scalar();
    if (f == std::complex<double>(1.0, 0.0) || f == std::complex<double>(-1.0, 0.0)) return false;
    auto s = stored_magnitudes(m, true);
    // A window: its own stored values, read in blocks of rows from a clone without the factor
    // (stored_magnitudes keeps the whole storage's, for unwindowed views). A window takes part
    // in the rule: (M[0:2, 0:1] * 2) * 0.5 of float32 3e38 must not fold to 3e38 (NumPy inf).
    if (!s && m.is_subview() && m.rows() > 0 && m.cols() > 0 &&
        (is_real_float_dtype(m.get_data_type()) || is_complex_dtype(m.get_data_type()))) {
        auto c = m.clone();
        auto* plain = static_cast<MatrixBase*>(c.get());
        plain->set_scalar(1.0);
        plain->set_conjugated(false);
        StoredMagnitudes acc;
        const uint64_t rows = m.rows(), cols = m.cols(), block = std::max<uint64_t>(1, (uint64_t{1} << 16) / cols);
        const bool cplx = is_complex_dtype(m.get_data_type());
        std::vector<double> re(cplx ? 0 : block * cols);
        std::vector<std::complex<double>> z(cplx ? block * cols : 0);
        bool ok = true;
        for (uint64_t i0 = 0; i0 < rows && ok; i0 += block) {
            const uint64_t i1 = std::min(rows, i0 + block), len = (i1 - i0) * cols;
            if (cplx) {
                ok = read_rows(*plain, i0, i1, z.data());
                for (uint64_t k = 0; ok && k < len; ++k) add_magnitude(acc, z[k]);
            } else {
                ok = read_rows(*plain, i0, i1, re.data());
                for (uint64_t k = 0; ok && k < len; ++k) add_magnitude(acc, re[k]);
            }
        }
        if (ok) s = acc;
    }
    if (!s) return false;
    const double re = std::abs(f.real()), im = std::abs(f.imag());
    if (!std::isfinite(re) || !std::isfinite(im)) return true;
    if (s->nonfinite && (re == 0.0 || im != 0.0)) return true;  // 0 * inf, or a complex factor's parts
    if (s->hi == 0.0) return false;                      // all zeros
    const double k = re + im, least = re == 0.0 ? im : im == 0.0 ? re : std::min(re, im);
    // The range of the view's own dtype: a float32 / float16 view's values are rounded to it on
    // every read, as NumPy's every step is ((2 * M) / 4 of 3e38 in float32 would fold to 1.5e38
    // where the steps give inf).
    double top = std::numeric_limits<double>::max(), low = std::numeric_limits<double>::min();
    switch (m.get_data_type()) {
        case DataType::FLOAT32:
        case DataType::COMPLEX_FLOAT32:
            top = std::numeric_limits<float>::max();
            low = std::numeric_limits<float>::min();
            break;
        case DataType::FLOAT16:
        case DataType::COMPLEX_FLOAT16:
            top = 65504.0;
            low = 6.103515625e-05;  // 2^-14, float16's least normal value
            break;
        default:
            break;
    }
    return s->hi * k > top / 2 || s->lo * least < low;
}

Extremes extremes(const VectorBase& v) {
    if (auto p = unit_reduction_proxy(v)) return extremes(*p);
    auto row = as_row_matrix(v);
    return extremes(*row);
}

}  // namespace pycauset
