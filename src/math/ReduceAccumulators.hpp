#pragma once
// The reduce family's accumulators (ReduceFamily.hpp's contract) and the helpers they use: one
// templated accumulator per reduction, shared by the whole-matrix reductions (ReduceWhole.hpp) and
// the reductions along an axis (ReduceLines.hpp). Compiled into a unit per compute type and the
// entries': everything here is in an anonymous namespace (CLAUDE.md: a header compiled into several units).

#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/ClassQuestions.hpp"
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
#include <atomic>
#include <limits>
#include <cmath>
#include <memory>
#include <optional>
#include <bit>
#include <stdexcept>
#include <type_traits>
#include <string>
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
#include "pycauset/math/DtypeRules.hpp"


namespace pycauset {

// Where a reduction along an axis puts its line results: the vector its entry declared (line_dtype), made once
// they are known.
struct LinesOut {
    core::Plan& plan;
    core::StoreId id;
    AxisReduction op;
    int axis;
};
namespace {

PYCAUSET_SCALAR_INLINE int128 checked_add(int128 a, int128 b) {
    int128 out;
    if (add_overflow(a, b, &out)) throw std::overflow_error("sum: integer result does not fit 128 bits");
    return out;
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



template <typename W>
struct Ext {
    W lo{}, hi{};
    bool any = false, nan = false;
};

template <typename W>
inline void take(Ext<W>& e, const W& x) {
    if (rules::Rules<W>::isnan(x)) {
        if (!e.nan) { e.nan = true; e.lo = e.hi = x; }
        return;
    }
    if (e.nan) return;
    if (!e.any) { e.lo = e.hi = x; e.any = true; return; }
    if (rules::Rules<W>::less_no_nan(x, e.lo)) e.lo = x;
    if (rules::Rules<W>::less_no_nan(e.hi, x)) e.hi = x;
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
    if constexpr (rules::Rules<T>::is_real) {
        // A sum of v - v is nan iff an element is nan or infinite: it vectorizes, a per-element
        // nan test did not (float64 max ran at 0.5x NumPy). Only then is the span searched for a nan.
        // The reductions are reordered (omp simd, as the CPU dot): exact for min / max, and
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
using reduce::negated;

inline ReductionValue::Kind value_kind(const MatrixBase& m) {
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
inline DataType reduce_compute(const MatrixBase& m, ReductionValue::Kind k) {
    const DataType dt = m.get_data_type();
    if (k == ReductionValue::Kind::Int) return promotion::resolve_int_loop(dt);  // (read as stored)
    const DataType r = promotion::resolve_reduction(dt, k == ReductionValue::Kind::Complex);
    return promotion::resolve_compare(r, r);
}

// A matrix whose transposition does not change the reduction is read as stored (its rows are the
// storage's).
inline const MatrixBase& as_stored(const MatrixBase& m, std::unique_ptr<MatrixBase>& keep) {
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
            if constexpr (rules::Rules<T>::kind == rules::Kind::Signed) v0 = _mm_xor_si128(v0, flip), v1 = _mm_xor_si128(v1, flip);
            a0 = _mm_add_epi64(a0, _mm_sad_epu8(v0, zero));
            a1 = _mm_add_epi64(a1, _mm_sad_epu8(v1, zero));
        }
        alignas(16) uint64_t lane[2];
        _mm_store_si128(reinterpret_cast<__m128i*>(lane), _mm_add_epi64(a0, a1));
        total = static_cast<int128>(lane[0]) + lane[1];
        if constexpr (rules::Rules<T>::kind == rules::Kind::Signed) total -= static_cast<int128>(128) * q;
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

// n line results as the vector the reduction's entry declared, each written once, as it is known: each(put) calls
// put(q0, q1, line) for blocks of the lines, in any order, from any thread, line(q) being the result of line q (lines_of).
template <typename T, typename Each>
std::unique_ptr<VectorBase> vector_from(const LinesOut& to, uint64_t n, const Each& each) {
    if constexpr (rules::Rules<T>::is_bool) {  // (a byte a line first: blocks of lines share words)
        const core::Plan held = scratch_plan<bool>(n);
        const core::PoolScratch<bool> x(n);
        each([&](uint64_t q0, uint64_t q1, const auto& line) {
            for (uint64_t q = q0; q < q1; ++q) x[q] = line(q);
        });
        auto out = to.plan.make_vector(to.id, MatrixTraits<T>::data_type);
        cls::expect<typename DenseVectorOf<T>::type>(*out).fill([&](uint64_t q) { return x[q]; });
        return out;
    } else {
        auto out = to.plan.make_vector(to.id, MatrixTraits<T>::data_type);
        io::Stored stored(*out, /*whole=*/true);
        io::Rows<T> rows = stored.rows<T>();
        each([&](uint64_t q0, uint64_t q1, const auto& line) {
            for (uint64_t b0 = q0, b1; b0 < q1; b0 = b1) {
                b1 = std::min(q1, b0 + (uint64_t{1} << 16));
                T* const p = rows.flat(b0, b1 - b0);
                for (uint64_t q = b0; q < b1; ++q) p[q - b0] = static_cast<T>(line(q));
                rows.put_flat(p, b0, b1 - b0);
            }
        });
        stored.finish();
        return out;
    }
}

// Exact integer line results (sums, products) as a vector of NumPy's dtype: int64 (signed and
// bool; uint64 where a non-negative one passes int64) or uint64, else OverflowError. (The 64 bits of a value are the
// same in both, so which it is can be settled once every line is written.)
template <typename Each>
std::unique_ptr<VectorBase> int_sums_vector(const LinesOut& to, uint64_t n, const Each& each, bool is_signed) {
    std::atomic<bool> fit64{true}, fitu{true};
    const auto bits = [&](const auto& put) {
        each([&](uint64_t q0, uint64_t q1, const auto& line) {
            bool s = true, u = true;
            put(q0, q1, [&](uint64_t q) {
                const int128 x = line(q);
                s = s && x >= std::numeric_limits<int64_t>::min() && x <= std::numeric_limits<int64_t>::max();
                u = u && x >= 0 && x <= static_cast<int128>(std::numeric_limits<uint64_t>::max());
                return static_cast<uint64_t>(x);
            });
            if (!s) fit64.store(false, std::memory_order_relaxed);
            if (!u) fitu.store(false, std::memory_order_relaxed);
        });
    };
    auto out = is_signed ? vector_from<int64_t>(to, n, bits) : vector_from<uint64_t>(to, n, bits);
    if (is_signed && fit64) return out;
    if (!fitu)
        throw std::overflow_error(std::string(axis_reduction_name(to.op)) + ": a " + (to.axis == 1 ? "row" : "column") +
                                  (to.op == AxisReduction::Prod ? " product" : " sum") + " does not fit " +
                                  (is_signed ? "int64 / uint64" : "uint64") + " (PyCauset does not wrap; NumPy would)");
    return is_signed ? std::make_unique<DenseVector<uint64_t>>(n, out->shared_mapper()) : std::move(out);
}

// Float line results, kept in W, rounded once to dt.
template <typename W, typename Each>
std::unique_ptr<VectorBase> float_sums_vector(const LinesOut& to, uint64_t n, const Each& each, DataType dt) {
    std::unique_ptr<VectorBase> out;
    visit_dtype(dt, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (rules::Rules<T>::is_float && std::is_same_v<typename rules::Rules<T>::Wide, W>)  // T sums in W
            out = vector_from<T>(to, n, each);
    });
    if (!out) throw std::logic_error("reduce_axis: no result dtype");
    return out;
}

// The sums (`kNan`: nansum, nan counted as 0; integers have none): each accumulator's total is
// its Line type (`line`), which it stores into a ReductionValue (`store`), and its row / column
// sums into a vector of the sum's dtype (`lines`).
template <typename C>
struct IntSum {
    // (An antisymmetric span: each element and its mirror, the dtype's wrapped negation: a signed
    // minimum stored through a cast is its own, an unsigned x its 2^k - x.)
    static constexpr bool kCounts = true, kNegates = true, kExact = true;  // (int128: any grouping)
    using Line = int128;
    int128 s = 0;
    Line line() const { return s; }
    void store(ReductionValue& out) const { out.i = s; }
    template <typename Each>
    static std::unique_ptr<VectorBase> lines(const LinesOut& to, uint64_t n, const Each& each, DataType dt) {
        return int_sums_vector(to, n, each, dt == DataType::BIT || !is_unsigned_int_dtype(dt));
    }
    // (The lanes() are functions of their own: inlined into the walk, GCC spilled a register in some units, 1.5
    // instructions a value. ComplexSum's is not: alone, or written over the parts, complex128 took two more.)
    // Column sums: 32-bit values in int64 lanes (exact for the family's 2^16 rows a lane), else int128.
    static constexpr bool kLightLanes = true;
    using Lane = std::conditional_t<sizeof(C) <= 4, int64_t, int128>;
    PYCAUSET_NOINLINE static void lanes(Lane* __restrict z, const C* __restrict x, uint64_t len) {
        for (uint64_t q = 0; q < len; ++q) z[q] += static_cast<Lane>(x[q]);
    }
    void absorb(const Lane& z) { s = checked_add(s, static_cast<int128>(z)); }
    void values(const C* x, uint64_t len, Mirror m) {
        const int128 v = int_span_sum<C>(x, len);
        if (m != Mirror::Negated) return void(s = checked_add(s, m == Mirror::None ? v : 2 * v));
        int128 w = 0;
        for (uint64_t q = 0; q < len; ++q) w += static_cast<int128>(negated(x[q]));
        s = checked_add(checked_add(s, v), w);
    }
    void repeat(C v, uint64_t count, Mirror m) {
        const int128 t = static_cast<int128>(v) * static_cast<int128>(count);
        if (m != Mirror::Negated) return void(s = checked_add(s, m == Mirror::None ? t : 2 * t));
        s = checked_add(checked_add(s, t), static_cast<int128>(negated(v)) * static_cast<int128>(count));
    }
    void scaled(const C*, uint64_t, double, Mirror) {}
    bool covers(C) const { return false; }
    void merge(const IntSum& o) { s = checked_add(s, o.s); }
    bool done() const { return false; }
};

// Floats in double, each span pairwise (NumPy's order within a span); a mirrored span counts
// twice (exact).
template <typename C, bool kNan = false>
struct RealSum {
    static constexpr bool kCounts = true, kNegates = true;  // (x + -x: 0, or nan from an inf)
    using Line = double;
    double s = 0.0;
    Line line() const { return s; }
    void store(ReductionValue& out) const { out.r = s; }
    template <typename Each>
    static std::unique_ptr<VectorBase> lines(const LinesOut& to, uint64_t n, const Each& each, DataType dt) {
        return float_sums_vector<Line>(to, n, each, promotion::resolve_reduction(dt, false));
    }
    void add(double v, Mirror m) { s += m == Mirror::None ? v : m == Mirror::Same ? 2 * v : v - v; }
    // Column sums: each column's values added in row order (NumPy's order along axis 0).
    static constexpr bool kLightLanes = true;
    using Lane = double;
    PYCAUSET_NOINLINE static void lanes(double* __restrict z, const C* __restrict x, uint64_t len) {
        for (uint64_t q = 0; q < len; ++q) {
            const double v = static_cast<double>(x[q]);
            z[q] += kNan && v != v ? 0.0 : v;
        }
    }
    void absorb(double z) { s += z; }
    void values(const C* x, uint64_t len, Mirror m) {
        if constexpr (kNan) {
            add(pairwise_sum<double>([x](uint64_t i) { const double v = static_cast<double>(x[i]); return v == v ? v : 0.0; }, 0, len), m);
        } else {
            add(chunk_sum_real<C>(x, len), m);
        }
    }
    void scaled(const C* x, uint64_t len, double k, Mirror m) {
        if constexpr (kNan) {
            add(pairwise_sum<double>([x, k](uint64_t i) {
                    const double v = detail::round_to_storage<C>(static_cast<double>(x[i]) * k);
                    return v == v ? v : 0.0;
                }, 0, len), m);
        } else {
            add(chunk_sum_real_scaled<C>(x, len, k), m);
        }
    }
    void repeat(C v, uint64_t count, Mirror m) {
        if (kNan && v != v) return;
        add(static_cast<double>(count) * static_cast<double>(v), m);
    }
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

template <typename C, bool kNan = false>
struct ComplexSum {
    static constexpr bool kCounts = true, kNegates = true, kConjugates = true;
    // A span's sum v and its mirror's, added as the mirror's values would be (inf / nan parts kept).
    static std::complex<double> mirrored(std::complex<double> v, Mirror m) {
        if (m == Mirror::Negated) return v - v;
        if (m == Mirror::Conjugated) return v + std::conj(v);
        if (m == Mirror::NegConjugated) return v - std::conj(v);
        return m == Mirror::None ? v : 2.0 * v;
    }
    using R = rules::Rules<C>;
    using Line = std::complex<double>;
    std::complex<double> s{};
    Line line() const { return s; }
    void store(ReductionValue& out) const { out.c = s; }
    template <typename Each>
    static std::unique_ptr<VectorBase> lines(const LinesOut& to, uint64_t n, const Each& each, DataType dt) {
        return float_sums_vector<Line>(to, n, each, promotion::resolve_reduction(dt, true));
    }
    void values(const C* x, uint64_t len, Mirror m) {
        std::complex<double> v{};
        if constexpr (kNan) {  // (blocks of 256 values with each nan one as 0, as NumPy's nansum)
            C buf[256];
            for (uint64_t o = 0; o < len; o += 256) {
                const uint64_t e = std::min<uint64_t>(256, len - o);
                for (uint64_t q = 0; q < e; ++q) buf[q] = R::isnan(x[o + q]) ? C(0) : x[o + q];
                v += complex_span_sum(reinterpret_cast<const typename R::Real*>(buf), e);
            }
        } else {
            v = complex_span_sum(reinterpret_cast<const typename R::Real*>(x), len);
        }
        s += mirrored(v, m);
    }
    // Column sums: the parts of each column's values added in row order.
    static constexpr bool kLightLanes = true;
    using Lane = std::complex<double>;
    // (Parts that widen are added in a function of their own: inside the walk GCC converts them
    // through the stack.)
    PYCAUSET_NOINLINE static void widened_lanes(double* __restrict z, const typename R::Real* __restrict x,
                                                uint64_t parts) {
        for (uint64_t q = 0; q < parts; ++q) z[q] += static_cast<double>(x[q]);
    }
    static void lanes(std::complex<double>* z, const C* x, uint64_t len) {
        double* __restrict zp = reinterpret_cast<double*>(z);
        const auto* __restrict xp = reinterpret_cast<const typename R::Real*>(x);
        if constexpr (!kNan) {
            if constexpr (sizeof(typename R::Real) < sizeof(double)) return widened_lanes(zp, xp, 2 * len);
            std::complex<double>* __restrict zc = z;
            for (uint64_t q = 0; q < len; ++q) zc[q] += std::complex<double>(x[q]);
            return;
        }
        for (uint64_t q = 0; q < 2 * len; q += 2) {
            const double re = static_cast<double>(xp[q]), im = static_cast<double>(xp[q + 1]);
            const bool skip = kNan && (re != re || im != im);
            zp[q] += skip ? 0.0 : re, zp[q + 1] += skip ? 0.0 : im;
        }
    }
    void absorb(const std::complex<double>& z) { s += z; }
    void repeat(C v, uint64_t count, Mirror m) {
        if (kNan && R::isnan(v)) return;
        s += mirrored(static_cast<double>(count) * std::complex<double>(v), m);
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
static constexpr uint64_t kSquaresBlock = 8192;
[[maybe_unused]] static double real_squares(const double* x, uint64_t len) {
    double s = 0.0;
    for (uint64_t o = 0; o < len; o += kSquaresBlock) {
        const int c = static_cast<int>(std::min(kSquaresBlock, len - o));
        s += blas::dot(c, x + o, 1, x + o, 1, false, false);
    }
    return s;
}
[[maybe_unused]] static double real_squares(const float* x, uint64_t len) {
    double s = 0.0;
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
    return s;
}
template <typename R>
static double real_squares(const R* x, uint64_t len) {  // integers
    double s = 0.0;
    if constexpr (sizeof(R) == 1) {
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
    static constexpr bool kCounts = true, kNegates = true, kConjugates = true;  // (a mirror's square is its own)
    double s = 0.0;
    void add(double v, Mirror m) { s += m == Mirror::None ? v : 2 * v; }
    using R = rules::Rules<C>;
    // (A complex span is its interleaved parts.)
    void values(const C* x, uint64_t len, Mirror m) {
        add(real_squares(reinterpret_cast<const typename R::Real*>(x), R::parts * len), m);
    }
    // The logical values C(double(x) * k) (the reader's rule), squared; four accumulators.
    void scaled(const C* x, uint64_t len, double k, Mirror m) {
        double a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        auto sq = [k](C v) { return R::abs2(R::scaled(v, k)); };
        uint64_t q = 0;
        for (; q + 4 <= len; q += 4) a0 += sq(x[q]), a1 += sq(x[q + 1]), a2 += sq(x[q + 2]), a3 += sq(x[q + 3]);
        for (; q < len; ++q) a0 += sq(x[q]);
        add((a0 + a1) + (a2 + a3), m);
    }
    void repeat(C v, uint64_t count, Mirror m) { add(static_cast<double>(count) * R::abs2(v), m); }
    // Column sums of |x|^2, a row at a time (down the columns: the stored order, NumPy's along axis 0).
    static constexpr bool kLightLanes = true;
    using Lane = double;
    PYCAUSET_NOINLINE static void lanes(double* __restrict z, const C* __restrict x, uint64_t len) {
        for (uint64_t q = 0; q < len; ++q) z[q] += R::abs2(x[q]);
    }
    void absorb(double z) { s += z; }
    bool covers(C) const { return false; }
    void merge(const SquareSum& o) { s += o.s; }
    bool done() const { return false; }
};

// |x|^p in double, summed: NumPy's vector p-norm before its root (p = 1; 0.5 and -1 as NumPy's
// power takes them, sqrt and 1 / |x|; any other p by pow); with p = +-inf the largest / least |x|
// instead (a nan makes it nan, as NumPy's max). |-x| = |conj x| = |x|: a mirrored span counts
// twice in a sum, once in an extreme. (p = 2 is SquareSum's, p = 0 Count's.)
// kOrd, picked once a call: 1 (p = 1), kInf (p = inf), -kInf (p = -inf) or 0 (any other p). The
// first three give the columns their lanes (|x| summed, or the largest / least |x|, a row at a
// time down the columns: the stored order); any other p's |x|^p needs the runtime p, which the
// family's static lanes() cannot see, so its columns take the family's other routes.
inline constexpr int kInfOrd = 1 << 20;
template <typename C, int kOrd = 0>
struct AbsPower {
    static constexpr bool kCounts = true, kNegates = true, kConjugates = true;
    static constexpr bool kMirrorBlind = true;  // (|-x| = |conj x| = |x|)
    static constexpr bool kLightLanes = kOrd != 0;  // (a general p has none)
    using R = rules::Rules<C>;
    struct ExtLane {  // the largest / least |x| of a column part (seen: any row; a nan stays)
        double v = 0.0;
        bool seen = false;
    };
    using Lane = std::conditional_t<kOrd == 1, double, std::conditional_t<kOrd == kInfOrd || kOrd == -kInfOrd, ExtLane, void>>;
    static PYCAUSET_SCALAR_INLINE void into_lane(ExtLane& l, double a) {
        if (l.seen && l.v != l.v) return;
        if (!l.seen || a != a || (kOrd > 0 ? a > l.v : a < l.v)) l.v = a;
        l.seen = true;
    }
    template <typename L = Lane>
    PYCAUSET_NOINLINE static void lanes(L* __restrict z, const C* __restrict x, uint64_t len) {
        if constexpr (kOrd == 1) {
            for (uint64_t q = 0; q < len; ++q) z[q] += R::abs(x[q]);
        } else {
            for (uint64_t q = 0; q < len; ++q) into_lane(z[q], R::abs(x[q]));
        }
    }
    template <typename L = Lane>
    static void join(L& z, const L& y) {
        if constexpr (kOrd == 1) {
            z += y;
        } else if (y.seen) {
            into_lane(z, y.v);
        }
    }
    template <typename L = Lane>
    void absorb(const L& z) {
        if constexpr (kOrd == 1) {
            s += z;
        } else if (z.seen) {
            take(z.v, 1, Mirror::None);
        }
    }
    double p = 1.0;
    double s = 0.0;    // the sum, or the extreme seen so far
    bool any = false;  // (an extreme: whether a value was seen)
    double term(double a) const { return p == 1 ? a : p == 0.5 ? std::sqrt(a) : p == -1 ? 1.0 / a : std::pow(a, p); }
    void take(double a, double count, Mirror m) {
        if (!std::isinf(p)) {
            s += term(a) * (m == Mirror::None ? count : 2 * count);
        } else if (std::isnan(a) || std::isnan(s)) {
            s = std::nan(""), any = true;
        } else if (!any || (p > 0 ? a > s : a < s)) {
            s = a, any = true;
        }
    }
    template <typename Get>
    void span(uint64_t len, const Get& get, Mirror m) {
        if (std::isinf(p)) {
            for (uint64_t q = 0; q < len; ++q) take(get(q), 1, m);
            return;
        }
        double a0 = 0, a1 = 0, a2 = 0, a3 = 0;  // (four running sums: one chain is the adds' latency)
        uint64_t q = 0;
        for (; q + 4 <= len; q += 4) a0 += term(get(q)), a1 += term(get(q + 1)), a2 += term(get(q + 2)), a3 += term(get(q + 3));
        for (; q < len; ++q) a0 += term(get(q));
        const double t = (a0 + a1) + (a2 + a3);
        s += m == Mirror::None ? t : 2 * t;
    }
    void values(const C* x, uint64_t len, Mirror m) {
        span(len, [x](uint64_t q) { return R::abs(x[q]); }, m);
    }
    void scaled(const C* x, uint64_t len, double k, Mirror m) {
        span(len, [x, k](uint64_t q) { return R::abs(R::scaled(x[q], k)); }, m);
    }
    void repeat(C v, uint64_t count, Mirror m) {
        if (count) take(R::abs(v), static_cast<double>(count), m);
    }
    bool covers(C) const { return false; }
    void merge(const AbsPower& o) {
        if (std::isinf(p)) {
            if (o.any) take(o.s, 1, Mirror::None);
        } else {
            s += o.s;
        }
    }
    bool done() const { return false; }
};

// Real extremes (integers and floats): the span kernel (pick_minmax_span); a nan makes both nan
// (kNan: nanmax / nanmin, a nan is passed over; none but nans: nan). An antisymmetric span also
// stands for its negation (the dtype's: an integer's wraps, so where the span's least value
// negates below its largest one's negation, a signed minimum or an unsigned 0, element by
// element). Bits stop once a 0 and a 1 are seen (`top`: the largest value there can be).
template <typename C, bool kNan = false>
struct RealExt {
    using R = rules::Rules<C>;
    static constexpr bool kCounts = false, kNegates = true;
    C lo{}, hi{};
    bool any = false, nan = false, bounded = false;
    void (*span)(const C*, uint64_t, C&, C&, bool&) = pick_minmax_span<C>();
    void take(C v) {
        if (R::isnan(v)) { nan = nan || !kNan; return; }
        if (!any) { lo = hi = v; any = true; return; }
        lo = v < lo ? v : lo;
        hi = hi < v ? v : hi;
    }
    void values(const C* x, uint64_t len, Mirror m) {
        if (!len) return;
        C l = x[0], h = x[0];
        bool seen = false;
        span(x, len, l, h, seen);
        if (seen || R::isnan(l)) {
            if (!kNan) { nan = true; return; }
            for (uint64_t q = 0; q < len; ++q) repeat(x[q], 1, m);  // (the values apart from the nans)
            return;
        }
        take(l), take(h);
        if (m != Mirror::Negated) return;
        if (negated(h) <= negated(l)) return take(negated(h)), take(negated(l));
        for (uint64_t q = 0; q < len; ++q) take(negated(x[q]));
    }
    // The view's x * k is monotone in x (k finite): the stored extremes' images.
    void scaled(const C* x, uint64_t len, double k, Mirror m) {
        if (!len) return;
        C l = x[0], h = x[0];
        bool seen = false;
        span(x, len, l, h, seen);
        if (seen || R::isnan(l)) {
            if (!kNan) { nan = true; return; }
            for (uint64_t q = 0; q < len; ++q) repeat(R::scaled(x[q], k), 1, m);
            return;
        }
        repeat(R::scaled(l, k), 1, m);
        repeat(R::scaled(h, k), 1, m);
    }
    void repeat(C v, uint64_t, Mirror m) {
        take(v);
        if (m == Mirror::Negated) take(negated(v));
    }
    bool covers(C v) const { return (kNan && R::isnan(v)) || nan || (any && !(v < lo) && !(hi < v) && v == v); }
    void merge(const RealExt& o) {
        nan = nan || o.nan;
        if (o.any) take(o.lo), take(o.hi);
    }
    // Each column's lane (arithmetic C): its running extremes, a row at a time, branch-free
    // (selects that vectorize). Lane{} has none seen: lo above every value, hi below. A nan is
    // kept in lo (it stays there: no comparison with it holds), unless kNan skips it.
    struct ExtLane {
        C lo = std::numeric_limits<C>::has_infinity ? std::numeric_limits<C>::infinity() : std::numeric_limits<C>::max();
        C hi = std::numeric_limits<C>::has_infinity ? -std::numeric_limits<C>::infinity() : std::numeric_limits<C>::lowest();
    };
    using Lane = std::conditional_t<(R::is_int || R::is_real) && !R::is_half, ExtLane, void>;
    template <typename L = Lane>
    PYCAUSET_NOINLINE static void lanes(L* __restrict z, const C* __restrict x, uint64_t len) {
        if constexpr (!kNan && R::is_real) {
            // (As minmax_body: a sum of v - v is nan iff a nan or an infinity is there; only then
            // the per-element nan test, which does not vectorize.)
            C bad = 0;
#pragma omp simd reduction(+ : bad)
            for (uint64_t q = 0; q < len; ++q) bad += x[q] - x[q];
            if (bad != bad) {
                for (uint64_t q = 0; q < len; ++q) {
                    const C v = x[q];
                    z[q].lo = (v < z[q].lo || v != v) ? v : z[q].lo;
                    z[q].hi = z[q].hi < v ? v : z[q].hi;
                }
                return;
            }
        }
        for (uint64_t q = 0; q < len; ++q) {
            const C v = x[q];
            z[q].lo = v < z[q].lo ? v : z[q].lo;
            z[q].hi = z[q].hi < v ? v : z[q].hi;
        }
    }
    template <typename L = Lane>
    static void join(L& z, const L& y) {
        z.lo = (y.lo < z.lo || y.lo != y.lo) ? y.lo : z.lo;
        z.hi = z.hi < y.hi ? y.hi : z.hi;
    }
    template <typename L = Lane>
    void absorb(const L& z) {
        if (z.lo != z.lo) {
            nan = true;
            return;
        }
        if (!(z.hi < z.lo)) take(z.lo), take(z.hi);  // (none seen: lo above hi)
    }
    bool done() const { return nan || (bounded && any && lo <= C(0) && hi >= C(1)); }
    // Into lo / hi of their kind (Int: exact; Real: nan if any element is).
    void store(ReductionValue& l, ReductionValue& h) const {
        if (l.kind == ReductionValue::Kind::Int) {
            l.i = static_cast<int128>(lo), h.i = static_cast<int128>(hi);
            return;
        }
        const double q = std::numeric_limits<double>::quiet_NaN();
        l.r = nan || !any ? q : static_cast<double>(lo), h.r = nan || !any ? q : static_cast<double>(hi);
    }
    // The line's least (lo) or largest value, nan as store.
    C line(bool high) const { return nan || !any ? std::numeric_limits<C>::quiet_NaN() : high ? hi : lo; }
};

// Complex extremes: lexicographic, the first nan in row-major order (parts merged in order; a
// mirrored reading meets every nan's upper element before its mirror).
template <typename C, bool kNan = false>
struct ComplexExt {
    static constexpr bool kCounts = false, kNegates = true, kConjugates = true;
    // Its nan is the first by position: read out of order (reduce::Transposed's stored order), at()
    // gives each span's logical position and the nan with the smallest one is kept.
    static constexpr bool kFirstByPosition = !kNan;
    using W = rules::Rules<std::complex<double>>;
    Ext<std::complex<double>> e;
    uint64_t p = 0, d = 1, nan_at = ~uint64_t{0};
    bool placed = false;
    void at(uint64_t k, uint64_t step) { p = k, d = step, placed = true; }
    void values(const C* x, uint64_t len, Mirror m) {
        for (uint64_t q = 0; q < len; ++q) one(x[q], q, m);
    }
    void repeat(C v, uint64_t, Mirror m) { one(v, 0, m); }
    void one(C v, uint64_t q, Mirror m) {
        const std::complex<double> z(v);
        if (W::isnan(z)) {
            if (kNan) return;
            if (placed && (!e.nan || p + q * d < nan_at)) e.nan = false, nan_at = p + q * d;
        }
        take(e, z);
        if (m == Mirror::Negated) take(e, -z);
        if (m == Mirror::Conjugated) take(e, std::conj(z));
        if (m == Mirror::NegConjugated) take(e, -std::conj(z));
    }
    void scaled(const C*, uint64_t, double, Mirror) {}
    bool covers(C v) const {
        const std::complex<double> z(v);
        if (kNan && W::isnan(z)) return true;
        // (Not once a nan is in: an earlier part may hold the first one.)
        return e.any && !e.nan && !W::isnan(z) && !W::less_no_nan(z, e.lo) && !W::less_no_nan(e.hi, z);
    }
    void merge(const ComplexExt& o) {
        if (o.placed && o.e.nan && (!e.nan || o.nan_at < nan_at)) e.nan = false, nan_at = o.nan_at;  // (o's is first)
        placed = placed || o.placed;
        pycauset::merge(e, o.e);
    }
    bool done() const { return false; }
    // (None but nans, kNan: nan, as NumPy's nan + 0j.)
    std::complex<double> none() const { return {std::numeric_limits<double>::quiet_NaN(), 0.0}; }
    void store(ReductionValue& l, ReductionValue& h) const {
        const bool empty = !e.any && !e.nan;
        l.c = empty ? none() : e.lo, h.c = empty ? none() : e.hi;
    }
    C line(bool high) const { return !e.any && !e.nan ? C(none()) : C(high ? e.hi : e.lo); }
};

// The accumulator of each reduction for compute type C.
template <typename C, bool kNan = false>
using SumOf = std::conditional_t<rules::Rules<C>::is_complex, ComplexSum<C, kNan>,
                                 std::conditional_t<rules::Rules<C>::is_real, RealSum<C, kNan>, IntSum<C>>>;
template <typename C, bool kNan = false>
using ExtremesOf = std::conditional_t<rules::Rules<C>::is_complex, ComplexExt<C, kNan>, RealExt<C, kNan && rules::Rules<C>::is_real>>;

// f(C{}) in the compute type of m's reduction of kind k.
template <typename F>
void with_reduce_compute(const MatrixBase& m, ReductionValue::Kind k, F&& f) {
    visit_dtype(reduce_compute(m, k), [&](auto ct) {
        using C = typename decltype(ct)::type;
        if constexpr (values::is_compute_v<C>) f(C{});
    });
}

// Whether a wanted value (a zero, or a non-zero: nan is one) occurs: only which values occur, done
// at the first.
template <typename C>
struct Seen {
    static constexpr bool kCounts = false, kNegates = true, kConjugates = true;
    static constexpr bool kMirrorBlind = true;  // (-x, conj(x): zero iff x is)
    using R = rules::Rules<C>;
    bool zero = false, hit = false;
    bool wanted(C v) const { return (v == C(0)) == zero; }
    void values(const C* x, uint64_t len, Mirror) {  // (blocks of 256 without a branch: they vectorize)
        for (uint64_t o = 0; o < len && !hit; o += 256) {
            const uint64_t e = std::min<uint64_t>(len, o + 256);
            bool h = false;
            for (uint64_t q = o; q < e; ++q) h |= wanted(x[q]);
            hit = h;
        }
    }
    void scaled(const C* x, uint64_t len, double k, Mirror) {
        if constexpr (R::scaled_reads)
            for (uint64_t q = 0; q < len && !hit; ++q) hit = wanted(R::scaled(x[q], k));
    }
    void repeat(C v, uint64_t count, Mirror) { hit = hit || (count && wanted(v)); }
    bool covers(C v) const { return hit || !wanted(v); }
    void merge(const Seen& o) { hit = hit || o.hit; }
    // Each column's lane: bit 0 a non-zero seen, bit 1 a zero (a byte a column: it vectorizes).
    static constexpr bool kLightLanes = true;
    using Lane = uint8_t;
    PYCAUSET_NOINLINE static void lanes(uint8_t* __restrict z, const C* __restrict x, uint64_t len) {
        for (uint64_t q = 0; q < len; ++q) z[q] |= x[q] == C(0) ? 2 : 1;
    }
    void absorb(uint8_t z) { hit = hit || (z & (zero ? 2 : 1)) != 0; }
    static void join(uint8_t& z, uint8_t y) { z |= y; }  // (bits, not counts: StreamFamily.hpp join_lane)
    bool done() const { return hit; }
};

// Products. Integers exactly: int128, a zero settles it, and past 2^64 in magnitude no later
// factor (|x| >= 1) brings it back (`big`: OverflowError unless a zero comes). Floats in double /
// complex128 (NumPy's (ac - bd) + (ad + bc) i), each span in four running products; a repeat is a
// power by squaring; a mirrored span counts twice.
inline double times(double a, double b) { return a * b; }
inline std::complex<double> times(std::complex<double> a, std::complex<double> b) {
    return {a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real()};
}
template <typename W>
W power(W v, uint64_t count) {
    W r(1.0);
    for (; count; count >>= 1, v = times(v, v))
        if (count & 1) r = times(r, v);
    return r;
}

template <typename C>
struct IntProd {
    static constexpr bool kCounts = true, kNegates = false, kExact = true;
    using Line = int128;
    int128 p = 1;
    bool zero = false, big = false;
    void mul(int128 v) {
        if (v == 0) { zero = true; return; }
        if (big) return;
        int128 r;
        const int128 top = static_cast<int128>(1) << 64;
        if (mul_overflow(p, v, &r) || r > top || r < -top) { big = true; return; }
        p = r;
    }
    Line line() const {
        if (zero) return 0;
        if (big) throw std::overflow_error("prod: the product does not fit int64 / uint64 (PyCauset does not wrap; NumPy would)");
        return p;
    }
    void store(ReductionValue& out) const { out.i = line(); }
    template <typename Each>
    static std::unique_ptr<VectorBase> lines(const LinesOut& to, uint64_t n, const Each& each, DataType dt) {
        return int_sums_vector(to, n, each, dt == DataType::BIT || !is_unsigned_int_dtype(dt));
    }
    void values(const C* x, uint64_t len, Mirror m) {
        IntProd s = *this;  // (a local: its value stays in registers, 1.5x faster than through this)
        uint64_t q = 0;
        for (; q < len && !s.zero && !s.big; ++q) {
            s.mul(static_cast<int128>(x[q]));
            if (m != Mirror::None) s.mul(static_cast<int128>(x[q]));
        }
        for (; q < len && !s.zero; ++q) s.zero = x[q] == C(0);  // (past the range only a zero can change it)
        *this = s;
    }
    void repeat(C v, uint64_t count, Mirror m) {
        if (m != Mirror::None) count *= 2;
        if (!count || zero) return;
        const int128 w = static_cast<int128>(v);
        if (w == 0 || w == 1) { mul(w); return; }
        if (w == -1) { if (count & 1) mul(-1); return; }
        for (uint64_t q = 0; q < count && !big; ++q) mul(w);  // (|w| >= 2: big within 65 steps)
    }
    void scaled(const C*, uint64_t, double, Mirror) {}
    bool covers(C) const { return false; }
    void merge(const IntProd& o) {
        if (o.zero) zero = true;
        if (zero) return;
        if (o.big) big = true;
        else mul(o.p);
    }
    bool done() const { return zero; }
};

// Floats: a part whose product is 0 (a zero factor, or an underflow) settles the product at 0
// unless an element is inf or nan (NumPy's order: the zero comes first in a causal matrix's row 0,
// so 2.5 * C's product is 0, where its parts' powers alone overflow to inf, and 0 * inf is nan).
template <typename C>
struct FloatProd {
    static constexpr bool kCounts = true, kNegates = true, kConjugates = true;
    using R = rules::Rules<C>;
    using Line = typename R::Wide;  // double or complex<double>
    Line p = Line(1.0);
    bool zero = false, special = false;  // a part's product is 0; an element is not finite
    static bool finite(double v) { return std::isfinite(v); }
    static bool finite(std::complex<double> v) { return std::isfinite(v.real()) && std::isfinite(v.imag()); }
    Line line() const { return zero && !special ? Line(0.0) : p; }
    void store(ReductionValue& out) const { put(out, line()); }
    static void put(ReductionValue& out, double v) { out.r = v; }
    static void put(ReductionValue& out, std::complex<double> v) { out.c = v; }
    template <typename Each>
    static std::unique_ptr<VectorBase> lines(const LinesOut& to, uint64_t n, const Each& each, DataType dt) {
        return float_sums_vector<Line>(to, n, each, promotion::resolve_reduction(dt, R::is_complex));
    }
    // A part's product t of `count` elements e(0..len) (scanned only when t is not finite: for an
    // element that is not finite, and for a zero, which a running product that overflowed first
    // turns into nan; the zero settles the line however the route cuts it into parts, catalog
    // 628), times its mirror's: t again, its conjugate, and (-1)^count where the mirror negates.
    template <typename E>
    void take(Line t, Mirror m, uint64_t count, uint64_t len, const E& e) {
        if (t == Line(0.0)) zero = true;
        if (!finite(t)) {
            bool z = false;
            for (uint64_t q = 0; q < len && !special; ++q) {
                const Line v = e(q);
                special = !finite(v);
                z = z || v == Line(0.0);
            }
            zero = zero || z;
        }
        if (m == Mirror::None) { p = times(p, t); return; }
        Line u = t;
        if constexpr (R::is_complex) {
            if (m == Mirror::Conjugated || m == Mirror::NegConjugated) u = std::conj(t);
        }
        if ((m == Mirror::Negated || m == Mirror::NegConjugated) && (count & 1)) u = -u;
        p = times(p, times(t, u));
    }
    void values(const C* x, uint64_t len, Mirror m) {
        Line a0(1.0), a1(1.0), a2(1.0), a3(1.0);
        uint64_t q = 0;
        for (; q + 4 <= len; q += 4) {
            a0 = times(a0, R::widen(x[q])), a1 = times(a1, R::widen(x[q + 1]));
            a2 = times(a2, R::widen(x[q + 2])), a3 = times(a3, R::widen(x[q + 3]));
        }
        for (; q < len; ++q) a0 = times(a0, R::widen(x[q]));
        take(times(times(a0, a1), times(a2, a3)), m, len, len, [x](uint64_t i) { return R::widen(x[i]); });
    }
    void scaled(const C* x, uint64_t len, double k, Mirror m) {
        const auto e = [x, k](uint64_t i) { return R::widen(R::scaled(x[i], k)); };
        Line a(1.0);
        for (uint64_t q = 0; q < len; ++q) a = times(a, e(q));
        take(a, m, len, len, e);
    }
    void repeat(C v, uint64_t count, Mirror m) {
        const Line w = R::widen(v);
        take(power(w, count), m, count, count ? 1 : 0, [w](uint64_t) { return w; });
    }
    bool covers(C) const { return false; }
    void merge(const FloatProd& o) {
        p = times(p, o.p);
        zero = zero || o.zero, special = special || o.special;
    }
    bool done() const { return false; }
};

template <typename C>
using ProdOf = std::conditional_t<rules::Rules<C>::is_float, FloatProd<C>, IntProd<C>>;

// How many values are non-zero (count_nonzero; nan is non-zero), or, with kNan, are not nan
// (nanmean's count). Bits by their popcount.
template <typename C, bool kNan = false>
struct Count {
    static constexpr bool kCounts = true, kNegates = true, kConjugates = true;  // (-x, conj(x): zero / nan iff x is)
    static constexpr bool kMirrorBlind = true, kExact = true;  // (an integer count: any grouping)
    using R = rules::Rules<C>;
    uint64_t c = 0;
    static PYCAUSET_SCALAR_INLINE bool hit(C v) { return kNan ? !R::isnan(v) : !(v == C(0)); }
    // Counted in blocks in a counter as wide as a value (8 bits for bytes: 16 to a vector), which
    // vectorizes; a 64-bit counter for bytes ran at a quarter of NumPy's speed.
    using K = std::conditional_t<sizeof(C) == 1, uint8_t, std::conditional_t<sizeof(C) == 2, uint16_t, uint64_t>>;
    void values(const C* x, uint64_t len, Mirror m) {
        constexpr uint64_t kBlock = std::numeric_limits<K>::max();
        uint64_t k = 0;
        for (uint64_t o = 0; o < len; o += kBlock) {
            const uint64_t e = std::min(len, o + kBlock);
            K b = 0;
            for (uint64_t q = o; q < e; ++q) b += hit(x[q]) ? 1 : 0;
            k += b;
        }
        c += m == Mirror::None ? k : 2 * k;
    }
    void scaled(const C* x, uint64_t len, double f, Mirror m) {
        uint64_t k = 0;
        for (uint64_t q = 0; q < len; ++q) k += hit(R::scaled(x[q], f)) ? 1 : 0;
        c += m == Mirror::None ? k : 2 * k;
    }
    void repeat(C v, uint64_t count, Mirror m) {
        if (hit(v)) c += m == Mirror::None ? count : 2 * count;
    }
    bool covers(C) const { return false; }
    void merge(const Count& o) { c += o.c; }
    // Each column's lane: its count (absorbed every kLaneRows rows).
    using Lane = uint64_t;
    static constexpr bool kLightLanes = true;
    PYCAUSET_NOINLINE static void lanes(uint64_t* __restrict z, const C* __restrict x, uint64_t len) {
        for (uint64_t q = 0; q < len; ++q) z[q] += hit(x[q]) ? 1 : 0;
    }
    void absorb(uint64_t z) { c += z; }
    bool done() const { return false; }
};

// Two reductions in one pass (nanmean: the sum and the count of what is not nan): every span, run
// and repeat goes to both, so the operand is read once for the two. At most one of them may depend
// on the grouping of its spans (the other kExact), and what that one says of its lanes (kLightLanes) is the
// pair's, so its values are those it has alone. No positions.
template <typename A, typename B>
struct Both {
    static_assert(reduce::exact_v<A> || reduce::exact_v<B>, "Both: one of the two must be exact (its values the same in any grouping)");
    static_assert(!reduce::positions_v<A> && !reduce::positions_v<B>, "Both: no positional accumulator");
    static constexpr bool kCounts = A::kCounts || B::kCounts, kNegates = A::kNegates && B::kNegates;
    static constexpr bool kConjugates = reduce::conjugates_v<A> && reduce::conjugates_v<B>;
    static constexpr bool kMirrorBlind = reduce::mirror_blind_v<A> && reduce::mirror_blind_v<B>;
    static constexpr bool kExact = reduce::exact_v<A> && reduce::exact_v<B>;
    A a{};
    B b{};
    template <typename C>
    void values(const C* x, uint64_t len, Mirror m) { a.values(x, len, m), b.values(x, len, m); }
    template <typename C>
    void scaled(const C* x, uint64_t len, double k, Mirror m) { a.scaled(x, len, k, m), b.scaled(x, len, k, m); }
    template <typename C>
    void repeat(C v, uint64_t count, Mirror m) { a.repeat(v, count, m), b.repeat(v, count, m); }
    template <typename C>
    bool covers(C v) const { return a.covers(v) && b.covers(v); }
    void merge(const Both& o) { a.merge(o.a), b.merge(o.b); }
    bool done() const { return a.done() && b.done(); }
    // Lanes where both have them: a column's two lanes side by side.
    struct Pair {
        typename reduce::LaneOf<A, int>::type a{};
        typename reduce::LaneOf<B, int>::type b{};
    };
    using Lane = std::conditional_t<reduce::lanes_v<A> && reduce::lanes_v<B>, Pair, void>;
    static constexpr bool kLightLanes = reduce::exact_v<A> ? stream::light_lanes_v<B> : stream::light_lanes_v<A>;
    template <typename C>
    static void lanes(Pair* __restrict z, const C* __restrict x, uint64_t len) {
        for (uint64_t q = 0; q < len; ++q) A::lanes(&z[q].a, x + q, 1), B::lanes(&z[q].b, x + q, 1);
    }
    static void join(Pair& z, const Pair& y) { reduce::join_lane<A>(z.a, y.a), reduce::join_lane<B>(z.b, y.b); }
    void absorb(const Pair& z) { a.absorb(z.a), b.absorb(z.b); }
};

// The sum of |x - mean|^2 in double (var / std) in one pass: each span's own mean and squared
// deviations from it (two passes over the span, in cache), joined to the running count, mean and
// sum by Chan et al.'s update (merge the same). The mean of all values was a pass of its own
// first, NumPy's order: std(T, axis=1) of a packed file past the memory read it twice (catalog
// 597). A complex value's parts each have a mean; s sums both parts' deviations.
// The mean is kept as base + off: base a value of the data (exact), off the mean's distance from
// it, and a span is summed shifted by the running base. Unshifted, a span's sum of values near
// 1e9 lost their spread's digits, and each join took them into s: var(1e9 + noise) was 4.5e-9
// off, NumPy's two passes 5.6e-16 (catalog 830).
template <typename C>
struct SqDev {
    static constexpr bool kCounts = true, kNegates = true, kConjugates = true;
    using R = rules::Rules<C>;
    using Real = typename R::Real;
    static constexpr uint64_t P = R::parts;
    double n = 0.0;
    double base[2] = {0.0, 0.0}, off[2] = {0.0, 0.0};
    double s = 0.0;
    // count values with means bb + ob and squared deviations sb (from them) joined in.
    void join(double count, const double* bb, const double* ob, double sb) {
        if (count == 0.0) return;
        if (n == 0.0) {
            n = count, s = sb;
            for (uint64_t p = 0; p < P; ++p) base[p] = bb[p], off[p] = ob[p];
            return;
        }
        const double t = n + count;
        for (uint64_t p = 0; p < P; ++p) {
            const double d = (bb[p] - base[p]) + (ob[p] - off[p]);
            off[p] += d * (count / t);
            s += d * d * (n * count / t);
        }
        s += sb, n = t;
    }
    // The span and its mirror (the same squared deviations about the mirror's means).
    void join(double count, const double* bb, const double* ob, double sb, Mirror m) {
        join(count, bb, ob, sb);
        if (m == Mirror::None) return;
        const bool re = m == Mirror::Negated || m == Mirror::NegConjugated, im = m == Mirror::Negated || m == Mirror::Conjugated;
        double mb[2] = {re ? -bb[0] : bb[0], 0.0}, mo[2] = {re ? -ob[0] : ob[0], 0.0};
        if constexpr (P == 2) mb[1] = im ? -bb[1] : bb[1], mo[1] = im ? -ob[1] : ob[1];
        join(count, mb, mo, sb);
    }
    // e parts of len values (P a value, interleaved), read through `at` twice, shifted by k (the
    // running base, or the span's first value).
    template <typename At>
    void span(uint64_t len, const At& at, Mirror m) {
        if (len == 0) return;
        double k[2] = {0.0, 0.0};
        for (uint64_t p = 0; p < P; ++p) k[p] = n > 0.0 ? base[p] : at(0, p);
        double sum[2] = {0.0, 0.0};
        uint64_t q = 0;
        if constexpr (P == 1) {  // (four running sums: one chain is the adds' latency)
            double b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            for (; q + 4 <= len; q += 4)
                b0 += at(q, 0) - k[0], b1 += at(q + 1, 0) - k[0], b2 += at(q + 2, 0) - k[0], b3 += at(q + 3, 0) - k[0];
            sum[0] = (b0 + b1) + (b2 + b3);
        }
        for (; q < len; ++q)
            for (uint64_t p = 0; p < P; ++p) sum[p] += at(q, p) - k[p];
        const double mo[2] = {sum[0] / static_cast<double>(len), sum[1] / static_cast<double>(len)};
        double a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        q = 0;
        if constexpr (P == 1) {
            for (; q + 4 <= len; q += 4) {
                const double d0 = (at(q, 0) - k[0]) - mo[0], d1 = (at(q + 1, 0) - k[0]) - mo[0];
                const double d2 = (at(q + 2, 0) - k[0]) - mo[0], d3 = (at(q + 3, 0) - k[0]) - mo[0];
                a0 += d0 * d0, a1 += d1 * d1, a2 += d2 * d2, a3 += d3 * d3;
            }
        }
        for (; q < len; ++q)
            for (uint64_t p = 0; p < P; ++p) {
                const double d = (at(q, p) - k[p]) - mo[p];
                a0 += d * d;
            }
        join(static_cast<double>(len), k, mo, (a0 + a1) + (a2 + a3), m);
    }
    void values(const C* x, uint64_t len, Mirror m) {
        const auto* r = reinterpret_cast<const Real*>(x);
        span(len, [r](uint64_t q, uint64_t p) { return static_cast<double>(r[q * P + p]); }, m);
    }
    void scaled(const C* x, uint64_t len, double k, Mirror m) {
        span(len, [x, k](uint64_t q, uint64_t p) {
            const C v = R::scaled(x[q], k);
            return static_cast<double>(reinterpret_cast<const Real*>(&v)[p]);
        }, m);
    }
    void repeat(C v, uint64_t count, Mirror m) {
        const auto* r = reinterpret_cast<const Real*>(&v);
        const double bb[2] = {static_cast<double>(r[0]), static_cast<double>(r[P - 1])}, ob[2] = {0.0, 0.0};
        join(static_cast<double>(count), bb, ob, 0.0, m);
    }
    bool covers(C) const { return false; }
    void merge(const SqDev& o) { join(o.n, o.base, o.off, o.s); }
    bool done() const { return false; }
};

// The position of the largest (kMax) or least value, the first in order: NumPy's argmax / argmin.
// The first nan wins; complex values in NumPy's lexicographic order. Real spans through the span
// kernel (pick_minmax_span), then the first index of its answer.
template <typename C, bool kMax>
struct ArgOf {
    static constexpr bool kCounts = false, kNegates = false, kPositions = true;
    using R = rules::Rules<C>;
    C best{};
    uint64_t pos = 0, k = 0, step = 1;
    bool any = false, nan = false;
    void at(uint64_t p, uint64_t d = 1) { k = p, step = d; }
    PYCAUSET_SCALAR_INLINE static bool better(C v, C b) { return kMax ? R::less_no_nan(b, v) : R::less_no_nan(v, b); }
    PYCAUSET_SCALAR_INLINE void take(C v, uint64_t p) {  // (asked for every complex value)
        if (R::isnan(v)) {
            if (!nan || p < pos) best = v, pos = p, nan = any = true;
            return;
        }
        if (nan) return;
        if (!any || better(v, best) || (!better(best, v) && p < pos)) best = v, pos = p, any = true;
    }
    void values(const C* x, uint64_t len, Mirror) {
        if (!len) return;
        if constexpr (R::is_complex) {
            for (uint64_t q = 0; q < len; ++q) {  // (after a nan only a nan, its first in the span)
                if (nan && !R::isnan(x[q])) continue;
                take(x[q], k + q * step);
                if (R::isnan(x[q])) break;
            }
        } else {
            C l = x[0], h = x[0];
            bool seen = false;
            pick_minmax_span<C>()(x, len, l, h, seen);
            if (seen || R::isnan(l)) {
                for (uint64_t q = 0; q < len; ++q)
                    if (R::isnan(x[q])) { take(x[q], k + q * step); return; }
            }
            const C t = kMax ? h : l;
            if (any && !nan && better(best, t)) return;
            for (uint64_t q = 0; q < len; ++q)
                if (x[q] == t) { take(x[q], k + q * step); return; }
        }
    }
    void scaled(const C* x, uint64_t len, double f, Mirror) {
        for (uint64_t q = 0; q < len; ++q) take(R::scaled(x[q], f), k + q * step);
    }
    void repeat(C v, uint64_t, Mirror) { take(v, k); }
    // (Positions only grow within a part: a value no better than one seen changes nothing.)
    bool covers(C v) const { return any && (nan || (!R::isnan(v) && !better(v, best))); }
    void merge(const ArgOf& o) {
        if (o.any) take(o.best, o.pos);
    }
    bool done() const { return nan; }
    // Each column's lane (real and integer C): its best value and row so far, a row at a time
    // (whole rows, as the extremes' lanes: without them argmax(A, axis=0) of a file
    // read each row in 8-32 KB parts and transposed tiles, 1.7x max's time on Windows). A row
    // replaces the lane's value where it is better or the first nan; a nan stays (no comparison
    // with it holds). Lane{}: none seen (pos kNone).
    static constexpr uint64_t kNone = ~uint64_t{0};
    struct ArgLane {
        C best{};
        uint64_t pos = kNone;
    };
    using Lane = std::conditional_t<(R::is_int || R::is_real) && !R::is_half, ArgLane, void>;
    template <typename L = Lane>
    PYCAUSET_NOINLINE static void lanes(L* __restrict z, const C* __restrict x, uint64_t len, uint64_t row) {
        for (uint64_t q = 0; q < len; ++q) {
            const C v = x[q], b = z[q].best;
            const bool take = b == b && (z[q].pos == kNone || (kMax ? b < v : v < b) || v != v);
            z[q].best = take ? v : b;
            z[q].pos = take ? row : z[q].pos;
        }
    }
    template <typename L = Lane>
    static void join(L& z, const L& y) {  // (z: the earlier rows)
        if (y.pos == kNone || (z.pos != kNone && (z.best != z.best || !(y.best != y.best || (kMax ? z.best < y.best : y.best < z.best)))))
            return;
        z = y;
    }
    template <typename L = Lane>
    void absorb(const L& z) {
        if (z.pos != kNone) take(z.best, z.pos);
    }
};

inline void add_magnitude(StoredMagnitudes& acc, double x) {
    x = std::abs(x);
    if (!std::isfinite(x)) {
        acc.nonfinite = true;
    } else if (x != 0.0) {
        acc.hi = std::max(acc.hi, x);
        acc.lo = std::min(acc.lo, x);
    }
}
// The magnitudes of the values read (each part of a complex one), on the reduce family: which
// values occur, not how often.
template <typename C>
struct Magnitudes {
    // (|re| and |im| of -x, conj(x) and -conj(x) are x's: a packed kind's upper half holds them all.)
    static constexpr bool kCounts = false, kNegates = true, kConjugates = true;
    using R = rules::Rules<C>;
    StoredMagnitudes m;
    void values(const C* x, uint64_t len, Mirror) {
        // As minmax_body: min / max as selects and a sum of a - a (nan iff a nan or an infinity
        // was seen) vectorize; only a span with one takes the per-element rule.
        const auto* __restrict p = reinterpret_cast<const typename R::Real*>(x);
        const uint64_t e = R::parts * len;
        double lo = m.lo, hi = m.hi, bad = 0.0;
#pragma omp simd reduction(min : lo) reduction(max : hi) reduction(+ : bad)
        for (uint64_t q = 0; q < e; ++q) {
            const double a = std::abs(static_cast<double>(p[q])), nz = a == 0.0 ? lo : a;
            bad += a - a;
            hi = hi < a ? a : hi;
            lo = nz < lo ? nz : lo;
        }
        if (bad == bad) {
            m.lo = lo, m.hi = hi;
            return;
        }
        for (uint64_t q = 0; q < e; ++q) add_magnitude(m, static_cast<double>(p[q]));
    }
    void scaled(const C* x, uint64_t len, double k, Mirror) {
        for (uint64_t q = 0; q < len; ++q) add_magnitude(m, static_cast<double>(R::scaled(x[q], k)));
    }
    void repeat(C v, uint64_t, Mirror mi) { values(&v, 1, mi); }
    bool covers(C v) const {
        const auto* p = reinterpret_cast<const typename R::Real*>(&v);
        for (uint64_t q = 0; q < R::parts; ++q) {
            const double a = std::abs(static_cast<double>(p[q]));
            if (!(a == 0.0 || (std::isfinite(a) ? m.lo <= a && a <= m.hi : m.nonfinite))) return false;
        }
        return true;
    }
    void merge(const Magnitudes& o) {
        m = {std::min(m.lo, o.m.lo), std::max(m.hi, o.m.hi), m.nonfinite || o.m.nonfinite};
    }
    bool done() const { return false; }
};

// The mean of a reduction value over n elements, as a complex number.
inline std::complex<double> mean_of(const ReductionValue& s, uint64_t n) {
    const std::complex<double> v = s.kind == ReductionValue::Kind::Int    ? std::complex<double>(static_cast<double>(s.i))
                                   : s.kind == ReductionValue::Kind::Real ? std::complex<double>(s.r)
                                                                           : s.c;
    return v / static_cast<double>(n);
}

// Along an axis (ReduceLines.hpp): one accumulator a line, from init(line).
template <typename Acc>
using Fixed = reduce::Start<Acc>;  // every line's accumulator the same

inline uint64_t line_count(const MatrixBase& m, bool by_rows) { return by_rows ? m.rows() : m.cols(); }

// The lines' results value(accumulator), as vector_from takes them.
template <typename C, typename Acc, typename Value, typename Init = Fixed<Acc>>
auto lines_of(const MatrixBase& m, bool by_rows, Value value, Init init = Init{Acc{}}) {
    return [&m, by_rows, value, init](const auto& put) {
        reduce::each_line<C, Acc>(m, by_rows, init, [&](uint64_t q0, uint64_t q1, const auto* acc) {
            put(q0, q1, [&](uint64_t q) { return value(acc[q - q0]); });
        });
    };
}

}  // namespace

}  // namespace pycauset
