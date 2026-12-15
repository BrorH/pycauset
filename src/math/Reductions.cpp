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

// The distinct logical values of an unmaterialized closure C +- C^T with how many elements hold
// each (C's popcount): a set bit's upper cell and its mirror, a clear bit's and its mirror, the
// diagonal (`zero`, or +0 for C - C^T). The view rule on each (ViewValue.hpp); a count of 0
// contributes nothing (0 * inf would be nan).
template <typename T>
std::array<std::pair<std::complex<double>, int128>, 5> closure_value_counts(const BitClosure<T>& c) {
    const int128 n = static_cast<int128>(c.rows());
    const int128 pairs = n * (n - 1) / 2;
    const int128 ones = n >= 2 ? count_ones(c.bits()) : 0;
    const std::complex<double> s = c.get_scalar();
    const bool cj = c.is_conjugated(), anti = c.sign() < 0;
    auto v = [&](T raw) { return view_value(raw, s, cj); };
    return {{{v(c.one()), ones},
             {v(c.mirrored(c.one())), ones},
             {v(c.zero()), pairs - ones},
             {v(c.mirrored(c.zero())), pairs - ones},
             {anti ? std::complex<double>(0.0, 0.0) : v(c.zero()), n}}};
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

// A row's sum, pairwise (pairwise_sum: the order fixed by the length alone).
template <typename C>
static C row_total(const C* row, uint64_t n) {
    return pairwise_sum<C>([row](uint64_t j) { return row[j]; }, 0, n);
}

// Not a matrix-vector product with ones: the complex products give 0 * inf = nan (a column
// holding inf + 0i would sum to nan + nan i; NumPy inf + 0i), and the real ones through BLAS gemv
// have last bits that depend on the thread count. Additions only, in double /
// complex128, rounded once to the dtype. Rows come from the row reader (every view; a Hermitian
// diagonal is real) or, for a complex class it does not read, the element accessor; column
// sums are kept per block of rows, the blocks fixed by the shape and combined in order.
template <typename C>
static std::vector<C> axis_totals(const MatrixBase& m, int axis) {
    const uint64_t rows = m.rows(), cols = m.cols();
    const bool readable = rows_readable(m);
    // Rows [i0, i1) into buf (row-major, cols wide).
    auto read = [&](uint64_t i0, uint64_t i1, C* buf) {
        if (readable && read_rows(m, i0, i1, buf)) return;
        for (uint64_t i = i0; i < i1; ++i)
            for (uint64_t j = 0; j < cols; ++j) {
                if constexpr (std::is_same_v<C, double>) buf[(i - i0) * cols + j] = m.get_element_as_double(i, j);
                else buf[(i - i0) * cols + j] = m.get_element_as_complex(i, j);
            }
    };
    constexpr uint64_t kChunk = 16;  // rows read at a time
    const uint64_t len = axis == 0 ? cols : rows;
    std::vector<C> total(len, C{});
    if (axis == 1) {
        const uint64_t tiles = (rows + kChunk - 1) / kChunk;
        ParallelFor(0, tiles, [&](size_t t) {
            const uint64_t i0 = t * kChunk, i1 = std::min(rows, i0 + kChunk);
            core::PoolScratch<C> buf((i1 - i0) * cols);
            read(i0, i1, buf.get());
            for (uint64_t i = i0; i < i1; ++i) total[i] = row_total(buf.get() + (i - i0) * cols, cols);
        });
    } else if (rows > 0) {
        // At most 64 blocks of whole chunks (the partial sums take 64 x cols values at most), of at
        // least ~32K values each; fixed by the shape.
        const uint64_t chunks = (rows + kChunk - 1) / kChunk;
        const uint64_t per = std::max((chunks + 63) / 64, ((uint64_t{1} << 15) + kChunk * cols - 1) / (kChunk * std::max<uint64_t>(cols, 1)));
        const uint64_t blocks = (chunks + per - 1) / per;
        std::vector<std::vector<C>> part(blocks);
        ParallelFor(0, blocks, [&](size_t b) {
            std::vector<C>& acc = part[b];
            acc.assign(cols, C{});
            core::PoolScratch<C> buf(kChunk * cols);
            const uint64_t r0 = b * per * kChunk, r1 = std::min(rows, r0 + per * kChunk);
            for (uint64_t i0 = r0; i0 < r1; i0 += kChunk) {
                const uint64_t i1 = std::min(r1, i0 + kChunk);
                read(i0, i1, buf.get());
                for (uint64_t i = i0; i < i1; ++i) {
                    const C* row = buf.get() + (i - i0) * cols;
                    C* a = acc.data();
                    for (uint64_t j = 0; j < cols; ++j) a[j] += row[j];
                }
            }
        });
        for (const auto& acc : part)
            for (uint64_t j = 0; j < cols; ++j) total[j] += acc[j];
    }
    return total;
}

// A plain float32 / float64 DenseMatrix (a real factor allowed) read straight from its storage:
// the same additions as axis_totals<double>, without copying the rows (n = 512: the copy and its
// conversion took twice the sums' time).
template <typename T>
static std::optional<std::vector<double>> dense_axis_totals(const MatrixBase& m, int axis) {
    const auto* d = dynamic_cast<const DenseMatrix<T>*>(&m);
    const std::complex<double> f = m.get_scalar();
    if (!d || m.is_transposed() || m.is_subview() || m.cols() != m.base_cols() || f.imag() != 0.0) return std::nullopt;
    const double k = f.real();
    const uint64_t rows = m.rows(), cols = m.cols();
    const T* base = d->data();
    auto value = [k](T x) { return detail::round_to_storage<T>(static_cast<double>(x) * k); };
    const bool few = rows * cols < (uint64_t{1} << 16);  // the pool's wake-up costs more
    std::vector<double> total(axis == 0 ? cols : rows, 0.0);
    if (axis == 1) {
        auto run = [&](uint64_t i) {
            const T* row = base + i * cols;
            total[i] = k == 1.0 ? chunk_sum_real<T>(row, cols) : chunk_sum_real_scaled<T>(row, cols, k);
        };
        if (few) {
            for (uint64_t i = 0; i < rows; ++i) run(i);
        } else {
            ParallelFor(0, rows, [&](size_t i) { run(static_cast<uint64_t>(i)); });
        }
        return total;
    }
    if (rows == 0) return total;
    // Column sums per block of rows, the blocks fixed by the shape (at most 64, of at least ~32K
    // values: 64 blocks of 8 rows at n = 512 cost more in wake-ups than they saved), added in order.
    const uint64_t per = few ? rows : std::max((rows + 63) / 64, ((uint64_t{1} << 15) + cols - 1) / cols);
    const uint64_t blocks = (rows + per - 1) / per;
    std::vector<std::vector<double>> part(blocks);
    auto block = [&](uint64_t b) {
        std::vector<double>& acc = part[b];
        acc.assign(cols, 0.0);
        double* a = acc.data();
        const uint64_t r1 = std::min(rows, (b + 1) * per);
        for (uint64_t i = b * per; i < r1; ++i) {
            const T* row = base + i * cols;
            if (k == 1.0) {
                for (uint64_t j = 0; j < cols; ++j) a[j] += static_cast<double>(row[j]);
            } else {
                for (uint64_t j = 0; j < cols; ++j) a[j] += value(row[j]);
            }
        }
    };
    if (blocks == 1) {
        block(0);
    } else {
        ParallelFor(0, blocks, [&](size_t b) { block(static_cast<uint64_t>(b)); });
    }
    for (const auto& acc : part)
        for (uint64_t j = 0; j < cols; ++j) total[j] += acc[j];
    return total;
}

// Kernel contract: x is the row-major storage of a plain dense rows x cols matrix of T (8 to 32
// bits), rows < 2^31; z has cols int64 values. Writes z[j] = the exact sum of column j. Column
// blocks in parallel, each a run of int64 accumulators the rows are added into (in L1): a
// product with ones would read the matrix as doubles (several times slower for int8 at 30,000^2).
template <typename T>
static void column_totals(const T* x, uint64_t rows, uint64_t cols, int64_t* z) {
    constexpr uint64_t W = 2048;
    ParallelFor(0, (cols + W - 1) / W, [&](size_t b) {
        const uint64_t j0 = b * W, j1 = std::min(cols, j0 + W), w = j1 - j0;
        int64_t acc[W] = {};
        for (uint64_t i = 0; i < rows; ++i) {
            const T* __restrict r = x + i * cols + j0;
            for (uint64_t j = 0; j < w; ++j) acc[j] += static_cast<int64_t>(r[j]);
        }
        std::copy(acc, acc + w, z + j0);
    });
}

std::unique_ptr<VectorBase> sum_axis0_small_int(const MatrixBase& m) {
    const DataType dt = m.get_data_type();
    const uint64_t rows = m.rows(), cols = m.cols();
    if (m.get_structure() != Structure::DENSE || !is_plain(m) || m.is_subview() || m.is_transposed() ||
        rows != m.base_rows() || cols != m.base_cols() || rows >= (uint64_t{1} << 31) || cols == 0)
        return nullptr;
    std::unique_ptr<VectorBase> out;
    visit_dtype(dt, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool> && sizeof(T) <= 4) {
            const T* x = static_cast<const DenseMatrix<T>&>(m).data();
            if constexpr (std::is_signed_v<T>) {
                auto v = std::make_unique<DenseVector<int64_t>>(cols, std::string());
                column_totals<T>(x, rows, cols, v->data());
                out = std::move(v);
            } else {
                auto v = std::make_unique<DenseVector<uint64_t>>(cols, std::string());
                column_totals<T>(x, rows, cols, reinterpret_cast<int64_t*>(v->data()));  // non-negative
                out = std::move(v);
            }
        }
    });
    if (out) debug_trace::set_last("sum.axis0_small_int");
    return out;
}

std::unique_ptr<VectorBase> sum_axis_float(const MatrixBase& m, int axis) {
    const DataType dt = m.get_data_type();
    if (!is_complex_dtype(dt) && dt != DataType::FLOAT16 && dt != DataType::FLOAT32 && dt != DataType::FLOAT64)
        throw std::logic_error("sum_axis_float: float and complex dtypes only");
    // A real class the row reader does not read (a closure over bits) keeps its product route,
    // the bit kernels; the element accessor would be one virtual call per element. A real
    // diagonal or identity too: its product is one value per row, O(n) (its rows here: O(n^2)).
    if (!is_complex_dtype(dt) && (!rows_readable(m) || m.get_structure() == Structure::DIAGONAL ||
                                  m.get_structure() == Structure::IDENTITY))
        return nullptr;
    if (!is_complex_dtype(dt)) {
        std::optional<std::vector<double>> direct;
        if (dt == DataType::FLOAT64) direct = dense_axis_totals<double>(m, axis);
        else if (dt == DataType::FLOAT32) direct = dense_axis_totals<float>(m, axis);
        const std::vector<double> total = direct ? std::move(*direct) : axis_totals<double>(m, axis);
        const uint64_t len = total.size();
        if (dt == DataType::FLOAT16) {  // added in double, rounded once
            auto out = std::make_unique<DenseVector<float16_t>>(len, std::string());
            float16_t* p = out->data();
            for (uint64_t q = 0; q < len; ++q) p[q] = float16_t(total[q]);
            return out;
        }
        if (dt == DataType::FLOAT32) {
            auto out = std::make_unique<DenseVector<float>>(len, std::string());
            float* p = out->data();
            for (uint64_t q = 0; q < len; ++q) p[q] = static_cast<float>(total[q]);
            return out;
        }
        auto out = std::make_unique<DenseVector<double>>(len, std::string());
        std::copy(total.begin(), total.end(), out->data());
        return out;
    }
    // A complex diagonal or identity (not a window): each total is 0 + its diagonal element, as
    // axis_totals adds them (the other elements are zeros, which change no total), n reads. It
    // read all n^2 elements: complex64 identity at n = 8000 57 ms (the real ones' product 0.03).
    const Structure st = m.get_structure();
    const std::vector<std::complex<double>> total = [&] {
        if ((st != Structure::DIAGONAL && st != Structure::IDENTITY) || m.is_subview())
            return axis_totals<std::complex<double>>(m, axis);
        std::vector<std::complex<double>> t(axis == 0 ? m.cols() : m.rows(), std::complex<double>{});
        const uint64_t k = std::min(m.rows(), m.cols());
        if (m.rows() > 0 && m.cols() > 0)
            for (uint64_t q = 0; q < k; ++q) t[q] = std::complex<double>{} + m.get_element_as_complex(q, q);
        return t;
    }();
    const uint64_t len = total.size();
    if (dt == DataType::COMPLEX_FLOAT16) {  // added in double, rounded once
        auto out = std::make_unique<DenseVector<complex_half>>(len, std::string());
        complex_half* p = out->data();
        for (uint64_t q = 0; q < len; ++q) p[q] = complex_half(total[q]);
        return out;
    }
    if (dt == DataType::COMPLEX_FLOAT32) {
        auto out = std::make_unique<DenseVector<std::complex<float>>>(len, std::string());
        std::complex<float>* p = out->data();
        for (uint64_t q = 0; q < len; ++q) p[q] = std::complex<float>(total[q]);
        return out;
    }
    auto out = std::make_unique<DenseVector<std::complex<double>>>(len, std::string());
    std::copy(total.begin(), total.end(), out->data());
    return out;
}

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

namespace {
// Sum of a dense complex or half-precision vector (any factor, conjugation): chunks
// of 4K elements in parallel, each through the view rule (ViewValue.hpp) in complex128 / double
// (half storage converted a span at a time, F16C), the chunk sums added in chunk order. As a
// 1 x n row it was one n-element complex128 buffer on one thread (complex32 sum of 2^20
// elements 1.9 ms, NumPy's complex64 0.47).
template <typename T>
std::optional<ReductionValue> dense_vector_sum(const VectorBase& v) {
    const auto* d = dynamic_cast<const DenseVector<T>*>(&v);
    if (!d) return std::nullopt;  // (a vector window is a DenseVector over its own range: data()[i] is element i)
    constexpr bool kC = is_complex_storage_v<T>;
    using W = std::conditional_t<kC, std::complex<double>, double>;
    const uint64_t n = v.size();
    const std::complex<double> s = v.get_scalar();
    const bool cj = v.is_conjugated();
    if constexpr (!kC) {
        if (s.imag() != 0.0) return std::nullopt;  // a real vector with a complex factor: the general path
    }
    constexpr uint64_t kChunk = 4096;
    const uint64_t chunks = (n + kChunk - 1) / kChunk;
    std::vector<W> part(chunks);
    const T* x = d->data();
    ParallelFor(0, chunks, [&](size_t c) {
        const uint64_t k0 = c * kChunk, len = std::min(kChunk, n - k0);
        W acc{};
        if constexpr (std::is_same_v<T, complex_half> || std::is_same_v<T, float16_t>) {
            constexpr uint64_t kW = kC ? 2 : 1;
            float f[kChunk * kW];
            cpu_detail::halves_to_floats(reinterpret_cast<const uint16_t*>(x + k0), f, len * kW);
            // The view rule on the widened value rounds to float32: rounded again to the half
            // storage, as the rule does for half storage itself.
            for (uint64_t q = 0; q < len; ++q) {
                if constexpr (kC) acc += detail::round_to_storage<T>(view_value(std::complex<float>(f[2 * q], f[2 * q + 1]), s, cj));
                else acc += detail::round_to_storage<T>(view_value(f[q], s, false).real());
            }
        } else {
            if constexpr (kC) {
                // The span form of the view rule (the factor's case decided once; per element it
                // kept the loop scalar: 10^5 complex128 0.8 ms, NumPy 0.04), then the same
                // pairwise order over the chunk.
                W buf[kChunk];
                view_values(x + k0, 1, len, s, cj, buf);
                acc = pairwise_sum<W>([&](uint64_t q) { return buf[q]; }, 0, len);
            } else {
                acc = pairwise_sum<W>([&](uint64_t q) { return view_value(x[q], s, false).real(); }, k0, len);
            }
        }
        part[c] = acc;
    });
    const W total = tree_combine(part, 0, part.size(), [](const W& a, const W& b) { return a + b; });
    ReductionValue out;
    if constexpr (kC) {
        out.kind = ReductionValue::Kind::Complex;
        out.c = total;
    } else {
        out.kind = ReductionValue::Kind::Real;
        out.r = total;
    }
    debug_trace::set_last("sum.vector_chunks");
    return out;
}
}  // namespace

ReductionValue sum(const VectorBase& v) {
    if (auto p = unit_reduction_proxy(v)) return sum(*p);
    switch (v.get_data_type()) {
        case DataType::COMPLEX_FLOAT16: if (auto r = dense_vector_sum<complex_half>(v)) return *r; break;
        case DataType::COMPLEX_FLOAT32: if (auto r = dense_vector_sum<std::complex<float>>(v)) return *r; break;
        case DataType::COMPLEX_FLOAT64: if (auto r = dense_vector_sum<std::complex<double>>(v)) return *r; break;
        case DataType::FLOAT16: if (auto r = dense_vector_sum<float16_t>(v)) return *r; break;
        default: break;
    }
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
// layout): blocks of at most 512 values in eight double lanes (four values at a time, each lane
// at most NumPy's 128-element block). It vectorizes; a std::complex accumulator did not
// (complex64 sum at n = 2048: 1.3 ms, NumPy 0.9).
template <typename R>
static std::complex<double> complex_span_sum(const R* f, uint64_t len) {
    if (len <= 512) {
        double a[8] = {};
        uint64_t q = 0;
        for (; q + 4 <= len; q += 4)
            for (int l = 0; l < 8; ++l) a[l] += static_cast<double>(f[2 * q + l]);
        double re = (a[0] + a[2]) + (a[4] + a[6]), im = (a[1] + a[3]) + (a[5] + a[7]);
        for (; q < len; ++q) re += static_cast<double>(f[2 * q]), im += static_cast<double>(f[2 * q + 1]);
        return {re, im};
    }
    uint64_t h = len / 2;
    h -= h % 4;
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

// The Frobenius norm of an unmaterialized closure C +- C^T from its value counts:
// the root of the sum of count * |value|^2; nullopt for anything else.
std::optional<double> closure_frobenius_norm(const MatrixBase& m) {
    if (m.is_subview()) return std::nullopt;
    // A cast view k * C or shift C + cI (BitScaledMatrix): `one` at the set bits, `zero` at the
    // clear stored cells, the shift's diagonal, and the empty triangle's structural zero; its
    // norm read every element (2.5 * C at n = 1024: 1.0 ms, NumPy 0.06).
    auto scaled_norm = [&](const auto* v) -> std::optional<double> {
        if (!v || v->is_materialized()) return std::nullopt;
        using T = std::decay_t<decltype(v->one())>;
        const auto& bits = v->bits();
        const int128 n = static_cast<int128>(m.rows());
        const int128 cells = bits.has_diagonal() ? n * (n + 1) / 2 : n * (n - 1) / 2;
        const int128 ones = cells > 0 ? count_ones(bits) : 0;
        const int128 empty = n * n - cells - (v->diag() ? n : 0);
        const std::complex<double> s = m.get_scalar();
        const bool cj = m.is_conjugated();
        double acc = 0.0;
        auto add = [&](std::complex<double> value, int128 count) {
            if (count > 0) acc += static_cast<double>(count) * std::norm(value);
        };
        add(view_value(v->one(), s, cj), ones);
        add(view_value(v->zero(), s, cj), cells - ones);
        if (v->diag()) add(view_value(*v->diag(), s, cj), n);
        add(structural_zero<T>(s, cj), empty);
        debug_trace::set_last("norm.scaled_counts");
        return std::sqrt(acc);
    };
    if (dynamic_cast<const BitView*>(&m) && !dynamic_cast<const BitClosureMatrix*>(&m)) {
        if (auto r = scaled_norm(dynamic_cast<const BitScaledMatrix<double>*>(&m))) return r;
        return with_int_cells<BitScaledMatrix>(m, scaled_norm);
    }
    if (dynamic_cast<const BitClosureMatrix*>(&m) == nullptr) return std::nullopt;
    auto norm_of = [](const auto* c) -> std::optional<double> {
        if (!c || c->is_materialized()) return std::nullopt;
        double acc = 0.0;
        for (const auto& [value, count] : closure_value_counts(*c))
            if (count > 0) acc += static_cast<double>(count) * std::norm(value);
        return std::sqrt(acc);
    };
    if (auto r = with_int_cells<BitClosure>(m, norm_of)) return r;
    if (auto r = norm_of(dynamic_cast<const BitClosure<double>*>(&m))) return r;
    return norm_of(dynamic_cast<const BitClosure<std::complex<double>>*>(&m));
}

}  // namespace pycauset
