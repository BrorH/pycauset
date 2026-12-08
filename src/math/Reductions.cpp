#include "pycauset/math/DerivedAlgebra.hpp"
#include "pycauset/math/DerivedCache.hpp"
#include "pycauset/math/Reductions.hpp"

#if defined(_MSC_VER) && defined(_M_X64)
#include <immintrin.h>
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
#include "pycauset/core/RangeReader.hpp"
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

namespace pycauset {
namespace {


int128 checked_add(int128 a, int128 b) {
    int128 out;
    if (add_overflow(a, b, &out)) throw std::overflow_error("sum: integer result does not fit 128 bits");
    return out;
}

// Sum of per-row partials, rows in parallel, combined in row order (deterministic). row_cost:
// the work of a row in words; below ~32K words in all the rows run on this thread (the pool's
// wake-up cost more than a popcount of C at n = 1024: 54 us against ~5).
template <typename Acc, typename RowFn>
Acc sum_rows(uint64_t rows, RowFn&& row_sum, Acc zero, uint64_t row_cost = uint64_t{1} << 20) {
    std::vector<Acc> partial(rows, zero);
    if (rows * row_cost < (uint64_t{1} << 15)) {
        for (uint64_t i = 0; i < rows; ++i) partial[i] = row_sum(i);
    } else {
        ParallelFor(0, rows, [&](size_t i) { partial[i] = row_sum(static_cast<uint64_t>(i)); });
    }
    Acc total = zero;
    for (const Acc& p : partial) {
        if constexpr (std::is_same_v<Acc, int128>) total = checked_add(total, p);
        else total += p;
    }
    return total;
}

// Number of set bits of a bit triangle (strict or with diagonal): row popcounts, summed over
// contiguous row ranges of about equal bytes, each read front to back in pieces of whole rows
// through a RangeReader (out of core: explicit reads; core/RangeReader.hpp). The relation count of
// a 10^6-element causal set read its 62.5 GB file row by row through the mapping at ~1.55 GB/s.
// Integer sums: the order of the ranges changes nothing.
int128 count_ones(const TriangularMatrix<bool>& c) {
    const uint64_t n = c.base_rows();
    if (n == 0) return 0;
    auto row_end = [&](uint64_t i) { return c.get_row_offset(i) + (c.row_bits(i) + 63) / 64 * 8; };
    const uint64_t total = row_end(n - 1);
    // Ranges: ~16 per thread for files (a range is ~16 MB-250 MB at n = 10^6); one below ~32K words.
    const uint64_t parts = total / 8 < (uint64_t{1} << 15) ? 1 : std::min<uint64_t>(n, 256);
    std::vector<uint64_t> cut{0};
    for (uint64_t i = 0, k = 1; i < n && k < parts; ++i) {
        if (row_end(i) * parts >= total * k) {
            cut.push_back(i + 1);
            while (k < parts && row_end(i) * parts >= total * k) ++k;
        }
    }
    if (cut.back() != n) cut.push_back(n);
    const uint64_t P = cut.size() - 1;
    const pycauset::core::ReadRoute route = pycauset::core::choose_read_route(*c.require_mapper());
    constexpr uint64_t kPiece = uint64_t{4} << 20;
    std::vector<uint64_t> partial(P, 0);
    auto range = [&](size_t p) {
        pycauset::core::RangeReader reader(route);
        uint64_t cnt = 0;
        auto end_of = [&](uint64_t r0) {  // a piece: whole rows of about kPiece bytes, at least one
            uint64_t r1 = r0 + 1;
            while (r1 < cut[p + 1] && row_end(r1) - c.get_row_offset(r0) <= kPiece) ++r1;
            return r1;
        };
        for (uint64_t r0 = cut[p]; r0 < cut[p + 1];) {
            const uint64_t o0 = c.get_row_offset(r0), r1 = end_of(r0);
            const char* piece = reader.get(o0, row_end(r1 - 1) - o0);
            if (r1 < cut[p + 1])  // the next piece is read while this one is counted
                reader.prefetch(c.get_row_offset(r1), row_end(end_of(r1) - 1) - c.get_row_offset(r1));
            for (uint64_t i = r0; i < r1; ++i) {
                const uint64_t len = c.row_bits(i);
                if (len == 0) continue;
                const uint64_t* w = reinterpret_cast<const uint64_t*>(piece + (c.get_row_offset(i) - o0));
                const uint64_t words = (len + 63) / 64;
                cnt += cpu_detail::popcount_words(w, words - 1);
                const uint64_t tail = len % 64;
                cnt += std::popcount(tail ? (w[words - 1] & ((1ULL << tail) - 1)) : w[words - 1]);
            }
            r0 = r1;
        }
        partial[p] = cnt;
    };
    if (P == 1) range(0);
    else ParallelFor(0, P, range);
    int128 out = 0;
    for (uint64_t v : partial) out += v;
    return out;
}

// Whether rows of bits (row i: row_bits(i) bits from the word at row(i)) include a set one and a
// clear one: a word scan that stops once both are seen, as NumPy's any / all stop (a popcount
// reads every word: max of C + C^T at n = 1024 9 us, NumPy's 2).
struct BitPresence {
    bool one = false, zero = false;
};
template <typename Len, typename Row>
static BitPresence bit_presence(uint64_t rows, Len row_bits, Row row, BitPresence p = {}) {
    for (uint64_t i = 0; i < rows && !(p.one && p.zero); ++i) {
        const uint64_t len = row_bits(i);
        const uint64_t* w = row(i);
        for (uint64_t k = 0; k * 64 < len && !(p.one && p.zero); ++k) {
            const uint64_t bits = std::min<uint64_t>(64, len - k * 64);
            const uint64_t mask = bits == 64 ? ~uint64_t{0} : (uint64_t{1} << bits) - 1;
            const uint64_t v = w[k] & mask;
            p.one = p.one || v != 0;
            p.zero = p.zero || v != mask;
        }
    }
    return p;
}
// A bit triangle's stored bits.
static BitPresence bit_presence(const TriangularMatrix<bool>& t, BitPresence p = {}) {
    const char* base = reinterpret_cast<const char*>(t.data());
    return bit_presence(
        t.base_rows(), [&](uint64_t i) { return t.row_bits(i); },
        [&](uint64_t i) { return reinterpret_cast<const uint64_t*>(base + t.get_row_offset(i)); }, p);
}

int128 count_ones(const DenseMatrix<bool>& m) {
    const uint64_t rows = m.base_rows(), cols = m.base_cols();
    const auto* base = reinterpret_cast<const char*>(m.data());
    return sum_rows<int128>(rows, [&](uint64_t i) -> int128 {
        const uint64_t* w = reinterpret_cast<const uint64_t*>(base + i * m.stride_bytes());
        const uint64_t words = (cols + 63) / 64;
        if (words == 0) return 0;
        uint64_t cnt = cpu_detail::popcount_words(w, words - 1);
        const uint64_t tail = cols % 64;
        cnt += std::popcount(tail ? (w[words - 1] & ((1ULL << tail) - 1)) : w[words - 1]);
        return cnt;
    }, int128(0), (cols + 63) / 64 + 1);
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
// ulps from NumPy's 999.9999999999999 (VERIFY 273). Accumulators start at +0.0, as NumPy's sum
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
// k * sum overflowed where the elements did not and hid an inf - inf. Each value the view's:
// the product rounded to the storage's precision (float32: VERIFY 38, 109 / 120: 1e300 * A of
// float32 summed to 6e300 where its values are +-inf).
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

// Elements to visit in row i: all columns, or just the diagonal for diagonal/identity.
template <typename F>
void for_row(const MatrixBase& m, uint64_t i, F&& f) {
    const Structure s = m.get_structure();
    if (s == Structure::DIAGONAL || s == Structure::IDENTITY) {
        if (i < m.cols()) f(i);
        return;
    }
    for (uint64_t j = 0; j < m.cols(); ++j) f(j);
}

// Real or complex sum through the typed row reader (ViewRead.hpp), a block of rows at a time;
// rows summed in order, row sums added in row order (deterministic). Diagonal and identity
// read their diagonal only. The virtual accessor is left for what the reader cannot read
// (windows of structured classes, lazy closures).
template <typename W>
W sum_values(const MatrixBase& m) {
    const uint64_t rows = m.rows(), cols = m.cols();
    const Structure s = m.get_structure();
    if (s == Structure::DIAGONAL || s == Structure::IDENTITY) {
        std::vector<W> d(std::min(rows, cols));
        if (read_diagonal(m, d.data())) {
            W acc{};
            for (const W& x : d) acc += x;
            return acc;
        }
    } else if (rows >= 32 && rows_readable(m)) {
        // Tiles of at most 4K elements in parallel (heap buffers), each row summed in order and
        // the row sums added in row order: the values of the serial loop below, which read
        // 2^18-element blocks into one buffer on one thread (complex32 sum at n = 1024 4.5 ms,
        // NumPy's complex64 0.44).
        const uint64_t tl = std::clamp<uint64_t>(std::min<uint64_t>(rows / 32, 4096 / std::max<uint64_t>(cols, 1)), 1, 64);
        std::vector<W> row_sum(rows);
        std::atomic<bool> ok{true};
        ParallelFor(0, (rows + tl - 1) / tl, [&](size_t t) {
            const uint64_t i0 = t * tl, i1 = std::min(rows, i0 + tl);
            std::vector<W> buf((i1 - i0) * cols);
            if (!read_rows(m, i0, i1, buf.data())) {
                ok = false;
                return;
            }
            for (uint64_t i = i0; i < i1; ++i) {
                W acc{};
                const W* row = buf.data() + (i - i0) * cols;
                for (uint64_t j = 0; j < cols; ++j) acc += row[j];
                row_sum[i] = acc;
            }
        });
        if (ok) {
            W total{};
            for (const W& r : row_sum) total += r;
            return total;
        }
    } else {
        const uint64_t block = std::max<uint64_t>(1, (uint64_t{1} << 18) / std::max<uint64_t>(cols, 1));
        std::vector<W> buf(std::min(block, rows) * cols);
        W total{};
        bool ok = true;
        for (uint64_t i0 = 0; i0 < rows && ok; i0 += block) {
            const uint64_t i1 = std::min(rows, i0 + block);
            if (!(ok = read_rows(m, i0, i1, buf.data()))) break;
            for (uint64_t i = i0; i < i1; ++i) {
                W acc{};
                const W* row = buf.data() + (i - i0) * cols;
                for (uint64_t j = 0; j < cols; ++j) acc += row[j];
                total += acc;
            }
        }
        if (ok) return total;
    }
    return sum_rows<W>(rows, [&](uint64_t i) {
        W acc{};
        for_row(m, i, [&](uint64_t j) {
            if constexpr (std::is_same_v<W, double>) acc += m.get_element_as_double(i, j);
            else acc += m.get_element_as_complex(i, j);
        });
        return acc;
    }, W{});
}

ReductionValue sum_generic(const MatrixBase& m) {
    ReductionValue out;
    if (is_complex_dtype(m.get_data_type()) || m.get_scalar().imag() != 0.0) {
        out.kind = ReductionValue::Kind::Complex;
        out.c = sum_values<std::complex<double>>(m);
    } else {
        out.kind = ReductionValue::Kind::Real;
        out.r = sum_values<double>(m);
    }
    return out;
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

// sum by the counts for float / complex closures (0.5 * (C - C.T), the Pauli-Jordan operator):
// each value times its count, the five terms added (maintainer: allowed, not NumPy's
// summation order; it read all n^2 elements). Integer closures: the exact popcount path.
template <typename T>
std::optional<ReductionValue> closure_count_sum(const MatrixBase& m) {
    const auto* c = dynamic_cast<const BitClosure<T>*>(&m);
    if (!c || c->is_materialized() || m.is_subview()) return std::nullopt;
    std::complex<double> acc(0.0, 0.0);
    for (const auto& [value, count] : closure_value_counts(*c))
        if (count > 0) acc += static_cast<double>(count) * value;
    ReductionValue out;
    if constexpr (std::is_same_v<T, double>) {
        out.kind = ReductionValue::Kind::Real;
        out.r = acc.real();
    } else {
        out.kind = ReductionValue::Kind::Complex;
        out.c = acc;
    }
    debug_trace::set_last("sum.closure_counts");
    return out;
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

static ReductionValue sum_compute(const MatrixBase& m) {
    if (auto v = product_sum(m)) return *v;
    const DataType dt = m.get_data_type();
    const std::complex<double> f = m.get_scalar();
    const bool int_like = dt != DataType::BIT && !is_real_float_dtype(dt) && !is_complex_dtype(dt);
    ReductionValue out;

    if (m.rows() == 0 || m.cols() == 0) {
        out.kind = (int_like || dt == DataType::BIT) ? ReductionValue::Kind::Int
                 : is_complex_dtype(dt) ? ReductionValue::Kind::Complex : ReductionValue::Kind::Real;
        return out;
    }

    // C +- C^T closures: 1s at 2|C| places (sum) or +1 and -1 at |C| places each (difference).
    // (A set bit stores `one`: 1 for C +- C^T, k for K - K^T of K = k * C.)
    // (Integer cells of any width: wrapped in their own type, as the view rule wraps.)
    if (const auto r = with_int_cells<BitClosure>(m, [&](const auto* c) -> std::optional<int128> {
            if (!c || c->is_materialized() || c->zero() != 0 || !scalar::is_exact_int_factor(f)) return std::nullopt;
            using T = std::decay_t<decltype(c->one())>;
            const int64_t k = static_cast<int64_t>(f.real());
            const int128 ones = count_ones(c->bits());
            const T one = c->one();
            const int128 up = scalar::wrap_scale<T>(one, k), down = scalar::wrap_scale<T>(static_cast<T>(-one), k);
            return c->sign() > 0 ? 2 * ones * up : ones * (up + down);
        })) {
        out.kind = ReductionValue::Kind::Int;
        out.i = *r;
        return out;
    }

    if (auto r = closure_count_sum<double>(m)) return *r;
    if (auto r = closure_count_sum<std::complex<double>>(m)) return *r;

    // A non-finite factor on a class with structural zeros (T * inf): the row reader, which gives
    // them 0 (ViewValue.hpp's structural_zero). The bulk sums multiply each
    // raw value, the empty part's zeros included, by the factor (nan).
    if ((!std::isfinite(f.real()) || !std::isfinite(f.imag())) &&
        (m.get_structure() == Structure::TRIANGULAR || m.get_structure() == Structure::DIAGONAL ||
         m.get_structure() == Structure::IDENTITY) && !is_int_dtype(dt) && dt != DataType::BIT)
        return sum_generic(m);

    // Integer cast views k * C and shifts C + cI over causal bits (LAZY.md L1 / L2): the set bits
    // hold `one`, the clear stored cells `zero`, the shift's diagonal `diag` (each through the
    // integer factor), so the exact sum is a popcount (the block reader unpacked every bit: 5x
    // the eager time at n = 4000).
    if (const auto r = with_int_cells<BitScaledMatrix>(m, [&](const auto* v) -> std::optional<int128> {
            if (!v || v->is_materialized() || m.is_subview() || !scalar::is_exact_int_factor(f)) return std::nullopt;
            using T = std::decay_t<decltype(v->one())>;
            const int64_t k = static_cast<int64_t>(f.real());
            const int128 n = static_cast<int128>(m.rows());
            const auto& bits = v->bits();
            const int128 cells = bits.has_diagonal() ? n * (n + 1) / 2 : n * (n - 1) / 2;
            const int128 ones = count_ones(bits);
            int128 total = ones * static_cast<int128>(scalar::wrap_scale<T>(v->one(), k)) +
                           (cells - ones) * static_cast<int128>(scalar::wrap_scale<T>(v->zero(), k));
            if (v->diag()) total += n * static_cast<int128>(scalar::wrap_scale<T>(*v->diag(), k));
            return total;
        })) {
        out.kind = ReductionValue::Kind::Int;
        out.i = *r;
        return out;
    }

    // Float cast views k * C and shifts C + cI: by the value counts, as the closures (maintainer,
    // not NumPy's summation order, the same value to rounding); it read every element
    // (sum(2.5 * C) at n = 1024 1.07 ms, NumPy 0.32). A non-finite factor took
    // the row reader above.
    if (const auto* v = dynamic_cast<const BitScaledMatrix<double>*>(&m);
        v && !v->is_materialized() && !m.is_subview() && f.imag() == 0.0) {
        const int128 n = static_cast<int128>(m.rows());
        const auto& bits = v->bits();
        const int128 cells = bits.has_diagonal() ? n * (n + 1) / 2 : n * (n - 1) / 2;
        const int128 ones = cells > 0 ? count_ones(bits) : 0;
        double acc = 0.0;
        if (ones > 0) acc += static_cast<double>(ones) * view_value(v->one(), f, false).real();
        if (cells > ones) acc += static_cast<double>(cells - ones) * view_value(v->zero(), f, false).real();
        if (v->diag() && n > 0) acc += static_cast<double>(n) * view_value(*v->diag(), f, false).real();
        out.kind = ReductionValue::Kind::Real;
        out.r = acc;
        debug_trace::set_last("sum.scaled_counts");
        return out;
    }

    // Bit storage: popcount when the storage is the plain full matrix.
    if (dt == DataType::BIT && f == std::complex<double>(1.0, 0.0) && !m.is_subview() &&
        m.rows() * m.cols() == m.base_rows() * m.base_cols()) {
        if (const auto* t = dynamic_cast<const TriangularMatrix<bool>*>(&m)) {
            out.kind = ReductionValue::Kind::Int;
            out.i = count_ones(*t);
            return out;
        }
        if (const auto* d = dynamic_cast<const DenseMatrix<bool>*>(&m)) {
            out.kind = ReductionValue::Kind::Int;
            out.i = count_ones(*d);
            return out;
        }
        // A bool symmetric matrix (C | C.T) stores a byte per upper element: the diagonal's
        // count once, the rest twice. Per-row counts, added in row order. It read all n^2
        // elements through the row reader: 0.68 ms at n = 1024, NumPy 0.35.
        if (const auto* sb = dynamic_cast<const SymmetricMatrix<bool>*>(&m); sb && sb->kind() == Structure::SYMMETRIC) {
            const uint64_t n = m.rows();
            const auto* base = static_cast<const uint8_t*>(sb->require_mapper()->get_data());
            std::vector<uint64_t> per_row(n, 0);
            ParallelFor(0, n, [&](size_t i) {
                const uint8_t* r = base + sb->get_row_offset(i);
                uint64_t c = 0;
                for (uint64_t j = 1; j < n - i; ++j) c += r[j] != 0;
                per_row[i] = 2 * c + (r[0] != 0);
            });
            int128 total = 0;
            for (const uint64_t c : per_row) total += c;
            out.kind = ReductionValue::Kind::Int;
            out.i = total;
            debug_trace::set_last("sum.bool_symmetric");
            return out;
        }
    }

    // Integer / bit: exact, typed reads.
    if ((int_like && scalar::is_exact_int_factor(f)) ||  // conj of an integer is a no-op
        (dt == DataType::BIT && f == std::complex<double>(1.0, 0.0))) {
        const int64_t k = int_like ? static_cast<int64_t>(f.real()) : 1;
        out.kind = ReductionValue::Kind::Int;
        out.i = visit_matrix(m, [&](const auto& typed) -> int128 {
            using T = std::decay_t<decltype(typed.get(0, 0))>;
            if constexpr (!std::is_integral_v<T>) {
                throw std::logic_error("sum: integer path on a non-integer matrix");
            } else {
                if constexpr (!std::is_same_v<T, bool>) {
                    using M = std::decay_t<decltype(typed)>;
                    if (auto r = bulk_sum<int128, T, M>(
                            typed, m, [k](const T* p, uint64_t len) { return chunk_sum_int<T>(p, len, k); },
                            [](int128 a, int128 b) { return checked_add(a, b); }))
                        return *r;
                }
                return sum_rows<int128>(m.rows(), [&](uint64_t i) -> int128 {
                    int128 acc = 0;
                    for_row(m, i, [&](uint64_t j) {
                        if constexpr (std::is_same_v<T, bool>) acc += typed.get(i, j) ? 1 : 0;
                        else acc += scalar::wrap_scale<T>(typed.get(i, j), k);
                    });
                    return acc;
                }, int128(0));
            }
        });
        return out;
    }

    // Real float32/float64 with a real factor: typed reads (contiguous rows when plain dense).
    if ((dt == DataType::FLOAT32 || dt == DataType::FLOAT64) && f.imag() == 0.0) {
        const double k = f.real();
        out.kind = ReductionValue::Kind::Real;
        out.r = visit_matrix(m, [&](const auto& typed) -> double {
            using M = std::decay_t<decltype(typed)>;
            using T = std::decay_t<decltype(typed.get(0, 0))>;
            if constexpr (!std::is_floating_point_v<T>) {
                throw std::logic_error("sum: float path on a non-float matrix");
            } else {
                if (auto r = bulk_sum<double, T, M>(
                        typed, m,
                        [k](const T* p, uint64_t len) {
                            return k == 1.0 ? chunk_sum_real<T>(p, len) : chunk_sum_real_scaled<T>(p, len, k);
                        },
                        [](double a, double b) { return a + b; }))
                    return *r;
                const uint64_t cols = m.cols();
                const bool contiguous = std::is_same_v<M, DenseMatrix<T>> && !m.is_transposed() &&
                                        !m.is_subview() && cols == m.base_cols();
                return sum_rows<double>(m.rows(), [&](uint64_t i) {
                    double acc = 0.0;
                    if constexpr (std::is_same_v<M, DenseMatrix<T>>) {
                        if (contiguous) {
                            const T* row = typed.data() + i * cols;
                            for (uint64_t j = 0; j < cols; ++j) acc += detail::round_to_storage<T>(static_cast<double>(row[j]) * k);
                            return acc;
                        }
                    }
                    for_row(m, i, [&](uint64_t j) { acc += detail::round_to_storage<T>(static_cast<double>(typed.get(i, j)) * k); });
                    return acc;
                }, 0.0);
            }
        });
        return out;
    }

    // complex64 / complex128, any factor or conjugation: each stored value through the view, in
    // flat chunks in parallel (bulk_sum), combined in chunk order. Through the wide reader a vector
    // (one row) was summed on one thread: 2^20 complex128 values in 4.9 ms, NumPy 0.57.
    // A Hermitian / skew-Hermitian diagonal is real / imaginary under the view (ViewValue.hpp's
    // hermitian_diagonal, which the row reader below applies): the view rule here gives the same
    // values unless the factor or a diagonal element is not finite (inf + 0i times 2 is
    // inf + nan i). Checked in O(n); the row reader took 1.5x as long.
    const bool hermitian_nonfinite = [&] {
        const Structure st = m.get_structure();
        if (st != Structure::HERMITIAN && st != Structure::SKEW_HERMITIAN) return false;
        if (!std::isfinite(f.real()) || !std::isfinite(f.imag())) return true;
        // The stored diagonal (raw: under the view a factor 0 had made inf 0, and the bulk sum
        // below gave 0 * inf = nan for `0 * H`, VERIFY 110).
        return visit_matrix(m, [&](const auto& typed) -> bool {
            using T = std::decay_t<decltype(typed.get(0, 0))>;
            if constexpr (std::is_same_v<T, std::complex<float>> || std::is_same_v<T, std::complex<double>>) {
                for (uint64_t i = 0; i < std::min(m.rows(), m.cols()); ++i) {
                    const T z = typed.get(i, i);
                    if (!std::isfinite(z.real()) || !std::isfinite(z.imag())) return true;
                }
                return false;
            } else {
                return true;  // the row reader decides
            }
        });
    }();
    if ((dt == DataType::COMPLEX_FLOAT32 || dt == DataType::COMPLEX_FLOAT64) && !hermitian_nonfinite) {
        const bool cj = m.is_conjugated();
        const auto r = visit_matrix(m, [&](const auto& typed) -> std::optional<std::complex<double>> {
            using M = std::decay_t<decltype(typed)>;
            using T = std::decay_t<decltype(typed.get(0, 0))>;
            if constexpr (std::is_same_v<T, std::complex<float>> || std::is_same_v<T, std::complex<double>>) {
                return bulk_sum<std::complex<double>, T, M>(
                    typed, m,
                    [f, cj](const T* p, uint64_t len) {
                        std::complex<double> acc{};
                        for (uint64_t q = 0; q < len; ++q) acc += view_value(p[q], f, cj);
                        return acc;
                    },
                    [](std::complex<double> x, std::complex<double> y) { return x + y; });
            } else {
                return std::nullopt;
            }
        });
        if (r) {
            out.kind = ReductionValue::Kind::Complex;
            out.c = *r;
            return out;
        }
    }

    // float16 and the rest: the row reader, the virtual accessor where it cannot read.
    // Integer matrices with a non-integer factor are real-valued: float result.
    return sum_generic(m);
}

// A row's sum, pairwise (pairwise_sum: the order fixed by the length alone).
template <typename C>
static C row_total(const C* row, uint64_t n) {
    return pairwise_sum<C>([row](uint64_t j) { return row[j]; }, 0, n);
}

// It was a matrix-vector product with ones: the complex products gave 0 * inf = nan (a column
// holding inf + 0i summed to nan + nan i; NumPy inf + 0i), and the real ones went to BLAS gemv,
// whose last bits depended on the thread count (VERIFY 67, 107). Additions only, in double /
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
// blocks in parallel, each a run of int64 accumulators the rows are added into (in L1): the
// product with ones read the matrix as doubles (int8 30,000^2: 2.3 s, NumPy 0.70; VERIFY 280).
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
    if (dt == DataType::COMPLEX_FLOAT16) {  // added in double, rounded once (VERIFY 108)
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
            // storage, as the rule does for half storage itself (VERIFY 109).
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
//   rules:      bool: from the popcount (`sum`: min is True only when every element is, max when
//               any is); diagonal / identity: the diagonal, plus the implicit 0 off it
//   normaliser: the typed row reader (ViewRead.hpp: every view, the antisymmetric +0 diagonal,
//               a structured class's implicit zeros) a block of rows at a time; a class it
//               cannot read (windows of structured matrices) is written out once first
//   kernel:     per-row extremes in parallel, combined in row order (deterministic). Real:
//               nan if any element is nan; Complex: lexicographic, nan if any part is nan.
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

// R: the reader's buffer type (int64, double, complex128); W: the value compared (uint64 for
// uint64 storage, whose values the int64 reader holds mod 2^64).
template <typename R, typename W = R>
Ext<W> scan_extremes(const MatrixBase& m) {
    const uint64_t rows = m.rows(), cols = m.cols();
    Ext<W> out;
    const Structure st = m.get_structure();
    if (st == Structure::DIAGONAL || st == Structure::IDENTITY) {
        std::vector<R> d(std::min(rows, cols));
        if (read_diagonal(m, d.data())) {
            for (const R& x : d) take(out, static_cast<W>(x));
            if (rows * cols > d.size()) take(out, W{});  // the implicit zeros
            return out;
        }
    }
    const uint64_t block = std::max<uint64_t>(1, (uint64_t{1} << 18) / std::max<uint64_t>(cols, 1));
    std::vector<R> buf(std::min(block, std::max<uint64_t>(rows, 1)) * cols);
    std::vector<Ext<W>> part;
    for (uint64_t i0 = 0; i0 < rows; i0 += block) {
        const uint64_t i1 = std::min(rows, i0 + block);
        if (!read_rows(m, i0, i1, buf.data())) {
            if (i0 != 0) throw std::logic_error("extremes: the row reader failed mid-matrix");
            const auto h = write_out(m);
            return scan_extremes<R, W>(*h);
        }
        part.assign(i1 - i0, Ext<W>{});
        ParallelFor(i0, i1, [&](size_t i) {
            Ext<W> e;
            const R* r = buf.data() + (i - i0) * cols;
            for (uint64_t j = 0; j < cols; ++j) take(e, static_cast<W>(r[j]));
            part[i - i0] = e;
        });
        for (const auto& e : part) merge(out, e);
    }
    return out;
}

// The extremes of p[0, n) into lo / hi (seeded by the caller), nan set if one is nan. The loop
// vectorizes (min / max as selects; the nan test apart); the AVX2 copy is the same loop compiled
// for AVX2 (GCC / Clang `target`, chosen at run time), as the matmul kernels' row updates. The
// baseline is SSE2: 16-byte lanes, no 32-bit-lane integer min.
template <typename T>
void minmax_span(const T* __restrict p, uint64_t n, T& olo, T& ohi, bool& onan) {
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
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#define PYCAUSET_HAS_AVX2_MINMAX 1
template <typename T>
__attribute__((target("avx2"))) void minmax_span_avx2(const T* __restrict p, uint64_t n, T& olo, T& ohi, bool& onan) {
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

// A dense matrix (no window: transposition does not change the extremes) read as stored, the
// typed loop vectorizes (the widening row reader ran at 0.2x - 0.4x NumPy). The logical extremes
// follow from the stored ones where the view is a monotone map: factor 1, a finite real factor
// of real storage (x * f rounds monotonically; f < 0 swaps), an integer factor of integer
// storage that cannot wrap (k * lo and k * hi fit the dtype). Empty: not applicable.
template <typename T>
std::optional<Extremes> viewed_extremes(T lo, T hi, bool nan, std::complex<double> f);

template <typename T>
std::optional<Extremes> dense_extremes(const MatrixBase& m, const DenseMatrix<T>& d) {
    const std::complex<double> f = m.get_scalar();
    if (f.imag() != 0.0 || !std::isfinite(f.real())) return std::nullopt;
    if constexpr (std::is_integral_v<T>) {
        if (!scalar::is_exact_int_factor(f)) return std::nullopt;
    }
    const auto span = pick_minmax_span<T>();
    if (m.is_subview()) {
        // A window: a rectangle of the storage, each stored row of it contiguous. The extremes do
        // not depend on the order the values are read in (a nan makes both nan), so each stored
        // row goes through the span kernel, rows in parallel. Through the element-wise reader the
        // max of a 4000 x 4000 int8 window took 16 ms (NumPy 0.9), and an integer W + W, which
        // reads both operands' ranges, 68 ms.
        const bool tr = d.is_transposed();
        const uint64_t srows = tr ? m.cols() : m.rows(), scols = tr ? m.rows() : m.cols();
        const uint64_t bc = d.base_cols();
        const T* x = d.data() + d.row_offset() * bc + d.col_offset();
        const uint64_t per = std::max<uint64_t>(1, ((uint64_t{1} << 18) / sizeof(T)) / std::max<uint64_t>(scols, 1));
        const uint64_t groups = (srows + per - 1) / per;
        struct Part { T lo, hi; bool nan; };
        std::vector<Part> part(groups);
        ParallelFor(0, groups, [&](size_t g) {
            const uint64_t r0 = g * per, r1 = std::min(srows, r0 + per);
            Part q{x[r0 * bc], x[r0 * bc], false};
            for (uint64_t r = r0; r < r1; ++r) span(x + r * bc, scols, q.lo, q.hi, q.nan);
            part[g] = q;
        });
        T lo = part[0].lo, hi = part[0].hi;
        bool nan = false;
        for (const auto& q : part) {
            lo = q.lo < lo ? q.lo : lo;
            hi = hi < q.hi ? q.hi : hi;
            nan |= q.nan;
        }
        return viewed_extremes<T>(lo, hi, nan, f);
    }
    const T* x = d.data();
    const uint64_t len = m.rows() * m.cols();
    // Chunks of at least 256 KiB, at most 64 of them: an array below 8 MiB is read on one thread
    // or a few (handing 1 MiB of int8 to 64 workers cost more than the read: 0.2x NumPy), a large
    // one in parallel.
    const uint64_t chunk = std::max<uint64_t>((uint64_t{1} << 18) / sizeof(T), (len + 63) / 64);
    const uint64_t chunks = (len + chunk - 1) / chunk;
    struct Part { T lo, hi; bool nan; };
    std::vector<Part> part(chunks);
    ParallelFor(0, chunks, [&](size_t c) {
        const uint64_t k0 = c * chunk, k1 = std::min(len, k0 + chunk);
        Part q{x[k0], x[k0], false};
        span(x + k0, k1 - k0, q.lo, q.hi, q.nan);
        part[c] = q;
    });
    T lo = part[0].lo, hi = part[0].hi;
    bool nan = false;
    for (const auto& q : part) {
        lo = q.lo < lo ? q.lo : lo;
        hi = hi < q.hi ? q.hi : hi;
        nan |= q.nan;
    }
    return viewed_extremes<T>(lo, hi, nan, f);
}

// The logical extremes from the stored ones lo / hi (nan: a stored nan) under the factor f (the
// monotone cases of dense_extremes; empty where an integer factor could wrap).
template <typename T>
std::optional<Extremes> viewed_extremes(T lo, T hi, bool nan, std::complex<double> f) {
    ReductionValue a, b;
    if constexpr (std::is_integral_v<T>) {
        const int64_t k = static_cast<int64_t>(f.real());
        int128 l = static_cast<int128>(lo) * k, h = static_cast<int128>(hi) * k;
        if (k < 0) std::swap(l, h);
        if (l < static_cast<int128>(std::numeric_limits<T>::min()) || h > static_cast<int128>(std::numeric_limits<T>::max()))
            return std::nullopt;  // could wrap: the element-wise reader
        a.kind = b.kind = ReductionValue::Kind::Int;
        a.i = l;
        b.i = h;
    } else {
        a.kind = b.kind = ReductionValue::Kind::Real;
        if (nan) {
            a.r = b.r = std::numeric_limits<double>::quiet_NaN();
        } else {
            // The view rule on the two stored extremes (ViewValue.hpp): the logical extremes.
            double l = view_value(lo, f, false).real(), h = view_value(hi, f, false).real();
            if (f.real() < 0) std::swap(l, h);
            // A nan value (0 * -inf: (M * 0) with M holding -inf) makes both nan, as NumPy's
            // min / max; max was 0 (VERIFY 195).
            if (l != l || h != h) l = h = std::numeric_limits<double>::quiet_NaN();
            a.r = l;
            b.r = h;
        }
    }
    return Extremes{a, b};
}

// A triangular or symmetric-family matrix of real T (no window), from its stored rows: the
// stored extremes (the dense kernel per row, rows in parallel), widened by the values the class
// implies: 0 for a triangle's empty part, the mirror for an antisymmetric matrix (-x; its
// diagonal 0). Through the row reader, max of a 1024 x 1024 int32 symmetric matrix took 3 ms.
// Empty where it does not apply (Hermitian kinds, an int antisymmetric matrix
// holding the dtype's minimum, whose mirror wraps).
template <typename T, typename M>
std::optional<Extremes> packed_extremes(const MatrixBase& m, const M& p) {
    const std::complex<double> f = m.get_scalar();
    const uint64_t n = m.rows();
    if (m.is_subview() || n == 0 || f.imag() != 0.0 || !std::isfinite(f.real())) return std::nullopt;
    if constexpr (std::is_integral_v<T>) {
        if (!scalar::is_exact_int_factor(f)) return std::nullopt;
    }
    bool anti = false, empty_zero = false;
    uint64_t skip = 0;  // stored row i holds columns first(i) .. n - 1
    if constexpr (std::is_same_v<M, SymmetricMatrix<T>>) {
        if (p.kind() == Structure::ANTISYMMETRIC) anti = true;
        else if (p.kind() != Structure::SYMMETRIC) return std::nullopt;
    } else {
        empty_zero = n >= 2 || !p.has_diagonal();
        skip = p.has_diagonal() ? 0 : 1;
    }
    const auto* base = static_cast<const uint8_t*>(p.require_mapper()->get_data());
    struct Part { T lo, hi; bool nan, any; };
    const auto span = pick_minmax_span<T>();
    // Groups of whole rows of about equal element counts (row i holds n - i values): 64 groups
    // in parallel above ~2M stored elements, else one pass. A task per row (results in adjacent
    // slots) took int8 max of a 1024 symmetric matrix 28 -> 64 us on 4 threads.
    const uint64_t total = n * (n + 1) / 2;
    const uint64_t groups = total >= (uint64_t{1} << 21) ? std::min<uint64_t>(64, n) : 1;
    std::vector<uint64_t> start(groups + 1, n);
    start[0] = 0;
    for (uint64_t g = 1, i = 0, acc = 0; g < groups; ++g) {
        while (i < n && acc < g * (total / groups)) acc += n - i++;
        start[g] = i;
    }
    std::vector<Part> part(groups);
    ParallelFor(0, groups, [&](size_t g) {
        Part q{T(0), T(0), false, false};
        for (uint64_t i = start[g]; i < start[g + 1]; ++i) {
            const uint64_t first = i + skip + (anti ? 1 : 0);  // an antisymmetric diagonal reads as 0
            if (first >= n) continue;
            const T* r = reinterpret_cast<const T*>(base + p.get_row_offset(i)) + (anti ? 1 : 0);
            if (!q.any) q.lo = q.hi = r[0], q.any = true;
            span(r, n - first, q.lo, q.hi, q.nan);
        }
        part[g] = q;
    });
    bool any = false, nan = false;
    T lo{}, hi{};
    for (const auto& q : part) {
        if (!q.any) continue;
        if (!any) lo = q.lo, hi = q.hi, any = true;
        lo = q.lo < lo ? q.lo : lo;
        hi = hi < q.hi ? q.hi : hi;
        nan |= q.nan;
    }
    if (anti) {
        if (any) {
            if constexpr (std::is_integral_v<T>) {
                if constexpr (std::is_signed_v<T>) {
                    if (lo == std::numeric_limits<T>::min()) return std::nullopt;
                    const T nl = static_cast<T>(-hi), nh = static_cast<T>(-lo);
                    lo = std::min(lo, nl);
                    hi = std::max(hi, nh);
                } else {
                    return std::nullopt;  // unsigned antisymmetric: the mirror wraps
                }
            } else {
                const T nl = -hi, nh = -lo;
                lo = nl < lo ? nl : lo;
                hi = hi < nh ? nh : hi;
            }
        }
        empty_zero = true;  // the diagonal
    }
    if (empty_zero) {
        if (!any) lo = hi = T(0), any = true;
        lo = T(0) < lo ? T(0) : lo;
        hi = hi < T(0) ? T(0) : hi;
    }
    if (!any) return std::nullopt;
    return viewed_extremes<T>(lo, hi, nan, f);
}

ReductionValue int_value(int128 v) {
    ReductionValue r;
    r.kind = ReductionValue::Kind::Int;
    r.i = v;
    return r;
}

// Extremes of an unmaterialized C +- C^T closure (integer / float64 cells, a real factor): the
// values are `one` where a bit is set, `zero` where not, their mirror below the diagonal
// (negated for C - C^T) and the diagonal (`zero`, or 0 for C - C^T); which appear follows from
// C's popcount. Exact, O(n^2 / 64). Through the view every integer op on X = C + C^T scanned it
// element by element. (Function templates, not generic lambdas: their nested
// lambdas take the cell type, CLAUDE.md's MSVC rule.)
template <typename Cl>
static std::optional<Extremes> closure_extremes(const MatrixBase& m, std::complex<double> f, const Cl* c) {
    using T = std::decay_t<decltype(c->one())>;
    if (!c || c->is_materialized() || m.is_subview() || f.imag() != 0.0 || !std::isfinite(f.real()))
        return std::nullopt;
    if constexpr (std::is_integral_v<T>) {
        if (!scalar::is_exact_int_factor(f)) return std::nullopt;
    }
    const uint64_t n = m.rows();
    // Which of a set and a clear bit occur among C's n (n - 1) / 2 (a scan that stops once both are
    // seen; bits with a diagonal, which the closure does not read, by their count).
    BitPresence seen;
    if (n >= 2 && !c->bits().has_diagonal()) {
        seen = bit_presence(c->bits());
    } else if (n >= 2) {
        const int128 pairs = static_cast<int128>(n) * (n - 1) / 2, ones = count_ones(c->bits());
        seen = {ones > 0, ones < pairs};
    }
    std::vector<T> raw;  // stored values (before the factor), each present one
    if (seen.one) raw.push_back(c->one()), raw.push_back(c->mirrored(c->one()));
    if (seen.zero) raw.push_back(c->zero()), raw.push_back(c->mirrored(c->zero()));
    ReductionValue lo, hi;
    bool first = true;
    auto take = [&](ReductionValue v) {
        auto less = [](const ReductionValue& x, const ReductionValue& y) {
            return x.kind == ReductionValue::Kind::Int ? x.i < y.i : x.r < y.r;
        };
        if (first) lo = hi = v, first = false;
        if (less(v, lo)) lo = v;
        if (less(hi, v)) hi = v;
    };
    auto logical = [&](T v) {
        ReductionValue r;
        if constexpr (std::is_integral_v<T>) {
            r.kind = ReductionValue::Kind::Int;
            r.i = static_cast<int128>(scalar::wrap_scale<T>(v, static_cast<int64_t>(f.real())));
        } else {
            r.kind = ReductionValue::Kind::Real;
            r.r = view_value(v, f, false).real();
        }
        return r;
    };
    for (const T v : raw) {
        if constexpr (std::is_same_v<T, double>) {
            if (v != v) return std::nullopt;  // a nan cell: the scan's nan rules
        }
        take(logical(v));
    }
    if (c->sign() < 0) {  // the antisymmetric diagonal is 0 whatever the factor
        ReductionValue z;
        z.kind = std::is_integral_v<T> ? ReductionValue::Kind::Int : ReductionValue::Kind::Real;
        take(z);
    } else {
        if constexpr (std::is_same_v<T, double>) {
            // A nan diagonal ((C + C^T) * inf: 0 * inf) makes both extremes nan, as NumPy's min /
            // max; `take` skipped it ((inf, inf): VERIFY 215).
            if (n > 0 && c->zero() != c->zero()) {
                ReductionValue q;
                q.kind = ReductionValue::Kind::Real;
                q.r = std::numeric_limits<double>::quiet_NaN();
                return Extremes{q, q};
            }
        }
        take(logical(c->zero()));
    }
    return Extremes{lo, hi};
}

// Extremes of a cast view k * C or shift C + cI over causal bits (integer / float64 cells, a real
// factor): `one` where a bit is set, `zero` at the clear stored cells, the shift's diagonal, and
// 0 (through the factor) in the empty triangle; which appear follows from C's popcount. Exact,
// O(n^2 / 64); through the view 1.6 ms at n = 1024.
template <typename V>
static std::optional<Extremes> scaled_extremes(const MatrixBase& m, std::complex<double> f, const V* v) {
    using T = std::decay_t<decltype(v->one())>;
    if (!v || v->is_materialized() || m.is_subview() || f.imag() != 0.0 || !std::isfinite(f.real()))
        return std::nullopt;
    if constexpr (std::is_integral_v<T>) {
        if (!scalar::is_exact_int_factor(f)) return std::nullopt;
    }
    const auto& bits = v->bits();
    const int128 n = static_cast<int128>(m.rows());
    const int128 cells = bits.has_diagonal() ? n * (n + 1) / 2 : n * (n - 1) / 2;
    const BitPresence seen = cells > 0 ? bit_presence(bits) : BitPresence{};
    const int128 empty = n * n - cells - (v->diag() ? n : 0);
    std::vector<T> raw;
    if (seen.one) raw.push_back(v->one());
    if (seen.zero) raw.push_back(v->zero());
    if (v->diag() && n > 0) raw.push_back(*v->diag());
    if (empty > 0) raw.push_back(T(0));
    if (raw.empty()) return std::nullopt;
    ReductionValue lo, hi;
    for (size_t q = 0; q < raw.size(); ++q) {
        ReductionValue r;
        if constexpr (std::is_integral_v<T>) {
            r.kind = ReductionValue::Kind::Int;
            r.i = static_cast<int128>(scalar::wrap_scale<T>(raw[q], static_cast<int64_t>(f.real())));
            if (q == 0 || r.i < lo.i) lo = r;
            if (q == 0 || hi.i < r.i) hi = r;
        } else {
            if (raw[q] != raw[q]) return std::nullopt;  // nan: the scan's rules
            r.kind = ReductionValue::Kind::Real;
            r.r = view_value(raw[q], f, false).real();
            if (q == 0 || r.r < lo.r) lo = r;
            if (q == 0 || hi.r < r.r) hi = r;
        }
    }
    return Extremes{lo, hi};
}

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
    // C +- C^T closures and cast views over causal bits: from their cells and C's popcount
    // (closure_extremes / scaled_extremes above).
    if (auto e = with_int_cells<BitClosure>(m, [&](const auto* c) { return c ? closure_extremes(m, f, c) : std::nullopt; })) return *e;
    if (const auto* c = dynamic_cast<const BitClosure<double>*>(&m))
        if (auto e = closure_extremes(m, f, c)) return *e;
    if (auto e = with_int_cells<BitScaledMatrix>(m, [&](const auto* v) { return v ? scaled_extremes(m, f, v) : std::nullopt; })) return *e;
    if (const auto* v = dynamic_cast<const BitScaledMatrix<double>*>(&m))
        if (auto e = scaled_extremes(m, f, v)) return *e;
    if (dt == DataType::BIT) {
        // A bool symmetric matrix (C | C.T): its stored upper rows hold every value there is (the
        // lower triangle mirrors them), so a byte scan answers both (the sum read n^2 elements
        // through the row reader: 1.1 ms at n = 1024, NumPy's any / all 0.002).
        if (const auto* sb = dynamic_cast<const SymmetricMatrix<bool>*>(&m);
            sb && sb->kind() == Structure::SYMMETRIC && !m.is_subview() && m.rows() > 0) {
            const auto* base = static_cast<const uint8_t*>(sb->require_mapper()->get_data());
            bool one = false, zero = false;
            for (uint64_t i = 0; i < m.rows() && !(one && zero); ++i) {
                const uint8_t* r = base + sb->get_row_offset(i);
                const uint64_t len = m.rows() - i;
                one = one || std::find_if(r, r + len, [](uint8_t v) { return v != 0; }) != r + len;
                zero = zero || std::find(r, r + len, uint8_t{0}) != r + len;
            }
            return {int_value(zero ? 0 : 1), int_value(one ? 1 : 0)};
        }
        // Dense bits and bit triangles: a word scan that stops once a set and a clear bit are
        // both seen, as NumPy's any / all stop (the popcount sum read every word: 31 us at
        // n = 1024, NumPy 2). A triangle's empty part is a clear bit (n >= 2 or strict).
        if (!m.is_subview() && m.rows() > 0 && m.cols() > 0) {
            const auto* db = dynamic_cast<const DenseMatrix<bool>*>(&m);
            const auto* tb = dynamic_cast<const TriangularMatrix<bool>*>(&m);
            if (db || tb) {
                BitPresence p;
                if (tb) {
                    p = bit_presence(*tb, {false, m.rows() >= 2 || !tb->has_diagonal()});
                } else {
                    const uint64_t srows = m.is_transposed() ? m.cols() : m.rows();
                    const uint64_t scols = m.is_transposed() ? m.rows() : m.cols();
                    const char* base = reinterpret_cast<const char*>(db->data());
                    p = bit_presence(
                        srows, [&](uint64_t) { return scols; },
                        [&](uint64_t i) { return reinterpret_cast<const uint64_t*>(base + i * db->stride_bytes()); });
                }
                debug_trace::set_last("extremes.bits");
                return {int_value(p.zero ? 0 : 1), int_value(p.one ? 1 : 0)};
            }
        }
        // A bool diagonal or identity: its diagonal bits and, past 1 x 1, the zeros off it, O(n)
        // (through the sum: 57 us at n = 1024).
        if ((m.get_structure() == Structure::DIAGONAL || m.get_structure() == Structure::IDENTITY) && !m.is_subview() &&
            m.rows() > 0 && m.cols() > 0 && m.get_scalar() == std::complex<double>(1.0, 0.0)) {
            std::vector<int64_t> d(std::min(m.rows(), m.cols()));
            if (read_diagonal(m, d.data())) {
                bool one = false, zero = m.rows() * m.cols() > d.size();
                for (const int64_t v : d) (v != 0 ? one : zero) = true;
                debug_trace::set_last("extremes.bit_diagonal");
                return {int_value(zero ? 0 : 1), int_value(one ? 1 : 0)};
            }
        }
        const ReductionValue ones = sum(m);
        const int128 cells = static_cast<int128>(m.rows()) * m.cols();
        return {int_value(ones.i == cells ? 1 : 0), int_value(ones.i > 0 ? 1 : 0)};
    }
    if (dt != DataType::FLOAT16 && !is_complex_dtype(dt)) {
        std::optional<Extremes> fast;
        visit_dtype(dt, [&](auto tag) {
            using T = typename decltype(tag)::type;
            if constexpr (std::is_arithmetic_v<T> && !std::is_same_v<T, bool>) {
                if (const auto* d = dynamic_cast<const DenseMatrix<T>*>(&m)) fast = dense_extremes<T>(m, *d);
                else if (const auto* t = dynamic_cast<const TriangularMatrix<T>*>(&m)) fast = packed_extremes<T>(m, *t);
                else if (const auto* y = dynamic_cast<const SymmetricMatrix<T>*>(&m)) fast = packed_extremes<T>(m, *y);
            }
        });
        if (fast) {
            debug_trace::set_last("extremes.dense");
            return *fast;
        }
    }
    if (dt == DataType::UINT64 && scalar::is_exact_int_factor(f)) {
        // The int64 reader holds uint64 values mod 2^64: their order as unsigned numbers.
        const Ext<uint64_t> e = scan_extremes<int64_t, uint64_t>(m);
        return {int_value(e.lo), int_value(e.hi)};
    }
    if (is_int_dtype(dt) && scalar::is_exact_int_factor(f)) {
        const Ext<int64_t> e = scan_extremes<int64_t>(m);
        return {int_value(e.lo), int_value(e.hi)};
    }
    if (is_complex_dtype(dt) || f.imag() != 0.0) {
        // A whole dense matrix (a vector is one row): flat chunks in parallel, each value through
        // the view, merged in chunk order. By rows, a vector was scanned on one thread (2^20
        // complex128 values: 8 ms, NumPy 2.5).
        std::optional<Ext<std::complex<double>>> flat;
        const bool cj = m.is_conjugated();
        visit_matrix(m, [&](const auto& typed) {
            using M = std::decay_t<decltype(typed)>;
            using T = std::decay_t<decltype(typed.get(0, 0))>;
            constexpr bool viewable = std::is_same_v<T, std::complex<float>> || std::is_same_v<T, std::complex<double>> ||
                                      std::is_floating_point_v<T> || (std::is_integral_v<T> && !std::is_same_v<T, bool>);
            if constexpr (std::is_same_v<M, DenseMatrix<T>> && viewable) {
                const uint64_t total = m.rows() * m.cols();
                if (m.is_subview() || total != m.base_rows() * m.base_cols() || total == 0) return;
                const T* p = typed.data();
                constexpr uint64_t B = uint64_t{1} << 14;
                std::vector<Ext<std::complex<double>>> part((total + B - 1) / B);
                ParallelFor(0, part.size(), [&](size_t c) {
                    const uint64_t b0 = c * B, b1 = std::min(total, b0 + B);
                    Ext<std::complex<double>> e;
                    for (uint64_t q = b0; q < b1; ++q) take(e, view_value(p[q], f, cj));
                    part[c] = e;
                });
                Ext<std::complex<double>> acc;
                for (const auto& e : part) merge(acc, e);
                flat = acc;
            }
        });
        // A nan result is the first nan in NumPy's (logical, row-major) order: storage order is
        // the transpose's column order, so a transposed matrix holding one is read by its rows
        // (VERIFY 288).
        auto has_nan = [](std::complex<double> z) { return std::isnan(z.real()) || std::isnan(z.imag()); };
        if (flat && m.is_transposed() && (has_nan(flat->lo) || has_nan(flat->hi))) flat.reset();
        const Ext<std::complex<double>> e = flat ? *flat : scan_extremes<std::complex<double>>(m);
        ReductionValue lo, hi;
        lo.kind = hi.kind = ReductionValue::Kind::Complex;
        lo.c = e.lo;
        hi.c = e.hi;
        return {lo, hi};
    }
    const Ext<double> e = scan_extremes<double>(m);
    ReductionValue lo, hi;
    lo.kind = hi.kind = ReductionValue::Kind::Real;
    lo.r = e.lo;
    hi.r = e.hi;
    return {lo, hi};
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
    // (stored_magnitudes keeps the whole storage's, for unwindowed views). A window took no part
    // in the rule: (M[0:2, 0:1] * 2) * 0.5 of float32 3e38 folded to 3e38 (NumPy inf; round 25).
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
    // every read, as NumPy's every step is ((2 * M) / 4 of 3e38 in float32 folded to 1.5e38
    // where the steps give inf; round 24, VERIFY 318).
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
