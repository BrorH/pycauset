// NumPy's sort and argsort along a matrix's rows or columns, on the lines family (LinesFamily.hpp,
// documentation/dev/design/LINES_FAMILY.md): each a functor of the one lines loop.
//
// Order: NumPy's (Rules<C>::sort_less): nan after every number, complex lexicographic with nan
// parts last; one order on both routes below (a radix sort of keys, a comparison sort). sort's result has the operand's dtype; argsort's is int64 and stable (equal values
// keep their order, NumPy's kind="stable"), whatever kind is asked for.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "LinesFamily.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/math/Reductions.hpp"

namespace pycauset {
namespace {

// Integers and floats (half precision is computed in single) sort by an LSD radix sort of 8-bit
// digits over an unsigned key in the value's order (Rules<C>::sort_key) (floats: nan set apart first, to the end); a
// digit every key shares is skipped. A radix sort is stable, so argsort gets NumPy's stable order
// with no comparisons. Complex values and short lines (a digit histogram costs more there) take
// std::sort / std::stable_sort with Rules<C>::sort_less: the same order.
template <typename C>
inline constexpr bool kRadix = !rules::Rules<C>::is_complex;
constexpr uint64_t kRadixFrom = 64;

// LSD radix sort of k[0, n) (positions ix carried along, when given), tk / ti the second buffers.
// Returns whether the result ended in the second buffers.
template <typename K>
bool radix_sort(K* k, K* tk, int64_t* ix, int64_t* ti, uint64_t n) {
    constexpr int D = sizeof(K);
    uint64_t h[D][256] = {};
    for (uint64_t i = 0; i < n; ++i) {
        const K v = k[i];
        for (int d = 0; d < D; ++d) ++h[d][(v >> (8 * d)) & 0xFF];
    }
    bool swapped = false;
    for (int d = 0; d < D; ++d) {
        uint64_t* c = h[d];
        if (c[(k[0] >> (8 * d)) & 0xFF] == n) continue;  // every key shares this digit
        uint64_t at = 0;
        for (int b = 0; b < 256; ++b) {
            const uint64_t t = c[b];
            c[b] = at;
            at += t;
        }
        for (uint64_t i = 0; i < n; ++i) {
            const uint64_t to = c[(k[i] >> (8 * d)) & 0xFF]++;
            tk[to] = k[i];
            if (ix) ti[to] = ix[i];
        }
        std::swap(k, tk);
        std::swap(ix, ti);
        swapped = !swapped;
    }
    return swapped;
}

struct SortLine {
    static constexpr bool kPositions = false;
    static uint64_t out_len(uint64_t n) { return n; }
    static uint64_t scratch_words(uint64_t n) { return 2 * n; }
    template <typename C, typename O>
    void operator()(C* line, uint64_t n, O* out, uint64_t* scratch) const {
        if constexpr (kRadix<C>) {
            if (n >= kRadixFrom) {
                using R = rules::Rules<C>;
                using K = typename R::SortKey;
                K* k = reinterpret_cast<K*>(scratch);
                K* tk = k + n;
                uint64_t m = 0, nans = 0;
                for (uint64_t i = 0; i < n; ++i) {
                    if (R::isnan(line[i])) out[n - 1 - nans++] = line[i];
                    else k[m++] = R::template sort_key<false>(line[i]);
                }
                if (m) {
                    const K* r = radix_sort(k, tk, nullptr, nullptr, m) ? tk : k;
                    for (uint64_t i = 0; i < m; ++i) out[i] = R::from_sort_key(r[i]);
                }
                return;
            }
        }
        std::copy(line, line + n, out);
        std::sort(out, out + n, [](const C& x, const C& y) { return rules::Rules<C>::sort_less(x, y); });
    }
};

struct ArgSortLine {
    static constexpr bool kPositions = true;
    static uint64_t out_len(uint64_t n) { return n; }
    static uint64_t scratch_words(uint64_t n) { return 3 * n; }
    template <typename C, typename O>
    void operator()(C* line, uint64_t n, O* out, uint64_t* scratch) const {
        if constexpr (kRadix<C>) {
            if (n >= kRadixFrom) {
                using R = rules::Rules<C>;
                using K = typename R::SortKey;
                int64_t* ti = reinterpret_cast<int64_t*>(scratch);
                K* k = reinterpret_cast<K*>(scratch + n);
                K* tk = k + n;
                uint64_t m = 0;
                for (uint64_t i = 0; i < n; ++i) m += !R::isnan(line[i]);
                uint64_t p = 0, q = m;
                for (uint64_t i = 0; i < n; ++i) {
                    if (R::isnan(line[i])) {
                        out[q++] = O(i);
                    } else {
                        k[p] = R::template sort_key<true>(line[i]);
                        out[p++] = O(i);
                    }
                }
                if (m && radix_sort(k, tk, out, ti, m)) std::copy(ti, ti + m, out);
                return;
            }
        }
        std::iota(out, out + n, O(0));
        std::stable_sort(out, out + n, [line](O i, O j) { return rules::Rules<C>::sort_less(line[i], line[j]); });
    }
};

// The type a line is sorted in: the operand's, single precision for half, 0 / 1 bytes for bool
// (every route is exact: a sort only compares and moves values).
DataType sort_compute(DataType dt) {
    return dt == DataType::BIT ? DataType::UINT8 : promotion::compute_dtype_for(dt, dt, promotion::Compute::Arithmetic);
}

int checked_axis(const char* name, int axis) {
    if (axis == -1) return 1;
    if (axis == 0 || axis == 1) return axis;
    throw std::out_of_range(std::string(name) + ": axis " + std::to_string(axis) + " is out of bounds for array of dimension 2");
}

}  // namespace

std::unique_ptr<MatrixBase> sort_lines(const MatrixBase& a, int axis) {
    const DataType dt = a.get_data_type();
    return lines::run(a, checked_axis("sort", axis), sort_compute(dt), dt, SortLine{}, axis == 0 ? "lines.sort_columns" : "lines.sort_rows");
}

std::unique_ptr<MatrixBase> argsort_lines(const MatrixBase& a, int axis) {
    return lines::run(a, checked_axis("argsort", axis), sort_compute(a.get_data_type()), DataType::INT64, ArgSortLine{},
                      axis == 0 ? "lines.argsort_columns" : "lines.argsort_rows");
}

}  // namespace pycauset
