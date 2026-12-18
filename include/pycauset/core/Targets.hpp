#pragma once
// The elements a block write selects, in NumPy's order: every (rows[a], cols[b]) row by row, or
// with `paired` index arrays (A[[0, 1], [2, 3]]) the pairs (rows[k], cols[k]), a length-1 side
// repeated. Positions only: no list of pairs is built (500,000 of them, 8 MB of new pages, were
// most of `S[0:500, 1000:2000] = 0.5`).

#include <cstdint>
#include <span>
#include <utility>

namespace pycauset {

struct Targets {
    std::span<const uint64_t> rows, cols;
    bool paired = false;

    size_t size() const {
        if (!paired) return rows.size() * cols.size();
        return rows.size() == 1 ? cols.size() : rows.size();
    }
    bool empty() const { return size() == 0; }
    // A grid whose columns are one unit-step run (a slice): each row's targets are columns
    // [cols[0], cols[0] + cols.size()).
    bool column_run() const { return !paired && !cols.empty() && cols.back() - cols.front() + 1 == cols.size() && cols.back() >= cols.front(); }
    // Element k of the selection.
    std::pair<uint64_t, uint64_t> operator[](size_t k) const {
        if (paired) return {rows[rows.size() == 1 ? 0 : k], cols[cols.size() == 1 ? 0 : k]};
        return {rows[k / cols.size()], cols[k % cols.size()]};
    }
    // f(k, i, j) for every element k = (i, j), in order.
    template <typename F>
    void each(F&& f) const {
        if (paired) {
            for (size_t k = 0, n = size(); k < n; ++k) {
                const auto [i, j] = (*this)[k];
                f(k, i, j);
            }
            return;
        }
        size_t k = 0;
        for (const uint64_t i : rows)
            for (const uint64_t j : cols) f(k++, i, j);
    }
};

}  // namespace pycauset
