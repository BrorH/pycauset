#pragma once
// The panels (documentation/dev/design/MEMORY_PLAN.md §3.3): how a routine reads an operand past
// the memory. A panel is a run of stored rows, in storage order; the routine walks them with the
// stored-rows source (core/StoredRows.hpp), which asks for the next one's bytes while it computes
// on one, so a file is read front to back once, whatever the routine does with the rows.
//
// The panels' boundaries are a function of the shape and the dtype only: about kPanelBytes of
// stored rows each, the same in RAM and in a file. A routine that splits a sum at them
// (a transposed product's panels adding into y) therefore gives the same bits wherever the
// operand lives (§3.4's rule: a route never changes a value).
//
// A view is read as stored: a transpose is a panel of stored rows the routine uses as columns, a
// window a panel with the base's stride, a factor or a conjugation the routine's own (a BLAS
// alpha, a conjugated operand). The panel product (PanelProduct.cpp) and the integer k-panels
// (CpuProductPanels.cpp) read through it.

#include <algorithm>
#include <cstdint>
#include <vector>

#include "pycauset/core/MemoryBudget.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/matrix/MatrixBase.hpp"

namespace pycauset::ooc {

// The panel: about this many bytes of stored rows (#163's 64 MB: 1.03 passes a product).
inline constexpr uint64_t kPanelBytes = uint64_t{64} << 20;

// Rows of `row_bytes` each in one panel: at least one.
inline uint64_t panel_rows(uint64_t row_bytes) { return std::max<uint64_t>(1, kPanelBytes / std::max<uint64_t>(row_bytes, 1)); }

// The panels of `rows` stored rows whose row i starts at byte offset(i) (rows of varying length:
// a packed triangle), in units of `unit` rows (a group the routine takes whole, 4 for the packed
// kernels): starts[p] .. starts[p + 1], starts.front() = 0, starts.back() = rows. A new panel
// starts where the bytes since the last start pass kPanelBytes.
template <typename Offset>
std::vector<uint64_t> panel_starts(uint64_t rows, uint64_t unit, Offset&& offset) {
    std::vector<uint64_t> starts{0};
    uint64_t from = offset(0);
    for (uint64_t i = unit; i < rows; i += unit) {
        const uint64_t at = offset(i);
        if (at - from >= kPanelBytes) {
            starts.push_back(i);
            from = at;
        }
    }
    starts.push_back(rows);
    return starts;
}

// Whether a routine whose values do not depend on the panels (the packed kernel's chunks; not
// ?gemv, whose last bits depend on its row count) reads [p, p + bytes) by panels: a file that
// does not stay in memory whole (budget::keep_resident). In RAM, or a file that stays, one
// panel: each panel waits for its slowest thread (the packed product of a 1.02 GB file in the
// page cache: 25.8 ms by panels, 18.0 in one).
inline bool read_by_panels(bool file_backed, const void* p, uint64_t bytes) {
    return file_backed && core::budget::keep_resident(p, bytes, 2 * kPanelBytes) < bytes;
}

// Whether read_block reads x's columns through a window (windowed_clone: dense storage of a
// byte-addressed dtype); otherwise whole rows, and its `rows` scratch is needed. A window of
// bits read back another row's word past the first 256 columns (bool @ int64, k > 256).
inline bool reads_window(const MatrixBase& x) {
    return x.get_structure() == Structure::DENSE && x.get_data_type() != DataType::BIT;
}

// Logical rows [i0, i1) and columns [k0, k1) of x into out (row-major, k1 - k0 wide) in F through
// the value reader (every class, dtype and view): a window (reads_window), or whole rows into
// `rows` (scratch of (i1 - i0) x x.cols()) whose columns are copied out.
template <typename F>
void read_block(const MatrixBase& x, uint64_t i0, uint64_t i1, uint64_t k0, uint64_t k1, F* out, F* rows) {
    const uint64_t w = k1 - k0;
    if (k0 == 0 && k1 == x.cols()) {
        read_rows(x, i0, i1, out);
    } else if (reads_window(x)) {
        read_rows(*x.windowed_clone(i0, i1 - i0, k0, w), 0, i1 - i0, out);
    } else {
        const uint64_t c = x.cols();
        read_rows(x, i0, i1, rows);
        ParallelFor(0, i1 - i0, [&](size_t i) { std::copy(rows + i * c + k0, rows + i * c + k1, out + i * w); });
    }
}

}  // namespace pycauset::ooc
