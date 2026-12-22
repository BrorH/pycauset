#pragma once
// The panel source (documentation/dev/design/MEMORY_PLAN.md §3.3): how a routine reads an operand
// past the memory. A panel is a run of stored rows, in storage order; the routine computes on
// one while the next one's bytes are asked for (core::read_soon), so a file is read front to
// back once, whatever the routine does with the rows.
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

#include "pycauset/core/IOAccelerator.hpp"  // read_soon, read_done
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

// Whether [p, p + bytes) is in memory but for a panel's worth: then a read-ahead request for it
// is only cost (Windows' PrefetchVirtualMemory checks every page: 0.42 s for a resident 11.7 GB
// file, each pass of an eigensolver's products over it).
inline bool in_memory(const char* p, uint64_t bytes) { return core::resident_bytes(p, bytes) + kPanelBytes >= bytes; }

// Calls f(p, i0, i1) for each panel [i0, i1) of `starts` in order, the next panel's bytes
// [offset(i1), offset(i2)) asked for first when the storage is a file. f runs on the calling
// thread (its own ParallelFor inside). A file that does not stay in memory whole keeps its
// first budget::keep_resident bytes there: the panels past them are let go first once used
// (core::read_done), so the next pass finds that part in memory and reads only the rest.
// `run`: the bytes read of each row, when that is less than the row (a window of a matrix,
// rows offset(i + 1) - offset(i) apart): only those runs' pages are asked for (catalog 551).
// `backward`: the panels last to first (a back substitution's rows), the previous one asked for.
template <typename Offset, typename F>
void for_each_panel(const std::vector<uint64_t>& starts, const char* base, bool file_backed, Offset&& offset, F&& f,
                    uint64_t run = 0, bool backward = false) {
    auto ask = [&](uint64_t i0, uint64_t i1) {
        if (run && i1 > i0) core::read_soon_runs(base + offset(i0), static_cast<int64_t>(offset(i0 + 1) - offset(i0)), run, i1 - i0);
        else core::read_soon(base + offset(i0), offset(i1) - offset(i0));
    };
    // The end of rows [.., i1): with a run, the last row's run (offset(i1) is a row pitch past the
    // last selected row: past the mapping's end for x @ A[::-2], where mincore then failed and the
    // file's own resident pages counted 0).
    auto end_of = [&](uint64_t i1) { return run && i1 > starts.front() ? offset(i1 - 1) + run : offset(i1); };
    uint64_t keep = UINT64_MAX;  // the byte offset past which a used panel is let go
    if (file_backed && starts.size() > 2) {
        const uint64_t b0 = offset(starts.front()), b1 = end_of(starts.back());
        const uint64_t k = core::budget::keep_resident(base + b0, b1 - b0, 2 * kPanelBytes);
        if (k < b1 - b0) keep = b0 + k;
    }
    const size_t np = starts.size() - 1;
    for (size_t k = 0; k < np; ++k) {
        const size_t p = backward ? np - 1 - k : k;
        if (file_backed && k + 1 < np) {
            const size_t q = backward ? p - 1 : p + 1;
            ask(starts[q], starts[q + 1]);
        } else if (file_backed && np == 1 && !in_memory(base + offset(starts[0]), offset(starts[1]) - offset(starts[0]))) {
            ask(starts[0], starts[1]);
        }
        f(p, starts[p], starts[p + 1]);
        const uint64_t from = std::max(offset(starts[p]), keep), to = end_of(starts[p + 1]);
        if (to > from) core::read_done(base + from, to - from);
    }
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
