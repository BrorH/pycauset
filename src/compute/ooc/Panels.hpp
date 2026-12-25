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

#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/matrix/MatrixBase.hpp"

namespace pycauset::ooc {

// The panel: about this many bytes of stored rows (#163's 64 MB: 1.03 passes a product).
inline constexpr uint64_t kPanelBytes = uint64_t{64} << 20;

// Rows of `row_bytes` each in one panel: at least one.
inline uint64_t panel_rows(uint64_t row_bytes) { return std::max<uint64_t>(1, kPanelBytes / std::max<uint64_t>(row_bytes, 1)); }

// The row blocks of an untransposed row-major ?gemv (rows x cols) whose sums are the bits of one
// ?gemv call over the whole matrix, NumPy's M @ x of the same values (PanelProduct.cpp): starts,
// starts.front() = 0, starts.back() = rows, each block at most block_rows rows (rounded down to a
// multiple of 4, at least 4). `threads_split` false: a single-threaded call's (the same bits
// whatever the thread count). Every untransposed matrix-vector product runs its rows as these
// blocks, so its sums never depend on where M lives, how it is read or the block size.
std::vector<uint64_t> gemv_row_blocks(uint64_t rows, uint64_t cols, bool threads_split, uint64_t block_rows);

// Blocks grouped into pieces of whole blocks for a walk of the stored rows: block `first[p]` ..
// `first[p + 1]` in piece p, whose first stored row is rows[p] (rows.back(): the end). A piece is
// at most `cap` bytes of rows `row_bytes` apart (at least one block). gemv_piece_cap: for a file
// read by pieces (io::walk_of), a sixteenth of the operand, so a file under 512 MB is read on the
// explicit route too (its pieces within the walk's eighth), at most a panel; else the whole
// matrix, one ?gemv (gemv_blocks), NumPy's own call.
struct GemvPieces {
    std::vector<uint64_t> rows;
    std::vector<size_t> first;
};
GemvPieces gemv_pieces(const std::vector<uint64_t>& blocks, uint64_t row_bytes, uint64_t cap);
inline uint64_t gemv_piece_cap(bool by_pieces, uint64_t bytes) { return by_pieces ? std::min(kPanelBytes, bytes / 16) : UINT64_MAX; }
// Rows of a block of `cols` columns when the rows are used as stored: an eighth of a piece, so a
// piece's blocks keep the workers busy, and below OpenBLAS's threading size (115200 x 4
// elements), so each block's ?gemv is single-threaded (a threaded one splits its rows again: other
// sums).
inline uint64_t gemv_block_rows(uint64_t cols, uint64_t row_bytes, uint64_t cap) {
    return std::min(cap / 8 / std::max<uint64_t>(row_bytes, 1), (uint64_t{115200} * 4 - 1) / std::max<uint64_t>(cols, 1));
}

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

// Logical rows [i0, i1) and columns [k0, k1) of x into out (row-major, k1 - k0 wide) in F through
// the value reader (every class, dtype and view): a window where cls::typed_window(x), or whole
// rows into `rows` (scratch of (i1 - i0) x x.cols(), needed only then) whose columns are copied out.
template <typename F>
void read_block(const MatrixBase& x, uint64_t i0, uint64_t i1, uint64_t k0, uint64_t k1, F* out, F* rows) {
    const uint64_t w = k1 - k0;
    if (k0 == 0 && k1 == x.cols()) {
        read_rows(x, i0, i1, out);
    } else if (cls::typed_window(x)) {
        read_rows(*x.windowed_clone(i0, i1 - i0, k0, w), 0, i1 - i0, out);
    } else {
        const uint64_t c = x.cols();
        read_rows(x, i0, i1, rows);
        ParallelFor(0, i1 - i0, [&](size_t i) { std::copy(rows + i * c + k0, rows + i * c + k1, out + i * w); });
    }
}

}  // namespace pycauset::ooc
