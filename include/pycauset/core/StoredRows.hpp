#pragma once
// StoredRows: the one source of "the next stored rows of an operand" (explicit reads and writes,
// step E1a; the interface's review: analysis/stored-rows-review.md).
//
// A routine that walks an operand's stored rows piece by piece (the panel routines, later the
// causal scans and the reductions' workers) says three things: where the rows are (the
// operand's access::Layout, as it is), the pieces (stored-row boundaries it chose), and whether
// it walks the operand again (Passes). The source decides everything else: which bytes are asked
// for ahead, which used ones are let go, and later (E2) whether the bytes come through the
// mapping or through explicit reads. The routine's loop is the same on every route.
//
// Rules:
// 1. Values never depend on the source. The pieces are the routine's, a function of shape and
//    dtype only (they may group a sum: row_panels, panel_starts); the source never moves them.
//    It only chooses I/O sizes (read-ahead, what stays resident).
// 2. Every empty case is a walk of no pieces: `starts` holds at least one entry (the constructor
//    checks), and a single entry is a walk that calls nothing.
// 3. The first piece walked is asked for too (unless it is in memory already), as every later
//    one is asked for while the one before it is computed on.
// 4. Nothing below the source asks the memory budget about the walk: the source asks it, once
//    per walk (core::Plan::keep for Passes::again: once a call).
// 5. The piece contract: Piece::data has the same address modulo 4096 as the file offset of
//    row r0 (on the mapped route: it is the mapping). The explicit route (E2) also guarantees 64
//    readable bytes after the piece; on the mapped route they are there when the mapping has
//    them (no caller relies on them yet).
// E1a has the mapped route only (today's hints: core::read_soon / read_done, bit for bit what
// ooc::for_each_panel does). The explicit route, its claimed buffers, its coherence with
// unwritten mapped changes, its errors (storage_error naming the file and offset; reads in
// flight cancelled by the destructor) and its read handles come with E2, as do the pull form
// (a cursor per worker, E1c) and the in-flight default (two of the walk's widest pieces).

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "pycauset/core/IOAccelerator.hpp"  // AskedScope
#include "pycauset/math/Access.hpp"

namespace pycauset::io {

// What the routine knows about its walks of the operand: one pass, or it walks it again (an
// iterative solver's products, a reduction per row block). The source turns it into keeping.
enum class Passes { once, again };

// The pieces: stored-row boundaries [starts[p], starts[p + 1]), starts.front() the first row,
// starts.back() the end.
struct Pieces {
    std::vector<uint64_t> starts;
    uint64_t run = 0;       // bytes used of each stored row, when less than its stride (a window:
                            // a dense layout's, one stride for every row)
    bool backward = false;  // pieces last to first (a back substitution; a negative row step)
};

// One piece as the routine sees it: stored rows [r0, r1), row r0 at `data` (the rows after it
// where the layout puts them: layout.offset(r) - layout.offset(r0) further on). Valid until the
// walk's next piece.
struct Piece {
    size_t index;
    uint64_t r0, r1;
    const char* data;
};

// A band of a routine read in narrow pieces (the zip square route's direct operand, a piece's
// columns of each band row at a time; trace's blocks): its stored pages asked for at once when
// `ask`, the stored rows' runs of the band's columns (whole rows: one range), and the scope in
// which the pieces' own asks of runs inside it are left out on this thread (core::AskedScope; a
// piece's run of each row was 1-5 KB: 9 million calls and 4-7 KB disk requests for A + A.T of a
// 16 GB file). A file's rows stored as the region's rows (not a transposed dense layout); none
// otherwise.
struct BandAsk {
    std::unique_ptr<core::AskedScope> scope;
};
BandAsk ask_band(const access::Layout& L, const access::Region& g, bool ask);

class StoredRows {
public:
    StoredRows(const access::Layout& layout, Pieces pieces, Passes passes);

    // f(piece) for every piece in order, on the calling thread (f runs its own ParallelFor). The
    // next piece is asked for while f runs; a used piece is let go past what stays resident.
    template <class F>
    void for_each(F&& f) const {
        const size_t np = pieces_.starts.size() - 1;
        if (np == 0) return;
        const uint64_t keep = keep_from();
        for (size_t k = 0; k < np; ++k) {
            const size_t p = pieces_.backward ? np - 1 - k : k;
            if (k == 0) ask_first(p);
            if (k + 1 < np) ask(pieces_.backward ? p - 1 : p + 1);
            const uint64_t r0 = pieces_.starts[p], r1 = pieces_.starts[p + 1];
            f(Piece{p, r0, r1, layout_.base + (layout_.offset(r0) - layout_.origin)});
            let_go(p, keep);
        }
    }

    // Byte offsets of rows [r0, r1) (Layout::offset; with a run, their end is the last row's run,
    // not a stride past it: past the mapping's end for a negative step; no rows: begin = end).
    uint64_t begin_of(uint64_t r0) const { return layout_.offset(r0); }
    uint64_t end_of(uint64_t r0, uint64_t r1) const {
        return pieces_.run && r1 > r0 ? layout_.offset(r1 - 1) + pieces_.run : layout_.offset(r1);
    }

private:
    uint64_t keep_from() const;    // the kept bytes' edge: they end there (forward) or begin there (backward)
    void ask_first(size_t p) const;
    void ask(size_t p) const;      // piece p's bytes asked for (a file only)
    void let_go(size_t p, uint64_t keep) const;
    access::Layout layout_;
    Pieces pieces_;
    Passes passes_;
};

}  // namespace pycauset::io
