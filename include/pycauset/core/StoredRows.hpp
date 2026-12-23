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
// 5. The piece contract: RowPiece::data has the same address modulo 4096 as the file offset of
//    row r0 (on the mapped route: it is the mapping). The explicit route (E2) also guarantees 64
//    readable bytes after the piece; on the mapped route they are there when the mapping has
//    them (no caller relies on them yet).
// The mapped route only so far (core::read_soon / read_done; the panel loop it replaced, E1b). The explicit route, its claimed buffers, its coherence with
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
struct RowPiece {
    size_t index;
    uint64_t r0, r1;
    const char* data;
};

// (io::ask_band, a band asked at once, is declared in math/Access.hpp: defined in StoredRows.cpp.)

// Stored rows `pitch` bytes apart from `base`, of no class's storage (a BLAS operand's strips, a
// selection's rows): their layout for the source (offsets only, a row's values are the routine's).
inline access::Layout pitched_rows(const void* base, uint64_t rows, uint64_t pitch, bool file) {
    access::Layout L;
    L.base = static_cast<const char*>(base), L.elem = 1, L.rows = rows, L.cols = pitch, L.stride = pitch;
    L.bytes = rows * pitch, L.file = file;
    return L;
}

// Whether a routine whose values do not depend on its pieces (the packed kernel's chunks; not
// ?gemv, whose last bits depend on its row count) walks [p, p + bytes) by pieces: a file that does
// not stay in memory whole (core::Plan::keep). In RAM, or a file that stays, one piece: each
// piece waits for its slowest thread (the packed product of a 1.02 GB file in the page cache:
// 25.8 ms by panels, 18.0 in one).
bool read_by_pieces(bool file, const void* p, uint64_t bytes);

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
            f(RowPiece{p, r0, r1, layout_.base ? layout_.base + (layout_.offset(r0) - layout_.origin) : nullptr});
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
