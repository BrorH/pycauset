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
//    per walk (budget::keep_resident for Passes::again).
// 5. The piece contract: Piece::data has the same address modulo 4096 as the file offset of
//    row r0 (on the mapped route: it is the mapping). The explicit route (E2) also guarantees 64
//    readable bytes after the piece; on the mapped route they are there when the mapping has
//    them (no caller relies on them yet).
// Two forms. The push form (for_each, the panel routines) is on the mapped route only so far
// (core::read_soon / read_done; the panel loop it replaced, E1b). The pull form (Cursor, the
// causal scans and save's payload; E1c) takes the operand's read route (core/ReadRoute.hpp):
// mapped, or explicit reads into its own buffers. The push form's explicit route, the buffers'
// claim, and the in-flight default (two of the walk's widest pieces) come with E2.

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "pycauset/math/Access.hpp"

namespace pycauset::core {
struct ReadRoute;
}

namespace pycauset::io {

// I/O sizes of the pull form's walks (never value boundaries: rule 1). A scan's piece per worker
// (the causal scans: about 20 reads of 4 MB in flight keep an NVMe at its ceiling), and a single
// stream's (save's payload, load's checksum: one reader, a write or a hash beside it).
inline constexpr uint64_t kScanPieceBytes = uint64_t{4} << 20;
inline constexpr uint64_t kStreamPieceBytes = uint64_t{64} << 20;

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
// not stay in memory whole (budget::keep_resident). In RAM, or a file that stays, one piece: each
// piece waits for its slowest thread (the packed product of a 1.02 GB file in the page cache:
// 25.8 ms by panels, 18.0 in one).
bool read_by_pieces(bool file, const void* p, uint64_t bytes);

// Pieces of whole stored rows [r0, r1) for a walk whose values do not depend on them: at least
// min_rows rows each (the last may be shorter), then as many as `bytes` holds (end_of: a run's
// rows end at their run).
Pieces pieces_by_bytes(const access::Layout& L, uint64_t r0, uint64_t r1, uint64_t min_rows, uint64_t bytes, uint64_t run = 0);

// Bytes [0, bytes) of a storage as stored rows of one byte (a payload walked whole).
inline access::Layout byte_rows(const void* base, uint64_t bytes, bool file) { return pitched_rows(base, bytes, 1, file); }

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
            f(Piece{p, r0, r1, layout_.base ? layout_.base + (layout_.offset(r0) - layout_.origin) : nullptr});
            let_go(p, keep);
        }
    }

    // Byte offsets of rows [r0, r1) (Layout::offset; with a run, their end is the last row's run,
    // not a stride past it: past the mapping's end for a negative step; no rows: begin = end).
    uint64_t begin_of(uint64_t r0) const { return layout_.offset(r0); }
    uint64_t end_of(uint64_t r0, uint64_t r1) const {
        return pieces_.run && r1 > r0 ? layout_.offset(r1 - 1) + pieces_.run : layout_.offset(r1);
    }

    size_t pieces() const { return pieces_.starts.size() - 1; }

    // Pull form: one cursor per worker and walk, over the operand's read route, chosen once for
    // the call on the calling thread (core::choose_read_route). get(p) returns piece p: on the
    // mapped route a pointer into the mapping (the bytes after it asked for ahead, 64 MB renewed
    // at half), on the explicit route its bytes read into one of the cursor's two pooled buffers
    // (the address congruent to the file offset modulo 4096, at least 64 readable bytes after the
    // piece: rule 5). Valid until the cursor's next get. prefetch(q) starts reading piece q now,
    // for the next get (which must ask for it), so the read runs while the caller computes. A
    // read that fails or comes back short throws pycauset::io_error (OSError; never stale bytes,
    // never a switch of route); a read in flight is cancelled by the destructor.
    // (ReadRoute.cpp: the only code that differs between the systems.)
    class Cursor {
    public:
        Cursor(const StoredRows& rows, const core::ReadRoute& route);
        ~Cursor();
        Cursor(const Cursor&) = delete;
        Cursor& operator=(const Cursor&) = delete;
        Piece get(size_t p);
        void prefetch(size_t q);

    private:
        struct Buffer {
            char* p = nullptr;
            size_t cap = 0;
            void* event = nullptr;
            uint64_t delta = 0;  // the piece starts at p + delta (a read starts on a sector)
        };
        struct Op;  // the record of a pending read (ReadRoute.cpp)
        const char* read_bytes(uint64_t pos, uint64_t len);
        void ahead(uint64_t pos);  // the mapped route: read-ahead from pos
        void reserve(Buffer& b, uint64_t len);
        void start(Buffer& b, uint64_t pos, uint64_t len, bool ahead);  // issue the read of [pos, pos + len)
        void finish(Buffer& b);  // wait for it; throw on failure or a short read
        void cancel();           // a pending read: cancel it and wait (before its buffer is freed)
        const StoredRows& s_;
        const core::ReadRoute& r_;
        Buffer buf_[2];
        int cur_ = 0;            // buf_[cur_] holds the last get()'s bytes
        bool pending_ = false;   // buf_[1 - cur_] has piece pending_p_ in flight
        size_t pending_p_ = 0;
        Op* ops_ = nullptr;
        uint64_t ahead_to_ = 0;
    };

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
