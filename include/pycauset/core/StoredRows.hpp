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
// The routes (core/ReadRoute.hpp): the pull form (Cursor: the causal scans, save) reads on the
// operand's read route; the push form (for_each) too when the routine gives it one (E2: the
// reductions' flat span so far), otherwise on the mapped route (read_soon / read_done). On the
// explicit route a piece is read into one of the cursor's two pooled buffers while the one before
// it is computed on (pieces of at most 64 MB: one read each).

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/MemoryBudget.hpp"
#include "pycauset/core/ReadRoute.hpp"
#include "pycauset/core/IOAccelerator.hpp"  // AskedScope
#include "pycauset/math/Access.hpp"

namespace pycauset::io {

// The pull form's piece sizes (I/O, never value boundaries): a scan's per worker (~20 reads of 4 MB
// in flight keep an NVMe at its ceiling) and a single stream's (save's payload, load's checksum).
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

// Pieces of whole stored rows [r0, r1) for a walk whose values do not depend on them: at least
// min_rows rows each (the last may be shorter), then as many as `bytes` holds (end_of: a run's
// rows end at their run).
Pieces pieces_by_bytes(const access::Layout& L, uint64_t r0, uint64_t r1, uint64_t min_rows, uint64_t bytes, uint64_t run = 0);

// A stored storage that made rows are read from: its bytes (pitched_rows of one byte), and where
// the bytes of each made piece begin in it (the made walk's boundaries, mapped; rising).
struct MadeInput {
    access::Layout bytes;
    std::vector<uint64_t> starts;
    core::ReadRoute route;  // (choose_read_route of the storage; the explicit route: its pieces read)
};

// Bytes of an input in hand while a made piece is made: the storage's bytes [begin, end) (the
// storage whose data starts at base) are at data. held_at: where the bytes [lo, hi) of the storage
// at base are, held or (not held) in its mapping.
struct HeldBytes {
    const char* base;
    uint64_t begin, end;
    const char* data;
};
inline const char* held_at(const std::vector<HeldBytes>& held, const char* base, uint64_t lo, uint64_t hi) {
    for (const HeldBytes& h : held)
        if (h.base == base && h.begin <= lo && hi <= h.end) return h.data + (lo - h.begin);
    return base + lo;
}

// Rows that no storage holds yet, made a piece at a time (a pending element-wise result's:
// make_rows, math/LinearAlgebra.hpp's made_rows): make(ctx, from, to, out, held) writes the made
// bytes [from, to) into out, its stored bytes taken where held_at says; inputs(ctx, at) the stored
// storages read for the made bytes between the boundaries `at`. The source walks each input beside
// the made rows: on the explicit route its piece read (and the next one while this is made), else
// its next piece asked for and the used ones let go, as for stored rows.
struct MadeRows {
    void (*make)(const void* ctx, uint64_t from, uint64_t to, void* out, const std::vector<HeldBytes>& held) = nullptr;
    std::vector<MadeInput> (*inputs)(const void* ctx, const std::vector<uint64_t>& at) = nullptr;
    const void* ctx = nullptr;
};

class StoredRows {
public:
    // `made`: the walk's rows are made, not stored (the layout's offsets only; no base, no file):
    // each piece made into one buffer of the walk's widest piece, the next one's bytes asked for.
    // A made walk runs forward.
    // `route`: the stored rows' read route for this call (choose_read_route of the storage whose
    // bytes the layout's base is; it outlives the walk): the push form reads on it.
    StoredRows(const access::Layout& layout, Pieces pieces, Passes passes, MadeRows made = {},
               const core::ReadRoute* route = nullptr);

    // f(piece) for every piece in order, on the calling thread (f runs its own ParallelFor). The
    // next piece is asked for while f runs; a used piece is let go past what stays resident.
    template <class F>
    void for_each(F&& f) const {
        for_each_while([&f](const RowPiece& q) { return f(q), true; });
    }

    // for_each, ended by a false from go (an early stop: no later piece is read).
    template <class F>
    void for_each_while(F&& go) const {
        const size_t np = pieces_.starts.size() - 1;
        if (np == 0) return;
        if (explicit_walk()) {  // (the cursor's two buffers: the next piece read while f runs)
            Cursor c(*this, *route_);  // (route_: this walk's, held by value)
            for (size_t k = 0; k < np; ++k) {
                const size_t p = pieces_.backward ? np - 1 - k : k;
                const RowPiece q = c.get(p);
                if (k + 1 < np) c.prefetch(pieces_.backward ? p - 1 : p + 1);
                if (!go(q)) return;
            }
            return;
        }
        if (made_.make) {
            const core::PoolScratch<char> buf(widest());
            const size_t ni = inputs_.size();
            std::vector<uint64_t> keep;
            std::vector<std::unique_ptr<Cursor>> read(ni);  // (an input on the explicit route)
            for (size_t k = 0; k < ni; ++k) {
                keep.push_back(inputs_[k].keep_from());
                if (inputs_[k].explicit_walk()) read[k] = std::make_unique<Cursor>(inputs_[k], *inputs_[k].route_);
            }
            std::vector<HeldBytes> held;
            for (size_t p = 0; p < np; ++p) {
                const uint64_t r0 = pieces_.starts[p], r1 = pieces_.starts[p + 1];
                held.clear();
                for (size_t k = 0; k < ni; ++k) {
                    const StoredRows& in = inputs_[k];
                    if (!read[k]) {
                        in.reached(p);
                        continue;
                    }
                    const RowPiece q = read[k]->get(p);
                    if (p + 1 < np) read[k]->prefetch(p + 1);
                    held.push_back({in.layout_.base, in.begin_of(q.r0), in.end_of(q.r0, q.r1), q.data});
                }
                made_.make(made_.ctx, begin_of(r0), end_of(r0, r1), buf.get(), held);
                const bool more = go(RowPiece{p, r0, r1, buf.get()});
                for (size_t k = 0; k < ni; ++k)
                    if (!read[k]) inputs_[k].let_go(p, keep[k]);
                if (!more) return;
            }
            return;
        }
        const uint64_t keep = keep_from();
        for (size_t k = 0; k < np; ++k) {
            const size_t p = pieces_.backward ? np - 1 - k : k;
            reached(p);
            const uint64_t r0 = pieces_.starts[p], r1 = pieces_.starts[p + 1];
            const bool more = go(RowPiece{p, r0, r1, layout_.base ? layout_.base + (layout_.offset(r0) - layout_.origin) : nullptr});
            let_go(p, keep);
            if (!more) return;
        }
    }

    // For a routine that owns its loop (the value reader: its rows come one call at a time, from
    // any thread): reached(p) as it starts on piece p, before reading it (for_each calls it for
    // every piece). The walk's first piece is asked for unless it is in memory already, and the
    // next piece in the walk's order is asked for. [b0, b1): the bytes of each stored row it reads
    // now, a part of them (rows a stride apart only): piece p's part is asked for, as the next
    // piece's part is not known yet (0, 0: whole pieces, or their run).
    void reached(size_t p, uint64_t b0 = 0, uint64_t b1 = 0) const;

    // Byte offsets of rows [r0, r1) (Layout::offset; with a run, their end is the last row's run,
    // not a stride past it: past the mapping's end for a negative step; no rows: begin = end).
    uint64_t begin_of(uint64_t r0) const { return layout_.offset(r0); }
    uint64_t end_of(uint64_t r0, uint64_t r1) const {
        return pieces_.run && r1 > r0 ? layout_.offset(r1 - 1) + pieces_.run : layout_.offset(r1);
    }

    size_t pieces() const { return pieces_.starts.size() - 1; }

    // Pull form: a cursor per worker over the route chosen once per call (choose_read_route).
    // get(p): piece p, in the mapping (read ahead) or read into one of two pooled buffers (rule 5),
    // valid until the next get. prefetch(q): piece q's read starts now, for the next get. A failed
    // or short read throws io_error (never stale bytes, never another route). ReadRoute.cpp.
    class Cursor {
    public:
        Cursor(const StoredRows& rows, const core::ReadRoute& route);
        ~Cursor();
        Cursor(const Cursor&) = delete;
        Cursor& operator=(const Cursor&) = delete;
        RowPiece get(size_t p);
        void prefetch(size_t q);

    private:
        struct Buffer {  // the piece starts at p + delta (a read starts on a sector)
            char* p = nullptr;
            size_t cap = 0;
            void* event = nullptr;
            uint64_t delta = 0;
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
    bool explicit_walk() const { return route_ && route_->explicit_route(); }  // for_each reads on it
    uint64_t widest() const;       // the widest piece's bytes
    uint64_t keep_from() const;    // the kept bytes' edge: they end there (forward) or begin there (backward)
    void ask_first(size_t p) const;
    void ask(size_t p, uint64_t b0, uint64_t b1) const;  // piece p's bytes asked for (a file only)
    void let_go(size_t p, uint64_t keep) const;
    access::Layout layout_;
    Pieces pieces_;
    Passes passes_;
    MadeRows made_;
    std::vector<StoredRows> inputs_;  // (made rows: the storages they are read from)
    std::optional<core::ReadRoute> route_;
    std::shared_ptr<core::budget::Claim> claim_;  // (the explicit route's two buffers, from the plan)
};

}  // namespace pycauset::io
