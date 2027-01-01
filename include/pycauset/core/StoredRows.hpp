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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <array>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include "pycauset/core/Ram.hpp"
#include "pycauset/core/Doors.hpp"
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/MemoryBudget.hpp"
#include "pycauset/core/ReadRoute.hpp"
#include "pycauset/core/IOAccelerator.hpp"  // AskedScope
#include "pycauset/math/Access.hpp"

namespace pycauset {
class MatrixBase;
}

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
    // A window per piece: the columns [cols[p][0], cols[p][1]) of each stored row of piece p (a
    // packed row's from max(cols[p][0], first(r))), when the routine uses only those (the slab
    // LU's chunks: rows of the factor's columns from the diagonal down, or down to it). Empty:
    // whole rows (or their run). Only the windows' bytes are read; the piece is laid out as the
    // storage is (row r at layout.offset(r) - layout.offset(r0) past row r0), and its other
    // bytes are not valid. A piece whose window is empty reads nothing. (Rows with elements:
    // not bits.)
    std::vector<std::array<uint64_t, 2>> cols = {};
};

// One piece as the routine sees it: stored rows [r0, r1), row r0 at `data` (the rows after it
// where the layout puts them: layout.offset(r) - layout.offset(r0) further on). Valid until the
// walk's next piece.
struct RowPiece {
    size_t index;
    uint64_t r0, r1;
    const char* data;
    // Its values for a BLAS routine (core/Ram.hpp).
    template <typename T>
    core::Ram<const T> block() const { return core::Ram<const T>(reinterpret_cast<const T*>(data)); }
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
// The same of bytes of m's storage (null: memory of no storage), a file when m's is one.
inline access::Layout pitched_rows(const void* base, uint64_t rows, uint64_t pitch, const MatrixBase* m) {
    return pitched_rows(base, rows, pitch, core::detail::in_file(m));
}

// The read route of m's storage for one call (choose_read_route) when it is the explicit one (a
// file that does not stay in memory) and `first` is the storage's first byte; else none (the
// mapped route). On the calling thread, before the walk.
std::optional<core::ReadRoute> explicit_route(const MatrixBase* m, const void* first);

// m's stored rows when m is a plain dense file (dense, not transposed, not a window, a file's
// storage that is not pending, at least one row): pitched_rows of its mapping, its rows a stride
// apart. None otherwise (a routine that reads values from stored bytes also needs the reader's
// reads_stored).
std::optional<access::Layout> dense_file_rows(const MatrixBase& m);

// Whether a routine whose values do not depend on its pieces (the packed kernel's chunks; not
// ?gemv, whose last bits depend on its row count) walks [p, p + bytes) by pieces: a file that does
// not stay in memory whole (core::Plan::keep). In RAM, or a file that stays, one piece: each
// piece waits for its slowest thread (the packed product of a 1.02 GB file in the page cache:
// 25.8 ms by panels, 18.0 in one).
PYCAUSET_DOOR(hint) bool read_by_pieces(bool file, const void* p, uint64_t bytes);

// How a walk over [first + at, first + at + bytes) of m's storage (`first` its first byte) reads
// it, asked once on the calling thread: none when it is read in place at once (RAM, or a file
// that stays in memory: read_by_pieces), else by pieces of the stored-rows source, on the
// explicit route when that is m's (explicit_route(): the route a StoredRows takes; null for the
// mapping, whose route is `route`, choose_read_route's).
struct Walk {
    core::ReadRoute route;
    const core::ReadRoute* explicit_route() const { return route.explicit_route() ? &route : nullptr; }
};
std::optional<Walk> walk_of(const MatrixBase& m, const void* first, uint64_t at, uint64_t bytes);
// The same over all the rows of L, m's storage from its first byte (dense_file_rows).
std::optional<Walk> walk_of(const MatrixBase& m, const access::Layout& L);

// Stored rows [r0, r1) of L (rows of `storage`), just read through the mapping by a routine that
// reads a band at a time (the value reader's rows, a fresh reader per band): where the governing plan streams the storage (Plan::of: Streamed), their
// pages are given back (read_done; rows end to end in one range, else each row's run). A streamed
// operand's pages then never stay in the working set beside the plan's claim (MEMORY_PLAN.md
// §10.3.4: the 54k inv held 13 GB of its operand's pages beside 15 GB private on Windows, where
// only the write-behind's passes let them go). Rows of a transposed dense view are stored
// columns, many to a page: not let go here. Of a part of each row, columns [c0, c1), that part.
void let_go_streamed_rows(const access::Layout& L, const MemoryMapper& storage, uint64_t r0, uint64_t r1, uint64_t c0, uint64_t c1);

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

// One piece of a tiled read (access::plan: a transposed or mirrored storage's tile, a run of each
// stored row) of a storage on the explicit read route, its runs (access::piece_runs) read at once
// into one buffer, so the tile is not faulted in through the mapping (ONE_READ_PATH.md, phase B).
// runs()[r - p.r0]: stored row r's run (null where it has none), for access::read's `held`. Runs
// whose sectors touch are one read; a run in the route's resident part is its mapping. Counted by
// the I/O ledger as the stored-rows source's reads are. ReadRoute.cpp.
class HeldPiece {
public:
    HeldPiece(const core::ReadRoute& route, const access::Layout& L, const access::Region& g, const access::Piece& p);
    ~HeldPiece();
    HeldPiece(const HeldPiece&) = delete;
    HeldPiece& operator=(const HeldPiece&) = delete;
    const char* const* runs() const { return at_.data(); }
    uint64_t rows() const { return at_.size(); }

private:
    std::vector<const char*> at_;
    char* buf_ = nullptr;
    size_t cap_ = 0;
};

// A tiled reader's held pieces of one storage on the explicit route, for one call: take(L, g, p)
// reads piece p's runs (a HeldPiece). A folded layout's (the symmetric family's) direct piece and
// the mirror piece over the same stored rows read the same bytes (the mirror's runs are the direct
// rows' values past the diagonal, the region's own rows): the first of the two to come holds the
// direct rows, the second takes them from it (in any order, from any thread), so each stored
// byte of a band is read once. Pieces of one region plan (access::plan) are aligned for it.
class HeldTiles {
public:
    explicit HeldTiles(const core::ReadRoute& route) : route_(route) {}
    struct Taken {
        std::shared_ptr<const HeldPiece> held;
        std::vector<const char*> mirror;  // (a pair's mirror runs, from the direct ones)
        const char* const* runs() const { return mirror.empty() ? held->runs() : mirror.data(); }
    };
    Taken take(const access::Layout& L, const access::Region& g, const access::Piece& p);

private:
    core::ReadRoute route_;
    std::mutex m_;
    std::map<std::array<uint64_t, 4>, std::shared_ptr<const HeldPiece>> waiting_;  // (g.i0, g.j0, g.j1, r0): the other one's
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
        if (!made_.make) {
            together(np, {this}, [&](size_t p, const std::vector<const char*>& at) {
                return go(RowPiece{p, pieces_.starts[p], pieces_.starts[p + 1], at[0]});
            });
            return;
        }
        const core::Plan held_buf = core::Plan::loop(0, 0, np ? widest() : 0);
        const core::PoolScratch<char> buf(np ? widest() : 0);
        std::vector<const StoredRows*> in;
        for (const StoredRows& s : inputs_) in.push_back(&s);
        std::vector<HeldBytes> held;
        together(np, in, [&](size_t p, const std::vector<const char*>& at) {
            const uint64_t r0 = pieces_.starts[p], r1 = pieces_.starts[p + 1];
            held.clear();
            for (size_t k = 0; k < in.size(); ++k) {
                const StoredRows& s = *in[k];
                const uint64_t q0 = s.pieces_.starts[p], q1 = s.pieces_.starts[p + 1];
                if (s.explicit_walk()) held.push_back({s.layout_.base, s.begin_of(q0), s.end_of(q0, q1), at[k]});
            }
            made_.make(made_.ctx, begin_of(r0), end_of(r0, r1), buf.get(), held);
            return go(RowPiece{p, r0, r1, buf.get()});
        });
    }

    // Walks of `np` pieces each walked together (an element-wise routine's operands, a made walk's
    // inputs), in the first walk's order: go(p, at) for every piece p, at[k] walk k's piece p (its
    // row r0's bytes), each walk on its own route: on the explicit one its piece read into a
    // cursor's buffer (the next one read while go runs), else asked for in the mapping and let go
    // past what stays resident. A false from go: an early stop (no later piece is read). Between pieces the
    // check for Ctrl-C (core/LongRun.hpp); the pull form's get has its own.
    template <class F>
    static void together(size_t np, const std::vector<const StoredRows*>& walks, F&& go) {
        if (np == 0) return;
        const size_t nw = walks.size();
        const bool back = nw && walks[0]->pieces_.backward;
        std::vector<uint64_t> keep(nw);
        std::vector<std::unique_ptr<Cursor>> read(nw);
        for (size_t k = 0; k < nw; ++k) {
            if (walks[k]->explicit_walk()) read[k] = std::make_unique<Cursor>(*walks[k], *walks[k]->route_);
            else keep[k] = walks[k]->keep_from();
        }
        std::vector<const char*> at(nw);
        for (size_t i = 0; i < np; ++i) {
            const size_t p = back ? np - 1 - i : i;
            if (i != 0) core::check_interrupt();  // (a small call's walk is one piece: no clock read for it)
            for (size_t k = 0; k < nw; ++k) {
                const StoredRows& w = *walks[k];
                if (read[k]) {
                    at[k] = read[k]->get(p).data;
                    if (i + 1 < np) read[k]->prefetch(back ? p - 1 : p + 1);
                } else {
                    w.reached(p);
                    const access::Layout& L = w.layout_;
                    at[k] = L.base ? L.base + (L.offset(w.pieces_.starts[p]) - L.origin) : nullptr;
                }
            }
            const bool more = go(p, at);
            for (size_t k = 0; k < nw; ++k)
                if (!read[k]) walks[k]->let_go(p, keep[k]);
            if (!more) return;
        }
    }

    // For a routine that owns its loop (the value reader: its rows come one call at a time, from
    // any thread): reached(p) as it starts on piece p, before reading it (for_each calls it for
    // every piece). The walk's first piece is asked for unless it is in memory already, and the
    // next piece in the walk's order is asked for. [b0, b1): the bytes of each stored row it reads
    // now, a part of them (rows a stride apart only): piece p's part is asked for, as the next
    // piece's part is not known yet (0, 0: whole pieces, or their run). A walk read once whose
    // rows do not stay in memory (keep_from: a storage the governing plan streams) lets go of the
    // piece two behind (its part, the same columns), so a routine owning its loop gives the pages
    // back as for_each does (MEMORY_PLAN.md §10, step 5). (Two behind: the tiles of a parallel loop
    // reach a piece while others still read the one before; a release is a hint, never a value.)
    void reached(size_t p, uint64_t b0 = 0, uint64_t b1 = 0) const;

    // Byte offsets of rows [r0, r1) (Layout::offset; with a run, their end is the last row's run,
    // not a stride past it: past the mapping's end for a negative step; no rows: begin = end).
    uint64_t begin_of(uint64_t r0) const { return layout_.offset(r0); }
    uint64_t end_of(uint64_t r0, uint64_t r1) const {
        return pieces_.run && r1 > r0 ? layout_.offset(r1 - 1) + pieces_.run : layout_.offset(r1);
    }

    size_t pieces() const { return pieces_.starts.size() - 1; }

    // The storage bytes piece p uses: [begin_of(r0), end_of(r0, r1)), or with a window from its
    // first run's start to its last run's end (none: begin = end).
    std::array<uint64_t, 2> span_of(size_t p) const;
    // f(r, offset, bytes) for each run of piece p's window (its stored rows' columns, rising).
    template <class F>
    void window_runs(size_t p, F&& f) const {
        const uint64_t r0 = pieces_.starts[p], r1 = pieces_.starts[p + 1], j0 = pieces_.cols[p][0], j1 = pieces_.cols[p][1];
        for (uint64_t r = r0; r < r1; ++r) {
            const uint64_t lo = std::max(j0, layout_.first(r));
            if (lo < j1) f(r, layout_.offset(r) + (lo - layout_.first(r)) * layout_.elem, (j1 - lo) * layout_.elem);
        }
    }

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
        // A windowed piece p (Pieces::cols): its runs read into b, laid out as the storage from
        // row r0's start (rule 5), on a job of its own for a prefetch.
        void start_window(Buffer& b, size_t p, bool ahead);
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
        // Ctrl-C is asked for once per this many bytes handed out: a short call's pieces are a few hundred
        // bytes each, and a clock read at every one was a quarter of the sum of 1,024 x 1,024 bits.
        static constexpr uint64_t kCheckBytes = uint64_t{4} << 20;
        uint64_t unchecked_ = 0;
    };

private:
    bool explicit_walk() const { return route_ && route_->explicit_route(); }  // for_each reads on it
    uint64_t widest() const;       // the widest piece's bytes
    uint64_t keep_from() const;    // the kept bytes' edge: they end there (forward) or begin there (backward)
    void ask_first(size_t p) const;
    void ask(size_t p, uint64_t b0, uint64_t b1) const;  // piece p's bytes asked for (a file only)
    void let_go(size_t p, uint64_t keep) const;
    void let_go_part(size_t p, uint64_t b0, uint64_t b1) const;  // each row's part [b0, b1) of piece p
    access::Layout layout_;
    Pieces pieces_;
    Passes passes_;
    MadeRows made_;
    std::vector<StoredRows> inputs_;  // (made rows: the storages they are read from)
    std::optional<core::ReadRoute> route_;
    std::shared_ptr<core::budget::Claim> claim_;  // (the explicit route's two buffers, from the plan)
    std::shared_ptr<void> drawn_;                 // (or drawn from the governing plan's work: Plan::draw_work)
    uint64_t done_from_ = UINT64_MAX;             // (a walk read once in the mapping: reached() lets go from here)
};

// f(r0, r1, rows) over all of m once, in order, on the calling thread: m plain dense (as stored, no
// view or window), stored rows [r0, r1) at `rows`, each cols() values of T (a bool matrix's: T =
// uint64_t, a stride of words). For a routine that copies an operand whole into memory of its own.
// In RAM, or a file that stays in memory, one piece, in place (walk_of); else pieces of 16 MB.
template <typename T, class F>
void dense_rows(const MatrixBase& m, F&& f) {
    const MemoryMapper& mp = *m.require_mapper();
    if (m.rows() == 0 || m.cols() == 0) return;
    const void* data = mp.get_data(PYCAUSET_READ);
    const access::Layout L = pitched_rows(data, m.rows(), mp.get_data_size() / m.rows(), &m);
    if (!L.file) return f(uint64_t{0}, m.rows(), static_cast<const T*>(data));  // (nothing to read ahead of)
    const std::optional<Walk> walk = walk_of(m, L);
    StoredRows(L, walk ? pieces_by_bytes(L, 0, m.rows(), 1, uint64_t{16} << 20) : Pieces{{0, m.rows()}}, Passes::once, {},
               walk ? walk->explicit_route() : nullptr)
        .for_each([&](const RowPiece& q) { f(q.r0, q.r1, reinterpret_cast<const T*>(q.data)); });
}

}  // namespace pycauset::io
