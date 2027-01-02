#pragma once

#include "pycauset/core/Doors.hpp"
#include "pycauset/core/Keys.hpp"
#include "pycauset/core/BitWords.hpp"
// The access planner (documentation/dev/design/ACCESS_PLANNER.md §3): the one place that knows where
// a matrix's stored values lie and in which order a region of them is read.
//
//     const access::Layout L = access::layout_of(m);         // dense rows or packed upper rows
//     const access::Region g{i0, i1, j0, j1};                 // logical rows x columns
//     for (const access::Piece& p : access::plan(L, g))       // stored order; any order is correct
//         access::read<In>(L, g, p, scratch, f);              // f(i, j0, j1, run, mirrored)
//
// A logical element (i, j) is stored either at stored (i, j) (a dense row, or a packed row's upper
// part: a *direct* run, handed over in place) or at stored (j, i) (a transposed dense storage, or
// the part below the diagonal of the symmetric family: a *mirror* piece, gathered from a run of
// each of its stored rows). A region is read in pieces of whole stored rows' runs, so a band of
// logical rows reads each stored page about once: a mirror piece's runs are bands() values long
// (at least kRunBytes: 1-8 KB runs shared their first and last pages with the next band's, which
// read them again: a dense result of an antisymmetric float16 operand read its storage 8.7 times
// through the read gate's window, 4.1 times float64; ReadGate.hpp).
//
// The planner moves bytes only: the view rule (factor, conjugation, the mirror's sign or
// conjugate, a structural diagonal) is the caller's (values::Reader, ViewValue.hpp).

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "pycauset/core/IOAccelerator.hpp"  // read_soon_runs
#include "pycauset/core/DebugTrace.hpp"  // log_only: a file's bands
#include "pycauset/core/MemoryPlan.hpp"  // Plan::step: a file's bands
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"

namespace pycauset::access {

// The side of a routine's square tiles where two operands are read by the same tiles (the zip
// family's square route, the symmetry check): 512 values of each stored row (4 KB of float64).
inline constexpr uint64_t kTile = 512;
// A mirror piece's run of each stored row: 8 pages, so a band's first and last pages are a small
// part of what it reads.
inline constexpr uint64_t kRunBytes = uint64_t{32} << 10;
// Stored rows a piece holds: a mirror piece gathers that many side by side, so each logical row of it
// is a piece of the result that many values wide (the write sink takes it in one call).
inline constexpr uint64_t kStrip = 32;
inline constexpr uint64_t kWide = 128;

struct Layout {
    PYCAUSET_DOOR(layout) const char* base = nullptr;
    uint64_t elem = 0;                  // bytes per stored value (0: bits, `bits` per value)
    uint64_t rows = 0, cols = 0;        // logical
    uint64_t stride = 0;                // dense: bytes from one stored row to the next
    const uint64_t* offsets = nullptr;  // packed: stored row r's byte offset; it holds columns [first(r), cols)
    uint64_t skip = 0;                  // packed: row r's first stored column is r + skip (1: a strict triangle)
    uint64_t bytes = 0;                 // the storage's bytes from base: offset(stored rows)
    uint64_t origin = 0;                // the byte offset at `base` (rows made into scratch: rebased())
    bool transposed = false;            // (i, j) is stored (j, i) (a dense or triangle's view; the
                                        // symmetric family keeps it in the view's factor)
    bool zeros = false;                 // packed: a triangle (no mirror: what is not stored is a
                                        // structural zero, handed over as a null run by read())
    bool file = false;

    bool packed() const { return offsets != nullptr; }
    // The symmetric family's packed rows: (i, j) below the diagonal is stored at (j, i).
    bool folded() const { return packed() && !zeros; }
    // Stored rows: a packed storage's rows are its logical rows' (a triangle's transposition is a
    // reading of the same rows); a transposed dense storage has cols of them.
    uint64_t stored_rows() const { return packed() || !transposed ? rows : cols; }
    // Stored values (packed: square, row r holds [first(r), cols)).
    uint64_t stored() const {
        if (!packed()) return rows * cols;
        const uint64_t w = cols > skip ? cols - skip : 0;  // (row 0's)
        return w * (w + 1) / 2;
    }
    // The first stored column of stored row r.
    uint64_t first(uint64_t r) const { return packed() ? r + skip : 0; }
    // Stored row r's byte offset from the storage's start, offset(stored_rows()) its size: the
    // panels' boundaries (ooc/Panels.hpp) and file read-ahead.
    uint64_t offset(uint64_t r) const {
        if (r >= stored_rows()) return bytes;
        return packed() ? offsets[r] : r * stride;
    }
    // Stored element (r, c) (c >= first(r) when packed): the only stored-offset arithmetic of the
    // planner (byte elements; bits: stored_row()).
    PYCAUSET_DOOR(layout) const char* at(uint64_t r, uint64_t c) const {
        return packed() ? base + (offsets[r] - origin) + (c - first(r)) * elem : base + (r * stride - origin) + c * elem;
    }
    // Stored row r: where its stored columns [first, last) begin.
    struct Row {
        const char* ptr;
        uint64_t first, last;
    };
    PYCAUSET_DOOR(layout) Row stored_row(uint64_t r) const {
        return {base + (offset(r) - origin), first(r), packed() || !transposed ? cols : rows};
    }
    // Stored row r of a storage the caller writes (a result it made, a scratch copy).
    PYCAUSET_DOOR(raw_write) char* writable_row(uint64_t r, key::Raw) const { return const_cast<char*>(base) + (offset(r) - origin); }
    // Whether logical (i, j) is stored at (j, i).
    bool mirrored(uint64_t i, uint64_t j) const { return folded() ? (transposed || j < i) : transposed; }
    // This layout with its stored rows from stored row r0 on at p (a panel of them made into
    // scratch: a pending element-wise result's rows, elementwise_rows).
    Layout rebased(const char* p, uint64_t r0) const {
        Layout out = *this;
        out.base = p, out.origin = offset(r0);
        return out;
    }
};

// A packed triangle's layout (TriangularMatrix.hpp: row r stores columns [r + skip, n)), of the
// triangle or the symmetric family (its view's transposition in its factor: `transposed`
// false), over `base` of `bytes` (its mapper's data; null for rows made into scratch: rebased()).
inline Layout packed_layout(const TriangularMatrixBase& m, uint64_t elem, const void* base, uint64_t bytes, bool transposed) {
    Layout L;
    L.elem = elem, L.rows = m.rows(), L.cols = m.cols();
    L.base = static_cast<const char*>(base), L.bytes = bytes;
    L.offsets = m.row_offsets_data(), L.skip = m.has_diagonal() ? 0 : 1;
    L.transposed = transposed, L.file = base && m.is_file_backed();  // (never asked of a pending result: it would compute it)
    L.zeros = m.get_structure() == Structure::TRIANGULAR;  // (a triangle, bits too: not the symmetric family)
    return L;
}

// Stored rows a fixed `stride` apart from `base`, `cols` columns of `elem` bytes each (a dense
// storage or window, a dense bit storage, a diagonal as n rows of one value); the view's
// transposition in `transposed` (logical (i, j) at stored (j, i)).
inline Layout strided_layout(const MatrixBase& m, uint64_t elem, uint64_t cols, uint64_t stride, const void* base,
                             bool transposed) {
    Layout L;
    L.elem = elem, L.rows = m.rows(), L.cols = cols, L.stride = stride;
    L.base = static_cast<const char*>(base);
    L.transposed = transposed, L.file = m.is_file_backed();
    L.bytes = (transposed ? cols : L.rows) * stride;
    return L;
}

namespace {  // (compiled into units with different settings: CLAUDE.md)

// A bit triangle (a causal matrix's storage): rows of 64-bit words from column first(r), its
// view's transposition in `transposed`.
PYCAUSET_DOOR(layout) inline Layout layout_of(const TriangularMatrix<bool>& m) {
    const MemoryMapper* mp = m.require_mapper();
    return packed_layout(m, 0, mp->get_data(PYCAUSET_READ), mp->get_data_size(), m.is_transposed());
}

// A dense storage (a window too: its rows and columns are the window's).
template <typename T>
PYCAUSET_DOOR(layout) Layout layout_of(const DenseMatrix<T>& m) {
    return strided_layout(m, sizeof(T), m.cols(), m.base_cols() * sizeof(T),
                          m.data(PYCAUSET_READ) + m.row_offset() * m.base_cols() + m.col_offset(), m.is_transposed());
}

// The symmetric family's packed upper rows (the view's transposition is in its factor and
// conjugation: ViewValue.hpp).
template <typename T>
PYCAUSET_DOOR(layout) Layout layout_of(const SymmetricMatrix<T>& m) {
    const MemoryMapper* mp = m.require_mapper();
    return packed_layout(m, sizeof(T), mp->get_data(PYCAUSET_READ), mp->get_data_size(), false);
}

// A packed triangle of byte elements, its view's transposition in `transposed` (logical (i, j)
// of the transpose at stored (j, i)).
template <typename T>
PYCAUSET_DOOR(layout) Layout layout_of(const TriangularMatrix<T>& m) {
    static_assert(!std::is_same_v<T, bool>, "a bit triangle's rows are words: packed_layout with elem 0");
    const MemoryMapper* mp = m.require_mapper();
    return packed_layout(m, sizeof(T), mp->get_data(PYCAUSET_READ), mp->get_data_size(), m.is_transposed());
}

// A dense bit storage: rows of 64-bit words, stride_bytes() apart (no window: a result's storage).
PYCAUSET_DOOR(layout) inline Layout layout_of(const DenseMatrix<bool>& m) {
    if (m.is_subview()) throw std::logic_error("access::layout_of: a window of a dense bit matrix");
    return strided_layout(m, 0, m.cols(), m.stride_bytes(), m.require_mapper()->get_data(PYCAUSET_READ), m.is_transposed());
}

// A diagonal's n values as n stored rows of one value each (column 0 of stored row i is (i, i)).
template <typename T>
PYCAUSET_DOOR(layout) Layout layout_of(const DiagonalMatrix<T>& m) {
    return strided_layout(m, sizeof(T), 1, sizeof(T), m.data(PYCAUSET_READ), false);
}

}  // namespace

struct Region {
    uint64_t i0, i1, j0, j1;  // logical rows [i0, i1) x columns [j0, j1)
};

// Stored rows [r0, r1): direct (logical rows r0 .. r1, their stored part of the region's columns)
// or mirror (logical columns r0 .. r1 of the region's rows).
struct Piece {
    uint64_t r0, r1;
    bool mirror;
};

// A band's rows, and the claim on the memory of a file's taller bands (held while they are read:
// the caller keeps the Bands for its band loop).
struct Bands {
    uint64_t rows;
    core::Plan claim;  // the band memory's (claimed() 0: a band of at most 64 MB of the result)
};

namespace {  // (compiled into units with different settings: CLAUDE.md)

// The bands of rows whose mirror runs are kRunBytes long, at least kTile, such that a band of a
// result `cols` wide of `out_bytes` values stays under what a band may hold (the write sink holds
// a band's rows until they are complete; a reduction or a bit result copies them into scratch).
//
// A band's run of each stored row is its rows' values: under a page, every band reads every page
// of the storage. In RAM a band holds at most 64 MB: a larger one is slower (A.T.astype(float64) of
// int8 at n = 8192: benchmarks/packed_lines.py I8Tf64; the read gate's 2-3 reads there are its
// budget, tests/atlas/reads.py). A file can page, so its bands are as tall as the runs ask, with
// the memory past 64 MB claimed through the call's plan (core::Plan::step "access.bands", at
// most half the room: the write-behind, the derived cache, the result's placement and the plan's
// Resident records see it) and the band's
// height from what was granted: an int8 operand read into a float64 result held 64 MB / (8 n)
// rows, a run of 2029 bytes at n = 4133 (3 reads of each page); at n = 100 000 a floor of kTile
// rows (about 9 reads).
//
// One rule (catalogs 487 and 712): a band is as tall as the memory it holds, 64 MB or what its
// claim was granted, never taller (an unclaimed floor of 512 rows of 400 KB went past the memory
// limit: A.T.copy() of a 100,000 x 1,000 float32 file +265 MB under set_memory_limit(300 MB), of
// a 60,000 x 1,000 one in RAM +231 MB). Its floor is two pages of each stored row (8192 / elem
// rows, at least kTile, at most what it wants): a run straddles a page more often than not (no row
// is a whole number of pages), so at one page each was read twice. A file's claim takes the floor
// as its min, granted past the room (Plan::step: an overdraft the plan counts, within half of what
// giving back PyCauset's own file pages leaves, under the memory limit): past the memory the room
// is near zero (those pages are all the cache there is) and a 6.4 GB int8 file's transposed copy
// read a 512-byte run of each stored row per band, 59 GB in 84 s; with the floor 32 GB, 54 s. RAM
// asks its floor and gets what fits. The floor is memory a band holds (the write sink's rows, a
// reduction's scratch): Floor::none for a reader that writes straight into its result (the
// selections' pieces, Gather.cpp), where taller bands only crowd the cache (S[::3] / S[:, ::3] of a
// 4.2 GB packed int8 file at --balloon 11.5: 6.5 -> 7.4 GB read with them).
// kHeld: the bytes a band may hold whatever was granted.
inline constexpr uint64_t kHeld = uint64_t{64} << 20;
enum class Floor { pages, none };
inline Bands bands(const Layout& L, uint64_t out_bytes, Floor with = Floor::pages) {
    const uint64_t elem = std::max<uint64_t>(L.elem, 1);
    const uint64_t run = std::max(kTile, kRunBytes / elem);
    const uint64_t row = std::max<uint64_t>(L.cols * out_bytes, 1);
    const uint64_t want = std::min({run, L.rows, L.file ? run : std::max(kTile, kHeld / row)});  // (rows)
    const uint64_t floor = std::min(want, std::max<uint64_t>(kTile, 8192 / elem));             // (rows)
    Bands out{0, core::Plan()};
    uint64_t held = kHeld;
    if (want * row > kHeld) {
        const bool overdraft = L.file && with == Floor::pages;
        out.claim = core::Plan::step("access.bands", overdraft ? floor * row : 0, kHeld, want * row);
        if (out.claim.claimed()) {
            held = out.claim.claimed();
            if (L.file && debug_trace::logging())
                debug_trace::log_only(("access.bands: a file's, floor " + std::to_string(out.claim.floor())).c_str());
        }
    }
    out.rows = std::max<uint64_t>(1, std::min(want, held / row));
    if (out.rows < floor && with == Floor::pages) debug_trace::log_only("access.bands: below the floor");
    return out;
}

// (plan() and read() take dense layouts and the symmetric family's; a triangle's rows are read by
// stored_row(), its structural zeros the caller's.)
// The pieces of region g in stored order (stored rows ascending; a row's direct run before the
// mirror piece over it). Each logical element of g is in exactly one piece. A triangle (`zeros`) is
// planned as a dense storage of its transposition: direct rows, or mirror pieces of a transpose
// (its structural zeros handed over by read()).
inline std::vector<Piece> plan(const Layout& L, const Region& g, uint64_t rows_per_piece = kStrip) {
    std::vector<Piece> out;
    if (g.i0 >= g.i1 || g.j0 >= g.j1) return out;
    uint64_t d0 = g.i0, d1 = g.i1, m0 = 0, m1 = 0;  // direct stored rows, mirror stored rows
    if (L.folded()) {
        d1 = std::min(g.i1, g.j1);                   // row i stores columns [i, cols)
        m0 = g.j0, m1 = std::min(g.j1, g.i1 - 1);    // (i, j) for j < i at stored (j, i)
    } else if (L.transposed) {
        d0 = d1 = 0, m0 = g.j0, m1 = g.j1;
    }
    for (uint64_t r = d0; r < d1; r += rows_per_piece) out.push_back({r, std::min(d1, r + rows_per_piece), false});
    // (Mirror pieces of stored rows outside the region's own rows are kWide wide: each logical row of
    // one is a longer piece of the result. Over its own rows a mirror piece follows the direct
    // piece of the same rows, both in the cache.)
    const uint64_t outside = d0 < d1 ? std::min(m1, d0) : m1;
    // (Those outside end at the region's own rows, so a mirror piece over them starts where a direct
    // piece does: a held read's pair, io::HeldPiece.)
    // Stored rows of a few values (a transposed n x 1, n x 4): a piece holds kRunBytes of them, or its own cost is
    // more than its values' (64 to 128 rows of one value a piece: the copy took 16 times the storage's own order's time).
    const bool short_rows = L.transposed && !L.packed() && L.stride && L.stride * kWide < kRunBytes;
    for (uint64_t r = m0; r < m1;) {
        uint64_t step = std::max(rows_per_piece, r + kWide <= outside ? kWide : 0);
        if (short_rows) step = std::max(step, kRunBytes / L.stride);
        if (r < outside) step = std::min(step, outside - r);
        out.push_back({r, std::min(m1, r + step), true});
        r += step;
    }
    if (out.size() > 1) std::stable_sort(out.begin(), out.end(), [](const Piece& a, const Piece& b) { return a.r0 < b.r0; });
    return out;
}

// The rows of a mirror piece of g `w` stored rows wide gathered at a time: about 256 KB of
// scratch where the piece is at most kWide wide (its stored rows' pages stay in memory from one
// sub-band to the next), all of them otherwise (a square tile: every sub-band would read each of
// its 512 stored rows' pages again).
inline uint64_t sub_rows(const Layout& L, const Region& g, uint64_t w) {
    if (w > kWide) return g.i1 - g.i0;
    return std::min(g.i1 - g.i0, std::max<uint64_t>(64, (uint64_t{256} << 10) / std::max<uint64_t>(w * L.elem, 1)));
}
// Mirror piece p's scratch: values (rows gathered at a time) x (its stored rows).
inline uint64_t scratch_values(const Layout& L, const Region& g, const Piece& p) {
    return p.mirror ? sub_rows(L, g, p.r1 - p.r0) * (p.r1 - p.r0) : 0;
}

// The most of it over the pieces plan() cuts of any region of h rows and w columns (the same rows a piece).
inline uint64_t most_scratch_values(const Layout& L, uint64_t h, uint64_t w, uint64_t rows_per_piece = kStrip) {
    if (!L.folded() && !L.transposed) return 0;  // (every row direct)
    uint64_t piece = std::max(rows_per_piece, kWide);
    if (!L.packed() && L.stride && L.stride * kWide < kRunBytes) piece = std::max(piece, kRunBytes / L.stride);  // (short rows)
    piece = std::min(piece, w);
    return sub_rows(L, {0, h, 0, w}, piece) * piece;
}

// A mirror piece's stored row r holds (i, r) for the region's rows i from mirror_first(r).
inline uint64_t mirror_first(const Layout& L, const Region& g, uint64_t r) {
    return L.packed() ? std::max(g.i0, r + (L.zeros ? L.skip : 1)) : g.i0;
}

// The stored bytes piece p of g reads: f(r, start, bytes) for each of its stored rows r in order
// that has a run in it, start its first byte. A direct piece's run of row r is its columns
// [max(g.j0, first(r)), g.j1); a mirror piece's the region's rows [mirror_first(r), g.i1) (a dense
// bit storage, elem 0: the words holding them, from word mirror_first(r) / 64). read() takes a run
// from `start` (a caller may hand it over read: held runs).
template <typename F>
void piece_runs(const Layout& L, const Region& g, const Piece& p, F&& f) {
    for (uint64_t r = p.r0; r < p.r1; ++r) {
        if (!p.mirror) {
            const uint64_t lo = L.packed() ? std::max(g.j0, L.first(r)) : g.j0;
            if (lo < g.j1) f(r, L.at(r, lo), (g.j1 - lo) * L.elem);
            continue;
        }
        const uint64_t a = mirror_first(L, g, r);
        if (a >= g.i1) continue;
        if (L.elem) f(r, L.at(r, a), (g.i1 - a) * L.elem);
        else f(r, L.stored_row(r).ptr + a / 64 * 8, (words_of(g.i1) - a / 64) * 8);
    }
}

// A file's runs of piece p of g asked for at once (piece_runs).
inline void ask_piece(const Layout& L, const Region& g, const Piece& p) {
    // (Dense rows less than a page apart: every page from the first run to the last holds one, so one range. Asked run
    // by run, a file of 65,536 x 4 bytes took 4 times as long to ask for as to copy.)
    if (!L.packed() && L.stride && L.stride <= 4096 && p.r0 < p.r1) {
        const char *from = nullptr, *to = nullptr;
        piece_runs(L, g, {p.r0, p.r0 + 1, p.mirror}, [&](uint64_t, const char* at, uint64_t) { from = at; });
        piece_runs(L, g, {p.r1 - 1, p.r1, p.mirror}, [&](uint64_t, const char* at, uint64_t bytes) { to = at + bytes; });
        if (from && to) core::read_soon(from, static_cast<size_t>(to - from));
        return;
    }
    const char* starts[kWide];
    size_t sizes[kWide], count = 0;
    piece_runs(L, g, p, [&](uint64_t, const char* at, uint64_t bytes) {
        starts[count] = at, sizes[count++] = bytes;
        if (count == kWide) core::read_soon_runs(starts, sizes, count), count = 0;
    });
    core::read_soon_runs(starts, sizes, count);
}

// Several callables as one, by their arguments (a row, or rows side by side).
template <typename... F>
struct Overloaded : F... {
    using F::operator()...;
};
template <typename... F>
Overloaded(F...) -> Overloaded<F...>;

// Piece p of g: f(i, j0, j1, run, mirrored) for each logical row i with values in it, run[j - j0]
// the stored value of (i, j) (mirrored: of (j, i)); a triangle's structural zeros as null runs
// (direct) or In{} in the scratch (mirror: its rows over the piece's stored rows whole). A direct run is the storage itself; a mirror
// piece is gathered into scratch (scratch_values() of them; `whole`: every row of g, as the region is laid out). A file's runs are asked for first,
// unless `ask` is false: g is one tile of a region read in parallel tiles (raw_rows), whose every tile
// would ask for the same stored rows' pages again (a mirror piece: one madvise per stored row per
// tile, 1.2 million in a Cholesky at n = 6000 under a 600 MB limit, twice its time).
// `held`: the piece's runs read already (piece_runs' runs, held[r - p.r0] stored row r's start; a
// file on the explicit read route, io::HeldPiece): taken from there, nothing asked for.
// An f that also takes (i0, i1, j0, j1, run) has a mirror piece's gathered rows in one call, side by side (j1 - j0 apart);
// a folded layout's are of several lengths, each a call.
template <typename In, typename F>
void read(const Layout& L, const Region& g, const Piece& p, In* scratch, F&& f, bool whole = false, bool ask = true,
          const char* const* held = nullptr) {
    if (held) ask = false;
    if (!p.mirror) {
        if (ask && L.file && L.packed() && std::max(g.j0, L.first(p.r1 - 1)) < g.j1) {  // (packed rows: one range)
            const char* a = L.at(p.r0, std::max(g.j0, L.first(p.r0)));
            core::read_soon(a, static_cast<size_t>(L.at(p.r1 - 1, g.j1 - 1) - a) + L.elem);
        } else if (ask && L.file && !L.packed()) {  // (a window's runs only: catalog 551)
            core::read_soon_runs(L.at(p.r0, g.j0), static_cast<int64_t>(L.stride), (g.j1 - g.j0) * L.elem, p.r1 - p.r0);
        }
        for (uint64_t r = p.r0; r < p.r1; ++r) {
            const uint64_t lo = L.packed() ? std::max(g.j0, L.first(r)) : g.j0;
            if (L.zeros && g.j0 < lo) f(r, g.j0, std::min(lo, g.j1), static_cast<const In*>(nullptr), false);
            if (lo < g.j1) f(r, lo, g.j1, reinterpret_cast<const In*>(held ? held[r - p.r0] : L.at(r, lo)), false);
        }
        return;
    }
    // Stored row r holds (i, r) for i in [first(r), g.i1): a run at at(r, first(r)).
    const auto first = [&](uint64_t r) { return mirror_first(L, g, r); };
    const uint64_t w = p.r1 - p.r0;
    if (L.file && ask) ask_piece(L, g, p);
    // The runs a sub-band of rows at a time (the scratch stays in the cache; the next sub-band's
    // part of each run is the next bytes of the same pages), 8 stored rows side by side so each
    // scratch row is written in runs (a column at a time down the rows ran at memory latency).
    // `whole`: scratch holds every row of g (block()).
    constexpr uint64_t B = 8;
    const uint64_t sub = whole ? g.i1 - g.i0 : sub_rows(L, g, w);
    for (uint64_t a0 = g.i0; a0 < g.i1; a0 += sub) {
        const uint64_t a1 = std::min(g.i1, a0 + sub);
        In* const t = whole ? scratch + (a0 - g.i0) * w : scratch;
        for (uint64_t q0 = 0; q0 < w; q0 += B) {
            const uint64_t qn = std::min(B, w - q0);
            const In* src[B];
            uint64_t from[B], lo = a1;
            for (uint64_t q = 0; q < qn; ++q) {
                from[q] = std::max(a0, first(p.r0 + q0 + q));
                const uint64_t r = p.r0 + q0 + q;
                src[q] = from[q] >= a1 ? nullptr
                         : held        ? reinterpret_cast<const In*>(held[r - p.r0]) + (from[q] - first(r))
                                       : reinterpret_cast<const In*>(L.at(r, from[q]));
                lo = std::min(lo, from[q]);
            }
            if (L.zeros)  // (a triangle's rows above its stored ones: structural zeros)
                for (uint64_t i = a0; i < lo; ++i) std::fill(t + (i - a0) * w + q0, t + (i - a0) * w + q0 + qn, In{});
            if (qn == B && from[B - 1] == lo) {  // (every run from the same row: a branch-free transpose)
                for (uint64_t i = lo; i < a1; ++i) {
                    In* __restrict o = t + (i - a0) * w + q0;
                    for (uint64_t q = 0; q < B; ++q) o[q] = src[q][i - lo];
                }
                continue;
            }
            for (uint64_t i = lo; i < a1; ++i) {
                In* __restrict o = t + (i - a0) * w + q0;
                for (uint64_t q = 0; q < qn; ++q)
                    if (i >= from[q]) o[q] = src[q][i - from[q]];
                    else if (L.zeros) o[q] = In{};
            }
        }
        if constexpr (std::is_invocable_v<F&, uint64_t, uint64_t, uint64_t, uint64_t, const In*>)  // (its rows in one call)
            if (!L.folded()) {
                f(a0, a1, p.r0, p.r1, t);
                continue;
            }
        for (uint64_t i = a0; i < a1; ++i) {
            const uint64_t e = L.folded() ? std::min(p.r1, i) : p.r1;
            if (p.r0 < e) f(i, p.r0, e, t + (i - a0) * w, true);
        }
    }
}

}  // namespace

}  // namespace pycauset::access

// The stored-rows source's band ask (defined in core/StoredRows.cpp, the one source of read hints).
namespace pycauset::io {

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
PYCAUSET_DOOR(hint) BandAsk ask_band(const access::Layout& L, const access::Region& g, bool ask);

}  // namespace pycauset::io

namespace pycauset::access {

// The square route's pieces (an operand read by mirror tiles: a transposed dense one, the symmetric
// family under a dense result): bands of rows whose stored pages are read about
// once a band (h rows: bands, whose claim the caller holds while they are read), each band's region (its rows
// x the result's stored columns from its first row's) in the planner's pieces of the first such
// operand's layout L, every band's pieces in one list in stored order. 512-square tiles read runs
// of 512 values of each stored row: the next band's tiles read their pages again (eq(K, K) of an
// antisymmetric int8 operand 8 reads through the read gate, flip(S) float32 5.6).
struct Columns {
    uint64_t j0, j1;
};
struct PieceTask {
    Region g;  // the piece's band
    Piece p;
    size_t band;       // the band's index
};
template <typename Cols>
std::vector<PieceTask> piece_tasks(const Layout& L, uint64_t rows, uint64_t n, uint64_t h, const Cols& row_cols,
                                   uint64_t rows_per_piece = kStrip) {
    std::vector<PieceTask> out;
    for (uint64_t i0 = 0, b = 0; i0 < rows; i0 += h, ++b) {
        const Region g{i0, std::min(rows, i0 + h), row_cols(i0).j0, n};
        for (const Piece& p : plan(L, g, rows_per_piece)) out.push_back({g, p, b});
    }
    return out;
}
// The box of logical rows x columns piece k's values lie in (a mirror piece: its band's rows x its
// stored rows, from the first of them where folded; a direct one: its rows x the band's columns
// from its first row's stored ones), and its columns of row i in it (each element of the band in
// one piece).
inline Region piece_box(const Layout& L, const PieceTask& k) {
    // (A packed mirror piece holds rows below its stored rows' first: the rows above are other
    // pieces' direct runs, read again a run of each stored row a piece.)
    if (k.p.mirror) return {L.folded() ? std::max(k.g.i0, k.p.r0) : k.g.i0, k.g.i1, k.p.r0, k.p.r1};
    return {k.p.r0, k.p.r1, L.folded() ? std::max(k.g.j0, k.p.r0) : k.g.j0, k.g.j1};
}
inline Columns piece_cols(const Layout& L, const PieceTask& k, uint64_t i) {
    if (k.p.mirror) return {k.p.r0, L.folded() ? std::min(k.p.r1, i) : k.p.r1};
    return {L.folded() ? std::max(k.g.j0, i) : k.g.j0, k.g.j1};
}
// Task t's own ask of an operand with layout L that is read by the same pieces (a file: a piece's columns of each band
// row): the band's stored rows asked for by its first task, every task's asks inside them left out.
inline io::BandAsk ask_task(const Layout& L, const std::vector<PieceTask>& tasks, size_t t) {
    return io::ask_band(L, tasks[t].g, t == 0 || tasks[t - 1].band != tasks[t].band);
}

}  // namespace pycauset::access
