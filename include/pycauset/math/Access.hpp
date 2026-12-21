#pragma once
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
// logical rows reads each stored page about once: a mirror piece's runs are band_rows() values long
// (at least kRunBytes: 1-8 KB runs shared their first and last pages with the next band's, which
// read them again: a dense result of an antisymmetric float16 operand read its storage 8.7 times
// through the read gate's window, 4.1 times float64; ReadGate.hpp).
//
// The planner moves bytes only: the view rule (factor, conjugation, the mirror's sign or
// conjugate, a structural diagonal) is the caller's (values::Reader, ViewValue.hpp).

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "pycauset/core/IOAccelerator.hpp"  // read_soon_runs
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"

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
    const char* base = nullptr;
    uint64_t elem = 0;                  // bytes per stored value
    uint64_t rows = 0, cols = 0;        // logical
    uint64_t stride = 0;                // dense: bytes from one stored row to the next
    const uint64_t* offsets = nullptr;  // packed: stored row r's byte offset; it holds columns [r, cols)
    bool transposed = false;            // dense: (i, j) is stored (j, i)
    bool file = false;

    bool packed() const { return offsets != nullptr; }
    // Stored element (r, c) (c >= r when packed): the only stored-offset arithmetic of the planner.
    const char* at(uint64_t r, uint64_t c) const {
        return packed() ? base + offsets[r] + (c - r) * elem : base + r * stride + c * elem;
    }
    // Whether logical (i, j) is stored at (j, i).
    bool mirrored(uint64_t i, uint64_t j) const { return packed() ? j < i : transposed; }
};

namespace {  // (compiled into units with different settings: CLAUDE.md)

// A dense storage (a window too: its rows and columns are the window's).
template <typename T>
Layout layout_of(const DenseMatrix<T>& m) {
    Layout L;
    L.elem = sizeof(T), L.rows = m.rows(), L.cols = m.cols(), L.stride = m.base_cols() * sizeof(T);
    L.base = reinterpret_cast<const char*>(m.data() + m.row_offset() * m.base_cols() + m.col_offset());
    L.transposed = m.is_transposed(), L.file = m.is_file_backed();
    return L;
}

// The symmetric family's packed upper rows (the view's transposition is in its factor and
// conjugation: ViewValue.hpp).
template <typename T>
Layout layout_of(const SymmetricMatrix<T>& m) {
    Layout L;
    L.elem = sizeof(T), L.rows = m.rows(), L.cols = m.cols();
    L.base = static_cast<const char*>(m.require_mapper()->get_data());
    L.offsets = m.row_offsets_data();
    L.file = m.is_file_backed();
    return L;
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

namespace {  // (compiled into units with different settings: CLAUDE.md)

// The rows of a band whose mirror runs are kRunBytes long, at least kTile, such that a band of a
// result `cols` wide of `out_bytes` values stays under 64 MB (the write sink holds a band's rows
// until they are complete).
inline uint64_t band_rows(const Layout& L, uint64_t out_bytes) {
    const uint64_t run = std::max(kTile, kRunBytes / std::max<uint64_t>(L.elem, 1));
    const uint64_t held = (uint64_t{64} << 20) / std::max<uint64_t>(L.cols * out_bytes, 1);
    return std::max<uint64_t>(1, std::min({run, std::max(kTile, held), L.rows}));
}

// The pieces of region g in stored order (stored rows ascending; a row's direct run before the
// mirror piece over it). Each logical element of g is in exactly one piece.
inline std::vector<Piece> plan(const Layout& L, const Region& g, uint64_t rows_per_piece = kStrip) {
    std::vector<Piece> out;
    if (g.i0 >= g.i1 || g.j0 >= g.j1) return out;
    uint64_t d0 = g.i0, d1 = g.i1, m0 = 0, m1 = 0;  // direct stored rows, mirror stored rows
    if (L.packed()) {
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
    for (uint64_t r = m0; r < m1;) {
        const uint64_t step = std::max(rows_per_piece, r + kWide <= outside ? kWide : 0);
        out.push_back({r, std::min(m1, r + step), true});
        r += step;
    }
    std::stable_sort(out.begin(), out.end(), [](const Piece& a, const Piece& b) { return a.r0 < b.r0; });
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

// Piece p of g: f(i, j0, j1, run, mirrored) for each logical row i with values in it, run[j - j0]
// the stored value of (i, j) (mirrored: of (j, i)). A direct run is the storage itself; a mirror
// piece is gathered into scratch (scratch_values() of them; `whole`: every row of g, as the region is laid out). A file's runs are asked for first.
template <typename In, typename F>
void read(const Layout& L, const Region& g, const Piece& p, In* scratch, F&& f, bool whole = false) {
    if (!p.mirror) {
        if (L.file && L.packed() && std::max(g.j0, p.r1 - 1) < g.j1) {  // (packed rows: one range)
            const char* a = L.at(p.r0, std::max(g.j0, p.r0));
            core::read_soon(a, static_cast<size_t>(L.at(p.r1 - 1, g.j1 - 1) - a) + L.elem);
        } else if (L.file && !L.packed()) {  // (a window's runs only: catalog 551)
            core::read_soon_runs(L.at(p.r0, g.j0), static_cast<int64_t>(L.stride), (g.j1 - g.j0) * L.elem, p.r1 - p.r0);
        }
        for (uint64_t r = p.r0; r < p.r1; ++r) {
            const uint64_t lo = L.packed() ? std::max(g.j0, r) : g.j0;
            if (lo < g.j1) f(r, lo, g.j1, reinterpret_cast<const In*>(L.at(r, lo)), false);
        }
        return;
    }
    // Stored row r holds (i, r) for i in [first(r), g.i1): a run at at(r, first(r)).
    const auto first = [&](uint64_t r) { return L.packed() ? std::max(g.i0, r + 1) : g.i0; };
    const uint64_t w = p.r1 - p.r0;
    if (L.file) {
        const char* starts[kWide];
        size_t sizes[kWide], count = 0;
        for (uint64_t r = p.r0; r < p.r1; ++r) {
            if (first(r) < g.i1) starts[count] = L.at(r, first(r)), sizes[count++] = (g.i1 - first(r)) * L.elem;
            if (count == kWide) core::read_soon_runs(starts, sizes, count), count = 0;
        }
        core::read_soon_runs(starts, sizes, count);
    }
    // The runs a sub-band of rows at a time (the scratch stays in the cache; the next sub-band's
    // part of each run is the next bytes of the same pages), 8 stored rows side by side so each
    // scratch row is written in runs (RawRows.hpp's gather_dense_columns: a column at a time down
    // the rows ran at memory latency). `whole`: scratch holds every row of g (block()).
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
                src[q] = from[q] < a1 ? reinterpret_cast<const In*>(L.at(p.r0 + q0 + q, from[q])) : nullptr;
                lo = std::min(lo, from[q]);
            }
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
            }
        }
        for (uint64_t i = a0; i < a1; ++i) {
            const uint64_t e = L.packed() ? std::min(p.r1, i) : p.r1;
            if (p.r0 < e) f(i, p.r0, e, t + (i - a0) * w, true);
        }
    }
}

}  // namespace

}  // namespace pycauset::access
