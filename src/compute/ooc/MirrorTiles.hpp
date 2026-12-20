#pragma once
// Mirror tiles (documentation/dev/design/MEMORY_PLAN.md §3.4.2): how a routine reads an operand
// whose rows are its storage's columns (a transposed dense matrix: `A + A.T`, `A.T.copy()`,
// `A * B.T`, the symmetry check's mirror). Such an operand is read a square tile at a time: tile
// (i, j) of X^T is tile (j, i) of X's storage, kMirrorTile stored rows with a run of kMirrorTile
// values in each (4 KB of float64: whole pages), gathered into the tile's rows in cache. A routine
// that walks its result's tiles a band of rows at a time reads each stored page about once
// (the band's runs are a column strip of the storage; the next band takes the pages the strip
// shares with it while they are still in memory), where whole rows of X^T read a value or 16 of
// every stored row and page (bug catalog 470, 494: 4-48 passes past the memory).
//
// A file's runs are asked for before a tile is gathered (read_soon), with the OS's read-around
// left on: past the memory (a 17 GB file on a 15 GB machine) it read a little more than the
// file (A + A.T 18.6 GB) at disk speed, where read-around off read the file once at a third of
// that speed (A + A.T 44 s against 17 s; the symmetry check 43 s against 13 s).
// The values are the operand's, element by element: no route depends on the tiles.

#include <algorithm>
#include <cstdint>

#include "pycauset/core/IOAccelerator.hpp"  // read_soon_runs
#include "pycauset/math/RawRows.hpp"        // gather_dense_columns

namespace pycauset::ooc {

// A tile's side: rows and columns of the result a task computes from mirror tiles.
inline constexpr uint64_t kMirrorTile = 512;

namespace {  // (compiled into units with different settings: CLAUDE.md)

// Rows [i0, i1) x columns [j0, j1) of X^T into dst (row-major, j1 - j0 wide), X's storage at
// `base` with rows `stride` elements apart: stored rows j0 .. j1, the run [i0, i1) of each.
// `file`: X is a mapped file (its runs asked for first).
template <typename T>
void mirror_tile(const T* base, uint64_t stride, uint64_t i0, uint64_t i1, uint64_t j0, uint64_t j1, T* dst, bool file) {
    const T* rows = base + j0 * stride;
    // One request for all the tile's runs (core::read_soon_runs): asked one run at a time,
    // Windows read a 512-run tile at 0.26 GB/s, against 1.6 GB/s for the same runs in one call.
    if (file)
        core::read_soon_runs(rows + i0, static_cast<int64_t>(stride * sizeof(T)), (i1 - i0) * sizeof(T), j1 - j0);
    gather_dense_columns(dst, j1 - j0, i0, i1, rows, stride);
}


// Rows [i0, i1) x columns [j0, j1) of X itself into dst (j1 - j0 wide): the same block of a
// routine's square tiles for an operand that is not transposed (catalog 567: read per element in
// 512-column runs with no runs asked for, `A + A.T` read A 5.3 times past the memory).
template <typename T>
void straight_tile(const T* base, uint64_t stride, uint64_t i0, uint64_t i1, uint64_t j0, uint64_t j1, T* dst, bool file) {
    const T* rows = base + i0 * stride + j0;
    if (file) core::read_soon_runs(rows, static_cast<int64_t>(stride * sizeof(T)), (j1 - j0) * sizeof(T), i1 - i0);
    for (uint64_t i = i0; i < i1; ++i)
        std::copy(rows + (i - i0) * stride, rows + (i - i0) * stride + (j1 - j0), dst + (i - i0) * (j1 - j0));
}
}  // namespace

}  // namespace pycauset::ooc
