#pragma once
// The slab LU (blocks-ooc item 9): LU with partial pivoting of a matrix of any size, held as
// lu_factor's column-major factor F (A = P L U), with only a few column slabs of F in memory.
//
// Left-looking by slabs of F's columns (each a run of F's stored rows: contiguous in its file).
// Slab J is read from A (through the value reader, in T), then brought up to date by every
// earlier slab K in order: K's row interchanges, the unit lower solve with K's diagonal block and
// the product with K's L columns below it (?trsm, ?gemm), then factored in memory by the LU kernel
// (LuFactor.hpp) and written once. The interchanges of later slabs reach K's L columns in one
// pass at the end (each slab's L is kept as it was factored, so the earlier slabs' updates read
// it in the row order they need: the right-looking algorithm's arithmetic, in another order of
// reads).
//
// Past the memory the slabs are taken G at a time (a group, G from the plan's claim: slab_group):
// each earlier group's slabs are read once for the whole group and applied to each of its slabs,
// and the group's own earlier slabs are used from memory. Every slab still sees the same calls on
// the same shapes in the same order, so G changes the reads only, never a value. Reads of the
// earlier slabs: about P / (2 G) passes over F for P slabs (P / 2 a slab at a time: 1.2 TB of the
// 1.5 TB a solve at n = 80,000 read with 1 GiB slabs).
//
// The slabs are a function of the shape and dtype only (slab_columns): about slab_bytes() of F
// each. A matrix of one slab is the LU kernel's whole call (lu_factor's values as before); a
// larger one is factored by slabs on every route, in memory (F's own storage, no copies) or past
// it (copies of the slabs, the next earlier slab read while one is used), with the same BLAS
// calls on the same shapes, so its values do not depend on where F lives (MEMORY_PLAN.md §3.4).
// The solves with such a factor go by its slabs the same way (slab_lu_solve).

#include <complex>
#include <cstdint>
#include <span>

#include "pycauset/compute/cpu/Blas.hpp"
#include "pycauset/core/MemoryPlan.hpp"

namespace pycauset {
class MatrixBase;
}

namespace pycauset::ooc {

// About this many bytes of F per slab (256 MiB); tests set a smaller one to see slabs on small
// matrices. The slabs fix the values, so their width comes from the shape alone, never from the
// room: 256 MiB keeps the least room of a factor past the memory near 400 MB (a slab, two
// quarter-slab chunks, the reader's block), where 1 GiB slabs refused below about 1.6 GB (n =
// 16,000 under a 1 GB cgroup: slogdet and cholesky refused, now 27 s and 15 s). In RAM it costs
// nothing measurable against 1 GiB at n = 6,000-12,000, cholesky too once its updates were rank-k on
// the diagonal block (128 MiB slabs: 15% slower), and past the
// memory the groups (slab_group) take as many slabs as the room holds (n = 30,000 under 4 GB:
// solve 130 -> 115 s, slogdet 125 -> 116 s, cholesky 72 -> 62 s; benchmarks/db, 2026-12-23). Process-wide; the setter returns the previous value (0 restores the default).
uint64_t slab_bytes();
uint64_t set_slab_bytes(uint64_t bytes);

// The columns of one slab of an m x n factor of `elem`-byte elements: n (one slab) while the
// factor is at most slab_bytes(), else n shared evenly by the fewest slabs of about slab_bytes(),
// rounded up to a multiple of 64 (at least 64).
uint64_t slab_columns(uint64_t m, uint64_t n, uint64_t elem);
inline bool slabbed(uint64_t m, uint64_t n, uint64_t elem) { return slab_columns(m, n, elem) < n; }

// The columns of a chunk of a slab of w columns: a quarter, a multiple of 64 (at least 64). The
// earlier slabs are read and applied a chunk at a time (shape-only too: the same calls on every route).
uint64_t chunk_columns(uint64_t w);
// The working memory of the slab LU past the memory with `group` slabs in memory: the group's
// slabs, two chunks of the earlier ones (the one in use and the next, read meanwhile) and the
// reader's block of A.
uint64_t slab_lu_work(uint64_t m, uint64_t n, uint64_t elem, uint64_t group = 1);
uint64_t slab_cholesky_work(uint64_t n, uint64_t elem, uint64_t group = 1);
// The slabs of a group past the memory: the most whose working memory fits in `work` (the plan's
// claim; slab_lu_work or slab_cholesky_work), at least 1 and at most every slab. Tests set a fixed
// group (several groups on small matrices); 0 restores the budget's. Process-wide; the setter
// returns the previous value.
uint64_t slab_group(uint64_t m, uint64_t n, uint64_t elem, uint64_t work, bool cholesky);
uint64_t set_slab_group(uint64_t group);

// lu_factor's plan for a slabbed m x n matrix in the LAPACK dtype `dt`:
// "ram.slab_lu" (F in memory, factored in place) while F fits, "ooc.slab_lu" (F a file, a group of
// slabs and two chunks in memory: at least one slab, at most all) past it; refused when not even
// one slab fits. `ops`: the operands whose columns make up the m x n matrix, in order (A; solve's
// [A | B]: A and B), each its storage (or null when it is made later) and `cols[i]` its columns
// (none given: one operand of all n), declared with the storages' sweeps (each read once, its
// stored rows whole in memory and a group's columns at a time past it; F, past the memory, its
// earlier slabs read by each later group, and once more by the fix-up when `want_l`).
// `want_l` false: the factor's L left in its slabs' order (slab_lu_factor's): no fix-up pass.
// Declared: F (n x m stored rows, its columns) and the min(m, n) int32 interchanges.
struct LuStores {
    core::StoreId factor, pivots;
};
using LuCost = core::CostOf<LuStores>;
LuCost slab_lu_cost(uint64_t m, uint64_t n, DataType dt, std::span<const core::Operand> ops = {},
                    std::span<const uint64_t> cols = {}, bool want_l = true);
// The solve's plan with such a factor `f` (its operand: the factor's storage, or null for one an
// earlier part of the call makes): one block of X's (n x nrhs) columns in memory, or a group of
// them, the factor read once a group and X written a group's columns at a time (the sweeps the
// plan weighs). `temps`: the bytes its steps' own plans may write beside X (a converted copy of the factor).
// `inverse`: slab_lu_solve's inverse (b null), its forward pass on a block from the block's first row.
struct SolveStores {
    core::StoreId x;
};
using SolveCost = core::CostOf<SolveStores>;
SolveCost slab_solve_cost(uint64_t n, uint64_t nrhs, DataType dt, uint64_t temps, const core::Operand& f, bool inverse = false);
// The solve's working memory with `group` blocks of X's columns in memory (and two chunks of the
// factor, the reader's block of B), and the blocks of a group: the most whose working memory fits
// in `work` (the plan's), at least 1 (set_slab_group's fixed group, when set, for tests).
uint64_t slab_solve_work(uint64_t n, uint64_t nrhs, uint64_t elem, uint64_t group);
uint64_t solve_group(uint64_t n, uint64_t nrhs, uint64_t elem, uint64_t work);

// The LU of the logical m x n matrix `a` (any class, dtype and view, read in T) into `f`, the
// column-major m x n factor (F's n x m row-major storage; a file when `f_file`), and `piv`, the
// min(m, n) 0-based row interchanges. A zero pivot leaves a singular factor, as the LU kernel.
// `work`: the plan's claim (the group's size past the memory; values never depend on it).
// `rhs` (solve's B, any class, dtype and view, read in T): the LU of [A | B], n counting B's
// columns after a's: A's factor as without them, and B's columns L^-1 P B (solve's forward pass,
// done while the factor's slabs are in memory instead of one more pass over them). `want_l`
// false: each slab's L columns stay in the row order of its own interchanges (the later slabs'
// are not applied: no pass over L to read and write them back); U, the diagonal and `piv` as
// always (what solve's backward pass, det and slogdet read).
template <typename T>
void slab_lu_factor(const MatrixBase& a, T* f, bool f_file, const MatrixBase& fs, uint64_t m, uint64_t n, int32_t* piv, uint64_t work,
                    const MatrixBase* rhs = nullptr, bool want_l = true);

// X = A^-1 B (trans 0), A^T (1) or A^H (2) X = B from slab_lu_factor's square n x n factor:
// X (n x nrhs, a new dense result of dtype T, written through io::Stored) from `b` (any class, dtype and view, read in T;
// null for the identity: the inverse). By blocks of X's columns (slab_columns of an n x nrhs
// matrix), each two passes over the factor's slabs (half of it each); a file factor's blocks a
// group at a time (solve_group of `work`, the plan's working memory: the group moves the reads
// only, every block sees the same calls). `singular_raises`: an exact zero pivot
// raises (solve's LinAlgError). piv null: f is a Cholesky factor L (A = L L^H, only its lower
// triangle read; cho_solve), the same chunks and blocks, L forwards and L^H backwards.
// `own_order` (trans 0 only): f is slab_lu_factor's with want_l false, each slab's L in the row
// order of its own interchanges; the forward pass applies each slab's interchanges as it reaches
// the slab (as the factor's own updates do), so the factor needs no pass to put L in LAPACK's order.
// b null (trans 0, an LU): X = A^-1 into x as X^T (row-major: X's columns are its rows), from
// A^-1 P = U^-1 L^-1: the forward pass of a block from column c0 starts at row c0 (the identity's
// zeros above it stay zero under L^-1: a quarter of the inverse's arithmetic, and L's chunks
// before the group's first column not read), and each of its columns is a whole row of x.
template <typename T>
void slab_lu_solve(const T* f, bool f_file, const MatrixBase& fs, uint64_t n, const int64_t* piv, const MatrixBase* b, uint64_t nrhs, MatrixBase& x,
                   int trans, bool singular_raises, uint64_t work, bool own_order = false);

// X = A^-1 B from slab_lu_factor's LU of the n x (n + nrhs) [A | B] (its rhs): U backwards on its
// columns past n, by the same blocks of X's columns and chunks as slab_lu_solve's. An exact zero
// pivot raises (solve's LinAlgError).
template <typename T>
void slab_lu_back(const T* f, bool f_file, const MatrixBase& fs, uint64_t n, uint64_t nrhs, MatrixBase& x, uint64_t work);

// (`fs`: the factor's storage, f its data: a file's read on its read route past the memory, by the
// stored-rows source, only the rows each chunk uses.)
// SciPy's lu (p_indices) from slab_lu_factor's m x n factor, by its slabs: L (m x k, unit lower)
// and U (k x n), new results of dtype T, dense or, a square one, packed triangles (U, and L^T: a stored row a
// column of L), and p, the m row indices of A = L[p] U.
// Its cost, after the factor's in one plan: F (its operand, null: made by the call) read once, and the three results
// (a square L declared as L^T).
struct UnpackStores {
    core::StoreId l, u, p;
};
using UnpackCost = core::CostOf<UnpackStores>;
UnpackCost slab_unpack_cost(uint64_t m, uint64_t n, DataType dt);
template <typename T>
void slab_lu_unpack(const T* f, bool f_file, const MatrixBase& fs, uint64_t m, uint64_t n, const int32_t* piv, int64_t* p, MatrixBase& l,
                    MatrixBase& u);

// Cholesky A = L L^H (A's lower triangle read: NumPy's UPLO = 'L') of a slabbed n x n matrix
// `a` (any class, dtype and view, read in T), left-looking by the same column slabs: each slab's
// columns updated by every earlier slab's (?gemm), its diagonal block by ?potrf and the rows
// below by ?trsm. L goes into the packed upper triangle L^T (row c at base + offsets[c]: L[c:, c];
// `bytes` its size; a file when `file`; `lt` its storage). Not positive definite: linalg_error, as the kernel.
// Past the memory by groups of slabs as the LU (`work`: the plan's claim).
template <typename T>
void slab_cholesky(const MatrixBase& a, char* base, const uint64_t* offsets, uint64_t bytes, bool file, const MatrixBase& lt, uint64_t n,
                   uint64_t work);
// Its plan: the slab (past the memory a group of them) and two chunks of earlier ones in memory;
// the result L^T placed by the room.
struct CholeskyStores {
    core::StoreId lt;
};
using CholeskyCost = core::CostOf<CholeskyStores>;
CholeskyCost slab_cholesky_cost(uint64_t n, DataType dt);

}  // namespace pycauset::ooc
