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
// reads). Reads: about P / 2 passes over F for P slabs.
//
// The slabs are a function of the shape and dtype only (slab_columns): about slab_bytes() of F
// each. A matrix of one slab is the LU kernel's whole call (lu_factor's values as before); a
// larger one is factored by slabs on every route, in memory (F's own storage, no copies) or past
// it (copies of the slabs, the next earlier slab read while one is used), with the same BLAS
// calls on the same shapes, so its values do not depend on where F lives (MEMORY_PLAN.md §3.4).
// The solves with such a factor go by its slabs the same way (slab_lu_solve).

#include <complex>
#include <cstdint>

#include "pycauset/compute/cpu/Blas.hpp"
#include "pycauset/core/MemoryPlan.hpp"

namespace pycauset {
class MatrixBase;
}

namespace pycauset::ooc {

// About this many bytes of F per slab (1 GiB); tests set a smaller one to see slabs on small
// matrices. Process-wide; the setter returns the previous value (0 restores the default).
uint64_t slab_bytes();
uint64_t set_slab_bytes(uint64_t bytes);

// The columns of one slab of an m x n factor of `elem`-byte elements: n (one slab) while the
// factor is at most slab_bytes(), else slab_bytes() / (m elem) rounded down to a multiple of 64,
// at least 64.
uint64_t slab_columns(uint64_t m, uint64_t n, uint64_t elem);
inline bool slabbed(uint64_t m, uint64_t n, uint64_t elem) { return slab_columns(m, n, elem) < n; }

// The columns of a chunk of a slab of w columns: a quarter, a multiple of 64 (at least 64). The
// earlier slabs are read and applied a chunk at a time (shape-only too: the same calls on every route).
uint64_t chunk_columns(uint64_t w);
// The working memory of the slab routes past the memory: the slab being factored, two chunks of
// the earlier ones (the one in use and the next, read meanwhile) and the reader's block of A.
uint64_t slab_lu_work(uint64_t m, uint64_t n, uint64_t elem);

// lu_factor's plan for a slabbed m x n matrix in the LAPACK dtype of `elem` bytes (`complex`):
// "ram.slab_lu" (F in memory, factored in place) while F fits, "ooc.slab_lu" (F a file, a slab and
// two chunks in memory) past it; refused when not even the slabs fit.
core::Cost slab_lu_cost(uint64_t m, uint64_t n, uint64_t elem, uint64_t temps = 0);
// The solve's plan with such a factor: X (n x nrhs) and one block of its columns in memory.
// `temps`: what the call writes out beside X (the factor, a converted copy of A).
core::Cost slab_solve_cost(uint64_t n, uint64_t nrhs, uint64_t elem, const char* op, uint64_t temps);

// The LU of the logical m x n matrix `a` (any class, dtype and view, read in T) into `f`, the
// column-major m x n factor (F's n x m row-major storage; a file when `f_file`), and `piv`, the
// min(m, n) 0-based row interchanges. A zero pivot leaves a singular factor, as the LU kernel.
template <typename T>
void slab_lu_factor(const MatrixBase& a, T* f, bool f_file, uint64_t m, uint64_t n, int32_t* piv);

// X = A^-1 B (trans 0), A^T (1) or A^H (2) X = B from slab_lu_factor's square n x n factor:
// X (n x nrhs, row-major; a file when `x_file`) from `b` (any class, dtype and view, read in T;
// null for the identity: the inverse). By blocks of X's columns (slab_columns of an n x nrhs
// matrix), each two passes over the factor's slabs. `singular_raises`: an exact zero pivot
// raises (solve's LinAlgError).
template <typename T>
void slab_lu_solve(const T* f, bool f_file, uint64_t n, const int64_t* piv, const MatrixBase* b, uint64_t nrhs, T* x,
                   bool x_file, int trans, bool singular_raises);

// X = A^-1 B for A = L L^H from the Cholesky factor L (column-major n x n, L's columns at the
// rows of its L^T storage; a file when `l_file`; only the lower triangle read): X (n x b.cols(),
// row-major) from `b` (any class, dtype and view, read in T), by the same chunks and blocks of
// X's columns as slab_lu_solve (cho_solve of a slabbed factor).
template <typename T>
void slab_cho_solve(const T* l, bool l_file, uint64_t n, const MatrixBase& b, T* x, bool x_file);

// SciPy's lu (p_indices) from slab_lu_factor's m x n factor, by its slabs: L (m x k, unit lower)
// and U (k x n), row-major (each a file when its flag says so), and p, the m row indices of
// A = L[p] U.
template <typename T>
void slab_lu_unpack(const T* f, bool f_file, uint64_t m, uint64_t n, const int32_t* piv, int64_t* p, T* l, bool l_file,
                    T* u, bool u_file);

// Cholesky A = L L^H (A's lower triangle read: NumPy's UPLO = 'L') of a slabbed n x n matrix
// `a` (any class, dtype and view, read in T), left-looking by the same column slabs: each slab's
// columns updated by every earlier slab's (?gemm), its diagonal block by ?potrf and the rows
// below by ?trsm. L goes into the packed upper triangle L^T (row c at base + offsets[c]: L[c:, c];
// `bytes` its size; a file when `file`). Not positive definite: linalg_error, as the kernel.
template <typename T>
void slab_cholesky(const MatrixBase& a, char* base, const uint64_t* offsets, uint64_t bytes, bool file, uint64_t n);
// Its plan: the slab and two earlier ones in memory; the result L^T placed by the room.
core::Cost slab_cholesky_cost(uint64_t n, uint64_t elem);

}  // namespace pycauset::ooc
