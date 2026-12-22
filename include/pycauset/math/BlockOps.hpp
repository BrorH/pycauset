#pragma once
// Operations on block matrices (matrix/BlockMatrix.hpp) that keep the grid: the one place that
// lowers an operation onto the leaves (documentation/dev/design/BLOCK_MATRICES.md §6). Every other
// operation reads a grid through the value reader like any class.
//
//  - tilewise: an element-wise operation of any arity. The grid operands are refined to a common
//    partition, every other matrix operand is cut at it (a 1 x 1 or a row / column operand
//    broadcasts as it is), and block (i, j) of the result is the operation's own entry on the tiles
//    (i, j): its dtype rule, its class rule and its kernel, per leaf. A leaf of another dtype than
//    its grid is converted to the grid's first (its class kept), so a result equals the operation
//    on the assembled matrices.
//  - matmul: the product of two grids (a matrix is a 1 x 1 grid) over the refined inner partition,
//    each block a sum of leaf products, each through the leaf pair's own route (bits, BLAS, ...).

#include <complex>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "pycauset/core/Types.hpp"

namespace pycauset {

class MatrixBase;
class BlockMatrix;
class VectorBase;
enum class BlockSums;  // math/LinearAlgebra.hpp

namespace block {

// The grid m is, or null: structure is the class (Structure::BLOCK is only ever a BlockMatrix).
const BlockMatrix* grid_of(const MatrixBase& m);
BlockMatrix* grid_of(MatrixBase& m);

// Rows [r0, r1) and columns [c0, c1) of m as an engine matrix: m (a clone) when whole; a window of
// dense storage (no copy); a sub-grid of a grid; a zero block where m's class holds only zeros
// (below a triangle, off a diagonal); a principal window of a structured class in that class; a
// dense copy of the values otherwise.
std::shared_ptr<MatrixBase> cut(const MatrixBase& m, uint64_t r0, uint64_t r1, uint64_t c0, uint64_t c1);

// A structural zero block (cls::structural_zero: an identity of factor 0, no storage) of this shape
// and dtype. Products skip it; cut gives one for a tile its class holds no value in.
std::unique_ptr<MatrixBase> zero_block(uint64_t rows, uint64_t cols, DataType dtype);

// Whether any operand is a grid.
bool any_grid(const std::vector<const MatrixBase*>& operands);

using TileFn = std::function<std::unique_ptr<MatrixBase>(const std::vector<const MatrixBase*>&)>;

// fn lowered onto the tiles of the operands (at least one a grid), as a grid; null when none is.
std::unique_ptr<MatrixBase> tilewise(const std::vector<const MatrixBase*>& operands, const TileFn& fn);

// The same for an operation of one matrix (a scalar operation, a map, a cast): null when a is not a grid.
std::unique_ptr<MatrixBase> tilewise(const MatrixBase& a, const std::function<std::unique_ptr<MatrixBase>(const MatrixBase&)>& fn);

// For a square grid a: f(x, y, diagonal) on each pair of mirrored tiles x = a[I, J], y = a[J, I]
// (I <= J, the rows and columns cut at the union of the grid's row and column partitions, so
// every tile lies in one leaf: a leaf or a window of it, no copy), until f returns false. False
// when a is not a square grid (f not called); true otherwise. A mirror question (symmetry,
// antisymmetry) is then answered tile pair by tile pair: a diagonal tile by its own class, an
// off-diagonal pair without reading the rest of the grid.
using MirrorFn = std::function<bool(const MatrixBase& x, const MatrixBase& y, bool diagonal)>;
bool mirrored_tiles(const MatrixBase& a, const MirrorFn& f);

// a @ b where either is a grid; null when neither is.
std::unique_ptr<MatrixBase> matmul(const MatrixBase& a, const MatrixBase& b);

// The eigensolver's block product (matrix_block_multiply, OneDigit sums) of a square grid m: Y = M X
// for w float64 vectors (X, Y n x w row-major), each block row the sum, in fixed leaf order, of its
// leaves' products with their part of X (a square leaf's own block product, recursively; another
// through its matrix product), zero blocks skipped. False (nothing written) for anything else.
bool block_multiply(const MatrixBase& m, const double* x, uint64_t w, double* y, BlockSums sums);

// Linear algebra of a square grid that is a block triangle by class: cut at the union of its
// partitions, every tile on one side of the diagonal a zero block (block upper or lower triangular,
// or block-diagonal; never decided by reading values). Each is the leaves' own operation on the
// diagonal tiles (in the grid's dtype), so the values are the assembled matrix's to rounding: LU's
// partial pivoting of a block upper triangle never leaves a diagonal block. Null / nullopt for
// any other matrix (the caller's general route). No Schur complements of full grids.
//  - determinant, slogdet: the product over the diagonal tiles.
//  - solve: block substitution (a dense result, as solve's).
//  - inverse: a grid, block triangular as the input (block-diagonal: the tiles' inverses).
//  - eigvals: the diagonal tiles' eigenvalues, block by block.
std::optional<std::complex<double>> determinant(const MatrixBase& a);
std::optional<std::pair<std::complex<double>, double>> slogdet(const MatrixBase& a);
std::unique_ptr<MatrixBase> solve(const MatrixBase& a, const MatrixBase& b);
std::unique_ptr<MatrixBase> inverse(const MatrixBase& a);
std::unique_ptr<VectorBase> eigvals(const MatrixBase& a);

}  // namespace block
}  // namespace pycauset
