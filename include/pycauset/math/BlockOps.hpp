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

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "pycauset/core/Types.hpp"

namespace pycauset {

class MatrixBase;
class BlockMatrix;

namespace block {

// Rows [r0, r1) and columns [c0, c1) of m as an engine matrix: m (a clone) when whole; a window of
// dense storage (no copy); a sub-grid of a grid; a principal window of a structured class in that
// class; a dense copy of the values otherwise.
// The grid m is, or null: structure is the class (Structure::BLOCK is only ever a BlockMatrix).
const BlockMatrix* grid_of(const MatrixBase& m);
BlockMatrix* grid_of(MatrixBase& m);

std::shared_ptr<MatrixBase> cut(const MatrixBase& m, uint64_t r0, uint64_t r1, uint64_t c0, uint64_t c1);

// Whether any operand is a grid.
bool any_grid(const std::vector<const MatrixBase*>& operands);

using TileFn = std::function<std::unique_ptr<MatrixBase>(const std::vector<const MatrixBase*>&)>;

// fn lowered onto the tiles of the operands (at least one a grid), as a grid; null when none is.
std::unique_ptr<MatrixBase> tilewise(const std::vector<const MatrixBase*>& operands, const TileFn& fn);

// The same for an operation of one matrix (a scalar operation, a map, a cast): null when a is not a grid.
std::unique_ptr<MatrixBase> tilewise(const MatrixBase& a, const std::function<std::unique_ptr<MatrixBase>(const MatrixBase&)>& fn);

// a @ b where either is a grid; null when neither is.
std::unique_ptr<MatrixBase> matmul(const MatrixBase& a, const MatrixBase& b);

}  // namespace block
}  // namespace pycauset
