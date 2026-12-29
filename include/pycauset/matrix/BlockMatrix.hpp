#pragma once
// A matrix stored as a grid of other matrices (its leaves), each any engine class, nested grids
// included (documentation/dev/design/BLOCK_MATRICES.md §6). The grid is a storage layout like any
// other: the value reader (src/math/Values.hpp) reads a row segment by handing each block's part
// of it to that leaf's own reader, so every family kernel (map, zip, reduce), the row readers and
// the export read a grid with no block code. Operations that keep the grid (element-wise ones,
// products) lower onto its leaves in one place, math/BlockOps.hpp.
//
// Value semantics: a grid holds its own clones of the leaves it was given (O(1): shared storage,
// copy on write), so writing a matrix after it went into a grid, or writing an element of the
// grid, changes nothing else (LAZY.md §2).
//
// The grid's dtype is the promotion of its leaves' dtypes (promotion::resolve, as np.block's); a
// leaf keeps its own dtype and storage (a causal matrix stays bits in a float64 grid) and is read
// in the grid's.
//
// Its view state (a transposition, conjugation, factor or window set by the generic clone helpers)
// is the leaves': resolved() is the same values as a grid of plain view state whose leaves carry it.

#include <complex>
#include <cstdint>
#include <memory>
#include <vector>

#include "pycauset/core/Doors.hpp"
#include "pycauset/matrix/MatrixBase.hpp"

namespace pycauset {

class PYCAUSET_DOOR(grid) BlockMatrix : public MatrixBase {
public:
    using Leaf = std::shared_ptr<MatrixBase>;
    using Grid = std::vector<std::vector<Leaf>>;

    // A grid of leaves, each block row of one height and each block column of one width (a block
    // may be empty: 0 rows or columns); at least one row and one column in all. Each leaf is held
    // as a clone of the one given. The dtype: the promotion of the leaves' dtypes, or `dtype` when
    // given (one the leaves promote into). std::invalid_argument otherwise.
    explicit BlockMatrix(const Grid& blocks, DataType dtype = DataType::UNKNOWN);

    std::unique_ptr<PersistentObject> clone() const override;

    // Boundaries of the block rows and columns in the grid's storage orientation: {0, h0, h0 + h1,
    // ..., rows}.
    const std::vector<uint64_t>& row_partitions() const { return row_parts_; }
    const std::vector<uint64_t>& col_partitions() const { return col_parts_; }
    uint64_t block_rows() const { return row_parts_.size() - 1; }
    uint64_t block_cols() const { return col_parts_.size() - 1; }
    const Leaf& leaf(uint64_t r, uint64_t c) const { return leaves_[r * block_cols() + c]; }
    // The leaf holding (i, j) of a plain grid, to write element (li, lj) of: this grid's own clone
    // of it (copy on write), the grid's write gate passed.
    MatrixBase& writable_leaf(uint64_t i, uint64_t j, uint64_t& li, uint64_t& lj);
    // Block (r, c) replaced by a clone of `m` (its shape must be the block's).
    void set_leaf(uint64_t r, uint64_t c, const MatrixBase& m);
    // This grid becomes `g`'s values as a plain grid: its partitions and its leaves (clones, copy
    // on write). `G += x` of a grid (core/Destination.hpp).
    void take_grid(const BlockMatrix& g);

    // No view state of its own: factor 1, no transposition, conjugation or window.
    bool plain() const;
    // The same values as a plain grid: this one when plain, else a grid of views of the leaves
    // (a window cut at its bounds, the transposition, conjugation and factor applied to each).
    std::shared_ptr<const BlockMatrix> resolved() const;

    // Rows [r0, r1) and columns [c0, c1) (logical) as a grid of the leaves' parts (math/BlockOps.hpp's
    // cut for a leaf a window crosses).
    std::shared_ptr<BlockMatrix> window(uint64_t r0, uint64_t r1, uint64_t c0, uint64_t c1) const;

    // Element (i, j) (logical) as a 1 x 1 matrix in the grid's dtype (its leaf's view of it).
    PYCAUSET_DOOR(element) std::shared_ptr<const MatrixBase> element(uint64_t i, uint64_t j) const;

    // The block row (column) holding row i (column j) of a plain grid: the non-empty one.
    uint64_t block_row_of(uint64_t i) const;
    uint64_t block_col_of(uint64_t j) const;

    std::unique_ptr<MatrixBase> multiply_scalar(double s) const override;
    std::unique_ptr<MatrixBase> multiply_scalar(int64_t s) const override;
    std::unique_ptr<MatrixBase> multiply_scalar(std::complex<double> s) const override;
    std::unique_ptr<MatrixBase> transpose() const override;

    // A grid of the given leaves on the given partitions (no clone: the caller made them), of dtype
    // `dtype` (a part of another grid keeps that grid's), or the leaves' promotion.
    static std::unique_ptr<BlockMatrix> of_leaves(std::vector<uint64_t> row_parts, std::vector<uint64_t> col_parts,
                                                  std::vector<Leaf> leaves, DataType dtype = DataType::UNKNOWN);

protected:
    PYCAUSET_DOOR(element) double element_as_double(uint64_t i, uint64_t j) const override;
    PYCAUSET_DOOR(element) std::complex<double> element_as_complex(uint64_t i, uint64_t j) const override;
    void set_element_double(uint64_t i, uint64_t j, double value) override;

private:
    struct Parts {};
    BlockMatrix(Parts, std::vector<uint64_t> row_parts, std::vector<uint64_t> col_parts, std::vector<Leaf> leaves,
                DataType dtype);
    void init_storage(DataType dtype);
    // The leaf holding logical (i, j) and the coordinates in it, view state applied.
    std::shared_ptr<const MatrixBase> leaf_at(uint64_t i, uint64_t j, uint64_t& li, uint64_t& lj) const;

    std::vector<uint64_t> row_parts_, col_parts_;
    std::vector<Leaf> leaves_;  // row-major, block_rows() x block_cols()
};

// The promotion of dtypes (promotion::resolve's table, as np.block's); float64 for none.
DataType promote_dtypes(const std::vector<DataType>& dtypes);
// The promotion of the leaves' dtypes: the dtype of a grid of these.
DataType block_dtype(const std::vector<BlockMatrix::Leaf>& leaves);

}  // namespace pycauset
