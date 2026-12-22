#include "pycauset/matrix/BlockMatrix.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/math/BlockOps.hpp"
#include "pycauset/math/ScalarOps.hpp"

namespace pycauset {

namespace {

// The leaf as seen through a grid's transposition, conjugation and factor: value = conj?(x * s)
// for x the leaf's value (ViewValue.hpp's rule, through the clone helpers that compose it). The
// transposition is the leaf class's own (`transpose()`): a class whose storage ignores the
// transposed flag says how its transpose reads (the antisymmetric family negates, the Hermitian
// family conjugates). Flipping the flag (`transposed_clone`) left those leaves untransposed.
std::shared_ptr<MatrixBase> leaf_view(const MatrixBase& leaf, bool transposed, bool conj, std::complex<double> s) {
    std::unique_ptr<MatrixBase> v = transposed ? leaf.transpose() : leaf.view_clone();
    if (conj) v->set_conjugated(!v->is_conjugated());
    if (s != std::complex<double>(1.0, 0.0)) {
        const std::complex<double> f = conj ? std::conj(s) : s;
        v = f.imag() == 0.0 ? v->scaled_clone(f.real()) : v->scaled_clone(f);
    }
    return std::shared_ptr<MatrixBase>(v.release());
}

std::vector<uint64_t> partitions_of(const std::vector<uint64_t>& sizes) {
    std::vector<uint64_t> p{0};
    for (uint64_t s : sizes) p.push_back(p.back() + s);
    return p;
}

uint64_t part_of(const std::vector<uint64_t>& p, uint64_t i) {
    // The last boundary <= i: past empty blocks to the one holding i. At the end of the axis (an
    // empty window's position: i == p.back()), the last block: the boundary after it was one past
    // the grid's blocks, and an empty window of an empty grid read that leaf (a segfault).
    const uint64_t b = static_cast<uint64_t>(std::upper_bound(p.begin(), p.end(), i) - p.begin()) - 1;
    return std::min<uint64_t>(b, p.size() - 2);
}

}  // namespace

DataType promote_dtypes(const std::vector<DataType>& dtypes) {
    DataType d = DataType::UNKNOWN;
    for (const DataType x : dtypes)
        d = d == DataType::UNKNOWN || d == x ? x : promotion::resolve(promotion::BinaryOp::Add, d, x).result_dtype;
    return d == DataType::UNKNOWN ? DataType::FLOAT64 : d;
}

DataType block_dtype(const std::vector<BlockMatrix::Leaf>& leaves) {
    std::vector<DataType> dts;
    for (const auto& l : leaves) dts.push_back(l->get_data_type());
    return promote_dtypes(dts);
}

BlockMatrix::BlockMatrix(const Grid& blocks, DataType dtype) : MatrixBase(0, 0, Structure::BLOCK, DataType::FLOAT64) {
    if (blocks.empty() || blocks[0].empty()) throw std::invalid_argument("BlockMatrix: the grid needs at least one block");
    const size_t R = blocks.size(), C = blocks[0].size();
    std::vector<uint64_t> heights(R), widths(C);
    for (size_t r = 0; r < R; ++r) {
        if (blocks[r].size() != C) throw std::invalid_argument("BlockMatrix requires a rectangular block grid");
        for (size_t c = 0; c < C; ++c) {
            const Leaf& b = blocks[r][c];
            if (!b) throw std::invalid_argument("BlockMatrix: a block is not a matrix");
            if (c == 0) heights[r] = b->rows();
            else if (b->rows() != heights[r])
                throw std::invalid_argument("BlockMatrix invalid grid: block-row " + std::to_string(r) +
                                            " has inconsistent heights");
            if (r == 0) widths[c] = b->cols();
            else if (b->cols() != widths[c])
                throw std::invalid_argument("BlockMatrix invalid grid: block-col " + std::to_string(c) +
                                            " has inconsistent widths");
            leaves_.push_back(std::shared_ptr<MatrixBase>(b->view_clone().release()));
        }
    }
    row_parts_ = partitions_of(heights);
    col_parts_ = partitions_of(widths);
    if (row_parts_.back() == 0 || col_parts_.back() == 0)
        throw std::invalid_argument("BlockMatrix needs at least one row and one column (its blocks may be empty)");
    if (dtype != DataType::UNKNOWN) {
        const DataType p = block_dtype(leaves_);
        if (p != dtype && promotion::resolve(promotion::BinaryOp::Add, p, dtype).result_dtype != dtype)
            throw std::invalid_argument(std::string("BlockMatrix: blocks of dtype ") + dtype_name(p) +
                                        " do not promote into " + dtype_name(dtype));
    }
    init_storage(dtype);
}

BlockMatrix::BlockMatrix(Parts, std::vector<uint64_t> row_parts, std::vector<uint64_t> col_parts, std::vector<Leaf> leaves,
                         DataType dtype)
    : MatrixBase(0, 0, Structure::BLOCK, DataType::FLOAT64),
      row_parts_(std::move(row_parts)),
      col_parts_(std::move(col_parts)),
      leaves_(std::move(leaves)) {
    init_storage(dtype);
}

void BlockMatrix::init_storage(DataType dtype) {
    rows_ = logical_rows_ = row_parts_.back();
    cols_ = logical_cols_ = col_parts_.back();
    data_type_ = dtype == DataType::UNKNOWN ? block_dtype(leaves_) : dtype;
    // No payload of its own (the leaves hold the values): a storage of 0 bytes carries the
    // version and the derived-value cache, as an identity's.
    initialize_storage(0, "", "block", 0, Structure::BLOCK, data_type_, rows_, cols_);
}

std::unique_ptr<BlockMatrix> BlockMatrix::of_leaves(std::vector<uint64_t> row_parts, std::vector<uint64_t> col_parts,
                                                    std::vector<Leaf> leaves, DataType dtype) {
    return std::unique_ptr<BlockMatrix>(new BlockMatrix(Parts{}, std::move(row_parts), std::move(col_parts), std::move(leaves), dtype));
}

std::unique_ptr<PersistentObject> BlockMatrix::clone() const {
    // Each leaf a clone (shared storage, copy on write): a write through either grid is its own.
    std::vector<Leaf> leaves;
    leaves.reserve(leaves_.size());
    for (const auto& l : leaves_) leaves.push_back(std::shared_ptr<MatrixBase>(l->view_clone().release()));
    std::unique_ptr<BlockMatrix> out(new BlockMatrix(Parts{}, row_parts_, col_parts_, std::move(leaves), data_type_));
    out->set_scalar(get_scalar());
    out->set_transposed(is_transposed());
    out->set_conjugated(is_conjugated());
    out->set_view(logical_rows_, logical_cols_, row_offset_, col_offset_);
    return out;
}

void BlockMatrix::set_leaf(uint64_t r, uint64_t c, const MatrixBase& m) {
    if (!plain()) throw std::invalid_argument("set_block: not on a view of a block matrix (a transpose, window or factor)");
    if (r >= block_rows() || c >= block_cols()) throw std::out_of_range("set_block: block index out of range");
    if (m.rows() != row_parts_[r + 1] - row_parts_[r] || m.cols() != col_parts_[c + 1] - col_parts_[c])
        throw std::invalid_argument("set_block: the block must have the shape of the one it replaces");
    ensure_unique();
    leaves_[r * block_cols() + c] = std::shared_ptr<MatrixBase>(m.view_clone().release());
    data_type_ = block_dtype(leaves_);
}

void BlockMatrix::take_grid(const BlockMatrix& g) {
    const auto r = g.resolved();
    std::vector<Leaf> leaves;
    leaves.reserve(r->leaves_.size());
    for (const Leaf& l : r->leaves_) leaves.push_back(std::shared_ptr<MatrixBase>(l->view_clone().release()));
    ensure_unique();  // the write gate: this grid's derived values go
    row_parts_ = r->row_parts_;
    col_parts_ = r->col_parts_;
    leaves_ = std::move(leaves);
    rows_ = r->rows();
    cols_ = r->cols();
    set_view(rows_, cols_, 0, 0);
    set_scalar(1.0);
    set_transposed(false);
    set_conjugated(false);
    data_type_ = r->get_data_type();
}

bool BlockMatrix::plain() const {
    return !is_transposed() && !is_conjugated() && get_scalar() == std::complex<double>(1.0, 0.0) && !is_subview();
}

uint64_t BlockMatrix::block_row_of(uint64_t i) const { return part_of(row_parts_, i); }
uint64_t BlockMatrix::block_col_of(uint64_t j) const { return part_of(col_parts_, j); }

std::shared_ptr<const BlockMatrix> BlockMatrix::resolved() const {
    if (plain()) return std::static_pointer_cast<const BlockMatrix>(std::shared_ptr<const PersistentObject>(clone()));
    // The window in storage orientation, then the transposition, conjugation and factor per leaf.
    const uint64_t r0 = row_offset_, r1 = r0 + logical_rows_, c0 = col_offset_, c1 = c0 + logical_cols_;
    auto storage = BlockMatrix::of_leaves(row_parts_, col_parts_, leaves_, data_type_);
    auto win = storage->window(r0, r1, c0, c1);
    const bool t = is_transposed();
    const uint64_t R = t ? win->block_cols() : win->block_rows(), C = t ? win->block_rows() : win->block_cols();
    std::vector<Leaf> leaves;
    leaves.reserve(R * C);
    for (uint64_t r = 0; r < R; ++r)
        for (uint64_t c = 0; c < C; ++c)
            leaves.push_back(leaf_view(*(t ? win->leaf(c, r) : win->leaf(r, c)), t, is_conjugated(), get_scalar()));
    return of_leaves(t ? win->col_parts_ : win->row_parts_, t ? win->row_parts_ : win->col_parts_, std::move(leaves),
                     data_type_);
}

std::shared_ptr<BlockMatrix> BlockMatrix::window(uint64_t r0, uint64_t r1, uint64_t c0, uint64_t c1) const {
    if (!plain()) return resolved()->window(r0, r1, c0, c1);
    if (r0 > r1 || c0 > c1 || r1 > rows() || c1 > cols()) throw std::out_of_range("BlockMatrix window out of range");
    // The blocks the window meets, each cut at the window's bounds. An empty window keeps one
    // empty block on its axis.
    auto axis = [](const std::vector<uint64_t>& p, uint64_t a0, uint64_t a1, std::vector<uint64_t>& owners,
                   std::vector<uint64_t>& parts) {
        parts = {0};
        for (uint64_t b = 0; b + 1 < p.size(); ++b) {
            const uint64_t lo = std::max(p[b], a0), hi = std::min(p[b + 1], a1);
            if (lo < hi) owners.push_back(b), parts.push_back(parts.back() + hi - lo);
        }
        if (owners.empty()) owners.push_back(part_of(p, std::min(a0, p.back() - 1))), parts.push_back(0);
    };
    std::vector<uint64_t> ro, co, rp, cp;
    axis(row_parts_, r0, r1, ro, rp);
    axis(col_parts_, c0, c1, co, cp);
    std::vector<Leaf> leaves;
    for (uint64_t r : ro)
        for (uint64_t c : co) {
            const uint64_t lr0 = std::clamp(r0, row_parts_[r], row_parts_[r + 1]) - row_parts_[r];
            const uint64_t lr1 = std::clamp(r1, row_parts_[r], row_parts_[r + 1]) - row_parts_[r];
            const uint64_t lc0 = std::clamp(c0, col_parts_[c], col_parts_[c + 1]) - col_parts_[c];
            const uint64_t lc1 = std::clamp(c1, col_parts_[c], col_parts_[c + 1]) - col_parts_[c];
            leaves.push_back(block::cut(*leaf(r, c), lr0, std::max(lr0, lr1), lc0, std::max(lc0, lc1)));
        }
    return of_leaves(std::move(rp), std::move(cp), std::move(leaves), data_type_);
}

std::shared_ptr<const MatrixBase> BlockMatrix::leaf_at(uint64_t i, uint64_t j, uint64_t& li, uint64_t& lj) const {
    if (i >= rows() || j >= cols()) throw std::out_of_range("BlockMatrix index out of range");
    const bool t = is_transposed();
    const uint64_t si = (t ? j : i) + row_offset_, sj = (t ? i : j) + col_offset_;
    const uint64_t r = block_row_of(si), c = block_col_of(sj);
    const uint64_t a = si - row_parts_[r], b = sj - col_parts_[c];
    li = t ? b : a, lj = t ? a : b;
    if (plain()) return leaf(r, c);
    return leaf_view(*leaf(r, c), t, is_conjugated(), get_scalar());
}

std::shared_ptr<const MatrixBase> BlockMatrix::element(uint64_t i, uint64_t j) const {
    uint64_t li, lj;
    const auto l = leaf_at(i, j, li, lj);
    auto e = block::cut(*l, li, li + 1, lj, lj + 1);
    if (e->get_data_type() == get_data_type()) return e;
    // A leaf of another dtype: the element read in the grid's, as every reader reads it.
    return std::shared_ptr<const MatrixBase>(convert(*e, get_data_type()).release());
}

double BlockMatrix::element_as_double(uint64_t i, uint64_t j) const { return element_as_complex(i, j).real(); }

std::complex<double> BlockMatrix::element_as_complex(uint64_t i, uint64_t j) const {
    uint64_t li, lj;
    const auto l = leaf_at(i, j, li, lj);
    if (l->get_data_type() == get_data_type()) return l->get_element_as_complex(li, lj);
    return element(i, j)->get_element_as_complex(0, 0);
}

namespace {
// Whether m stores (i, j) as its own element: dense storage, or a triangle's stored part.
bool takes_element(const MatrixBase& m, uint64_t i, uint64_t j) {
    if (m.as_bit_view() != nullptr) return false;
    const Structure st = m.get_structure();
    if (st == Structure::DENSE) return true;
    if (st != Structure::TRIANGULAR || m.is_subview()) return false;
    if (m.is_transposed()) std::swap(i, j);
    return cls::stored_diagonal(m) ? j >= i : j > i;
}
}  // namespace

MatrixBase& BlockMatrix::writable_leaf(uint64_t i, uint64_t j, uint64_t& li, uint64_t& lj) {
    if (!plain()) throw std::invalid_argument("assignment to a view of a block matrix (a transpose, window or factor)");
    leaf_at(i, j, li, lj);
    ensure_unique();  // the write gate: this grid's derived values go
    // This grid's own clone of the leaf (a write copies its storage first: no other holder sees it).
    Leaf& leaf = leaves_[block_row_of(i) * block_cols() + block_col_of(j)];
    // A leaf's class and dtype are the grid's storage detail, not the grid's: the value is the
    // grid's dtype's (NumPy's cast), so a leaf of another dtype is converted to it first (0.5 into
    // an int8 leaf of a float64 grid stays 0.5), and a write its class cannot hold as one element
    // (a mirrored kind's mirror, a triangle's or diagonal's structural zero, an identity, a view
    // of bits) makes it dense first, so only (i, j) changes.
    if (leaf->get_data_type() != data_type_)
        leaf = std::shared_ptr<MatrixBase>(convert(*leaf, data_type_, Keep::Structure).release());
    if (!takes_element(*leaf, li, lj)) leaf = std::shared_ptr<MatrixBase>(convert(*leaf, data_type_).release());
    return *leaf;
}

void BlockMatrix::set_element_double(uint64_t i, uint64_t j, double value) {
    uint64_t li, lj;
    writable_leaf(i, j, li, lj).set_element_as_double(li, lj, value);
}

std::unique_ptr<MatrixBase> BlockMatrix::multiply_scalar(double s) const {
    return block::tilewise(*this, [s](const MatrixBase& x) { return x.multiply_scalar(s); });
}
std::unique_ptr<MatrixBase> BlockMatrix::multiply_scalar(int64_t s) const {
    return block::tilewise(*this, [s](const MatrixBase& x) { return x.multiply_scalar(s); });
}
std::unique_ptr<MatrixBase> BlockMatrix::multiply_scalar(std::complex<double> s) const {
    return block::tilewise(*this, [s](const MatrixBase& x) { return x.multiply_scalar(s); });
}

std::unique_ptr<MatrixBase> BlockMatrix::transpose() const {
    const auto g = resolved();
    std::vector<Leaf> leaves;
    for (uint64_t c = 0; c < g->block_cols(); ++c)
        for (uint64_t r = 0; r < g->block_rows(); ++r)
            leaves.push_back(std::shared_ptr<MatrixBase>(g->leaf(r, c)->transpose().release()));
    std::unique_ptr<BlockMatrix> out(new BlockMatrix(Parts{}, g->col_parts_, g->row_parts_, std::move(leaves), data_type_));
    return out;
}

}  // namespace pycauset
