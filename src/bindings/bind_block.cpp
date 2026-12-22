// pycauset.BlockMatrix: the engine's grid class (matrix/BlockMatrix.hpp). Every operation is the
// engine's (MatrixBase's operators and functions); this file adds the grid's own questions.
#include "bindings_common.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "pycauset/math/BlockOps.hpp"
#include "pycauset/matrix/BlockMatrix.hpp"

using pycauset::BlockMatrix;
using pycauset::MatrixBase;

namespace {

uint64_t block_index(int64_t k, uint64_t n, const char* axis, uint64_t rows, uint64_t cols) {
    const int64_t m = static_cast<int64_t>(n);
    if (k < -m || k >= m)
        throw py::index_error(std::string("block ") + axis + " index " + std::to_string(k) + " is out of range of the " +
                              std::to_string(rows) + " x " + std::to_string(cols) + " block grid");
    return static_cast<uint64_t>(k < 0 ? k + m : k);
}

// A partition of one axis that refines `current`: from 0 to its end, increasing, every boundary of
// `current` in it.
std::vector<uint64_t> refinement(const py::object& target, const std::vector<uint64_t>& current, const char* axis) {
    if (target.is_none()) return current;
    const std::string name = std::string(axis) + "_partitions";
    if (!py::isinstance<py::list>(target) && !py::isinstance<py::tuple>(target))
        throw py::type_error(name + " must be a list of integers");
    std::vector<uint64_t> out;
    for (const auto& x : target) {
        if (py::isinstance<py::bool_>(x)) throw py::type_error(name + " must be a list of integers");
        int64_t v;
        try {
            v = py::reinterpret_steal<py::object>(PyNumber_Index(x.ptr())).cast<int64_t>();
        } catch (const py::error_already_set&) {
            throw py::type_error(name + " must be a list of integers");
        }
        if (v < 0) throw py::value_error(name + " must be non-negative");
        out.push_back(static_cast<uint64_t>(v));
    }
    const uint64_t total = current.back();
    if (out.size() < 2) throw py::value_error(name + " must have at least [0, " + std::to_string(total) + "]");
    if (out.front() != 0 || out.back() != total)
        throw py::value_error(name + " must start at 0 and end at " + std::to_string(total));
    if (!std::is_sorted(out.begin(), out.end())) throw py::value_error(name + " must be non-decreasing");
    for (uint64_t b : current)
        if (!std::binary_search(out.begin(), out.end(), b))
            throw py::value_error(name + " must include every current boundary (a refinement)");
    return out;
}

}  // namespace

void bind_block_matrix(py::module_& m) {
    m.def(
        "_zero_block",
        [](uint64_t rows, uint64_t cols) -> std::shared_ptr<MatrixBase> {
            // bool: the dtype every other promotes over, so a 0 in a grid leaves its dtype as the other blocks'.
            return pycauset::block::zero_block(rows, cols, pycauset::DataType::BIT);
        },
        py::arg("rows"), py::arg("cols"), "A zero block (an identity of factor 0, no storage): a 0 in pc.matrix's grid.");
    py::class_<BlockMatrix, MatrixBase, std::shared_ptr<BlockMatrix>>(
        m, "BlockMatrix",
        "A matrix stored as a grid of matrices (its blocks), each of any class and dtype, never "
        "assembled. Block rows share a height, block columns a width; a block may be empty. The "
        "dtype is the promotion of the blocks' dtypes. Every matrix operation takes it; element-wise "
        "operations and products give block matrices, block by block.")
        .def(py::init([](const std::vector<std::vector<std::shared_ptr<MatrixBase>>>& blocks, const py::object& dtype) {
                 const auto dt = dtype.is_none() ? pycauset::DataType::UNKNOWN
                                                 : pycauset::parse_dtype_name(py::str(dtype).cast<std::string>());
                 return std::make_shared<BlockMatrix>(blocks, dt);
             }),
             py::arg("blocks"), py::arg("dtype") = py::none())
        .def_property_readonly("row_partitions", [](const BlockMatrix& b) { return b.resolved()->row_partitions(); },
                               "Boundaries of the block rows: [0, h0, h0 + h1, ..., rows].")
        .def_property_readonly("col_partitions", [](const BlockMatrix& b) { return b.resolved()->col_partitions(); },
                               "Boundaries of the block columns: [0, w0, w0 + w1, ..., cols].")
        .def_property_readonly("block_rows", [](const BlockMatrix& b) { return b.resolved()->block_rows(); })
        .def_property_readonly("block_cols", [](const BlockMatrix& b) { return b.resolved()->block_cols(); })
        .def("get_block",
             [](const BlockMatrix& b, int64_t r, int64_t c) -> std::shared_ptr<MatrixBase> {
                 const auto g = b.resolved();
                 const auto& l = g->leaf(block_index(r, g->block_rows(), "row", g->block_rows(), g->block_cols()),
                                         block_index(c, g->block_cols(), "col", g->block_rows(), g->block_cols()));
                 return std::shared_ptr<MatrixBase>(l->view_clone().release());  // a copy (on write): the grid keeps its own
             },
             py::arg("r"), py::arg("c"), "Block (r, c) (negative indices count from the end).")
        .def("set_block",
             [](BlockMatrix& b, int64_t r, int64_t c, const MatrixBase& block) {
                 b.set_leaf(block_index(r, b.block_rows(), "row", b.block_rows(), b.block_cols()),
                            block_index(c, b.block_cols(), "col", b.block_rows(), b.block_cols()), block);
             },
             py::arg("r"), py::arg("c"), py::arg("block"),
             "Replace block (r, c) by (a copy of) a matrix of its shape.")
        .def("refine_partitions",
             [](const BlockMatrix& b, const py::object& row_partitions, const py::object& col_partitions) {
                 const auto g = b.resolved();
                 const auto rp = refinement(row_partitions, g->row_partitions(), "row");
                 const auto cp = refinement(col_partitions, g->col_partitions(), "col");
                 std::vector<BlockMatrix::Leaf> leaves;
                 for (uint64_t i = 0; i + 1 < rp.size(); ++i)
                     for (uint64_t j = 0; j + 1 < cp.size(); ++j)
                         leaves.push_back(pycauset::block::cut(*g, rp[i], rp[i + 1], cp[j], cp[j + 1]));
                 return std::shared_ptr<BlockMatrix>(BlockMatrix::of_leaves(rp, cp, std::move(leaves), b.get_data_type()).release());
             },
             py::arg("row_partitions") = py::none(), py::arg("col_partitions") = py::none(),
             "The same matrix on a finer grid (each new block a part of one block).");
}
