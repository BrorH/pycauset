#pragma once
// Indexing of matrices and vectors from Python: the entry points bind_matrix.cpp and
// bind_vector.cpp share. The bodies (subscript parsing, dense slicing and assignment, element
// get / set through every view, the __getitem__ / __setitem__ dispatch) are in
// matrix_indexing.cpp, compiled once.
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "bindings_common.hpp"
#include "element_conversion.hpp"
#include "numpy_import.hpp"
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/Doors.hpp"
#include "pycauset/core/MatrixTraits.hpp"
#include "pycauset/core/MemoryPlan.hpp"
#include "pycauset/matrix/MatrixBase.hpp"

namespace pycauset_bindings::indexing {

using namespace pycauset;
using namespace pycauset_bindings::numpy_import;

// An index array's positions, the plan that counts them kept beside them: the key holds both until its call is done
// (the second list of a pair is granted on top of the first).
struct IndexList {
    core::Plan plan;
    core::PoolScratch<uint64_t> at;
};

struct SliceInfo {
    bool is_scalar;
    bool is_array;
    uint64_t index;
    py::ssize_t start;
    py::ssize_t step;
    uint64_t length;
    std::unique_ptr<IndexList> indices;  // (`length` of them; a slice pays one pointer)
};

struct ParsedIndex {
    SliceInfo rows;
    SliceInfo cols;
    // np.ix_(r, c): index arrays of shapes (p, 1) and (1, q), which NumPy broadcasts to the p x q
    // grid of rows r and columns c (M[r][:, c] in one subscript). Two 1-D arrays pair up instead.
    bool outer = false;
    bool paired() const { return rows.is_array && cols.is_array && !outer; }
};

// A subscript: an integer, a slice or an index array along an axis of `dim`; the (rows, cols)
// pair of a matrix key.
SliceInfo slice_from_object(const py::handle& obj, uint64_t dim);
std::optional<uint64_t> integer_key(const py::handle& obj, uint64_t dim);
SliceInfo make_scalar_index(py::ssize_t idx, uint64_t dim);
ParsedIndex parse_matrix_subscript(const py::handle& key, uint64_t rows, uint64_t cols);

// Elements through every view (the class's element rules; element_set_checked refuses a non-finite
// value where the class cannot hold it).
std::string describe(const MatrixBase& mat);
PYCAUSET_DOOR(element) py::object element_get(const MatrixBase& mat, uint64_t i, uint64_t j);
PYCAUSET_DOOR(element) void element_set(MatrixBase& mat, uint64_t i, uint64_t j, const py::object& value);
PYCAUSET_DOOR(element) void element_set_checked(MatrixBase& mat, uint64_t i, uint64_t j, const py::object& value);
std::optional<py::object> pending_product_value(const MatrixBase& mat, uint64_t i, uint64_t j);

// M[key] and M[key] = value for every class; the other operand of a bitwise operator as a matrix.
py::object matrixbase_getitem_dispatch(const MatrixBase& mat, const py::object& key);
py::object matrixbase_getitem_parsed(const MatrixBase& mat, const ParsedIndex& parsed);  // (a key already read)
void matrixbase_setitem_dispatch(MatrixBase& mat, const py::object& key, const py::object& value);
bool assign_row_masked(MatrixBase& row, const py::object& key, const py::object& value);  // (a vector's v[mask] = value)

// Python value -> element type, NumPy assignment semantics: integers must fit (OverflowError
// otherwise, as NumPy 2); floats assigned to integer dtypes truncate toward zero; complex
// values can't go into real dtypes.
template <typename M>
pycauset::element_t<M> element_from_py(const py::object& value) {
    return pycauset_bindings::py_to_element<pycauset::element_t<M>>(value);
}

}  // namespace pycauset_bindings::indexing
