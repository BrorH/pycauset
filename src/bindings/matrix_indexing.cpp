// Indexing of matrices and vectors from Python (declared in matrix_indexing.hpp): subscript
// parsing (integers, slices, index arrays, masks), dense slicing and assignment, element get /
// set through every view, and the MatrixBase __getitem__ / __setitem__ dispatch. One unit:
// bind_matrix.cpp and bind_vector.cpp call it.
#include "matrix_indexing.hpp"

#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/math/ViewValue.hpp"
#include <atomic>
#include <tuple>
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/math/Bitwise.hpp"
#include "pycauset/math/BlockOps.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include <cmath>
#include <limits>
#include "bindings_common.hpp"
#include "element_conversion.hpp"
#include "scalar_args.hpp"
#include "pycauset/math/Reductions.hpp"
#include <vector>


#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/core/Float16.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/IdentityMatrix.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"

#include "pycauset/vector/DenseVector.hpp"
#include "pycauset/vector/VectorBase.hpp"

#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/math/Gather.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/core/BufferPool.hpp"


#include <bit>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

#include "numpy_import.hpp"
#include "pycauset/order/RelationMatrix.hpp"

namespace pycauset_bindings::indexing {

using namespace pycauset;
using namespace pycauset_bindings::numpy_import;

using pycauset_bindings::coerce_bit_value;

inline SliceInfo make_scalar_index(py::ssize_t idx, uint64_t dim) {
    if (idx < 0) {
        idx += static_cast<py::ssize_t>(dim);
    }
    if (idx < 0 || idx >= static_cast<py::ssize_t>(dim)) {
        throw py::index_error("Index out of bounds");
    }
    return SliceInfo{true, false, static_cast<uint64_t>(idx), 0, 1, 1, {}};
}

inline SliceInfo make_full_slice(uint64_t dim) {
    return SliceInfo{false, false, 0, 0, 1, dim, {}};
}

// Positions of a 1-D integer index array of one integer type I, read in place (`stride` bytes
// apart): negative positions count from the end; out of range raises IndexError, a uint64 of
// 2^63 or more too (it is out of range of every axis).
template <typename I>
inline void index_positions(const char* p, py::ssize_t n, py::ssize_t stride, uint64_t dim, uint64_t* out) {
    for (py::ssize_t k = 0; k < n; ++k) {
        I v;
        std::memcpy(&v, p + k * stride, sizeof(I));
        if constexpr (pycauset::rules::Rules<I>::kind == pycauset::rules::Kind::Unsigned) {
            if (static_cast<uint64_t>(v) >= dim) throw py::index_error("Index out of bounds");
            out[k] = static_cast<uint64_t>(v);
        } else {
            int64_t x = static_cast<int64_t>(v);
            if (x < 0) x += static_cast<int64_t>(dim);
            if (x < 0 || static_cast<uint64_t>(x) >= dim) throw py::index_error("Index out of bounds");
            out[k] = static_cast<uint64_t>(x);
        }
    }
}

// A NumPy index array (ndim >= 1) as positions, read in place in its own dtype and strides: it
// was converted to a C-ordered int64 array and read through the buffer protocol (~1.5 us of a
// 4 us A[idx, :3]). A non-native byte order is swapped within its kind first (astype to the
// native order: a big-endian uint64 of 2^63 or more stays out of range, where a cast to int64
// wrapped it negative and counted it from the end).
inline SliceInfo array_slice(py::array arr, uint64_t dim) {
    const char kind = arr.dtype().kind();
    if (kind == 'b') {
        // IndexError, NumPy's type (its result would have another number of dimensions).
        if (arr.ndim() != 1) throw py::index_error("a boolean index array on one axis must be 1-D (a 2-D mask indexes the whole matrix)");
        if (static_cast<uint64_t>(arr.shape(0)) != dim) throw py::index_error("Boolean index length must match dimension length");
        const char* p = static_cast<const char*>(arr.data());
        const py::ssize_t n = arr.shape(0), st = arr.strides(0);
        // A count, then the positions without a branch per element (a branch and push_back per
        // element: a 10^7 mask with one True took 8.7 ms, NumPy 1.3).
        uint64_t count = 0;
        if (st == 1) {
            const auto* __restrict q = reinterpret_cast<const uint8_t*>(p);  // the count vectorizes
            for (py::ssize_t i = 0; i < n; ++i) count += q[i] != 0;
        } else {
            for (py::ssize_t i = 0; i < n; ++i) count += p[i * st] != 0;
        }
        std::vector<uint64_t> indices(static_cast<size_t>(count) + 1);  // +1: the last write lands past the end
        uint64_t* out = indices.data();
        uint64_t c = 0;
        for (py::ssize_t i = 0; i < n; ++i) {
            out[c] = static_cast<uint64_t>(i);
            c += p[i * st] != 0;
        }
        indices.resize(static_cast<size_t>(count));
        return SliceInfo{false, true, 0, 0, 1, count, std::move(indices)};
    }
    // Only integer arrays index (a float array was truncated), as in NumPy.
    if (kind != 'i' && kind != 'u') throw py::index_error("arrays used as indices must be of integer (or boolean) type");
    if (arr.ndim() != 1)  // NumPy's result would have one more dimension: select rows, then columns
        throw py::index_error("index arrays must be 1-D (matrices are 2-D and vectors 1-D; select rows, then columns: M[r][:, c])");
    const char order = arr.dtype().byteorder();
    if (order == '>' || (order == '<' && std::endian::native != std::endian::little)) {
        arr = py::array(arr.attr("astype")(arr.dtype().attr("newbyteorder")("=")));
    }
    const py::ssize_t n = arr.shape(0), st = arr.strides(0);
    const char* p = static_cast<const char*>(arr.data());
    std::vector<uint64_t> indices(static_cast<size_t>(n));
    uint64_t* out = indices.data();
    const bool u = kind == 'u';
    switch (arr.dtype().itemsize()) {
        case 1: u ? index_positions<uint8_t>(p, n, st, dim, out) : index_positions<int8_t>(p, n, st, dim, out); break;
        case 2: u ? index_positions<uint16_t>(p, n, st, dim, out) : index_positions<int16_t>(p, n, st, dim, out); break;
        case 4: u ? index_positions<uint32_t>(p, n, st, dim, out) : index_positions<int32_t>(p, n, st, dim, out); break;
        case 8: u ? index_positions<uint64_t>(p, n, st, dim, out) : index_positions<int64_t>(p, n, st, dim, out); break;
        default: throw py::index_error("arrays used as indices must be of integer (or boolean) type");
    }
    return SliceInfo{false, true, 0, 0, 1, static_cast<uint64_t>(n), std::move(indices)};
}

// A list or tuple of exact Python ints, read in place (PySequence_Fast's items): through
// numpy.asarray a list key cost ~1 us more than the same array. Nullopt for anything else (bools,
// nested lists, NumPy scalars, an int beyond 64 bits): numpy.asarray then, which gives NumPy's
// reading and errors.
inline std::optional<SliceInfo> int_list_slice(const py::handle& obj, uint64_t dim) {
    PyObject* seq = obj.ptr();  // a list or a tuple: PySequence_Fast returns it as is
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    PyObject** items = PySequence_Fast_ITEMS(seq);
    std::vector<uint64_t> indices(static_cast<size_t>(n));
    for (Py_ssize_t k = 0; k < n; ++k) {
        if (!PyLong_CheckExact(items[k])) return std::nullopt;
        int overflow = 0;
        long long v = PyLong_AsLongLongAndOverflow(items[k], &overflow);
        if (overflow) return std::nullopt;
        if (v < 0) v += static_cast<long long>(dim);
        if (v < 0 || static_cast<uint64_t>(v) >= dim) throw py::index_error("Index out of bounds");
        indices[static_cast<size_t>(k)] = static_cast<uint64_t>(v);
    }
    return SliceInfo{false, true, 0, 0, 1, static_cast<uint64_t>(n), std::move(indices)};
}

SliceInfo slice_from_object(const py::handle& obj, uint64_t dim) {
    // A bool is an int in Python, so A[True, 0] read A[1, 0]. NumPy reads a
    // bool scalar as a 0-d mask (a new axis), which a 2-D matrix has no room for.
    const bool is_array = py::isinstance<py::array>(obj);
    const int ndim = is_array ? static_cast<int>(py::reinterpret_borrow<py::array>(obj).ndim()) : -1;
    if (PyBool_Check(obj.ptr()) || (ndim == 0 && py::reinterpret_borrow<py::array>(obj).dtype().kind() == 'b')) {
        throw py::index_error("boolean scalar indices are not supported (use a boolean array of the axis length)");
    }
    if (ndim > 0) return array_slice(py::reinterpret_borrow<py::array>(obj), dim);
    if (py::isinstance<py::int_>(obj)) {
        // An int beyond ssize_t is out of range: IndexError, as NumPy (it was pybind's cast
        // RuntimeError).
        const py::ssize_t idx = PyNumber_AsSsize_t(obj.ptr(), PyExc_IndexError);
        if (idx == -1 && PyErr_Occurred()) throw py::error_already_set();
        return make_scalar_index(idx, dim);
    }
    // NumPy integer scalars index like ints (they implement __index__; bool does not count).
    if (!PyBool_Check(obj.ptr()) && !is_array && PyIndex_Check(obj.ptr())) {
        const py::ssize_t idx = PyNumber_AsSsize_t(obj.ptr(), PyExc_IndexError);
        if (idx == -1 && PyErr_Occurred()) throw py::error_already_set();
        return make_scalar_index(idx, dim);
    }
    // A 0-d integer array is an int (A[np.array(1), 2]).
    if (ndim == 0) {
        const char kind = py::reinterpret_borrow<py::array>(obj).dtype().kind();
        if (kind != 'i' && kind != 'u') throw py::index_error("arrays used as indices must be of integer (or boolean) type");
        const py::ssize_t idx = PyNumber_AsSsize_t(obj.ptr(), PyExc_IndexError);
        if (idx == -1 && PyErr_Occurred()) throw py::error_already_set();
        return make_scalar_index(idx, dim);
    }
    // A Python list is an index array, as in NumPy (m[[0, 2], :]); [] is an empty integer one.
    // So is a tuple inside a key (M[(0, 1), (1, 2)]) and a PyCauset vector (an integer one, or a
    // bool mask), as NumPy takes arrays.
    const bool sequence = PyList_Check(obj.ptr()) || PyTuple_Check(obj.ptr());
    // A range is an integer array too, as NumPy reads it (v[range(3)]).
    // (int64 also for an empty range, which numpy.asarray makes float64.)
    if (PyRange_Check(obj.ptr()))
        return slice_from_object(py::array(py::module_::import("numpy").attr("asarray")(obj, "int64")), dim);
    // A PyCauset bool vector: its set positions by the index tool (math/Gather.hpp), read where it
    // is (no NumPy copy of it).
    if (is_vector_object(obj)) {
        auto v = obj.cast<std::shared_ptr<VectorBase>>();
        if (v->get_data_type() == DataType::BIT) {
            if (v->size() != dim) throw py::index_error("Boolean index length must match dimension length");
            std::shared_ptr<const MatrixBase> row(pycauset::as_row_matrix(*v).release());
            const auto pos = without_gil({row.get()}, [&] { return pycauset::index_positions(*row, pycauset::IndexForm::Pairs); });
            const auto cols = pos.col_positions();
            return SliceInfo{false, true, 0, 0, 1, pos.count, std::vector<uint64_t>(cols.begin(), cols.end())};
        }
    }
    if (sequence || is_vector_object(obj)) {
        if (sequence && py::len(obj) == 0) return SliceInfo{false, true, 0, 0, 1, 0, {}};
        if (sequence)
            if (auto s = int_list_slice(obj, dim)) return std::move(*s);
        // numpy.asarray, not array::ensure: a ragged list ([0, [1]]) fails to convert, ensure
        // swallows NumPy's error and returns a null array (a segfault); asarray raises it.
        return slice_from_object(py::array(py::module_::import("numpy").attr("asarray")(obj)), dim);
    }
    if (py::isinstance<py::slice>(obj)) {
        py::slice s = obj.cast<py::slice>();
        py::ssize_t start, stop, step, slicelength;
        if (!s.compute(static_cast<py::ssize_t>(dim), &start, &stop, &step, &slicelength)) {
            // Python's own error (slice(1.0, 3): TypeError, as NumPy).
            if (PyErr_Occurred()) throw py::error_already_set();
            throw py::value_error("Invalid slice");
        }
        return SliceInfo{false, false, 0, start, step, static_cast<uint64_t>(slicelength), {}};
    }
    if (py::isinstance<py::ellipsis>(obj)) {
        return make_full_slice(dim);
    }
    if (obj.is_none()) {
        throw py::index_error("newaxis (None) would add a dimension: matrices are 2-D and vectors 1-D");
    }
    if (py::isinstance(obj, PYCAUSET_PY_ONCE(py::module_::import("numpy").attr("bool_"))))  // np.True_, as True
        throw py::index_error("boolean scalar indices are not supported (use a boolean array of the axis length)");
    throw py::index_error("only integers, slices (`:`), ellipsis (`...`) and integer or boolean arrays are valid indices");
}

ParsedIndex parse_matrix_subscript(const py::handle& key, uint64_t rows, uint64_t cols) {
    // Normalize to exactly two entries (row, col). Ellipsis expands to full slices: a real
    // slice(None) object (pybind11's default py::slice() is a null handle, so `m[...]` raised).
    const auto full = [] { return py::reinterpret_steal<py::object>(PySlice_New(nullptr, nullptr, nullptr)); };
    py::object first;
    py::object second;

    if (py::isinstance<py::ellipsis>(key)) {
        first = full();
        second = full();
    } else if (py::isinstance<py::tuple>(key)) {
        // Only a tuple is a multi-axis key. A list is an index array on axis 0, as in NumPy
        // (A[[0, 2]] is not the element A[0, 2]). One ellipsis at most, standing for the missing
        // axes (none, one or two) where it is, as NumPy's (M[1, ..., 2] is M[1, 2], M[..., ...]
        // is an error); without one the missing axes are trailing.
        py::sequence seq = key.cast<py::sequence>();
        std::vector<py::object> items;
        size_t at = static_cast<size_t>(-1);
        for (size_t i = 0; i < seq.size(); ++i) {
            py::object item = seq[i];
            if (py::isinstance<py::ellipsis>(item)) {
                if (at != static_cast<size_t>(-1)) throw py::index_error("an index can only have a single ellipsis ('...')");
                at = items.size();
                continue;
            }
            items.push_back(std::move(item));
        }
        if (items.size() > 2) throw py::index_error("too many indices for a matrix: it is 2-dimensional");
        if (at == static_cast<size_t>(-1)) at = items.size();
        while (items.size() < 2) items.insert(items.begin() + static_cast<std::ptrdiff_t>(at), full());
        first = items[0];
        second = items[1];
    } else {
        // Any other key indexes the rows, every column (A[0], A[[0, 2]], A[1:3]), as in NumPy
        // (A[0] raised).
        first = py::reinterpret_borrow<py::object>(key);
        second = full();
    }
    // np.ix_(r, c) (or any (p, 1) and (1, q) integer arrays): the grid of rows r and columns c.
    if (py::isinstance<py::array>(first) && py::isinstance<py::array>(second)) {
        const auto a = py::reinterpret_borrow<py::array>(first), b = py::reinterpret_borrow<py::array>(second);
        if (a.ndim() == 2 && b.ndim() == 2 && a.shape(1) == 1 && b.shape(0) == 1 && a.dtype().kind() != 'b' &&
            b.dtype().kind() != 'b') {
            ParsedIndex out{slice_from_object(a.attr("reshape")(-1), rows), slice_from_object(b.attr("reshape")(-1), cols)};
            out.outer = true;
            return out;
        }
    }
    SliceInfo r = slice_from_object(first, rows);
    SliceInfo c = slice_from_object(second, cols);
    return ParsedIndex{r, c};
}

inline uint64_t slice_length(const SliceInfo& s) {
    return s.is_scalar ? 1 : s.length;
}

inline std::pair<uint64_t, uint64_t> slice_shape(const SliceInfo& r, const SliceInfo& c) {
    uint64_t out_r = slice_length(r);
    uint64_t out_c = slice_length(c);
    return {out_r, out_c};
}

// The LoopRunner of math/Gather.hpp: the GIL released around a kernel loop of 2^18 elements or
// more (a release and re-acquire cost more than a small loop), so other Python threads run. The
// loop touches only raw pointers, which the kernel took with the GIL held (with ensure_unique and
// the storage pins): nothing in it reads an engine object another thread could change.
inline void release_gil_if_large(uint64_t work, void (*loop)(const void*), const void* ctx) {
    if (work >= (uint64_t{1} << 18)) {
        released_and_watched(static_cast<double>(work), [&] { loop(ctx); });
    } else {
        loop(ctx);
    }
}

// The positions an axis selects, in order.
std::vector<uint64_t> slice_positions(const SliceInfo& s) {
    if (s.is_scalar) return {s.index};
    if (s.is_array) return s.indices;
    std::vector<uint64_t> out(s.length);
    for (uint64_t k = 0; k < s.length; ++k) out[k] = static_cast<uint64_t>(s.start + static_cast<py::ssize_t>(k) * s.step);
    return out;
}

// A 2-D selection (no integer axis, not two paired arrays) of a dense matrix: a window (unit
// steps, no index array) is a view of the same storage; anything else is a copy of the stored
// values (math/Gather.hpp: rows copied whole or gathered, a transposed source read in tiles,
// bits a word at a time) that keeps the source's factor and conjugation (B[[0, 1]] of B = A * 2 is
// 2 A[[0, 1]]). Element by element through get() / set(), B[idx] of a 200 x 200 float64 took
// 127 us (NumPy 3.6).
template <typename T>
inline std::shared_ptr<MatrixBase> slice_dense_matrix(const DenseMatrix<T>& mat, const SliceInfo& r, const SliceInfo& c) {
    (void)mat.require_mapper();  // a window of a closed matrix had no storage
    // DenseMatrix<bool> (DenseBitMatrix) does not support the mapper/view-offset constructor.
    // Guard the view path at compile time so the bool instantiation still compiles.
    if constexpr (!pycauset::rules::Rules<T>::is_bool) {
        const bool can_view = !r.is_array && !c.is_array && r.step == 1 && c.step == 1;
        if (can_view) {
            const uint64_t logical_rows = mat.is_transposed() ? slice_length(c) : slice_length(r);
            const uint64_t logical_cols = mat.is_transposed() ? slice_length(r) : slice_length(c);

            const uint64_t row_start = r.is_scalar ? r.index : static_cast<uint64_t>(r.start);
            const uint64_t col_start = c.is_scalar ? c.index : static_cast<uint64_t>(c.start);
            const uint64_t base_row_offset = mat.row_offset() + (mat.is_transposed() ? col_start : row_start);
            const uint64_t base_col_offset = mat.col_offset() + (mat.is_transposed() ? row_start : col_start);

            return std::make_shared<DenseMatrix<T>>(logical_rows,
                                                    logical_cols,
                                                    mat.shared_mapper(),
                                                    mat.base_rows(),
                                                    mat.base_cols(),
                                                    base_row_offset,
                                                    base_col_offset,
                                                    mat.get_seed(),
                                                    mat.get_scalar(),
                                                    mat.is_transposed(),
                                                    mat.is_conjugated());
        }
    }
    // Slices with a step (A[::2], A[::-1, ::3]): the copy is pending, read where it is used (A15).
    if (!r.is_array && !c.is_array && !r.is_scalar && !c.is_scalar)
        if (auto lazy = pycauset::lazy_selection(mat, {static_cast<uint64_t>(r.start), r.step, r.length},
                                                 {static_cast<uint64_t>(c.start), c.step, c.length}))
            return std::shared_ptr<MatrixBase>(lazy.release());
    const auto rows = slice_positions(r), cols = slice_positions(c);
    auto out = pycauset::gather_dense(mat, rows, cols, release_gil_if_large);
    if (!out) throw std::logic_error("gather_dense did not read a dense matrix");
    return std::shared_ptr<MatrixBase>(out.release());
}

template <typename T>
inline void maybe_warn_assignment_cast(const py::dtype& src_dtype) {
    constexpr bool kComplexHalf = !NumpyWire<T>::exists;  // no NumPy dtype: always a cast
    const py::dtype target_dtype = NumpyWire<T>::dtype();
    if (!kComplexHalf && src_dtype.equal(target_dtype)) {
        return;
    }

    const auto src_name = py::str(static_cast<py::object>(src_dtype)).cast<std::string>();
    const auto tgt_name = kComplexHalf ? std::string("complex_float16")
                                       : py::str(static_cast<py::object>(target_dtype)).cast<std::string>();
    std::string msg = "pycauset assignment: casting RHS from ";
    msg += src_name;
    msg += " to ";
    msg += tgt_name;
    warn_with_category(msg, "PyCausetDTypeWarning");

    if constexpr (pycauset::rules::Rules<T>::is_int) {
        const py::ssize_t src_size = src_dtype.itemsize();
        const py::ssize_t tgt_size = static_cast<py::ssize_t>(sizeof(T));
        const char kind = src_dtype.kind();
        if (kind == 'f' || src_size > tgt_size) {
            std::string risk = "pycauset assignment: possible overflow when casting from ";
            risk += src_name;
            risk += " to ";
            risk += tgt_name;
            warn_with_category(risk, "PyCausetOverflowRiskWarning");
        }
    }
}

template <typename T>
struct AssignmentValue {
    bool is_scalar = true;
    T scalar{};
    std::shared_ptr<DenseMatrix<T>> mat;  // a 1-D value is stored 1 x n
    uint64_t rows = 1;
    uint64_t cols = 1;
    int ndim = 0;
    bool as_column = false;  // a 1-D value filling a column target: rows = n, cols = 1
};

template <typename T>
inline AssignmentValue<T> normalize_assignment_value(const py::object& value_in) {
    AssignmentValue<T> out;
    py::object value = value_in;
    // Sequences and pycauset objects are array-likes, as in NumPy (they were rejected).
    // Python values (lists, tuples) convert element by element with the element setter's
    // rules; arrays cast as NumPy's unsafe astype.
    const bool python_seq = py::isinstance<py::list>(value) || py::isinstance<py::tuple>(value);
    // A matrix of the target's dtype: the engine's typed copy (its view applied), not an export to
    // NumPy (an extra n^2 copy, refused by the export guard for a large right-hand side).
    // Other dtypes go through NumPy below: its casting rules and warning are NumPy's.
    if (is_matrix_object(value)) {
        const auto& src = value.cast<const pycauset::MatrixBase&>();
        if (src.get_data_type() == MatrixTraits<T>::data_type) {
            auto dense = std::shared_ptr<MatrixBase>(pycauset::convert(src, src.get_data_type()).release());
            auto typed = std::dynamic_pointer_cast<DenseMatrix<T>>(dense);
            if (typed && pycauset::is_plain(*typed) && typed->rows() == typed->base_rows() &&
                typed->cols() == typed->base_cols()) {
                out.is_scalar = false;
                out.rows = typed->rows();
                out.cols = typed->cols();
                out.ndim = 2;
                out.mat = std::move(typed);
                return out;
            }
        }
    }
    if (python_seq || is_matrix_object(value) || is_vector_object(value)) {
        py::module_ np = py::module_::import("numpy");
        py::array arr = np.attr("asarray")(value);
        if (python_seq) {
            if (arr.ndim() > 2) throw py::value_error("Assignment array rank must be 0, 1, or 2");
            const uint64_t rows = arr.ndim() == 2 ? static_cast<uint64_t>(arr.shape(0)) : 1;
            const uint64_t cols = arr.ndim() == 2 ? static_cast<uint64_t>(arr.shape(1))
                                                  : (arr.ndim() == 1 ? static_cast<uint64_t>(arr.shape(0)) : 1);
            py::list flat = np.attr("asarray")(value, py::arg("dtype") = "object").attr("ravel")().attr("tolist")();
            auto m = std::make_shared<DenseMatrix<T>>(rows, cols);
            for (uint64_t k = 0; k < rows * cols; ++k) m->set(k / cols, k % cols, py_to_element<T>(flat[k]));
            if (arr.ndim() == 0) {
                out.scalar = m->get(0, 0);
                return out;
            }
            out.is_scalar = false;
            out.mat = std::move(m);
            out.rows = rows;
            out.cols = cols;
            out.ndim = static_cast<int>(arr.ndim());
            return out;
        }
        value = arr;
    }

    if (py::isinstance<py::array>(value)) {
        py::array arr = py::array::ensure(value);
        const py::dtype src_dtype = arr.dtype();
        auto buf = arr.request();
        if (buf.ndim == 0) {
            // The 0-d array itself to the element rules (they cast it as NumPy does: 300. into int8
            // is 44, nan into int32 -2**31); through .item() it was a Python float, refused.
            maybe_warn_assignment_cast<T>(src_dtype);
            out.scalar = py_to_element<T>(value);
            out.is_scalar = true;
            return out;
        }
        if (buf.ndim == 1 || buf.ndim == 2) {
            const uint64_t rows = (buf.ndim == 1) ? 1 : static_cast<uint64_t>(buf.shape[0]);
            const uint64_t cols = (buf.ndim == 1) ? static_cast<uint64_t>(buf.shape[0]) : static_cast<uint64_t>(buf.shape[1]);
            // NumPy casts the array (forcecast: its unsafe astype) into the element's wire type.
            using Wire = typename NumpyWire<T>::type;
            const py::object wire_src = NumpyWire<T>::array(arr);
            py::array_t<Wire, py::array::c_style | py::array::forcecast> arr_t = py::array_t<Wire, py::array::c_style | py::array::forcecast>::ensure(wire_src);
            if (!arr_t) {
                throw py::type_error("Assignment array dtype is not convertible to target matrix dtype");
            }
            maybe_warn_assignment_cast<T>(src_dtype);
            auto converted = arr_t.request();
            const Wire* src = static_cast<const Wire*>(converted.ptr);  // C-ordered (c_style)
            std::shared_ptr<DenseMatrix<T>> m;
            if constexpr (pycauset::rules::Rules<T>::is_bool) {
                // Packed 64 at a time (set() per bit: a 500 x 2000 value 11 ms, NumPy's write 0.06).
                m = std::make_shared<DenseMatrix<T>>(rows, cols);
                pack_bools(src, static_cast<ptrdiff_t>(cols), 1, rows, cols, m->data(), m->stride_bytes() / 8);
            } else {
                // Straight into new storage (set() per element was a copy-on-write check and a
                // storage-version bump each, 13 ns).
                {
                    UninitializedStorage u;  // every element is written below
                    m = std::make_shared<DenseMatrix<T>>(rows, cols, std::string());
                }
                T* dst = m->data();
                if constexpr (NumpyWire<T>::direct) {
                    if (rows * cols > 0) std::memcpy(dst, src, rows * cols * sizeof(T));
                } else {
                    for (uint64_t k = 0; k < rows * cols; ++k) dst[k] = NumpyWire<T>::from(src[k]);
                }
            }
            out.is_scalar = false;
            out.mat = std::move(m);
            out.rows = rows;
            out.cols = cols;
            out.ndim = static_cast<int>(buf.ndim);
            return out;
        }
        throw py::value_error("Assignment array rank must be 0, 1, or 2");
    }

    out.scalar = py_to_element<T>(value);  // the element setter's conversion
    out.is_scalar = true;
    return out;
}

template <typename T>
inline bool can_broadcast_to(uint64_t target_rows, uint64_t target_cols, const AssignmentValue<T>& v) {
    if (v.is_scalar) {
        return true;
    }
    const bool rows_ok = (v.rows == target_rows) || (v.rows == 1);
    const bool cols_ok = (v.cols == target_cols) || (v.cols == 1);
    return rows_ok && cols_ok;
}

// Two paired index arrays pick this many elements: equal lengths, or one of length 1 repeated.
inline uint64_t paired_length(uint64_t len_r, uint64_t len_c) {
    if (len_r == len_c) return len_r;
    if (len_r == 1) return len_c;
    if (len_c == 1) return len_r;
    throw py::index_error("shape mismatch: indexing arrays could not be broadcast together with shapes (" +
                          std::to_string(len_r) + ",) (" + std::to_string(len_c) + ",)");  // NumPy's error
}

template <typename T>
inline py::object dense_getitem(const DenseMatrix<T>& mat, const ParsedIndex& parsed) {  // not both scalar (the dispatch reads those)
    const SliceInfo& r = parsed.rows;
    const SliceInfo& c = parsed.cols;
    // NumPy drops an integer-indexed axis (M[0, :] and M[:, 0] are 1-D), and paired index
    // arrays pick elements (M[[0, 1], [2, 1]] is 1-D): the result is a vector of the stored
    // values with the view kept (an integer factor folded in: the vector element readers take
    // none), in one pass (math/Gather.hpp; M[i] of a row-major matrix is one memcpy).
    const bool paired = parsed.paired();
    if (!paired && !r.is_scalar && !c.is_scalar) return py::cast(slice_dense_matrix(mat, r, c));
    (void)mat.require_mapper();  // a closed matrix has no storage
    // One integer axis and a slice on the other: a strided copy, no position list.
    if (!paired && r.is_scalar != c.is_scalar && !(r.is_scalar ? c.is_array : r.is_array)) {
        const SliceInfo& s = r.is_scalar ? c : r;
        if (auto v = pycauset::gather_dense_line(mat, r.is_scalar, r.is_scalar ? r.index : c.index, s.start, s.step,
                                                 slice_length(s), release_gil_if_large))
            return py::cast(std::shared_ptr<VectorBase>(v.release()));
    }
    const uint64_t count = paired ? paired_length(slice_length(r), slice_length(c)) : r.is_scalar ? slice_length(c) : slice_length(r);
    const auto rows = slice_positions(r), cols = slice_positions(c);
    auto v = pycauset::gather_dense_points(mat, rows, cols, count, release_gil_if_large);
    if (!v) throw std::logic_error("gather_dense_points did not read a dense matrix");
    return py::cast(std::shared_ptr<VectorBase>(v.release()));
}

// mat[rows, cols] = value for a dense matrix whose view is folded (the dispatch folds it, as every
// write): the value converted and its broadcast checked as NumPy's, then one pass over the
// storage (math/Gather.hpp scatter_dense: ensure_unique once, then pointer writes). Element by
// element through set() (a copy-on-write check and a version bump each), B[idx] = 1.0 of a
// 200 x 200 float64 took 82 us (NumPy 3). Grid targets rows x cols, or with `paired` the
// positions (rows[k], cols[k]); `row_scalar` / `col_scalar`: that axis is an integer (NumPy's
// target is 1-D then).
template <typename T>
inline void dense_assign(DenseMatrix<T>& mat, pycauset::Positions rows, pycauset::Positions cols, bool paired, bool row_scalar,
                         bool col_scalar, const py::object& value, uint64_t col_start = 0, uint64_t col_run = 0) {
    const uint64_t ncols = col_run ? col_run : cols.size();  // col_run: the columns col_start ... (no list)
    AssignmentValue<T> vinfo = normalize_assignment_value<T>(value);
    // NumPy's target shape drops an integer axis: A[:, 0] and A[[0, 1], 1] are 1-D. A 1-D value
    // (or a (1, n) one) fills it along that axis; an (n, 1) value does not broadcast into (n,).
    if (!vinfo.is_scalar && row_scalar != col_scalar) {
        const uint64_t target = row_scalar ? ncols : rows.size();
        if (vinfo.ndim == 2 && vinfo.rows != 1) {
            throw py::value_error("could not broadcast input array from shape (" + std::to_string(vinfo.rows) + "," +
                                  std::to_string(vinfo.cols) + ") into shape (" + std::to_string(target) + ",)");
        }
        if (col_scalar) {  // a column target: the 1-D value runs down it
            vinfo.as_column = true;
            vinfo.rows = vinfo.cols;
            vinfo.cols = 1;
        }
    }
    const uint64_t out_r = paired ? 1 : rows.size();
    const uint64_t out_c = paired ? paired_length(rows.size(), cols.size()) : ncols;
    if (!can_broadcast_to(out_r, out_c, vinfo)) throw py::value_error("Right-hand side cannot broadcast to the indexed slice");
    pycauset::ScatterValues values;
    values.matrix = vinfo.is_scalar ? nullptr : vinfo.mat.get();
    values.scalar = vinfo.is_scalar ? static_cast<const void*>(&vinfo.scalar) : nullptr;
    values.as_column = vinfo.as_column;
    const bool done = col_run ? pycauset::scatter_dense_run(mat, rows, col_start, col_run, values)
                              : pycauset::scatter_dense(mat, rows, cols, paired, values);  // the GIL held: Gather.hpp
    if (!done)
        throw std::logic_error("scatter_dense did not write a dense matrix");
}

template <typename T>
inline void dense_setitem(DenseMatrix<T>& mat, const ParsedIndex& parsed, const py::object& value) {  // not both scalar
    const SliceInfo& r = parsed.rows;
    const SliceInfo& c = parsed.cols;
    // Unit-step columns go as a run, without a list of their positions (a list of every column of
    // a long row made v[:] = 1 of 4M int8 elements 40x NumPy).
    if (!c.is_scalar && !c.is_array && c.step == 1 && c.length > 0 && !r.is_array) {
        const auto rows = slice_positions(r);
        dense_assign(mat, rows, pycauset::Positions(), false, r.is_scalar, false, value, static_cast<uint64_t>(c.start),
                     c.length);
        return;
    }
    // A long strided column slice: its positions in pooled scratch (a fresh list of 10^6 / 2
    // positions page-faulted on every call: v[::2] = w of 10^6 int8 1.7 ms, NumPy 0.15).
    if (!c.is_scalar && !c.is_array && c.length >= (uint64_t{1} << 14)) {
        const auto rows = slice_positions(r);
        pycauset::core::PoolScratch<uint64_t> buf(c.length);
        uint64_t* out = buf.get();
        const py::ssize_t start = c.start, step = c.step;
        pycauset::ParallelForRange(0, c.length, [out, start, step](size_t k0, size_t k1) {
            for (size_t k = k0; k < k1; ++k) out[k] = static_cast<uint64_t>(start + static_cast<py::ssize_t>(k) * step);
        });
        dense_assign(mat, rows, pycauset::Positions(out, c.length), false, r.is_scalar, false, value);
        return;
    }
    const auto rows = slice_positions(r), cols = slice_positions(c);
    dense_assign(mat, rows, cols, parsed.paired(), r.is_scalar, c.is_scalar, value);
}


// ---------------------------------------------------------------------------------------
// Generic (all dtypes, all structures) element access for the structure classes.
// ---------------------------------------------------------------------------------------
std::string describe(const MatrixBase& mat) {
    return std::string(pycauset::structure_name(mat.get_structure())) + " matrix of dtype " +
           pycauset::dtype_name(mat.get_data_type());
}

using pycauset::is_complex_dtype;
using pycauset::is_real_float_dtype;


// Reads one element as the matching Python scalar. Floats and complex go through the
// view-aware readers (scale factor, conjugation); integers and bits are read exactly.
py::object element_get(const MatrixBase& mat, uint64_t i, uint64_t j) {
    mat.require_open();  // a structural zero reads no storage
    if (const auto* g = pycauset::block::grid_of(mat))  // in the grid's dtype, from its leaf
        return element_get(*g->element(i, j), 0, 0);
    const DataType dt = mat.get_data_type();
    if (is_complex_dtype(dt)) return py::cast(mat.get_element_as_complex(i, j));
    if (is_real_float_dtype(dt)) return py::float_(mat.get_element_as_double(i, j));
    const bool scaled = mat.get_scalar() != std::complex<double>(1.0, 0.0);
    if (scaled && !pycauset::scalar::is_exact_int_factor(mat.get_scalar())) {
        throw std::logic_error("integer matrix carries a non-integer scale factor");
    }
    const int64_t k = static_cast<int64_t>(mat.get_scalar().real());
    return pycauset::visit_matrix(mat, [&](const auto& typed) -> py::object {
        using E = element_of_t<std::decay_t<decltype(typed)>>;
        const E v = scaled ? pycauset::scalar::wrap_scale(typed.get(i, j), k) : typed.get(i, j);
        if constexpr (pycauset::rules::Rules<E>::is_float) throw std::logic_error("unreachable: non-integer dtype in the exact read path");
        else return element_to_py(v);
    });
}

// One element's value through the view (the one view rule, ViewValue.hpp), in the element
// type: exact wrapping for integer factors.
template <typename M>
auto viewed_element(const M& typed, uint64_t i, uint64_t j, std::complex<double> s, bool conj) {
    using E = element_of_t<M>;
    using R = pycauset::rules::Rules<E>;
    if constexpr (R::is_int) {
        return pycauset::scalar::wrap_scale(typed.get(i, j), static_cast<int64_t>(s.real()));
    } else {
        std::complex<double> z = pycauset::view_value(typed.get(i, j), s, R::is_complex && conj);
        // A Hermitian (skew-Hermitian) diagonal as the view reads it: real (imaginary) under a
        // real factor, `2 * H` with inf on it reads inf + 0j where the complex product gives
        // inf + nan j, which the class would refuse when a write folds the view.
        const auto st = typed.get_structure();
        if (i == j && (st == pycauset::Structure::HERMITIAN || st == pycauset::Structure::SKEW_HERMITIAN))
            z = pycauset::hermitian_diagonal(z, s, st == pycauset::Structure::SKEW_HERMITIAN);
        return R::from_complex(z);
    }
}

// Before writing into a view that carries a scale factor or conjugation, fold the view into
// private storage so a write reads back exactly what was written: every stored
// element is rewritten with its viewed value and the view is cleared. Conjugation of real
// values is a no-op flag and is just cleared (writing to `v.conj()` of an int / bool object
// raised).
inline void fold_value_view_for_write(MatrixBase& mat) {
    using S = pycauset::Structure;
    const auto st = mat.get_structure();
    // Every write starts here: an identity is read-only whatever its factor (a plain one raised
    // the engine's RuntimeError, a scaled one this TypeError).
    if (st == S::IDENTITY) throw py::type_error(describe(mat) + " is read-only");
    const std::complex<double> s = mat.get_scalar();
    const bool conj = mat.is_conjugated() && is_complex_dtype(mat.get_data_type());
    if (s == std::complex<double>(1.0, 0.0) && !conj) {
        mat.set_conjugated(false);
        return;
    }
    // Which logical positions are stored (each once). Dense: all of them.
    bool lower = false, diag_too = false;
    if (st == S::TRIANGULAR) {
        lower = mat.is_transposed();
        diag_too = cls::expect<TriangularMatrixBase>(mat).has_diagonal();
    }
    auto stored = [&](uint64_t i, uint64_t j) {
        switch (st) {
            case S::DENSE: return true;
            case S::DIAGONAL: return i == j;
            case S::SYMMETRIC:
            case S::HERMITIAN:
            case S::SKEW_HERMITIAN: return j >= i;  // a skew-Hermitian diagonal is imaginary, not zero
            case S::ANTISYMMETRIC: return j > i;
            case S::TRIANGULAR: return lower ? (i > j || (diag_too && i == j)) : (j > i || (diag_too && i == j));
            default: return false;
        }
    };
    pycauset::visit_matrix(mat, [&](auto& typed) {
        using M = std::decay_t<decltype(typed)>;
        using E = element_of_t<M>;
        if constexpr (pycauset::rules::Rules<E>::is_bool) {
            throw std::logic_error("bit matrix carries a scale factor");
        } else if constexpr (requires { typed.set(uint64_t{0}, uint64_t{0}, viewed_element(typed, 0, 0, s, conj)); }) {
            // All or nothing: a viewed value the class refuses (a Hermitian view's diagonal under
            // an infinite element or factor, (inf + 0j) * -2 = -inf + nan j) raised half way
            // through the loop below, the factor already cleared: the view's values changed
            // though the write failed. Every value the class could refuse is checked first: the
            // diagonal, and every element of a signed integer antisymmetric matrix (the dtype's
            // most negative value has no mirror).
            if constexpr (requires { typed.check(uint64_t{0}, uint64_t{0}, viewed_element(typed, 0, 0, s, conj)); }) {
                const bool every_element = pycauset::rules::Rules<E>::kind == pycauset::rules::Kind::Signed && typed.is_antisymmetric();
                const uint64_t n = typed.rows();
                for (uint64_t i = 0; i < n; ++i) {
                    for (uint64_t j = i; j < (every_element ? n : i + 1); ++j) {
                        if (!stored(i, j)) continue;
                        try {
                            typed.check(i, j, viewed_element(typed, i, j, s, conj));
                        } catch (const std::invalid_argument& e) {
                            throw py::value_error("cannot write into this view of a " + describe(mat) + ": its value at (" +
                                                  std::to_string(i) + ", " + std::to_string(j) + ") is not one the class can hold (" +
                                                  e.what() + "); the view is unchanged (write into a dense copy)");
                        }
                    }
                }
            }
            // In place, one pass: get / set read and write stored values, `stored` visits each
            // storage cell once, and the factor is the captured `s`, so each cell is read before
            // it is rewritten. (All values were collected first in a vector of tuples: 4x the
            // matrix in RAM, 22 GB for a file-backed 30,000^2 float64 view.)
            mat.set_scalar(1.0);
            mat.set_conjugated(false);
            const uint64_t r = typed.rows(), c = typed.cols();
            for (uint64_t i = 0; i < r; ++i)
                for (uint64_t j = 0; j < c; ++j)
                    if (stored(i, j)) typed.set(i, j, viewed_element(typed, i, j, s, conj));
        } else {
            throw py::type_error(describe(mat) + " cannot be written through a view");
        }
    });
    mat.set_scalar(1.0);
    mat.set_conjugated(false);
}

void element_set(MatrixBase& mat, uint64_t i, uint64_t j, const py::object& value) {
    if (auto* g = pycauset::block::grid_of(mat)) {  // into the grid's own copy of its leaf
        uint64_t li = 0, lj = 0;
        auto& leaf = g->writable_leaf(i, j, li, lj);
        return element_set(leaf, li, lj, value);
    }
    fold_value_view_for_write(mat);
    pycauset::visit_matrix(mat, [&](auto& typed) {
        using M = std::decay_t<decltype(typed)>;
        if constexpr (requires { typed.set(i, j, element_from_py<M>(value)); }) {
            typed.set(i, j, element_from_py<M>(value));
        } else {
            throw py::type_error(describe(mat) + " is read-only");
        }
    });
}

// M[i, j] = value for one element: a causal set's source matrix (write policy Order) checks the
// write keeps it a strict partial order (order::edit_violation) and raises otherwise, changing
// nothing; every other matrix, and a source already marked for validation, writes as it is.
void element_set_checked(MatrixBase& mat, uint64_t i, uint64_t j, const py::object& value) {
    using Policy = ::PersistentObject::WritePolicy;
    if (mat.write_policy() != Policy::Order || !mat.order_checked()) return element_set(mat, i, j, value);
    const int truth = PyObject_IsTrue(value.ptr());
    if (truth < 0) throw py::error_already_set();
    const std::string why = pycauset::order::edit_violation(mat, i, j, truth != 0);
    if (!why.empty()) throw std::invalid_argument(why);
    const ::PersistentObject::CheckedWrite checked(mat);
    element_set(mat, i, j, value);
}

// Slice / fancy-index assignment for structures without a bulk path (triangular, symmetric,
// diagonal, complex16): element by element with NumPy semantics. Two index arrays pair up
// (A[[0, 1], [2, 3]] = v sets (0,2) and (1,3)); otherwise rows x cols. The value is a scalar
// or has one entry per target element.

// The typed form of the write below, for a value of one element per target (or one for all) in
// the class's own element type: a Python scalar (the element rules, once), or an array already
// cast to the class's dtype (read through its bytes). (Passing each element through a Python
// object twice, element_get for the old value and element_set, made `S[0:500, 1000:2000] = 0.5`
// take 66 ms, NumPy 0.23 ms.) All or nothing as there: a class that can check a value without
// writing it (Symmetric's and Triangular's set_many) checks every one first; the others get
// their old values back.
// False (nothing written) for the cases the general loop keeps: Python lists, half types.
inline bool setitem_elementwise_typed(MatrixBase& mat, const pycauset::Targets& targets,
                                      const py::tuple& shape, const py::array& values, bool python_value) {
    if (python_value && values.ndim() != 0) return false;
    bool done = false;
    fold_value_view_for_write(mat);
    pycauset::visit_matrix(mat, [&](auto& typed) {
        using M = std::decay_t<decltype(typed)>;
        using E = element_of_t<M>;
        constexpr bool kPlain = std::is_arithmetic_v<E> || std::is_same_v<E, std::complex<float>> ||
                                std::is_same_v<E, std::complex<double>>;
        if constexpr (kPlain && requires { typed.set(uint64_t{0}, uint64_t{0}, std::declval<E>()); }) {
            py::array src;
            E one{};
            const E* vals = &one;
            size_t step = 0;
            if (python_value) {
                one = element_from_py<M>(values.attr("item")());
            } else {
                if (values.itemsize() != static_cast<py::ssize_t>(sizeof(E))) return;
                py::module_ np = py::module_::import("numpy");
                src = np.attr("ascontiguousarray")(np.attr("broadcast_to")(values, shape));
                if (static_cast<size_t>(src.size()) != targets.size()) return;
                vals = static_cast<const E*>(src.data());
                step = 1;
            }
            const size_t n = targets.size();
            if constexpr (requires { typed.set_many(targets, vals, step); }) {
                typed.set_many(targets, vals, step);  // checks all, then writes
            } else {
                std::vector<E> old(n);
                targets.each([&](size_t k, uint64_t i, uint64_t j) { old[k] = typed.get(i, j); });
                size_t k = 0;
                try {
                    for (; k < n; ++k) typed.set(targets[k].first, targets[k].second, vals[k * step]);
                } catch (...) {
                    for (size_t r = 0; r < k; ++r) typed.set(targets[r].first, targets[r].second, old[r]);
                    throw;
                }
            }
            done = true;
        }
    });
    return done;
}

// A NumPy scalar or 0-d array for a block write into a structured class: converted once by the
// element rules (NumPy's, as an element write and dense block writes take it: np.int64(300) into
// int8 raises, np.float64(-1.0) into uint8 is 255), then written as that exact Python value. Through
// NumPy's unsafe astype it wrapped (S[0, 1:3] = np.int64(300) stored 44), and through the Python
// rules it refused casts NumPy makes.
inline py::object block_scalar_value(const MatrixBase& mat, const py::object& value) {
    py::object out;
    pycauset::visit_matrix(mat, [&](const auto& typed) {
        using E = std::decay_t<decltype(typed.get(0, 0))>;
        out = element_to_py(py_to_element<E>(value));
    });
    return out;
}

inline void setitem_elementwise(MatrixBase& mat, const ParsedIndex& parsed, const py::object& value_in) {
    const bool zero_d = !PyLong_CheckExact(value_in.ptr()) && !PyFloat_CheckExact(value_in.ptr()) &&
                        !PyComplex_CheckExact(value_in.ptr()) && is_numpy_scalar_value(value_in);
    const py::object value = zero_d ? block_scalar_value(mat, value_in) : value_in;
    const auto rows = slice_positions(parsed.rows);
    const auto cols = slice_positions(parsed.cols);
    const pycauset::Targets targets{rows, cols, parsed.paired()};
    // The selection's shape, NumPy's: two index arrays pair up into one axis (a length-1 array
    // repeated), an integer index drops its axis. The value broadcasts to it as in NumPy
    // (`T[0:2, :] = np.zeros(4)`, `T[[0, 1], [3]] = 0`).
    py::tuple shape;
    if (targets.paired) {
        shape = py::make_tuple(paired_length(rows.size(), cols.size()));
    } else {
        if (parsed.rows.is_scalar && parsed.cols.is_scalar) shape = py::make_tuple();
        else if (parsed.rows.is_scalar) shape = py::make_tuple(cols.size());
        else if (parsed.cols.is_scalar) shape = py::make_tuple(rows.size());
        else shape = py::make_tuple(rows.size(), cols.size());
    }
    // numpy.asarray raises NumPy's own error for a ragged value (ensure returned null).
    py::module_ np = py::module_::import("numpy");
    py::array values = np.attr("asarray")(value);
    // An array (a NumPy array or scalar, a pycauset matrix or vector) casts as dense assignment
    // casts it: NumPy's unsafe astype with its warnings (a complex array into a real class takes
    // the real part with ComplexWarning; uint8 from int64 wraps). Python values (numbers, lists,
    // tuples) keep the element setter's rules, as dense.
    PyObject* vp = value.ptr();
    const bool python_value = py::isinstance<py::list>(value) || py::isinstance<py::tuple>(value) || PyLong_Check(vp) ||
                              PyFloat_Check(vp) || PyComplex_Check(vp) || vp == Py_None;
    if (!python_value) {
        pycauset::visit_matrix(mat, [&](auto& typed) {
            using E = std::decay_t<decltype(typed.get(0, 0))>;
            if (NumpyWire<E>::exists) {
                maybe_warn_assignment_cast<E>(values.dtype());
                values = values.attr("astype")(NumpyWire<E>::dtype());
            }
        });
    }
    if (!targets.empty() && setitem_elementwise_typed(mat, targets, shape, values, python_value)) return;
    // NumPy's broadcast (its ValueError when the shapes do not fit), in the selection's order.
    py::list flat = np.attr("broadcast_to")(values, shape).attr("ravel")().attr("tolist")();
    const size_t nvals = py::len(flat);
    // An empty selection writes nothing, but its value still converts (NumPy: `int M[[], []] =
    // inf` raises OverflowError): the first value through the element rules, on a scratch read.
    if (targets.empty()) {
        py::list given = values.attr("ravel")().attr("tolist")();
        if (py::len(given) > 0) {
            const py::object first = given[0];
            pycauset::visit_matrix(mat, [&](auto& typed) {
                using M = std::decay_t<decltype(typed)>;
                if constexpr (requires { element_from_py<M>(first); }) (void)element_from_py<M>(first);
            });
        }
    }
    // All or nothing, as NumPy: a structural violation (an off-diagonal of a diagonal matrix) or a
    // value that does not convert stopped the loop with the earlier elements already written.
    // The written elements get their old values back before the error goes on.
    std::vector<py::object> old;
    old.reserve(targets.size());
    targets.each([&](size_t, uint64_t i, uint64_t j) { old.push_back(element_get(mat, i, j)); });
    size_t k = 0;
    try {
        for (; k < targets.size(); ++k) element_set(mat, targets[k].first, targets[k].second, flat[nvals == 1 ? 0 : k]);
    } catch (...) {
        for (size_t r = 0; r < k; ++r) element_set(mat, targets[r].first, targets[r].second, old[r]);
        throw;
    }
}

// A 2-D boolean mask key of the matrix's shape: a pycauset bool matrix of any class or view (`A >
// 5`, a causal matrix, a transposed or windowed one, a closure) or a 2-D NumPy bool array. Its
// set positions come from the one index tool (math/Gather.hpp index_positions): a pycauset mask
// read where it is (its bits, or values::bit_words a band at a time; no copy of it), a NumPy
// array through its bytes (made C-ordered when it is not). The positions are taken whole before
// anything is written, so a mask sharing the target's storage (A[A] = False) needs no copy.
// Nullopt for any other key. Hidden like the pybind11 types it holds (-Wattributes, as
// NumpyLayout).
struct PYCAUSET_BINDINGS_HIDDEN MaskKey {
    std::shared_ptr<const MatrixBase> matrix;     // a pycauset mask
    pycauset::MaskRows bytes;                     // a NumPy mask
    py::object array;                             // keeps a NumPy mask's bytes alive
};

inline std::optional<MaskKey> mask_key(const py::object& key, uint64_t rows, uint64_t cols) {
    // The common keys (a tuple, an int, a slice: no tuple, int or slice is also a matrix or an
    // array) return at once: M[i, j] that reaches the bound method, rows, windows. A
    // default-constructed py::array is an empty NumPy array: one was made here for every key, 40%
    // of A[i, j] (0.4 us).
    PyObject* k = key.ptr();
    if (PyTuple_Check(k) || PyLong_Check(k) || PySlice_Check(k)) return std::nullopt;
    // A transposed bool vector is a (1, n) mask, as NumPy's: v.T[v.T > 0].
    if (is_vector_object(key)) {
        const auto& kv = key.cast<const VectorBase&>();
        if (kv.is_transposed() && kv.get_data_type() == DataType::BIT) {
            std::shared_ptr<MatrixBase> row(pycauset::as_row_matrix(kv).release());
            return mask_key(py::cast(row), rows, cols);
        }
    }
    const auto shape_error = [&](uint64_t r, uint64_t c) {
        return py::index_error("boolean index of shape (" + std::to_string(r) + ", " + std::to_string(c) +
                               ") does not match the matrix's (" + std::to_string(rows) + ", " + std::to_string(cols) + ")");
    };
    MaskKey m;
    if (is_matrix_object(key)) {
        auto km = key.cast<std::shared_ptr<MatrixBase>>();
        if (km->get_data_type() != DataType::BIT) throw py::index_error("a matrix used as an index must be boolean (a mask)");
        if (km->rows() != rows || km->cols() != cols) throw shape_error(km->rows(), km->cols());
        m.matrix = std::move(km);
        return m;
    }
    if (!py::isinstance<py::array>(key)) return std::nullopt;
    const auto arr = py::reinterpret_borrow<py::array>(key);
    if (arr.ndim() != 2 || arr.dtype().kind() != 'b') return std::nullopt;
    if (static_cast<uint64_t>(arr.shape(0)) != rows || static_cast<uint64_t>(arr.shape(1)) != cols)
        throw shape_error(static_cast<uint64_t>(arr.shape(0)), static_cast<uint64_t>(arr.shape(1)));
    auto c = py::array_t<bool, py::array::c_style | py::array::forcecast>::ensure(arr);  // itself when C-ordered
    if (!c) throw py::error_already_set();
    m.bytes = {reinterpret_cast<const uint8_t*>(c.data()), cols, rows, cols};
    m.array = std::move(c);
    return m;
}

// A mask's set positions (row-major: NumPy's order) as two int64 vectors, without the GIL for a
// large mask (Ctrl-C through the tool's parallel loops).
pycauset::IndexResult mask_positions(const MaskKey& m, pycauset::IndexForm form) {
    if (m.matrix) return without_gil({m.matrix.get()}, [&] { return pycauset::index_positions(*m.matrix, form); });
    return released_and_watched(static_cast<double>(m.bytes.rows) * static_cast<double>(m.bytes.cols),
                                [&] { return pycauset::index_positions(m.bytes, form); });
}

// mat[mask] of a dense matrix in one pass over the mask (math/Gather.hpp gather_dense_masked),
// without the GIL for a large mask; null where that does not apply.
std::unique_ptr<VectorBase> masked_values(const MatrixBase& mat, const MaskKey& m) {
    if (m.matrix) return without_gil({&mat, m.matrix.get()}, [&] { return pycauset::gather_dense_masked(mat, *m.matrix); });
    return released_and_watched(static_cast<double>(m.bytes.rows) * static_cast<double>(m.bytes.cols),
                                [&] { return pycauset::gather_dense_masked(mat, m.bytes); });
}

inline py::array_t<int64_t> positions_array(pycauset::Positions p) {
    py::array_t<int64_t> out(static_cast<py::ssize_t>(p.size()));
    if (!p.empty()) std::memcpy(out.mutable_data(), p.data(), p.size() * sizeof(int64_t));
    return out;
}

// A 2-D boolean mask selects its True positions in row-major order, as NumPy's A[mask]: for the
// vector bindings (a transposed vector's (1, n) key) it becomes the pair of index arrays of those
// positions. Any other key is returned as is.
py::object normalize_mask_key(const py::object& key, uint64_t rows, uint64_t cols) {
    auto m = mask_key(key, rows, cols);
    if (!m) return key;
    const auto pos = mask_positions(*m, pycauset::IndexForm::Pairs);
    return py::make_tuple(positions_array(pos.row_positions()), positions_array(pos.col_positions()));
}

// The selected positions of a parsed key: paired index arrays pick elements (1-D); otherwise
// rows x columns, 1-D when an axis is an integer (NumPy's shapes).
struct Selection {
    std::vector<uint64_t> rows, cols;
    bool paired = false;
    bool one_d = false;
    uint64_t count() const { return paired ? std::max(rows.size(), cols.size()) : rows.size() * cols.size(); }
    uint64_t out_cols() const { return paired ? count() : cols.size(); }
    std::pair<uint64_t, uint64_t> at(uint64_t k) const {
        if (paired) return {rows[rows.size() == 1 ? 0 : k], cols[cols.size() == 1 ? 0 : k]};
        return {rows[k / cols.size()], cols[k % cols.size()]};
    }
};

inline Selection select(const ParsedIndex& parsed) {
    Selection sel;
    sel.rows = slice_positions(parsed.rows);
    sel.cols = slice_positions(parsed.cols);
    sel.paired = parsed.paired();
    if (sel.paired && sel.rows.size() != sel.cols.size() && sel.rows.size() != 1 && sel.cols.size() != 1) {
        throw py::index_error("shape mismatch: index arrays of lengths " + std::to_string(sel.rows.size()) + " and " +
                              std::to_string(sel.cols.size()) + " could not be broadcast together");
    }
    if (sel.paired && (sel.rows.empty() || sel.cols.empty())) sel.rows.clear(), sel.cols.clear();
    sel.one_d = sel.paired || parsed.rows.is_scalar || parsed.cols.is_scalar;
    return sel;
}

// Exact values in a chunk: integers and bits as int64 bit patterns, the rest as complex128
// (which holds every float16 / float32 / float64 / complex value exactly).
struct ValueChunk {
    std::vector<int64_t> ints;
    std::vector<std::complex<double>> values;
};

template <typename E>
E chunk_value(const ValueChunk& c, size_t t) {
    if constexpr (pycauset::rules::Rules<E>::is_float) return pycauset::rules::Rules<E>::from_complex(c.values[t]);
    else return static_cast<E>(c.ints[t]);  // (bool: != 0)
}

// Reads positions [k0, k1) of `sel` from any matrix through its view (the one view rule).
// Integers exactly (wrapping integer factors); floats and complex values through the class's
// own element reader, which knows the elements the class does not store: a structural zero is
// 0 under an infinite or nan factor (ViewValue.hpp's structural-zero rule) and an antisymmetric
// diagonal +0.0. The stored value times the factor read (identity(3) * inf)[1] as
// [nan, inf, nan] where export and M[1, 0] give 0, and (A * -2.0)[1] with a -0.0 diagonal.
template <class At>
inline void read_values(const MatrixBase& mat, uint64_t k0, uint64_t k1, const At& at, ValueChunk& out) {
    const std::complex<double> s = mat.get_scalar();
    const bool conj = mat.is_conjugated() && is_complex_dtype(mat.get_data_type());
    pycauset::visit_matrix(mat, [&](const auto& typed) {
        using M = std::decay_t<decltype(typed)>;
        using E = element_of_t<M>;
        for (uint64_t k = k0; k < k1; ++k) {
            const auto [i, j] = at(k);
            if constexpr (pycauset::rules::Rules<E>::is_bool) {
                out.ints.push_back(typed.get(i, j) ? 1 : 0);  // bit matrices carry no factor
            } else if constexpr (pycauset::rules::Rules<E>::is_int) {
                out.ints.push_back(static_cast<int64_t>(viewed_element(typed, i, j, s, conj)));
            } else {
                out.values.push_back(mat.get_element_as_complex(i, j));
            }
        }
    });
}

inline void read_chunk(const MatrixBase& mat, const Selection& sel, uint64_t k0, uint64_t k1, ValueChunk& out) {
    out.ints.clear();
    out.values.clear();
    if (const auto* g = pycauset::block::grid_of(mat)) {
        // A block matrix: each element in the grid's dtype, from its leaf (element_get's rule; a
        // grid is no typed class, so a few selected elements of one raised).
        for (uint64_t k = k0; k < k1; ++k) {
            const auto [i, j] = sel.at(k);
            read_values(*g->element(i, j), 0, 1, [](uint64_t) { return std::pair<uint64_t, uint64_t>{0, 0}; }, out);
        }
        return;
    }
    read_values(mat, k0, k1, [&](uint64_t k) { return sel.at(k); }, out);
}

// Writes chunk values [k0, k1) of a selection into the new dense `out_m` (`cols` wide) or `out_v`
// of element type T, straight into the storage (set() per element was a copy-on-write check and a
// version bump each). New storage is zeroed: bits only set.
template <typename T>
inline void write_chunk(MatrixBase* out_m, VectorBase* out_v, uint64_t cols, const ValueChunk& chunk, uint64_t k0, uint64_t k1) {
    if constexpr (pycauset::rules::Rules<T>::is_bool) {
        if (out_v) {
            uint64_t* w = cls::expect<pycauset::DenseVector<bool>>(*out_v).data();
            for (uint64_t k = k0; k < k1; ++k)
                if (chunk_value<bool>(chunk, k - k0)) w[k >> 6] |= uint64_t{1} << (k & 63);
        } else {
            auto& o = cls::expect<DenseMatrix<bool>>(*out_m);
            uint64_t* w = o.data();
            const uint64_t os = o.stride_bytes() / 8;
            for (uint64_t k = k0; k < k1; ++k) {
                const uint64_t r = k / cols, c = k % cols;
                if (chunk_value<bool>(chunk, k - k0)) w[r * os + (c >> 6)] |= uint64_t{1} << (c & 63);
            }
        }
    } else {
        T* d = out_v ? cls::expect<pycauset::DenseVector<T>>(*out_v).data() : cls::expect<DenseMatrix<T>>(*out_m).data();
        for (uint64_t k = k0; k < k1; ++k) d[k] = chunk_value<T>(chunk, k - k0);
    }
}

// The elements `sel` picks, in a new dense matrix or vector of the source dtype, view folded
// in. For every class without a view-returning slice (structured, closures, complex_float16):
// whole rows through the typed row reader (math/Gather.hpp gather_rows) when the selection takes
// a sixteenth of each row or more (B[idx], B[:, idx], B[i], B[i, 2:9]); otherwise only the
// selected elements (a row of a causal matrix is O(n), a window O(window)), in chunks. (Rows were
// read for every grid of 4096 elements or more: B[:, [5, 7]] of a 4000 matrix read all 16M
// elements for 8000.) The row reader works on the engine objects: the GIL stays held.
inline py::object gather(const MatrixBase& mat, const Selection& sel) {
    const DataType dt = mat.get_data_type();
    const uint64_t n = sel.count();
    const bool by_rows = !sel.paired && !sel.rows.empty() && !sel.cols.empty() && (!sel.one_d || sel.rows.size() == 1) &&
                         mat.cols() <= 16 * sel.cols.size();
    if (by_rows) {
        if (sel.one_d) {
            if (auto v = pycauset::gather_rows_flat(mat, sel.rows, sel.cols)) return py::cast(std::shared_ptr<VectorBase>(v.release()));
        } else {
            if (auto m = pycauset::gather_rows(mat, sel.rows, sel.cols)) return py::cast(std::shared_ptr<MatrixBase>(m.release()));
        }
    }
    std::shared_ptr<MatrixBase> out_m;
    std::shared_ptr<VectorBase> out_v;
    if (sel.one_d) out_v = pycauset::ObjectFactory::create_vector(n, dt, pycauset::Structure::VECTOR);
    else out_m = pycauset::ObjectFactory::create_matrix(sel.rows.size(), sel.cols.size(), dt, pycauset::Structure::DENSE);
    constexpr uint64_t kChunk = uint64_t{1} << 16;
    ValueChunk chunk;
    for (uint64_t k0 = 0; k0 < n; k0 += kChunk) {
        const uint64_t k1 = std::min(n, k0 + kChunk);
        read_chunk(mat, sel, k0, k1, chunk);
        pycauset::visit_dtype(dt, [&](auto tag) {
            write_chunk<typename decltype(tag)::type>(out_m.get(), out_v.get(), sel.cols.size(), chunk, k0, k1);
        });
    }
    return out_v ? py::cast(out_v) : py::cast(out_m);
}

// A principal window (the same rows and columns, a positive step) of a structured matrix has the source's
// structure: a diagonal block of a triangular, symmetric, antisymmetric, Hermitian, diagonal or
// identity matrix is one, and a principal window of a causal matrix is a causal matrix (the
// sub-causet). It was a dense copy: twice the memory of the packed result (64x for bits), and a
// block matrix cut its structured leaves into dense tiles. Values are the same.
// (A lower, transposed, triangle stays dense: its packed form would be a transposed view.)
inline std::unique_ptr<MatrixBase> pending_product_window(const MatrixBase& mat, const std::vector<uint64_t>& rows,
                                                         uint64_t c0, uint64_t width);

inline std::optional<py::object> principal_window(const MatrixBase& mat, const ParsedIndex& p) {
    const SliceInfo& r = p.rows;
    const SliceInfo& c = p.cols;
    if (r.is_scalar || c.is_scalar || r.is_array != c.is_array) return std::nullopt;
    using S = pycauset::Structure;
    const S st = mat.get_structure();
    // A principal submatrix by index arrays, M[np.ix_(idx, idx)]: the same positions for rows and
    // columns. Any order and repeats keep a mirrored class (the pairs (i, j) and (j, i) are both
    // picked, a repeated i's off-diagonal entries are M[i, i]); a triangle, diagonal or identity
    // needs them strictly increasing.
    if (r.is_array) {
        if (!p.outer || r.indices != c.indices || r.indices.empty()) return std::nullopt;
        const bool mirror = st == S::SYMMETRIC || st == S::ANTISYMMETRIC || st == S::HERMITIAN || st == S::SKEW_HERMITIAN;
        bool increasing = true;
        for (size_t k = 1; increasing && k < r.indices.size(); ++k) increasing = r.indices[k] > r.indices[k - 1];
        if (!mirror && !increasing) return std::nullopt;
    } else if (r.step < 1 || r.step != c.step || r.start != c.start || r.length != c.length || r.length == 0) {
        // The same index set, increasing (a positive step), for rows and columns: A[1:4, 1:4], A[::2, ::2].
        return std::nullopt;
    }
    bool has_diagonal = false;
    switch (st) {
        case S::TRIANGULAR:
            if (mat.is_transposed()) return std::nullopt;
            has_diagonal = cls::expect<pycauset::TriangularMatrixBase>(mat).has_diagonal();
            break;
        case S::SYMMETRIC: case S::ANTISYMMETRIC: case S::HERMITIAN: case S::SKEW_HERMITIAN: case S::DIAGONAL:
            break;
        case S::IDENTITY: {
            auto id = pycauset::ObjectFactory::create_matrix(r.length, r.length, mat.get_data_type(), S::IDENTITY);
            id->set_scalar(mat.get_scalar());
            id->set_conjugated(mat.is_conjugated());
            return py::cast(std::shared_ptr<MatrixBase>(id.release()));
        }
        default:
            return std::nullopt;
    }
    // Contiguous (step 1): the rows in bulk (window_copy), then packed; the element-wise gather
    // took 62 ms for C[:2000, :2000] of a 4000 causal matrix (an off-diagonal window: 0.28 ms).
    if (!r.is_array && r.step == 1) {
        std::vector<uint64_t> rows(r.length);
        for (uint64_t i = 0; i < r.length; ++i) rows[i] = static_cast<uint64_t>(r.start) + i;
        // A small window of a pending integer product from its operands' rows and columns (the
        // product stays pending: (C @ C)[10:13, 10:13] at n = 6000 computed all of it, 775 ms).
        if (auto w = pending_product_window(mat, rows, static_cast<uint64_t>(c.start), c.length)) {
            auto packed = pycauset::pack_as(*w, st, has_diagonal);
            return py::cast(std::shared_ptr<MatrixBase>(packed.release()));
        }
        // Packed storage: its stored rows' first values, in its class (571).
        if (auto w = pycauset::packed_principal_window(mat, static_cast<uint64_t>(r.start), r.length))
            return py::cast(std::shared_ptr<MatrixBase>(w.release()));
        if (auto w = pycauset::window_copy(mat, rows, static_cast<uint64_t>(c.start), c.length)) {
            auto packed = pycauset::pack_as(*w, st, has_diagonal);
            return py::cast(std::shared_ptr<MatrixBase>(packed.release()));
        }
    }
    const py::object dense = gather(mat, select(p));
    auto packed = pycauset::pack_as(dense.cast<const MatrixBase&>(), st, has_diagonal);
    return py::cast(std::shared_ptr<MatrixBase>(packed.release()));
}

// A mask's positions as a parsed key of two paired index arrays (the element paths' form).
inline ParsedIndex mask_parsed(const pycauset::IndexResult& pos) {
    ParsedIndex p{SliceInfo{false, true, 0, 0, 1, pos.count, {}}, SliceInfo{false, true, 0, 0, 1, pos.count, {}}};
    p.rows.indices.assign(pos.row_positions().begin(), pos.row_positions().end());
    p.cols.indices.assign(pos.col_positions().begin(), pos.col_positions().end());
    return p;
}

// Rows `rows`, columns [c0, c0 + width) of a pending integer product (A @ B, its factor and
// transpose included), from those rows of A and columns of B alone: an element or a small window
// of a lazy C @ C would compute the whole product first ((C @ C)[0, n - 1] at n = 8000: 1.6 s, the
// row times the column 0.15 ms). Integers only: their sums are exact in any order, so
// the value is the one the whole product holds (a float sum's order could change the last bit).
// Null when this does not apply (then the whole product is computed).
inline std::unique_ptr<MatrixBase> pending_product_window(const MatrixBase& mat, const std::vector<uint64_t>& rows,
                                                         uint64_t c0, uint64_t width) {
    const DataType dt = mat.get_data_type();
    const auto mp = mat.shared_mapper();
    if (!is_int_dtype(dt) || !mp || !mp->is_pending()) return nullptr;
    if (static_cast<long double>(rows.size()) * width * 4 > static_cast<long double>(mat.rows()) * mat.cols()) return nullptr;
    // A transposed product: the stored product's columns `rows` of rows [c0, c0 + width),
    // transposed (P.T[i, j] read the transposed operands, which have no row window, and computed
    // all of P: 786 ms at n = 6000).
    if (mat.is_transposed()) {
        if (rows.empty()) return nullptr;
        for (uint64_t k = 1; k < rows.size(); ++k)
            if (rows[k] != rows[0] + k) return nullptr;
        const auto plain = mat.transpose();
        if (plain->is_transposed()) return nullptr;
        std::vector<uint64_t> prow(width);
        for (uint64_t k = 0; k < width; ++k) prow[k] = c0 + k;
        auto w = pending_product_window(*plain, prow, rows[0], rows.size());
        return w ? w->transpose() : nullptr;
    }
    const auto pv = pycauset::pending_product_view(mat);
    if (!pv || !pycauset::scalar::is_exact_int_factor(pv->factor)) return nullptr;
    auto l = pycauset::window_copy(*pv->left, rows, 0, pv->left->cols());
    std::vector<uint64_t> all(pv->right->rows());
    for (uint64_t i = 0; i < all.size(); ++i) all[i] = i;
    auto r = pycauset::window_copy(*pv->right, all, c0, width);
    if (!l || !r) return nullptr;
    auto p = pycauset::dispatch_matmul(*l, *r);
    if (pv->factor != std::complex<double>(1.0, 0.0))
        p = pycauset::scalar_op(*p, pycauset::ScalarOpKind::Mul,
                                pycauset::ScalarArg::from_int64(static_cast<int64_t>(pv->factor.real())));
    if (p->get_data_type() != dt) p = pycauset::convert(*p, dt, pycauset::Keep::Dense);
    return p;
}

// M[i, j] of a pending integer product: the row times the column (pending_product_window), for
// the first 64 reads of the same pending product; after that the product is computed, as before
// (a loop over every element at O(n) each would cost more than computing it once). The storage
// counts its own reads (MemoryMapper::count_recipe_read).

std::optional<py::object> pending_product_element(const MatrixBase& mat, uint64_t i, uint64_t j) {
    const auto mp = mat.shared_mapper();
    if (!mp || !mp->is_pending() || !is_int_dtype(mat.get_data_type())) return std::nullopt;
    if (!mp->count_recipe_read(64)) return std::nullopt;
    if (auto p = pending_product_window(mat, {i}, j, 1)) return element_get(*p, 0, 0);
    return std::nullopt;
}

py::object matrixbase_getitem_dispatch(const MatrixBase& mat, const py::object& key) {
    // A 2-D mask: its positions (popcount offsets, count-trailing-zeros), then the 1-D gather of a
    // dense matrix, or the paired element gather of any other class.
    if (auto m = mask_key(key, mat.rows(), mat.cols())) {
        if (auto v = masked_values(mat, *m)) return py::cast(std::shared_ptr<VectorBase>(v.release()));
        const auto pos = mask_positions(*m, pycauset::IndexForm::Pairs);
        if (auto v = pycauset::gather_dense_points(mat, pos.row_positions(), pos.col_positions(), pos.count, release_gil_if_large))
            return py::cast(std::shared_ptr<VectorBase>(v.release()));
        // Another class: each selected row read whole by the row reader (gather_rows_points),
        // where that reads at most 64 values per selected element (an accessor call costs ~100
        // reads); element by element otherwise (a few elements of a large matrix). Read element
        // by element, a symmetric 3000 x 3000 with every position took 204 ms, NumPy 17.
        uint64_t touched = 0;
        const auto pr = pos.row_positions();
        for (uint64_t k = 0; k < pos.count; ++k) touched += k == 0 || pr[k] != pr[k - 1];
        if (pos.count * 64 >= touched * mat.cols()) {
            auto v = ::without_gil({&mat}, [&] { return pycauset::gather_rows_points(mat, pr, pos.col_positions()); });
            return py::cast(std::shared_ptr<VectorBase>(v.release()));
        }
        return gather(mat, select(mask_parsed(pos)));
    }
    // The key is parsed once, here (dense_getitem parsed it again: ~1 us).
    const ParsedIndex parsed = parse_matrix_subscript(key, mat.rows(), mat.cols());
    if (parsed.rows.is_scalar && parsed.cols.is_scalar) {
        if (auto v = pending_product_element(mat, parsed.rows.index, parsed.cols.index)) return *v;
        return element_get(mat, parsed.rows.index, parsed.cols.index);
    }
    if (const auto* grid = pycauset::block::grid_of(mat)) {
        // A block matrix: a step-1 window is the sub-grid of the blocks' parts (no copy); any
        // other selection a copy of the values (the value reader).
        const SliceInfo& r = parsed.rows;
        const SliceInfo& c = parsed.cols;
        if (!r.is_scalar && !c.is_scalar && !r.is_array && !c.is_array && r.step == 1 && c.step == 1) {
            auto w = grid->window(r.start, r.start + r.length, c.start, c.start + c.length);
            return py::cast(std::shared_ptr<MatrixBase>(std::move(w)));
        }
        const Selection sel = select(parsed);
        if (sel.paired)
            throw py::type_error("a block matrix takes slices and index arrays per axis, not paired index arrays");
        if (sel.one_d) return py::cast(std::shared_ptr<VectorBase>(pycauset::gather_rows_flat(mat, sel.rows, sel.cols).release()));
        return py::cast(std::shared_ptr<MatrixBase>(pycauset::gather_rows(mat, sel.rows, sel.cols).release()));
    }
    return pycauset::visit_matrix(mat, [&](const auto& typed) -> py::object {
        if constexpr (requires { dense_getitem(typed, parsed); }) {
            return dense_getitem(typed, parsed);  // windows of dense matrices are views
        } else {
            if (auto w = principal_window(mat, parsed)) return *w;
            // A window of packed storage: pending, read where it is used (571).
            const SliceInfo& r = parsed.rows;
            const SliceInfo& c = parsed.cols;
            if (!r.is_array && !c.is_array && !r.is_scalar && !c.is_scalar)
                if (auto lazy = pycauset::lazy_selection(mat, {static_cast<uint64_t>(r.start), r.step, r.length},
                                                         {static_cast<uint64_t>(c.start), c.step, c.length}))
                    return py::cast(std::shared_ptr<MatrixBase>(lazy.release()));
            const Selection sel = select(parsed);
            // Contiguous columns: rows read in bulk (window_copy); element by element, C[100:2000,
            // 50:3000] of a causal matrix took 74 ms.
            bool consecutive = !sel.one_d && !sel.cols.empty();
            for (size_t k = 1; consecutive && k < sel.cols.size(); ++k) consecutive = sel.cols[k] == sel.cols[0] + k;
            if (consecutive && !sel.rows.empty() && !parsed.rows.is_scalar)
                if (auto w = pending_product_window(mat, sel.rows, sel.cols[0], sel.cols.size()))
                    return py::cast(std::shared_ptr<MatrixBase>(w.release()));
            if (consecutive && !sel.rows.empty())
                if (auto w = pycauset::window_copy(mat, sel.rows, sel.cols[0], sel.cols.size()))
                    return py::cast(std::shared_ptr<MatrixBase>(w.release()));
            return gather(mat, sel);  // a copy (structured storage has no window view)
        }
    });
}

void matrixbase_setitem_dispatch(MatrixBase& mat, const py::object& key, const py::object& value) {
    refuse_time_values(value);
    if (pycauset::block::grid_of(mat)) {
        // A block matrix: an element, written into the grid's own copy of its leaf.
        const ParsedIndex p = parse_matrix_subscript(key, mat.rows(), mat.cols());
        if (!p.rows.is_scalar || !p.cols.is_scalar)
            throw py::type_error("a block matrix is assigned one element at a time, or a block at a time (set_block)");
        return element_set(mat, p.rows.index, p.cols.index, value);
    }
    if (auto m = mask_key(key, mat.rows(), mat.cols())) {
        const auto pos = mask_positions(*m, pycauset::IndexForm::Pairs);  // (before the write: A[A] = False)
        fold_value_view_for_write(mat);
        // A dense matrix: one pass over its storage (the positions increase: in parallel). Other
        // classes: element by element, all or nothing (their structural rules).
        const bool dense = pycauset::visit_matrix(mat, [&](auto& typed) -> bool {
            if constexpr (requires { dense_assign(typed, pos.row_positions(), pos.col_positions(), true, false, false, value); }) {
                dense_assign(typed, pos.row_positions(), pos.col_positions(), true, false, false, value);
                return true;
            } else {
                return false;
            }
        });
        if (!dense) setitem_elementwise(mat, mask_parsed(pos), value);
        return;
    }
    const ParsedIndex parsed = parse_matrix_subscript(key, mat.rows(), mat.cols());
    if (parsed.rows.is_scalar && parsed.cols.is_scalar) {
        element_set_checked(mat, parsed.rows.index, parsed.cols.index, value);
        return;
    }
    fold_value_view_for_write(mat);
    pycauset::visit_matrix(mat, [&](auto& typed) {
        if constexpr (requires { dense_setitem(typed, parsed, value); }) {
            dense_setitem(typed, parsed, value);
        } else {
            setitem_elementwise(mat, parsed, value);
        }
    });
}

// The other operand of `a & other` (and | ^), as NumPy 2 reads it: a pycauset matrix or vector
// (a row), an ndarray, a NumPy scalar or 0-d array (strong: its own dtype), or a Python bool / int
// (weak: it takes the dtype of an integer `a`, and must fit; a Python int with a bool `a` is
// int64). Other values: nullptr (NotImplemented). Float operands reach `bitwise`, which raises
// TypeError as NumPy does (scalars, ndarrays and reflected forms).
std::shared_ptr<MatrixBase> bitwise_operand(const MatrixBase& a, const py::object& other) {
    PyObject* p = other.ptr();
    // A float or complex `a` with a Python int: NumPy's TypeError comes from `bitwise`, for any
    // int (one past int64 included, which the int64 operand would reject with OverflowError first).
    if (PyLong_Check(p) && !PyBool_Check(p) &&
        (pycauset::is_real_float_dtype(a.get_data_type()) || pycauset::is_complex_dtype(a.get_data_type())))
        return compare_operand(py::float_(other));
    if (PyBool_Check(p) || PyLong_Check(p)) {
        const DataType adt = a.get_data_type();
        const DataType dt = PyBool_Check(p) ? (adt == DataType::BIT || !pycauset::is_int_dtype(adt) ? DataType::BIT : adt)
                                            : (pycauset::is_int_dtype(adt) ? adt : DataType::INT64);
        std::shared_ptr<MatrixBase> m = pycauset::ObjectFactory::create_matrix(1, 1, dt, pycauset::Structure::DENSE);
        element_set(*m, 0, 0, other);  // OverflowError when the value does not fit, as NumPy 2
        return m;
    }
    if (py::isinstance<py::array>(other) && py::array::ensure(other).ndim() == 0) {
        return matrix_from_numpy(py::array::ensure(other).attr("reshape")(1, 1));
    }
    return compare_operand(other);  // matrices, vectors, ndarrays, NumPy scalars, floats
}

}  // namespace pycauset_bindings::indexing
