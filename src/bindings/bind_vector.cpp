#include "pycauset/math/Compare.hpp"
#include "bindings_common.hpp"
#include "element_conversion.hpp"
#include "scalar_args.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/core/ObjectFactory.hpp"

#include "binding_warnings.hpp"

#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/core/Float16.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/vector/VectorBase.hpp"
#include "pycauset/vector/DenseVector.hpp"
#include "pycauset/vector/UnitVector.hpp"
#include "pycauset/math/Bitwise.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/core/Errors.hpp"

#include "pycauset/matrix/MatrixBase.hpp"

#include "numpy_export_guard.hpp"
#include "matrix_indexing.hpp"
#include "fast_subscript.hpp"

#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <sstream>
#include <string>
#include <limits>

#include "numpy_import.hpp"

using namespace pycauset;
using namespace pycauset_bindings::numpy_import;

namespace {

struct DenseVectorBufferState {
    Py_ssize_t shape[2];
    Py_ssize_t strides[2];
};

inline bool u64_to_py_ssize(uint64_t v, Py_ssize_t* out) {
    if (v > static_cast<uint64_t>(PY_SSIZE_T_MAX)) {
        return false;
    }
    *out = static_cast<Py_ssize_t>(v);
    return true;
}


// Inner product of two vectors (orientation ignored, no conjugation, like np.dot).
// The engine's one dot (math/LinearAlgebra.cpp `dot`: matmul's rule), its 1 x 1 result read as
// a Python scalar.
// The products' dtype warnings, as the matrix bindings' (v @ M, dot and the
// NumPy-operand products did not warn about a float32 result of float32 and float64 operands).
inline py::object vector_dot(const VectorBase& a, const VectorBase& b) {
    warn_product("dot", promotion::BinaryOp::Matmul, a.get_data_type(), b.get_data_type());
    const auto r = pycauset::dot(a, b);
    return pycauset_bindings::indexing::element_get(*r, 0, 0);
}

// ---------------------------------------------------------------------------------------
// Generic (all dtypes) element access for DenseVector / UnitVector. Mirrors the matrix
// helpers in bind_matrix.cpp: floats and complex read through the view-aware readers,
// integers and bits exactly; writes fold a scale/conjugation view first.
// ---------------------------------------------------------------------------------------
template <typename V>
struct vec_element { using type = std::decay_t<decltype(std::declval<const V&>().get(uint64_t{0}))>; };
template <>
struct vec_element<UnitVector> { using type = double; };  // read via get_element_as_double
template <typename V>
using vec_element_t = typename vec_element<V>::type;

inline py::object vector_element_get(const VectorBase& v, uint64_t i) {
    v.require_open();  // a unit vector's zeros read no storage
    const DataType dt = v.get_data_type();
    if (is_complex_dtype(dt)) {
        return py::cast(v.get_element_as_complex(i));
    }
    if (is_real_float_dtype(dt)) {
        return py::float_(v.get_element_as_double(i));
    }
    // Integers of up to 32 bits and bool without a factor: the virtual read is exact (a double
    // holds them) and skips the class dispatch's dynamic_cast, which crosses the DLL boundary on
    // Windows (list() of an int32 vector: 0.09 us an element there, NumPy 0.024).
    if (v.get_scalar() == std::complex<double>(1.0, 0.0) &&
        (dt == DataType::BIT || dt == DataType::INT8 || dt == DataType::INT16 || dt == DataType::INT32 ||
         dt == DataType::UINT8 || dt == DataType::UINT16 || dt == DataType::UINT32) &&
        v.get_structure() != pycauset::Structure::UNIT_VECTOR) {
        const double x = v.get_element_as_double(i);
        if (dt == DataType::BIT) return py::bool_(x != 0.0);
        return py::int_(static_cast<int64_t>(x));
    }
    const int64_t k = static_cast<int64_t>(v.get_scalar().real());  // integer views: exact factors
    return pycauset::visit_vector(v, [&](const auto& typed) -> py::object {
        using V = std::decay_t<decltype(typed)>;
        if constexpr (std::is_same_v<V, UnitVector>) {
            const double x = typed.get_element_as_double(i);  // integer / bit dtypes: exact small values
            if (dt == DataType::BIT) return py::bool_(x != 0.0);
            return py::int_(static_cast<int64_t>(x));
        } else {
        using E = vec_element_t<V>;
        const E x = typed.get(i);
        if constexpr (std::is_same_v<E, bool>) return py::bool_(x);  // bool vectors carry no factor
        else if constexpr (std::is_integral_v<E>) return py::int_(pycauset::scalar::wrap_scale(x, k));  // NumPy's wrap
        else throw std::logic_error("unreachable: non-integer dtype in the exact read path");
        }
    });
}

inline void vector_fold_value_view(VectorBase& v) {
    const std::complex<double> s = v.get_scalar();
    const DataType dt = v.get_data_type();
    const bool conj = v.is_conjugated() && is_complex_dtype(dt);
    if (s == std::complex<double>(1.0, 0.0) && !conj) {
        v.set_conjugated(false);  // conj of real values is a no-op flag
        return;
    }
    pycauset::visit_vector(v, [&](auto& typed) {
        using V = std::decay_t<decltype(typed)>;
        using E = vec_element_t<V>;
        if constexpr (std::is_same_v<V, UnitVector>) {
            throw py::type_error("UnitVector is read-only");
        } else if constexpr (std::is_same_v<E, bool>) {
            throw std::logic_error("bool vector carries a scale factor");  // never made (as_vector)
        } else if constexpr (std::is_integral_v<E>) {
            // The integer factor folded in with NumPy's wrapping (the one view rule's integer case).
            const int64_t k = static_cast<int64_t>(s.real());
            for (uint64_t i = 0; i < typed.size(); ++i) typed.set(i, pycauset::scalar::wrap_scale(typed.get(i), k));
        } else {
            for (uint64_t i = 0; i < typed.size(); ++i) {
                const std::complex<double> x = pycauset::view_value(typed.get(i), s, conj);  // the one view rule
                if constexpr (std::is_same_v<E, std::complex<double>> || std::is_same_v<E, std::complex<float>> ||
                              std::is_same_v<E, complex_half>) {
                    typed.set(i, static_cast<E>(x));
                } else {
                    typed.set(i, static_cast<E>(x.real()));
                }
            }
        }
    });
    v.set_scalar(1.0);
    v.set_conjugated(false);
}

inline void vector_element_set(VectorBase& v, uint64_t i, const py::object& value) {
    vector_fold_value_view(v);
    pycauset::visit_vector(v, [&](auto& typed) {
        using V = std::decay_t<decltype(typed)>;
        if constexpr (std::is_same_v<V, UnitVector>) {
            throw py::type_error("UnitVector is read-only");
        } else {
            typed.set(i, pycauset_bindings::py_to_element<vec_element_t<V>>(value));
        }
    });
}

// v[key] for any NumPy 1-D key: an int (or NumPy integer, 0-d integer array) reads one
// element; a slice, `...`, an index list / array or a boolean mask (a NumPy array or a pycauset
// bool vector, as `v[v > 2]`) gives a new vector of those elements, view folded in (only ints
// were accepted before).
inline pycauset_bindings::indexing::SliceInfo vector_key(const VectorBase& v, py::object key) {
    using namespace pycauset_bindings::indexing;
    // An int (a bool too, refused there) is neither a tuple, `...` nor a vector: straight to the
    // parser (the VectorBase check below costs 0.1 us).
    if (PyLong_Check(key.ptr())) return slice_from_object(key, v.size());
    if (py::isinstance<py::tuple>(key)) {
        // `...` fills no dimension of a full key, as NumPy: v[..., 1] is v[1], v[...] is v[:].
        py::list parts;
        bool ellipsis = false;
        for (const auto& item : key.cast<py::tuple>()) {
            if (item.is(py::ellipsis())) {
                if (ellipsis) throw py::index_error("an index can only have a single ellipsis ('...')");
                ellipsis = true;
                continue;
            }
            parts.append(item);
        }
        if (parts.size() > 1) throw py::index_error("too many indices for a vector: it is 1-dimensional");
        key = parts.size() == 1 ? py::object(parts[0]) : py::object(py::slice(py::none(), py::none(), py::none()));
    } else if (key.is(py::ellipsis())) {
        key = py::slice(py::none(), py::none(), py::none());
    }
    return slice_from_object(key, v.size());  // a PyCauset vector: an index array or a mask
}

inline py::object vector_getitem(const VectorBase& v, const py::object& key) {
    using namespace pycauset_bindings::indexing;
    // A transposed vector is a row: shape (1, n), indexed as NumPy indexes a (1, n) array
    // (v.T[0, 2], v.T[0], v.T[:, 1:3]); it was indexed as 1-D against its own shape.
    if (v.is_transposed()) return matrixbase_getitem_dispatch(*pycauset::as_row_matrix(v), key);
    // A slice of a dense vector: its 1 x n row's 1-D selection (math/Gather.hpp, in parallel),
    // the view kept. Element by element through get / set, `v[1:]` of 3e7 float64 took 0.37 s,
    // 9x NumPy's copy (VERIFY 62).
    if (v.get_structure() == pycauset::Structure::VECTOR && py::isinstance<py::slice>(key)) {
        (void)v.require_mapper();  // a closed vector has no storage to share
        return matrixbase_getitem_dispatch(*pycauset::as_row_matrix(v), py::make_tuple(0, key));
    }
    // An index array, mask or list of a dense vector: the row's gather too, its key parsed once
    // there (element by element through get / set, v[idx] of 1.4e6 positions in a 1e7 bool
    // vector took 22-32 ms, NumPy 1.2-3.5). (A tuple key keeps this path: the row would read its
    // parts as two axes; a 0-d array is a scalar.)
    if (v.get_structure() == pycauset::Structure::VECTOR &&
        (PyList_Check(key.ptr()) || (py::isinstance<py::array>(key) && py::reinterpret_borrow<py::array>(key).ndim() >= 1))) {
        (void)v.require_mapper();
        return matrixbase_getitem_dispatch(*pycauset::as_row_matrix(v), py::make_tuple(0, key));
    }
    const SliceInfo s = vector_key(v, key);
    if (s.is_scalar) return vector_element_get(v, s.index);
    const std::vector<uint64_t> pos = slice_positions(s);
    const DataType dt = v.get_data_type();
    std::shared_ptr<VectorBase> out = pycauset::ObjectFactory::create_vector(pos.size(), dt, pycauset::Structure::VECTOR);
    const std::complex<double> f = v.get_scalar();
    const bool conj = v.is_conjugated() && is_complex_dtype(dt);
    pycauset::visit_vector(v, [&](const auto& typed) {
        using V = std::decay_t<decltype(typed)>;
        if constexpr (std::is_same_v<V, UnitVector>) {
            for (size_t k = 0; k < pos.size(); ++k) vector_element_set(*out, k, vector_element_get(v, pos[k]));
        } else {
            using E = vec_element_t<V>;
            auto& o = dynamic_cast<V&>(*out);
            for (size_t k = 0; k < pos.size(); ++k) {
                if constexpr (std::is_same_v<E, bool>) {
                    o.set(k, typed.get(pos[k]));  // bool vectors carry no factor
                } else if constexpr (std::is_integral_v<E>) {
                    o.set(k, pycauset::scalar::wrap_scale(typed.get(pos[k]), static_cast<int64_t>(f.real())));
                } else {
                    const std::complex<double> x = pycauset::view_value(typed.get(pos[k]), f, conj);  // the one view rule
                    if constexpr (std::is_same_v<E, std::complex<double>> || std::is_same_v<E, std::complex<float>> ||
                                  std::is_same_v<E, complex_half>) o.set(k, static_cast<E>(x));
                    else o.set(k, static_cast<E>(x.real()));
                }
            }
        }
    });
    return py::cast(out);
}

// A dense vector's selection written through its 1 x n row (the matrix's bulk writes: one pass
// over the storage, NumPy's broadcasting, casts and warnings, all or nothing). The vector wrote
// element by element through Python objects: 50-80x NumPy (`v[:] = x` of 2e7 float64 1.7 s,
// VERIFY 182). The row shares the vector's storage, so its write copies it (copy on write) and
// the vector takes the written copy. False: not this case (a unit vector, a short bool buffer).
inline bool vector_setitem_as_row(VectorBase& v, const py::object& key, const py::object& value) {
    using namespace pycauset_bindings::indexing;
    if (v.get_structure() != pycauset::Structure::VECTOR || v.size() == 0) return false;
    // One element: the element path (through the row, copy on write would copy the vector).
    if (v.is_transposed()) {
        const ParsedIndex p = parse_matrix_subscript(normalize_mask_key(key, 1, v.size()), 1, v.size());
        if (p.rows.is_scalar && p.cols.is_scalar) return false;
    } else if (vector_key(v, key).is_scalar) {
        return false;
    }
    py::object k = key;
    if (!v.is_transposed()) {
        // The vector's own key (`...` stands for no axis) as the row's column key.
        if (py::isinstance<py::tuple>(key)) {
            py::list parts;
            bool ellipsis = false;
            for (const auto& item : key.cast<py::tuple>()) {
                if (item.is(py::ellipsis())) {
                    if (ellipsis) throw py::index_error("an index can only have a single ellipsis ('...')");
                    ellipsis = true;
                    continue;
                }
                parts.append(item);
            }
            if (parts.size() > 1) throw py::index_error("too many indices for a vector: it is 1-dimensional");
            k = parts.size() == 1 ? py::object(parts[0]) : py::object(py::slice(py::none(), py::none(), py::none()));
        } else if (key.is(py::ellipsis())) {
            k = py::slice(py::none(), py::none(), py::none());
        }
        // A 2-D value into a 1-D selection is NumPy's broadcasting only where its leading axes are 1.
        if (py::isinstance<py::array>(value) || py::isinstance<MatrixBase>(value)) {
            const py::tuple shape = value.attr("shape");
            if (shape.size() > 1 && shape[0].cast<int64_t>() != 1)
                throw py::value_error("could not broadcast a " + std::to_string(shape.size()) + "-D value into a vector selection");
        }
        k = py::make_tuple(0, k);
    }
    vector_fold_value_view(v);
    const bool alone = v.holds_storage_alone();  // (before the row holds it too)
    auto row = pycauset::as_row_matrix(v);
    if (row->shared_mapper() != v.shared_mapper()) return false;
    if (alone) row->hold_storage_uncounted();  // written in place, v the only holder
    row->set_transposed(false);
    matrixbase_setitem_dispatch(*row, k, value);
    if (row->shared_mapper() != v.shared_mapper()) v.adopt_storage(row->shared_mapper());
    return true;
}

// v[key] = value: a scalar, or an array-like with one entry per selected element (or one).
inline void vector_setitem(VectorBase& v, const py::object& key, const py::object& value) {
    using namespace pycauset_bindings::indexing;
    pycauset_bindings::refuse_time_values(value);
    if (!(PyLong_Check(key.ptr()) && !v.is_transposed()) && vector_setitem_as_row(v, key, value)) return;
    SliceInfo s;
    if (v.is_transposed()) {
        // The (1, n) row's key (the row part checked against one row), written into the vector
        // itself (a row-matrix copy would not reach it).
        const py::object k = normalize_mask_key(key, 1, v.size());
        const ParsedIndex parsed = parse_matrix_subscript(k, 1, v.size());
        // A row selection of no rows (vt[1:2, 3], vt[2:], a False mask) writes nothing, as NumPy;
        // the columns were written whatever the rows selected.
        if (!parsed.rows.is_scalar && slice_positions(parsed.rows).empty()) return;
        s = parsed.cols;
    } else {
        s = vector_key(v, key);
    }
    if (s.is_scalar) {
        vector_element_set(v, s.index, value);
        return;
    }
    const std::vector<uint64_t> pos = slice_positions(s);
    py::list flat;
    // A flat list or tuple of Python numbers is taken as it is: through NumPy, a list holding
    // an integer of 2^63 or more next to a small one became float64, and a uint64 vector
    // stored 2^63 for it.
    bool plain_sequence = py::isinstance<py::list>(value) || py::isinstance<py::tuple>(value);
    if (plain_sequence) {
        for (const py::handle item : value) {
            if (!(py::isinstance<py::int_>(item) || py::isinstance<py::float_>(item) || PyComplex_Check(item.ptr()))) {
                plain_sequence = false;
                break;
            }
        }
    }
    if (plain_sequence) {
        flat = py::list(value);
    } else if (py::isinstance<py::list>(value) || py::isinstance<py::tuple>(value) || py::isinstance<py::array>(value) ||
        py::isinstance<MatrixBase>(value) || py::isinstance<VectorBase>(value)) {
        py::array arr = py::module_::import("numpy").attr("asarray")(value);
        const bool one_row = v.is_transposed() && arr.ndim() == 2 && arr.shape(0) == 1;  // v.T[:, 1:3] = [[a, b]]
        if (arr.ndim() > 1 && !one_row)
            throw py::value_error("could not broadcast a " + std::to_string(arr.ndim()) + "-D value into a vector selection");
        flat = arr.attr("ravel")().attr("tolist")();
    } else {
        flat.append(value);
    }
    const size_t nv = py::len(flat);
    if (nv != 1 && nv != pos.size()) {
        throw py::value_error("could not broadcast input array from shape (" + std::to_string(nv) + ",) into shape (" +
                              std::to_string(pos.size()) + ",)");
    }
    // An empty selection still converts a single value, as NumPy (an empty int8 vector took
    // nan, 1 + 2j and 300 without an error; a non-empty vector's empty selection raised): into a
    // one-element scratch vector of the dtype, the element setter's rules and errors.
    if (pos.empty() && nv == 1) {
        auto scratch = pycauset::ObjectFactory::create_vector(1, v.get_data_type(), pycauset::Structure::VECTOR);
        vector_element_set(*scratch, 0, flat[0]);
        return;
    }
    // All or nothing, as matrices: a value that does not convert (int8 300) stopped the loop with
    // the earlier elements written. The written elements get their old values back.
    std::vector<py::object> old;
    old.reserve(pos.size());
    for (const uint64_t p : pos) old.push_back(vector_element_get(v, p));
    size_t k = 0;
    try {
        for (; k < pos.size(); ++k) vector_element_set(v, pos[k], flat[nv == 1 ? 0 : k]);
    } catch (...) {
        for (size_t r = 0; r < k; ++r) vector_element_set(v, pos[r], old[r]);
        throw;
    }
}

// v.conj(): a view with the conjugation flag flipped (no copy).
inline std::shared_ptr<VectorBase> vector_conj(const VectorBase& v) {
    std::unique_ptr<VectorBase> out(static_cast<VectorBase*>(v.clone().release()));
    // Conjugating real values changes nothing: no flag, so kernels read them plain.
    out->set_conjugated(is_complex_dtype(v.get_data_type()) && !v.is_conjugated());
    return std::shared_ptr<VectorBase>(out.release());
}

// Vector arithmetic: `a op other` (or `other op a` when reflected) for another vector, a 1-D
// NumPy array or a scalar. Everything runs through the matrix machinery (math/VectorOps.hpp),
// so result dtypes follow NumPy and integers are exact. Anything else: NotImplemented.
// Whether a comparison's right side is two-dimensional: a matrix, or an object whose `ndim` is 2
// (an array, a block matrix).
inline bool operand_is_2d(const py::object& other) {
    if (py::isinstance<MatrixBase>(other)) return true;
    if (py::isinstance<VectorBase>(other)) return false;
    if (py::hasattr(other, "ndim")) {
        const py::object nd = other.attr("ndim");
        return py::isinstance<py::int_>(nd) && nd.cast<int>() == 2;
    }
    return false;
}

// NumPy's broadcast check for a vector against another operand, with NumPy's message: the
// operands' own shapes, (n,) for a vector, not the 1 x n row the engine computes on (it said
// "shapes (1,6) and (1,5)" for vector(6) + vector(5)). No-op when they broadcast or `other` has
// no shape (a scalar).
inline void check_vector_broadcast(const VectorBase& a, const py::object& other, bool reflected) {
    if (!py::hasattr(other, "shape")) return;
    std::vector<uint64_t> sb;
    try {
        for (const auto& d : py::tuple(other.attr("shape"))) sb.push_back(d.cast<uint64_t>());
    } catch (const std::exception&) {  // not a shape tuple of sizes: the operation's own checks
        return;
    }
    const std::vector<uint64_t> sa = a.is_transposed() ? std::vector<uint64_t>{1, a.size()} : std::vector<uint64_t>{a.size()};
    if (sb.empty()) return;  // a 0-d array: a scalar
    bool ok = true;
    for (size_t k = 1; k <= std::min(sa.size(), sb.size()); ++k) {
        const uint64_t x = sa[sa.size() - k], y = sb[sb.size() - k];
        if (x != y && x != 1 && y != 1) ok = false;
    }
    if (ok) return;
    auto text = [](const std::vector<uint64_t>& v) {
        std::string t = "(";
        for (size_t k = 0; k < v.size(); ++k) t += (k ? "," : "") + std::to_string(v[k]);
        return t + (v.size() == 1 ? ",)" : ")");
    };
    const std::string l = text(reflected ? sb : sa), r = text(reflected ? sa : sb);
    throw py::value_error("operands could not be broadcast together with shapes " + l + " " + r);
}

// Whether `other` is a transposed vector (NumPy's (1, n)): (n,) with (1, n) gives (1, n), so the
// result of a vector with it is a row (`v < w.T`, `v & w.T` were (n,); VERIFY 219).
inline bool other_is_row(const py::object& other) {
    return py::isinstance<VectorBase>(other) && other.cast<const VectorBase&>().is_transposed();
}

// v & other (| ^), or ~v when `invert`: as a row against the operand (bitwise_operand), a vector
// unless broadcasting against a matrix makes more than one row (as comparisons). (None marked
// the inversion: v | None, v ^ None and None & v of an integer vector returned ~v.)
inline py::object vector_bitwise(const VectorBase& a, const py::object& other, pycauset::BitwiseOp op,
                                 bool invert = false) {
    auto ra = pycauset::as_row_matrix(a);
    std::unique_ptr<MatrixBase> out;
    if (invert) {
        out = pycauset::bitwise_not(*ra);
    } else if (other.is_none()) {
        return py::reinterpret_borrow<py::object>(Py_NotImplemented);
    } else {
        check_vector_broadcast(a, other, false);
        const auto b = pycauset_bindings::indexing::bitwise_operand(*ra, other);
        if (!b) return py::reinterpret_borrow<py::object>(Py_NotImplemented);
        out = pycauset::bitwise(*ra, *b, op);
    }  // pycauset::dtype_error is a TypeError (translated globally)
    // Against a two-dimensional operand the result is a matrix, a one-row one too (NumPy's (1, n);
    // VERIFY 131, as the comparisons, 66).
    if (out->rows() != 1 || (!invert && operand_is_2d(other))) return py::cast(std::shared_ptr<MatrixBase>(out.release()));
    return py::cast(std::shared_ptr<VectorBase>(
        pycauset::as_vector(std::move(out), a.is_transposed() || (!invert && other_is_row(other))).release()));
}

inline py::object vector_arith(const VectorBase& a, const py::object& other_in, Arith op, bool reflected) {
    // A 0-d array is a scalar of its dtype, as in NumPy and matrix_arith (VERIFY 113).
    const py::object other = (py::isinstance<py::array>(other_in) && other_in.cast<py::array>().ndim() == 0)
                                 ? other_in[py::tuple()]
                                 : other_in;
    check_vector_broadcast(a, other, reflected);
    std::shared_ptr<VectorBase> b;
    if (py::isinstance<VectorBase>(other)) {
        b = other.cast<std::shared_ptr<VectorBase>>();
    } else if (py::isinstance<py::array>(other) && other.cast<py::array>().ndim() == 1) {
        b = vector_from_numpy(other.cast<py::array>());
    }
    if (!b && (py::isinstance<MatrixBase>(other) || (py::isinstance<py::array>(other) && other.cast<py::array>().ndim() == 2))) {
        // Against a matrix the vector is a row that broadcasts, as NumPy's (n,) with (m, n)
        // (a 2-D ndarray raised).
        static const char* names[2][4] = {{"__add__", "__sub__", "__mul__", "__truediv__"},
                                          {"__radd__", "__rsub__", "__rmul__", "__rtruediv__"}};
        py::object row = py::cast(std::shared_ptr<MatrixBase>(pycauset::as_row_matrix(a).release()));
        return row.attr(names[reflected ? 1 : 0][static_cast<int>(op)])(other);
    }
    if (b) {
        const VectorBase& x = reflected ? *b : a;
        const VectorBase& y = reflected ? a : *b;
        maybe_warn_float_underpromotion(arith_name(op), arith_binary_op(op), x.get_data_type(), y.get_data_type());
        if (op == Arith::Add || op == Arith::Sub) {
            maybe_warn_bit_promotes_to_int32(op == Arith::Add ? "add" : "subtract",
                                             op == Arith::Add ? promotion::BinaryOp::Add : promotion::BinaryOp::Subtract,
                                             x.get_data_type(), y.get_data_type());
        }
        const VectorBinaryOp vop = op == Arith::Add ? VectorBinaryOp::Add
                                 : op == Arith::Sub ? VectorBinaryOp::Sub
                                 : op == Arith::Mul ? VectorBinaryOp::Mul : VectorBinaryOp::Div;
        auto out = maybe_without_gil(std::max(x.size(), y.size()), {&x, &y}, [&] { return pycauset::binary_op(x, y, vop); });
        if (op == Arith::Div) maybe_warn_narrow_division(x.get_data_type(), pycauset::is_integer_or_bit(y.get_data_type()), out->get_data_type());
        return py::cast(std::shared_ptr<VectorBase>(out.release()));
    }
    ScalarArg s;
    if (!to_scalar_arg(other, s)) return py::reinterpret_borrow<py::object>(Py_NotImplemented);
    if (s.strong) maybe_warn_float_underpromotion(arith_name(op), arith_binary_op(op), a.get_data_type(), s.strong_dtype);
    auto out = maybe_without_gil(a.size(), {&a}, [&] { return pycauset::scalar_op(a, scalar_kind(op, reflected), s); });
    if (op == Arith::Div) maybe_warn_narrow_division(a.get_data_type(), s.kind == ScalarArg::Kind::Int, out->get_data_type());
    return py::cast(std::shared_ptr<VectorBase>(out.release()));
}


// v <op> other for a vector: element-wise, a bool vector (a bool matrix when broadcasting
// against a matrix makes more than one row). NotImplemented for operands that are not
// matrix-like.
inline py::object vector_compare(const VectorBase& v, const py::object& other, pycauset::CompareOp op) {
    check_vector_broadcast(v, other, false);
    // A unit vector against a scalar: a fill plus the active bit (no n-element write-out). Python
    // ints past int64 keep huge_int_compare's route.
    if (v.get_structure() == pycauset::Structure::UNIT_VECTOR) {
        bool fits = true;
        if (py::isinstance<py::int_>(other) && !py::isinstance<py::bool_>(other)) {
            int overflow = 0;
            (void)PyLong_AsLongLongAndOverflow(other.ptr(), &overflow);
            fits = overflow == 0;
        }
        if (py::isinstance<VectorBase>(other)) {  // two unit vectors: proxies again
            if (auto u = pycauset::unit_vector_compare(v, other.cast<const VectorBase&>(), op))
                return py::cast(std::shared_ptr<VectorBase>(u.release()));
        }
        if (fits) {
            if (const auto b = compare_operand(weak_scalar(v.get_data_type(), other))) {
                if (auto u = pycauset::unit_vector_compare(v, *b, op)) return py::cast(std::shared_ptr<VectorBase>(u.release()));
            }
        }
    }
    auto row = pycauset::as_row_matrix(v);
    std::unique_ptr<MatrixBase> out = huge_int_compare(*row, other, op);
    if (!out) {
        const auto b = compare_operand(weak_scalar(v.get_data_type(), other));
        if (!b) return py::reinterpret_borrow<py::object>(Py_NotImplemented);
        out = pycauset::compare(*row, *b, op);
    }
    // A 2-D right side keeps a 2-D result, as NumPy's (n,) with (1, n) gives (1, n).
    if (out->rows() != 1 || operand_is_2d(other)) return py::cast(std::shared_ptr<MatrixBase>(out.release()));
    return py::cast(std::shared_ptr<VectorBase>(
        pycauset::as_vector(std::move(out), v.is_transposed() || other_is_row(other)).release()));
}

// v[i], v[i] = x and `for x in v` through CPython's mapping and sequence slots
// (fast_subscript.hpp): an integer in range on an untransposed vector is the key vector_getitem /
// vector_setitem hand to vector_element_get / vector_element_set; any other call (a transposed
// vector is indexed as a (1, n) matrix) goes to the bound __getitem__ / __setitem__. B is the C++
// class the Python class is bound to.
namespace fast = pycauset_bindings::fast_subscript;

template <class B>
fast::GenericSlots g_vector_slots;

template <class B>
PyObject* vector_subscript(PyObject* self, PyObject* key) noexcept {
    const fast::GenericSlots& slots = g_vector_slots<B>;
    try {
        if (const B* typed = fast::held_value<B>(self, slots); typed != nullptr && !typed->is_transposed()) {
            const VectorBase& v = *typed;
            uint64_t i = 0;
            switch (fast::axis_index(key, v.size(), slots, i)) {
                case fast::Key::Index: return vector_element_get(v, i).release().ptr();
                case fast::Key::Error: return nullptr;
                case fast::Key::Other: break;
            }
        }
    } catch (...) {
        fast::set_python_error();
        return nullptr;
    }
    return slots.get(self, key);
}

// Iteration (PySeqIter asks for 0, 1, 2, ... until IndexError): the bound method raises it.
template <class B>
PyObject* vector_item(PyObject* self, Py_ssize_t i) noexcept {
    const fast::GenericSlots& slots = g_vector_slots<B>;
    try {
        if (const B* typed = fast::held_value<B>(self, slots);
            typed != nullptr && !typed->is_transposed() && i >= 0 && static_cast<uint64_t>(i) < typed->size()) {
            return vector_element_get(*typed, static_cast<uint64_t>(i)).release().ptr();
        }
    } catch (...) {
        fast::set_python_error();
        return nullptr;
    }
    return slots.item(self, i);
}

template <class B>
int vector_ass_subscript(PyObject* self, PyObject* key, PyObject* value) noexcept {
    const fast::GenericSlots& slots = g_vector_slots<B>;
    try {
        // A null value is `del v[key]`: the bound methods' (there is no __delitem__).
        if (B* typed = value != nullptr ? fast::held_value<B>(self, slots) : nullptr; typed != nullptr && !typed->is_transposed()) {
            VectorBase& v = *typed;
            uint64_t i = 0;
            switch (fast::axis_index(key, v.size(), slots, i)) {
                case fast::Key::Index: vector_element_set(v, i, py::reinterpret_borrow<py::object>(value)); return 0;
                case fast::Key::Error: return -1;
                case fast::Key::Other: break;
            }
        }
    } catch (...) {
        fast::set_python_error();
        return -1;
    }
    return slots.set(self, key, value);
}

template <class B>
void install_vector_slots(const py::object& getitem, const py::object& setitem) {
    fast::install(g_vector_slots<B>, py::type::of<B>(), getitem, setitem, &vector_subscript<B>, &vector_ass_subscript<B>,
                  &vector_item<B>);
}

} // namespace

void bind_vector_classes(py::module_& m) {
    py::reinterpret_borrow<py::class_<VectorBase, std::shared_ptr<VectorBase>>>(m.attr("VectorBase"))
        .def_property_readonly("backing_file", &VectorBase::get_backing_file)
        .def("get_backing_file", &VectorBase::get_backing_file)
        .def_property_readonly("is_temporary", &VectorBase::is_temporary)
        .def("close", &VectorBase::close)
        .def_property_readonly("size", &VectorBase::size, "Number of elements, as NumPy's ndarray.size.")
        .def_property_readonly("ndim", [](const VectorBase& v) { return v.is_transposed() ? 2 : 1; },
                               "Number of dimensions (len(shape): 1, or 2 for a transposed (1, n) vector).")
        .def("__len__", [](const VectorBase& v) -> uint64_t { return v.is_transposed() ? 1 : v.size(); })  // len of shape[0]
        .def("__bool__", [](const VectorBase& v) {  // NumPy's truth value (see MatrixBase)
            if (v.size() == 0) throw py::value_error("The truth value of an empty vector is ambiguous. Use `v.size > 0` to check that it is not empty.");
            if (v.size() != 1) {
                throw py::value_error("The truth value of a vector with more than one element is ambiguous");
            }
            return vector_element_get(v, 0).cast<bool>();
        })
        .def("__eq__", [](const VectorBase& v, const py::object& o) { return vector_compare(v, o, pycauset::CompareOp::Eq); }, py::arg("other"), py::is_operator())
        .def("__ne__", [](const VectorBase& v, const py::object& o) { return vector_compare(v, o, pycauset::CompareOp::Ne); }, py::arg("other"), py::is_operator())
        .def("__lt__", [](const VectorBase& v, const py::object& o) { return vector_compare(v, o, pycauset::CompareOp::Lt); }, py::arg("other"), py::is_operator())
        .def("__le__", [](const VectorBase& v, const py::object& o) { return vector_compare(v, o, pycauset::CompareOp::Le); }, py::arg("other"), py::is_operator())
        .def("__gt__", [](const VectorBase& v, const py::object& o) { return vector_compare(v, o, pycauset::CompareOp::Gt); }, py::arg("other"), py::is_operator())
        .def("__ge__", [](const VectorBase& v, const py::object& o) { return vector_compare(v, o, pycauset::CompareOp::Ge); }, py::arg("other"), py::is_operator())
        .def_property_readonly("seed", &VectorBase::get_seed)
        // The view flags are read-only (set_scalar(0.5) on an int32 matrix gave five
        // readers five answers); persistence restores conjugation through `_restore_conjugated`
        // (the factor and transpose come with the storage, `_open_storage`).
        .def_property_readonly("scalar", &VectorBase::get_scalar)
        .def("is_transposed", &VectorBase::is_transposed)
        .def("is_conjugated", &VectorBase::is_conjugated)
        // Internal (persistence): the saved conjugation flag (`conj()` sets it on every dtype).
        .def("_restore_conjugated", [](VectorBase& o) { o.set_conjugated(true); })
        .def_property_readonly(
            "dtype",
            [](const VectorBase& v) { return std::string(pycauset::dtype_name(v.get_data_type())); },
            "Element type, e.g. 'float64', 'int32', 'bool' (bit), 'complex_float64'.")
        .def("get", [](const VectorBase& v, const py::object& i) { return vector_element_get(v, index_arg(i, v.size())); }, py::arg("i"))
        .def("set", [](VectorBase& v, int64_t i, const py::object& value) { vector_element_set(v, index_arg(i, v.size()), value); },
             py::arg("i"), py::arg("value"))
        .def("__getitem__", &vector_getitem, py::arg("key"))
        .def("__setitem__", &vector_setitem, py::arg("key"), py::arg("value"))
        .def("fill", [](VectorBase& v, const py::object& value) {
            // v[:] = value: the bulk write through the vector's row (its casts and checks). Element
            // by element through Python objects, pc.ones(10**8, dtype="int8") took 3 s, 300x the
            // matrix's fill (VERIFY 279).
            // A dense vector: the matrix's typed fill over its 1 x n row (one parallel store; the
            // general write of a broadcast scalar took 77 ms for 10^7 int8, the row's fill 6 ms).
            // The row shares the storage: its fill copies a shared one (copy on write), which the
            // vector then takes, and the factor the vector carried no longer applies.
            if (v.get_structure() == pycauset::Structure::VECTOR && v.size() > 0) {
                auto row = pycauset::as_row_matrix(v);
                if (row->shared_mapper() == v.shared_mapper()) {
                    row->set_transposed(false);
                    bool done = false;
                    pycauset::visit_matrix(*row, [&](auto& typed) {
                        using M = std::remove_reference_t<decltype(typed)>;
                        if constexpr (requires { typed.fill(pycauset_bindings::indexing::element_from_py<M>(value)); }) {
                            typed.fill(pycauset_bindings::indexing::element_from_py<M>(value));
                            done = true;
                        }
                    });
                    if (done) {
                        if (row->shared_mapper() != v.shared_mapper()) v.adopt_storage(row->shared_mapper());
                        v.set_scalar(1.0);
                        v.set_conjugated(false);
                        return;
                    }
                }
            }
            vector_setitem(v, py::slice(py::none(), py::none(), py::none()), value);
        }, py::arg("value"))
        .def(
            "__repr__",
            [](py::object self) {
                const auto& v = self.cast<const VectorBase&>();
                std::string type_name = py::str(py::type::of(self).attr("__name__"));

                std::ostringstream oss;
                if (v.is_transposed()) {
                    oss << "<" << type_name << " shape=(1, " << v.size() << ") dtype=" << pycauset::dtype_name(v.get_data_type()) << " transposed=True>";
                } else {
                    oss << "<" << type_name << " shape=(" << v.size() << ",) dtype=" << pycauset::dtype_name(v.get_data_type()) << " transposed=False>";
                }
                return oss.str();
            })
        .def(
            "__str__",
            [](py::object self) {
                return py::cast<std::string>(self.attr("__repr__")());
            })
        .def_property_readonly("shape", [](const VectorBase& v) {
            if (v.is_transposed()) {
                return py::make_tuple(1, v.size());
            }
            return py::make_tuple(v.size());
        })
        .def(
            "_to_numpy_fast",
            [](const VectorBase& v, bool allow_huge) -> py::object {
                // pycauset.to_numpy: the same exporter as __array__, with the allow_huge policy.
                if (!allow_huge) pycauset::bindings::ensure_numpy_export_allowed(v);
                py::object out = pycauset_bindings::export_matrix_numpy(*pycauset::as_row_matrix(v));
                if (!v.is_transposed()) out = out.attr("reshape")(static_cast<py::ssize_t>(v.size()));
                return out;
            },
            py::arg("allow_huge") = false)
        .def_property_readonly(
            "T",
            [](const VectorBase& v) {
                auto out = v.transpose("");
                return std::shared_ptr<VectorBase>(out.release());
            })
        .def_property_readonly(
            "H",
            [](const VectorBase& v) {
                auto out = v.transpose("");
                out->set_conjugated(is_complex_dtype(v.get_data_type()) && !v.is_conjugated());
                return std::shared_ptr<VectorBase>(out.release());
            })
        .def(
            "transpose",
            [](const VectorBase& v) {
                auto out = v.transpose("");
                return std::shared_ptr<VectorBase>(out.release());
            })
        .def("conjugate", &vector_conj)  // NumPy has both names
        .def("conj", &vector_conj)
        .def(
            "dot",
            // A transposed vector is the (1, n) row of `@`: v.dot(w.T) is v @ w.T, the outer product
            // (it was the inner product, VERIFY 187).
            [](const py::object& self, const std::shared_ptr<VectorBase>& b) -> py::object {
                const auto& a = self.cast<const VectorBase&>();
                if (a.is_transposed() || b->is_transposed()) return self.attr("__matmul__")(b);
                return vector_dot(a, *b);
            },
            py::arg("other").none(false))
        // v.dot(M) is v @ M, as NumPy's ndarray.dot (it took vectors only).
        .def(
            "dot",
            [](const VectorBase& a, const std::shared_ptr<MatrixBase>& mtx) { return vecmat(a, *mtx); },
            py::arg("other").none(false))
        // Anything else is v @ other (a NumPy array), or a TypeError in words (None reached the
        // overloads above as a null pointer: a segfault).
        .def(
            "dot",
            [](const py::object& self, const py::object& other) -> py::object {
                py::object r = self.attr("__matmul__")(other);
                if (r.is(py::reinterpret_borrow<py::object>(Py_NotImplemented)))
                    throw py::type_error(std::string("dot: other must be a vector, a matrix or a NumPy array, not ") +
                                         Py_TYPE(other.ptr())->tp_name);
                return r;
            },
            py::arg("other"))
        // Bitwise ops through the matrix machinery (1 x n bridge, math/Bitwise.cpp).
        .def("__and__", [](const VectorBase& a, const py::object& o) { return vector_bitwise(a, o, pycauset::BitwiseOp::And); }, py::arg("other").none(false), py::is_operator())
        .def("__rand__", [](const VectorBase& a, const py::object& o) { return vector_bitwise(a, o, pycauset::BitwiseOp::And); }, py::arg("other"), py::is_operator())
        .def("__or__", [](const VectorBase& a, const py::object& o) { return vector_bitwise(a, o, pycauset::BitwiseOp::Or); }, py::arg("other"), py::is_operator())
        .def("__ror__", [](const VectorBase& a, const py::object& o) { return vector_bitwise(a, o, pycauset::BitwiseOp::Or); }, py::arg("other"), py::is_operator())
        .def("__xor__", [](const VectorBase& a, const py::object& o) { return vector_bitwise(a, o, pycauset::BitwiseOp::Xor); }, py::arg("other"), py::is_operator())
        .def("__rxor__", [](const VectorBase& a, const py::object& o) { return vector_bitwise(a, o, pycauset::BitwiseOp::Xor); }, py::arg("other"), py::is_operator())
        .def("__invert__", [](const VectorBase& a) { return vector_bitwise(a, py::none(), pycauset::BitwiseOp::And, true); }, py::is_operator())
        .def("__add__", [](const VectorBase& a, const py::object& b) { return vector_arith(a, b, Arith::Add, false); }, py::arg("other"), py::is_operator())
        .def("__radd__", [](const VectorBase& a, const py::object& b) { return vector_arith(a, b, Arith::Add, true); }, py::arg("other"), py::is_operator())
        .def("__sub__", [](const VectorBase& a, const py::object& b) { return vector_arith(a, b, Arith::Sub, false); }, py::arg("other"), py::is_operator())
        .def("__rsub__", [](const VectorBase& a, const py::object& b) { return vector_arith(a, b, Arith::Sub, true); }, py::arg("other"), py::is_operator())
        .def("__mul__", [](const VectorBase& a, const py::object& b) { return vector_arith(a, b, Arith::Mul, false); }, py::arg("other"), py::is_operator())
        .def("__rmul__", [](const VectorBase& a, const py::object& b) { return vector_arith(a, b, Arith::Mul, true); }, py::arg("other"), py::is_operator())
        .def("__truediv__", [](const VectorBase& a, const py::object& b) { return vector_arith(a, b, Arith::Div, false); }, py::arg("other"), py::is_operator())
        .def("__rtruediv__", [](const VectorBase& a, const py::object& b) { return vector_arith(a, b, Arith::Div, true); }, py::arg("other"), py::is_operator())
        .def("__neg__", [](const VectorBase& a) { return std::shared_ptr<VectorBase>(pycauset::negate(a).release()); })
        .def(
            "__pos__",
            [](const VectorBase& a) {
                // As the matrices' unary + (it was missing): a new vector with the same values
                // (the factor-one view); NumPy 2 has no `positive` for bool.
                if (a.get_data_type() == DataType::BIT) throw pycauset::dtype_error("unary + is not supported for bool vectors");
                return std::shared_ptr<VectorBase>(
                    pycauset::scalar_op(a, pycauset::ScalarOpKind::Mul, pycauset::ScalarArg::from_int64(1)).release());
            },
            py::is_operator())
        .def(
            "__matmul__",
            [](const VectorBase& a, const std::shared_ptr<VectorBase>& b) -> py::object {
                // Col @ Row -> Outer product; Row @ Row is undefined (a (1, n) by a (1, n), as
                // NumPy: it was the inner product, VERIFY 187); otherwise dot.
                // A (1, 1) row times a (1, k) row (k >= 1) is NumPy's (1, k) matrix: the outer product of the
                // single element with the row (VERIFY 268).
                if (a.is_transposed() && b->is_transposed() && a.size() == 1)
                    return py::cast(std::shared_ptr<MatrixBase>(pycauset::outer_product(a, *b, "").release()));
                if (a.is_transposed() && b->is_transposed() && b->size() != 1)
                    throw py::value_error("matmul: a row (1, " + std::to_string(a.size()) + ") times a row (1, " +
                                          std::to_string(b->size()) + "): the inner product is v.T @ w");
                if (!a.is_transposed() && b->is_transposed()) {
                    auto out = pycauset::outer_product(a, *b, "");
                    return py::cast(std::shared_ptr<MatrixBase>(out.release()));
                }
                return vector_dot(a, *b);
            },
            py::arg("other").none(false), py::is_operator())
        .def(
            "__matmul__",
            [](const VectorBase& a, const std::shared_ptr<MatrixBase>& mtx) { return vecmat(a, *mtx); },
            py::arg("other").none(false), py::is_operator())
        // NumPy operands, as matrices take them: v @ arr and arr @ v (NumPy
        // defers to us, __array_ufunc__ = None). 1-D: the dot; 2-D: the vector-matrix product.
        .def(
            "__matmul__",
            [](const VectorBase& a, const py::array& b) -> py::object {
                if (b.ndim() == 1) return vector_dot(a, *vector_from_numpy(b));
                if (b.ndim() == 2) return py::cast(vecmat(a, *matrix_from_numpy(b)));
                throw py::value_error("matmul: a NumPy operand must be 1-D or 2-D");
            },
            py::arg("other"), py::is_operator())
        .def(
            "__rmatmul__",
            [](const py::object& self, const py::array& b) -> py::object {
                const VectorBase& a = self.cast<const VectorBase&>();
                // A transposed vector is the (1, n) row of `@`: the array converted and the
                // product taken as with a PyCauset operand (ndarray @ v.T dropped the transpose:
                // the inner product for a 1-D array, a matrix-vector product for an (n, n) one).
                if (a.is_transposed()) {
                    py::object lhs = b.ndim() == 1 ? py::cast(vector_from_numpy(b)) : py::cast(matrix_from_numpy(b));
                    return py::module_::import("operator").attr("matmul")(lhs, self);
                }
                if (b.ndim() == 1) return vector_dot(*vector_from_numpy(b), a);
                if (b.ndim() == 2) {
                    auto m = matrix_from_numpy(b);
                    warn_product("matmul", promotion::BinaryOp::MatrixVectorMultiply, m->get_data_type(), a.get_data_type());
                    return py::cast(std::shared_ptr<VectorBase>(pycauset::matrix_vector_multiply(*m, a).release()));
                }
                throw py::value_error("matmul: a NumPy operand must be 1-D or 2-D");
            },
            py::arg("other"), py::is_operator());

    // One Python class per structure; dtype is an attribute.
    py::class_<pycauset::DenseVectorBase, VectorBase, std::shared_ptr<pycauset::DenseVectorBase>>(
        m, "DenseVector", "Dense vector of any dtype. Prefer pycauset.vector / zeros to construct.")
        .def(py::init([](int64_t n, const py::object& dtype) {
                 auto obj = pycauset::ObjectFactory::create_vector(dim_arg(n), dtype_arg(dtype), pycauset::Structure::VECTOR, "");
                 auto* typed = dynamic_cast<pycauset::DenseVectorBase*>(obj.get());
                 if (typed == nullptr) throw std::logic_error("factory returned the wrong vector structure");
                 obj.release();
                 return std::shared_ptr<pycauset::DenseVectorBase>(typed);
             }),
             py::arg("n"), py::arg("dtype") = "float64");

    py::class_<UnitVector, VectorBase, std::shared_ptr<UnitVector>>(m, "UnitVector", "Standard basis vector e_k (read-only).")
        .def(py::init([](int64_t n, int64_t active_index, const py::object& dtype) {
                 const uint64_t size = dim_arg(n);
                 return std::make_shared<UnitVector>(size, index_arg(active_index, size), "", dtype_arg(dtype));
             }),
             py::arg("n"), py::arg("active_index"), py::arg("dtype") = "float64")
        .def_property_readonly("active_index", &UnitVector::get_active_index);

    // v[i], v[i] = x and `for x in v` without pybind11's dispatch (fast_subscript.hpp), on every
    // vector class (all bound above).
    {
        const py::object vector_base = m.attr("VectorBase");
        const py::object getitem = py::getattr(vector_base, "__getitem__");
        const py::object setitem = py::getattr(vector_base, "__setitem__");
        install_vector_slots<VectorBase>(getitem, setitem);
        install_vector_slots<pycauset::DenseVectorBase>(getitem, setitem);
        install_vector_slots<UnitVector>(getitem, setitem);
    }

    // pycauset.materialize of a vector (its page promises a matrix or a vector; it took matrices
    // only): a view (a factor, a conjugation) written out, the orientation kept; a stored vector,
    // and a unit vector (it stores nothing: its factor is its value, as an identity's), as they are.
    m.def("materialize", [](const std::shared_ptr<VectorBase>& v) -> std::shared_ptr<VectorBase> {
        if (v->get_structure() == pycauset::Structure::UNIT_VECTOR ||
            (v->get_scalar() == std::complex<double>(1.0, 0.0) && !v->is_conjugated()))
            return v;
        auto row = pycauset::convert(*pycauset::as_row_matrix(*v), v->get_data_type(), pycauset::Keep::Structure);
        return std::shared_ptr<VectorBase>(pycauset::as_vector(std::move(row), v->is_transposed()).release());
    }, py::arg("vector").none(false), "The vector with its elements stored (a view written out).");
}
