#pragma once
#include "pycauset/math/Reductions.hpp"
// Python value -> matrix/vector element, with NumPy assignment semantics: integers must fit
// the dtype (error otherwise, as NumPy 2); floats assigned to integer dtypes truncate toward
// zero; complex values can't go into real dtypes; bit dtypes take 0/1/False/True only.
#include <cmath>
#include <complex>
#include <limits>
#include <string>
#include <type_traits>

#include "bindings_common.hpp"
#include "pycauset/core/Float16.hpp"
#include "pycauset/core/Int128.hpp"
#include "pycauset/math/DtypeRules.hpp"

namespace pycauset_bindings {

[[noreturn]] inline void throw_overflow(const std::string& msg) {
    PyErr_SetString(PyExc_OverflowError, msg.c_str());
    throw py::error_already_set();
}

// A value stored into a bool element: its truth value, as NumPy's bool assignment (B[0, 0] = 2.5
// is True, = None is False).
inline bool coerce_bit_value(const py::handle& value) {
    const int t = PyObject_IsTrue(value.ptr());
    if (t < 0) throw py::error_already_set();
    return t == 1;
}

// float(value), with Python's own errors: a string that is no number is a ValueError and a
// non-number a TypeError, as NumPy's element assignment.
// Numeric strings convert, as in NumPy.
inline double py_float(const py::object& value) {
    PyObject* f = PyNumber_Float(value.ptr());
    if (f == nullptr) throw py::error_already_set();
    const double d = PyFloat_AsDouble(f);
    Py_DECREF(f);
    return d;
}

template <typename E>
E py_to_element_rules(const py::object& value);

// How an element type travels to and from NumPy: the array dtype it is cast to (`dtype`), the C
// type its values are read as (`type`) and the element of one (`from`). pybind11 has no NumPy type
// for the half-precision elements: float16 travels as NumPy float16 bits (the same IEEE half,
// NumPy's own rounding); complex_float16 has no NumPy dtype (`exists` false) and travels as
// complex128, each part rounded once to half (through complex64 a float64 value near a half
// midpoint was rounded twice, to the wrong neighbour: 14548.00048828125 gave 14544, float16 14552).
template <typename T>
struct NumpyWire {
    using type = T;
    static constexpr bool exists = true, direct = true;  // direct: the wire values are the elements
    static py::dtype dtype() { return py::dtype::of<T>(); }
    static py::object array(const py::object& a) { return a; }  // the array whose buffer holds `type`
    static T from(T w) { return w; }
};
template <>
struct NumpyWire<pycauset::float16_t> {
    using type = uint16_t;  // the bits
    static constexpr bool exists = true, direct = false;
    static py::dtype dtype() { return py::dtype("float16"); }
    static py::object array(const py::object& a) { return a.attr("astype")(dtype()).attr("view")("uint16"); }
    static pycauset::float16_t from(uint16_t w) { return pycauset::float16_t(w); }
};
template <>
struct NumpyWire<pycauset::complex_half> {
    using type = std::complex<double>;
    static constexpr bool exists = false, direct = false;
    static py::dtype dtype() { return py::dtype("complex128"); }
    static py::object array(const py::object& a) { return a; }
    static pycauset::complex_half from(std::complex<double> w) { return static_cast<pycauset::complex_half>(w); }
};

// A NumPy scalar or 0-d array (np.float64 and np.complex128 are Python float / complex
// subclasses, and NumPy scalars too).
inline bool is_numpy_scalar_value(const py::object& value) {
    const py::handle generic = PYCAUSET_PY_ONCE(py::module_::import("numpy").attr("generic"));
    if (py::isinstance(value, generic)) return true;
    return py::isinstance<py::array>(value) && py::array::ensure(value).ndim() == 0;
}

// A datetime64 / timedelta64 value (a NumPy scalar or array, a list of them) is refused as the
// constructors refuse those dtypes (NumPy itself stores the count for some target dtypes and
// raises for others).
inline void refuse_time_values(const py::object& value) {
    PyObject* p = value.ptr();
    if (PyLong_CheckExact(p) || PyFloat_CheckExact(p) || PyComplex_CheckExact(p) || PyBool_Check(p)) return;  // the common case
    auto is_time = [](const py::handle h) {
        return py::isinstance(h, PYCAUSET_PY_ONCE(py::module_::import("numpy").attr("datetime64"))) ||
               py::isinstance(h, PYCAUSET_PY_ONCE(py::module_::import("numpy").attr("timedelta64")));
    };
    py::object probe = value;
    if (!py::isinstance<py::array>(value)) {
        if (is_time(value)) probe = py::module_::import("numpy").attr("asarray")(value);
        else if (!(py::isinstance<py::list>(value) || py::isinstance<py::tuple>(value))) return;
        else {
            bool any_time = false;
            for (const py::handle item : value) any_time = any_time || is_time(item);
            if (!any_time) return;
            probe = py::module_::import("numpy").attr("asarray")(value);
        }
    }
    const py::object dt = probe.attr("dtype");
    const std::string kind = dt.attr("kind").cast<std::string>();
    if (kind == "M" || kind == "m")
        throw py::type_error("Unsupported NumPy dtype " + py::str(dt).cast<std::string>() + " for a pycauset object");
}

// Python value -> element. Python numbers follow NumPy's rules for them (py_to_element_rules: an
// int must fit, a complex cannot go into a real dtype). A NumPy scalar or 0-d array those rules
// refuse (np.int64(-1) into uint8, np.complex128 into float64) is cast as NumPy's element
// assignment casts it: unsafe, with NumPy's ComplexWarning (255; the real part). Except that NumPy range-checks a scalar (not a 0-d array) into a signed integer
// dtype, after truncation and by a complex one's real part: np.int64(300) or np.float64(128.0)
// into int8 raises OverflowError. A non-finite NumPy float scalar into any integer dtype raises
// as a Python float does (NumPy does for signed dtypes; unsigned ones get a platform-dependent
// value there). The refusal is the rare case: the common writes make no NumPy call.
template <typename E>
E py_to_element(const py::object& value) {
    auto numpy_cast = [&]() -> py::object {
        if (!NumpyWire<E>::exists) return py::object();
        return py::module_::import("numpy").attr("asarray")(value).attr("astype")(NumpyWire<E>::dtype()).attr("item")();
    };
    using R = pycauset::rules::Rules<E>;
    // A sequence for one element is NumPy's ValueError.
    PyObject* p = value.ptr();
    if (!PyFloat_Check(p) && !PyLong_Check(p) && !PyComplex_Check(p) &&
        (PyList_Check(p) || PyTuple_Check(p) || py::isinstance<pycauset::MatrixBase>(value) ||
         py::isinstance<pycauset::VectorBase>(value) ||
         (py::isinstance<py::array>(value) && py::reinterpret_borrow<py::array>(value).ndim() > 0))) {
        throw py::value_error("setting an array element with a sequence.");
    }
    refuse_time_values(value);  // (returns at once for Python numbers)
    try {
        return py_to_element_rules<E>(value);
    } catch (const py::error_already_set& e) {
        // (A 0-d array's nan into an integer dtype, ValueError for a float, is cast as NumPy casts
        // it too: np.array(np.nan) into int32 is -2**31, as `np.array(np.inf)` already was.)
        const bool zero_d_nan = e.matches(PyExc_ValueError) && py::isinstance<py::array>(value) && is_numpy_scalar_value(value);
        if (!zero_d_nan && (!(e.matches(PyExc_OverflowError) || e.matches(PyExc_TypeError)) || !is_numpy_scalar_value(value)))
            throw;
        if constexpr (R::is_int) {
            if (e.matches(PyExc_OverflowError) && !py::isinstance<py::array>(value)) {
                if constexpr (R::kind == pycauset::rules::Kind::Signed) throw;
                const py::handle floating = PYCAUSET_PY_ONCE(py::module_::import("numpy").attr("floating"));
                if (py::isinstance(value, floating) && !std::isfinite(py_float(value))) throw;
            }
        }
    } catch (const py::value_error&) {
        if (!(py::isinstance<py::array>(value) && is_numpy_scalar_value(value))) throw;
    } catch (const py::type_error&) {
        if (!is_numpy_scalar_value(value)) throw;
        if constexpr (R::kind == pycauset::rules::Kind::Signed) {
            if (!py::isinstance<py::array>(value)) {
                const py::handle complexfloating =
                    PYCAUSET_PY_ONCE(py::module_::import("numpy").attr("complexfloating"));
                if (py::isinstance(value, complexfloating)) (void)py_to_element_rules<E>(value.attr("real"));
            }
        }
    }
    const py::object cast = numpy_cast();
    if (!cast) return py_to_element_rules<E>(value);  // raises again
    return py_to_element_rules<E>(cast);
}

template <typename E>
E py_to_element_rules(const py::object& value) {
    using R = pycauset::rules::Rules<E>;
    if constexpr (R::is_bool) {
        return coerce_bit_value(value);
    } else if constexpr (R::is_int) {
        if (PyComplex_Check(value.ptr())) throw py::type_error("can't assign a complex value to an integer matrix");
        if (PyUnicode_Check(value.ptr())) {  // int(value), as NumPy: '3' is 3, '1.5' a ValueError
            PyObject* i = PyNumber_Long(value.ptr());
            if (i == nullptr) throw py::error_already_set();
            return py_to_element<E>(py::reinterpret_steal<py::object>(i));
        }
        if (!PyIndex_Check(value.ptr())) {  // floats (Python or NumPy): truncate like NumPy
            const double d = py_float(value);
            // NumPy's errors: inf does not fit (OverflowError), nan is not a number (ValueError).
            if (std::isnan(d)) throw py::value_error("cannot convert float NaN to integer");
            if (std::isinf(d)) throw_overflow("cannot convert float infinity to integer");
            const long double t = std::trunc(static_cast<long double>(d));
            if (t < static_cast<long double>(std::numeric_limits<E>::min()) ||
                t > static_cast<long double>(std::numeric_limits<E>::max())) {
                throw_overflow("value out of range for the matrix dtype");
            }
            return static_cast<E>(t);
        }
        py::int_ iv(value);  // accepts Python ints, bools and NumPy integer scalars
        // (A NumPy integer scalar is not a "Python integer": the message names it by its value.)
        const std::string kind = PyLong_CheckExact(value.ptr()) ? "Python integer " : "integer ";
        if constexpr (R::kind == pycauset::rules::Kind::Signed) {
            int overflow = 0;
            const long long v = PyLong_AsLongLongAndOverflow(iv.ptr(), &overflow);
            if (overflow != 0 || v < std::numeric_limits<E>::min() || v > std::numeric_limits<E>::max()) {
                throw_overflow(kind + py::str(iv).cast<std::string>() + " out of bounds for the matrix dtype");
            }
            return static_cast<E>(v);
        } else {
            if (PyObject_RichCompareBool(iv.ptr(), py::int_(0).ptr(), Py_LT) == 1) {
                throw_overflow(kind + py::str(iv).cast<std::string>() + " out of bounds for the matrix dtype");
            }
            const unsigned long long v = PyLong_AsUnsignedLongLong(iv.ptr());
            if (PyErr_Occurred() || v > std::numeric_limits<E>::max()) {
                PyErr_Clear();
                throw_overflow(kind + py::str(iv).cast<std::string>() + " out of bounds for the matrix dtype");
            }
            return static_cast<E>(v);
        }
    } else if constexpr (R::is_real) {
        // None is NaN for float dtypes, as in NumPy.
        if (PyComplex_Check(value.ptr())) throw py::type_error("can't assign a complex value to a real matrix");
        return static_cast<E>(value.is_none() ? std::numeric_limits<double>::quiet_NaN() : py_float(value));
    } else {
        // complex(value), with Python's errors and its string parsing ('1+2j'), as NumPy.
        // None is nan + nan j, as NumPy (complex(nan) would be nan + 0j).
        if (value.is_none()) return E(std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN());
        const py::handle complex_type = PYCAUSET_PY_ONCE(py::module_::import("builtins").attr("complex"));
        const py::object z = complex_type(value);
        return static_cast<E>(z.template cast<std::complex<double>>());
    }
}

// An element as the Python value NumPy's item() gives: bool, int, float or complex.
template <typename E>
py::object element_to_py(E x) {
    using R = pycauset::rules::Rules<E>;
    if constexpr (R::is_bool) return py::bool_(x);
    else if constexpr (R::is_int) return py::int_(x);
    else {
        const std::complex<double> z = R::to_complex(x);
        if constexpr (R::is_real) return py::float_(z.real());
        else return py::reinterpret_steal<py::object>(PyComplex_FromDoubles(z.real(), z.imag()));
    }
}

// Exact Python int from a 128-bit integer (results of exact integer reductions).
inline py::object int128_to_py(pycauset::int128 v) {
    if (v >= static_cast<pycauset::int128>(std::numeric_limits<int64_t>::min()) &&
        v <= static_cast<pycauset::int128>(std::numeric_limits<int64_t>::max())) {
        return py::int_(static_cast<int64_t>(v));
    }
    const bool neg = v < 0;
    const pycauset::uint128 mag = neg ? static_cast<pycauset::uint128>(-(v + 1)) + 1 : static_cast<pycauset::uint128>(v);
    py::object out = py::int_(static_cast<uint64_t>(mag >> 64)).attr("__lshift__")(64).attr("__or__")(
        py::int_(static_cast<uint64_t>(mag)));
    return neg ? out.attr("__neg__")() : out;
}

// NumPy result kinds of a reduction: exact int for integer/bit, float for real, complex for
// complex.
inline py::object reduction_to_py(const pycauset::ReductionValue& r) {
    switch (r.kind) {
        case pycauset::ReductionValue::Kind::Int: return int128_to_py(r.i);
        case pycauset::ReductionValue::Kind::Real: return py::float_(r.r);
        case pycauset::ReductionValue::Kind::Complex: return py::cast(r.c);
    }
    return py::none();
}

}  // namespace pycauset_bindings
