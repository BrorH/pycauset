// A size argument of a bound constructor (`pc.DenseMatrix(1e3)`, `pc.TriangularMatrix(100.0)`):
// an integer (Python's or NumPy's) or a float that holds a whole number, as the Python layer's
// coercion.as_count takes them. bool, 2.8, nan and inf raise TypeError. pybind11's own integer
// caster refuses every float.
#pragma once

#include <pybind11/pybind11.h>

#include <cmath>
#include <cstdint>
#include <string>

namespace pycauset_bindings {
struct SizeArg {
    int64_t v = 0;
    operator int64_t() const { return v; }
};
}  // namespace pycauset_bindings

namespace pybind11::detail {
template <>
struct type_caster<pycauset_bindings::SizeArg> {
public:
    PYBIND11_TYPE_CASTER(pycauset_bindings::SizeArg, const_name("int"));

    bool load(handle src, bool) {
        PyObject* o = src.ptr();
        if (!o) return false;
        const std::string type_name = Py_TYPE(o)->tp_name;
        if (PyBool_Check(o) || type_name == "numpy.bool" || type_name == "numpy.bool_")
            throw type_error("a size must be an integer, not bool");
        if (PyIndex_Check(o)) {
            object i = reinterpret_steal<object>(PyNumber_Index(o));
            if (!i) {
                PyErr_Clear();
                return false;
            }
            const long long x = PyLong_AsLongLong(i.ptr());
            if (x == -1 && PyErr_Occurred()) {
                PyErr_Clear();
                throw value_error("Maximum allowed dimension exceeded");
            }
            value.v = static_cast<int64_t>(x);
            return true;
        }
        if (PyFloat_Check(o) || PyObject_HasAttrString(o, "__float__")) {
            const double d = PyFloat_AsDouble(o);
            if (d == -1.0 && PyErr_Occurred()) {
                PyErr_Clear();
                return false;
            }
            if (!std::isfinite(d) || d != std::floor(d))
                throw type_error("a size must be an integer (a float only when it holds one, such as 1e3), not " +
                                 std::string(str(src)));
            if (std::fabs(d) >= 9223372036854775808.0) throw value_error("Maximum allowed dimension exceeded");
            value.v = static_cast<int64_t>(d);
            return true;
        }
        return false;
    }

    static handle cast(const pycauset_bindings::SizeArg& src, return_value_policy, handle) {
        return PyLong_FromLongLong(src.v);
    }
};
}  // namespace pybind11::detail
