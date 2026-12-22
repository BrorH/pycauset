#pragma once
// The operand front (documentation/dev/design/VECTORS_AS_MATRICES.md, "The operand front"): what
// the other side of a binary operator is, decided once for every operator of the matrix and vector
// bindings (+ - * /, **, the comparisons, & | ^). Each operator decided for itself before (a ladder
// per operator, four scalar rules), and they disagreed: M + [1, 2] raised where M // [1, 2] worked,
// a 0-d array was a scalar for some and refused by others (catalog 113).
//
// A scalar is a Python or NumPy scalar or a 0-d array's value (to_scalar_arg: NEP 50's weak and
// strong). A list, a tuple or an ndarray is imported once (numpy_import), 1-d as a vector and 2-d
// as a matrix, as NumPy's np.asarray reads it (a range too: v + range(3) is v + [0, 1, 2]). A
// matrix or vector is itself. Anything else is no operand (the operator returns NotImplemented). What each operator then makes of a scalar stays
// its own, as NumPy's do: arithmetic computes with it (scalar_op), a comparison compares by value
// (compare_scalar), a bitwise operator takes it in the other operand's integer dtype when it fits.

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "numpy_import.hpp"
#include "scalar_args.hpp"
#include "bindings_common.hpp"
#include "pycauset/math/BinaryFunctions.hpp"
#include "pycauset/math/Compare.hpp"
#include "pycauset/math/ValueBounds.hpp"
#include "pycauset/math/VectorOps.hpp"

namespace pycauset_bindings {

struct Operand {
    enum class Kind { None, Scalar, Matrix, Vector };
    Kind kind = Kind::None;
    pycauset::ScalarArg scalar;                    // Kind::Scalar
    bool beyond_float = false;                     // Kind::Scalar: a Python int past float64's range
    py::object value;                              // Kind::Scalar: the value as Python holds it
    std::shared_ptr<pycauset::MatrixBase> matrix;  // Kind::Matrix: a matrix, a 2-d array or nested list
    std::shared_ptr<pycauset::VectorBase> vector;  // Kind::Vector: a vector, a 1-d array or flat list

    explicit operator bool() const { return kind != Kind::None; }
    bool is_scalar() const { return kind == Kind::Scalar; }
    // The scalar as arithmetic computes with it. A Python int past float64's range has no value
    // there (NumPy 2's OverflowError); a comparison answers it (huge_int_compare).
    const pycauset::ScalarArg& number() const {
        if (beyond_float) throw std::overflow_error("int too large to convert to float");
        return scalar;
    }
    // NumPy's shape of the operand: (n,) for a vector, (1, n) for a transposed one.
    std::vector<uint64_t> shape() const {
        if (kind == Kind::Matrix) return {matrix->rows(), matrix->cols()};
        if (kind == Kind::Vector) return vector->is_transposed() ? std::vector<uint64_t>{1, vector->size()} : std::vector<uint64_t>{vector->size()};
        return {};
    }
    // A transposed vector: a row, which a vector result keeps.
    bool row() const { return kind == Kind::Vector && vector->is_transposed(); }
    // The operand as the engine computes on it: a vector as its 1 x n row; null for a scalar.
    std::shared_ptr<pycauset::MatrixBase> as_matrix() const {
        if (kind == Kind::Matrix) return matrix;
        if (kind == Kind::Vector) return std::shared_ptr<pycauset::MatrixBase>(pycauset::as_row_matrix(*vector).release());
        return nullptr;
    }
};

inline Operand operand_of(const py::handle& other_in) {
    Operand o;
    py::object other = py::reinterpret_borrow<py::object>(other_in);
    if (is_matrix_object(other)) {
        o.kind = Operand::Kind::Matrix;
        o.matrix = other.cast<std::shared_ptr<pycauset::MatrixBase>>();
        return o;
    }
    if (is_vector_object(other)) {
        o.kind = Operand::Kind::Vector;
        o.vector = other.cast<std::shared_ptr<pycauset::VectorBase>>();
        return o;
    }
    if (py::isinstance<py::list>(other) || py::isinstance<py::tuple>(other) || PyRange_Check(other.ptr()))
        other = PYCAUSET_PY_ONCE(py::module_::import("numpy").attr("asarray"))(other);
    if (py::isinstance<py::array>(other)) {
        const py::array arr = other.cast<py::array>();
        switch (arr.ndim()) {
            case 0: other = arr[py::tuple()]; break;  // the scalar it holds, as NumPy reads it
            case 1:
                o.kind = Operand::Kind::Vector;
                o.vector = numpy_import::vector_from_numpy(arr);
                return o;
            case 2:
                o.kind = Operand::Kind::Matrix;
                o.matrix = numpy_import::matrix_from_numpy(arr);
                return o;
            default:
                throw py::value_error("an operand of " + std::to_string(arr.ndim()) +
                                      " dimensions: PyCauset's objects have one or two");
        }
    }
    if (PyLong_Check(other.ptr()) && !PyBool_Check(other.ptr())) {
        // Past float64's range (PyLong_AsDouble would raise): its sign is all a comparison needs.
        const double d = PyLong_AsDouble(other.ptr());
        if (d == -1.0 && PyErr_Occurred()) {
            if (!PyErr_ExceptionMatches(PyExc_OverflowError)) throw py::error_already_set();
            PyErr_Clear();
            o.kind = Operand::Kind::Scalar;
            o.value = other;
            o.beyond_float = true;
            o.scalar = pycauset::ScalarArg::from_double(other > py::int_(0) ? HUGE_VAL : -HUGE_VAL);
            o.scalar.beyond_64_bits = true;
            return o;
        }
    }
    if (to_scalar_arg(other, o.scalar)) {
        o.kind = Operand::Kind::Scalar;
        o.value = other;
    }
    return o;
}

// A comparison's scalar as the 1 x 1 matrix it compares with (scalar_operand, NEP 50): a weak
// scalar is rounded to a float operand's precision first (float32 [0.1] == 0.1 and float32
// [16777216] == 16777217 are True, as NumPy 2's); against an integer or bool operand a Python int
// is compared by its value, held in int64 or uint64 (NumPy 2 compares int8 [1] == 300 as False
// instead of raising). Python ints past 64 bits: huge_int_compare.
inline std::unique_ptr<pycauset::MatrixBase> compare_scalar(pycauset::DataType a, pycauset::ScalarArg s) {
    if (s.kind == pycauset::ScalarArg::Kind::Int && !s.strong && pycauset::is_integer_or_bit(a)) {
        s.strong = true;
        s.strong_dtype = s.negative || s.u <= static_cast<uint64_t>(INT64_MAX) ? pycauset::DataType::INT64 : pycauset::DataType::UINT64;
    }
    return pycauset::scalar_operand(a, s);
}

// The other operand of a comparison as an engine matrix (null: not an operand).
inline std::shared_ptr<pycauset::MatrixBase> compare_operand(const pycauset::MatrixBase& a, const Operand& o) {
    if (o.is_scalar()) return std::shared_ptr<pycauset::MatrixBase>(compare_scalar(a.get_data_type(), o.scalar).release());
    return o.as_matrix();
}

// `a op k` for a Python int k past 64 bits (NumPy 2 answers these comparisons; the scalar has no
// engine dtype). Every integer or bool element is on one side of k: a dense bool matrix of one
// value. A float or complex `a` compares with float(k), as NumPy's. Null for any other operand.
inline std::unique_ptr<pycauset::MatrixBase> huge_int_compare(const pycauset::MatrixBase& a, const Operand& o, pycauset::CompareOp op) {
    if (!o.is_scalar() || !o.scalar.beyond_64_bits) return nullptr;
    const pycauset::DataType dt = a.get_data_type();
    if (pycauset::is_complex_dtype(dt) || pycauset::is_real_float_dtype(dt)) {
        const auto b = compare_scalar(dt, o.number());  // (float(k): NumPy's OverflowError past float64)
        return without_gil({&a}, [&] { return pycauset::compare(a, *b, op); });
    }
    using C = pycauset::CompareOp;
    const bool above = o.scalar.f > 0;  // k above every element
    const bool truth = above ? (op == C::Ne || op == C::Lt || op == C::Le) : (op == C::Ne || op == C::Gt || op == C::Ge);
    auto out = std::make_unique<pycauset::DenseMatrix<bool>>(a.rows(), a.cols(), std::string());
    if (truth) out->fill(true);
    return out;
}

// The other operand of `a & other` (| ^) as NumPy 2 reads it. A Python int (weak) takes an integer
// `a`'s dtype and must fit it (NumPy 2's OverflowError), and is int64 with a bool `a`; a float or
// complex `a` keeps its own dtype, so `bitwise` raises NumPy's TypeError. Every other scalar is
// scalar_operand's (a Python bool and NumPy scalars in their own dtype); arrays and objects are
// themselves. Null: not an operand.
inline std::shared_ptr<pycauset::MatrixBase> bitwise_operand(const pycauset::MatrixBase& a, const Operand& o) {
    if (!o.is_scalar()) return o.as_matrix();
    pycauset::ScalarArg s = o.scalar;  // (a Python int past 64 bits: out of bounds, as 2**70's)
    const pycauset::DataType adt = a.get_data_type();
    if (s.kind == pycauset::ScalarArg::Kind::Int && !s.strong && !pycauset::is_real_float_dtype(adt) && !pycauset::is_complex_dtype(adt)) {
        const pycauset::DataType dt = adt == pycauset::DataType::BIT ? pycauset::DataType::INT64 : adt;
        const auto r = pycauset::int_range(s);
        const auto d = pycauset::dtype_range(dt);
        if (!r || r->lo < d.lo || r->hi > d.hi)
            throw std::overflow_error("Python integer " + std::string(py::str(o.value)) + " out of bounds for " +
                                     pycauset::dtype_name(dt));
        s.strong = true;
        s.strong_dtype = dt;
    }
    return std::shared_ptr<pycauset::MatrixBase>(pycauset::scalar_operand(adt, s).release());
}

// NumPy's broadcast check for a vector `a` against an operand, with NumPy's message: the
// operands' own shapes, (n,) for a vector, not the 1 x n row the engine computes on.
inline void check_vector_broadcast(const pycauset::VectorBase& a, const Operand& o, bool reflected) {
    const std::vector<uint64_t> sb = o.shape();
    if (sb.empty()) return;  // a scalar
    const std::vector<uint64_t> sa = a.is_transposed() ? std::vector<uint64_t>{1, a.size()} : std::vector<uint64_t>{a.size()};
    bool ok = true;
    for (size_t k = 1; k <= std::min(sa.size(), sb.size()); ++k) {
        const uint64_t x = sa[sa.size() - k], y = sb[sb.size() - k];
        if (x != y && x != 1 && y != 1) ok = false;
    }
    if (ok) return;
    const auto text = [](const std::vector<uint64_t>& s) {
        std::string t = "(";
        for (size_t k = 0; k < s.size(); ++k) t += (k ? "," : "") + std::to_string(s[k]);
        return t + (s.size() == 1 ? ",)" : ")");
    };
    throw py::value_error("operands could not be broadcast together with shapes " +
                          (reflected ? text(sb) + " " + text(sa) : text(sa) + " " + text(sb)));
}

}  // namespace pycauset_bindings
