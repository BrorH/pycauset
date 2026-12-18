#pragma once
// Element-wise math functions (np.exp, np.sqrt, np.abs, ...): the map family of the operator
// layer (documentation/dev/design/OPERATOR_LAYER.md §5). One entry, the function a template argument of
// the innermost loop; NumPy's result dtypes; the class kept where the function's algebra keeps
// it (f(0) = 0 keeps a triangle or a diagonal, an odd f keeps antisymmetry, an even one makes it
// symmetric, a conjugation-compatible f keeps a Hermitian matrix); dense otherwise.

#include <memory>
#include <optional>
#include <string_view>

#include "pycauset/matrix/MatrixBase.hpp"

namespace pycauset {

struct ScalarArg;

enum class MathFn {
    Abs, Sign, Sqrt, Cbrt, Square,
    Exp, Exp2, Expm1, Log, Log2, Log10, Log1p,
    Sin, Cos, Tan, Arcsin, Arccos, Arctan,
    Sinh, Cosh, Tanh, Arcsinh, Arccosh, Arctanh,
    Floor, Ceil, Trunc, Rint,
    // Predicates: a bool result (NumPy's isnan ... logical_not; isposinf, isneginf, isreal and
    // iscomplex are NumPy functions, not ufuncs).
    Isnan, Isinf, Isfinite, Signbit, Isposinf, Isneginf, LogicalNot, Isreal, Iscomplex,
};

// The function named as NumPy names it ("exp", "absolute" / "abs", ...); none for others.
std::optional<MathFn> math_fn_by_name(std::string_view name);
const char* math_fn_name(MathFn f);

// f applied to every element of a (its logical values: view applied). Raises dtype_error where
// NumPy has no loop for the dtype (np.sign of bool, np.floor of complex, np.cbrt of complex,
// np.signbit / isposinf / isneginf of complex).
std::unique_ptr<MatrixBase> unary_math(const MatrixBase& a, MathFn f);

// a ** s (s ** a when reflected), element-wise: NumPy's result dtype (bool ** int is int8) and
// values (the C library's pow; NumPy's complex power, repeated products for an integer exponent
// below 100). An integer result is exact under value bounds: the dtype widens where a value
// needs it (NumPy wraps), std::overflow_error past 64 bits; a negative integer exponent raises
// std::invalid_argument, as NumPy. The class follows the map's algebra (x ** 2 of an
// antisymmetric matrix is symmetric, x ** 3 antisymmetric, x ** k of a triangle a triangle for
// k > 0). `operator_form`: `x ** s` (ndarray.__pow__), whose exponent 0.5 is NumPy's sqrt loop;
// false for the ufunc np.power, which takes pow / cpow for every exponent (they differ at
// infinities and -0: sqrt(-inf) is nan, pow(-inf, 0.5) inf; sqrt(inf - inf j) is inf - inf j,
// cpow's inf + nan j).
std::unique_ptr<MatrixBase> scalar_power(const MatrixBase& a, const ScalarArg& s, bool reflected, bool operator_form = true);

}  // namespace pycauset
