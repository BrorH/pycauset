#pragma once
// Element-wise math functions (np.exp, np.sqrt, np.abs, ...): the map family of the operator
// layer (review/features/OPERATOR_LAYER.md §5). One entry, the function a template argument of
// the innermost loop; NumPy's result dtypes; the class kept where the function's algebra keeps
// it (f(0) = 0 keeps a triangle or a diagonal, an odd f keeps antisymmetry, an even one makes it
// symmetric, a conjugation-compatible f keeps a Hermitian matrix); dense otherwise.

#include <memory>
#include <optional>
#include <string_view>

#include "pycauset/matrix/MatrixBase.hpp"

namespace pycauset {

enum class MathFn {
    Abs, Sign, Sqrt, Cbrt, Square,
    Exp, Exp2, Expm1, Log, Log2, Log10, Log1p,
    Sin, Cos, Tan, Arcsin, Arccos, Arctan,
    Sinh, Cosh, Tanh, Arcsinh, Arccosh, Arctanh,
    Floor, Ceil, Trunc, Rint,
    Isnan, Isinf, Isfinite,
};

// The function named as NumPy names it ("exp", "absolute" / "abs", ...); none for others.
std::optional<MathFn> math_fn_by_name(std::string_view name);
const char* math_fn_name(MathFn f);

// f applied to every element of a (its logical values: view applied). Raises dtype_error where
// NumPy has no loop for the dtype (np.sign of bool, np.floor of complex, np.cbrt of complex).
std::unique_ptr<MatrixBase> unary_math(const MatrixBase& a, MathFn f);

}  // namespace pycauset
