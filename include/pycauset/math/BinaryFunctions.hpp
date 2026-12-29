#pragma once
// Element-wise functions of two operands beyond + - * / and the comparisons (NumPy's floor_divide,
// remainder, fmod, left_shift, right_shift, power, ...): the zip family of the operator layer
// (documentation/dev/design/OPERATOR_LAYER.md §3.4), one entry for all of them (maximum, gcd,
// hypot, logical_and, ldexp, ... too). Each function is a
// row of a table (its name, its dtype rule, its algebra) and a functor; the entry resolves the
// result's dtype (NumPy's promotion, integers widened by value bounds instead of wrapping), its
// class (the shared structure rule, StructureResolver.hpp) and runs the family. A scalar operand is
// a 1 x 1 matrix of the dtype NumPy gives a scalar (`scalar_operand`): the family reads it as a
// constant, and the 1 x 1 rule keeps the other operand's class where f(0, s) = 0.

#include <memory>
#include <optional>
#include <string_view>

#include "pycauset/core/ScalarArg.hpp"
#include "pycauset/matrix/MatrixBase.hpp"

namespace pycauset {

enum class BinaryFn {
    FloorDivide, Remainder, Fmod, LeftShift, RightShift, Power, FloatPower,
    Maximum, Minimum, Fmax, Fmin, Gcd, Lcm,
    LogicalAnd, LogicalOr, LogicalXor,
    Hypot, Arctan2, Copysign, Logaddexp, Logaddexp2, Heaviside, Nextafter, Ldexp,
};

// The function named as NumPy names it ("floor_divide", "remainder" / "mod", ...); none for others.
std::optional<BinaryFn> binary_fn_by_name(std::string_view name);
const char* binary_fn_name(BinaryFn f);

// f(a, b) element by element, a and b broadcast (NumPy's rule). Raises dtype_error where NumPy has
// no loop for the dtypes (floor_divide of complex, shifts of floats), std::invalid_argument for an
// integer to a negative integer power, std::overflow_error where an exact integer result passes
// 64 bits (PyCauset does not wrap).
std::unique_ptr<MatrixBase> binary_function(const MatrixBase& a, const MatrixBase& b, BinaryFn f);

// The scalar s as the 1 x 1 operand it is against a matrix of dtype a: NumPy's dtype for it (a NumPy scalar its own,
// a Python one weak: the matrix's kind, a bool matrix's Python int as int8), an integer wider where
// its value needs it (value bounds: int8 M // 300 holds 300 in int16).
// `f`: the function it is an operand of, where its loop fixes the scalar's kind (ldexp's exponent:
// a Python int is an integer there, as NumPy's loop (f, i), not the other operand's float; the
// others: promotion::resolve_number).
std::unique_ptr<MatrixBase> scalar_operand(DataType a, const ScalarArg& s, std::optional<BinaryFn> f = std::nullopt);

// The scalar s, from its full value, as a 1 x 1 matrix of dtype d (bool: its truth value).
std::unique_ptr<MatrixBase> number_operand(DataType d, const ScalarArg& s);

}  // namespace pycauset
