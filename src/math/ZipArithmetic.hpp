// Internal to src/math: the operations on the zip family (ZipFamily.hpp): + - * / (ZipArithmetic.cpp),
// comparisons (ZipCompare.cpp), & | ^ (ZipBitwise.cpp) and the functions of BinaryFunctions.hpp
// (ZipDivision.cpp, ZipShiftPower.cpp, ZipExtremum.cpp, ZipFloatFunctions.cpp).
#pragma once

#include "pycauset/core/Types.hpp"
#include "pycauset/math/BinaryFunctions.hpp"
#include "pycauset/math/Bitwise.hpp"
#include "pycauset/math/Compare.hpp"
#include "pycauset/math/ValueBounds.hpp"
#include "pycauset/matrix/MatrixBase.hpp"

namespace pycauset::detail {

enum class Arith { Add, Sub, Mul, Div };

// out = a op b, computed in `compute` (promotion::compute_dtype_for) and stored as out's dtype,
// into out's class (created by the caller; structure::resolve_result_structure).
void zip_arithmetic(Arith op, const MatrixBase& a, const MatrixBase& b, MatrixBase& out, DataType compute);

// out = a op b of integers, exactly, into an int64 or uint64 result: each operand's 64 bits as its own dtype says.
// False where an element lies outside `held` (out then holds nothing of use); `fits`: the caller knows that none does.
bool zip_exact64(Arith op, const MatrixBase& a, const MatrixBase& b, MatrixBase& out, const IntRange& held, bool fits);

// out = a op b (a bool matrix: dense bits, an upper bit triangle or a bool diagonal), compared in
// `compute` (promotion::resolve_compare); ZipCompare.cpp.
void zip_compare(CompareOp op, const MatrixBase& a, const MatrixBase& b, MatrixBase& out, DataType compute);

// out = a op b: integers computed in `compute` and stored as out's dtype; a bool out (dense bits,
// an upper bit triangle or a bool diagonal) from bool operands computed in int8; ZipBitwise.cpp.
void zip_bitwise(BitwiseOp op, const MatrixBase& a, const MatrixBase& b, MatrixBase& out, DataType compute);

// out = f(a, b) for the functions of BinaryFunctions.hpp, computed in `compute`: floor_divide,
// remainder, fmod (ZipDivision.cpp); left_shift, right_shift, power, float_power
// (ZipShiftPower.cpp); maximum, minimum, fmax, fmin, gcd, lcm (ZipExtremum.cpp); hypot, arctan2,
// copysign, logaddexp, logaddexp2, heaviside, nextafter, ldexp (ZipFloatFunctions.cpp).
void zip_division(BinaryFn f, const MatrixBase& a, const MatrixBase& b, MatrixBase& out, DataType compute);
void zip_shift_power(BinaryFn f, const MatrixBase& a, const MatrixBase& b, MatrixBase& out, DataType compute);
void zip_extremum(BinaryFn f, const MatrixBase& a, const MatrixBase& b, MatrixBase& out, DataType compute);
void zip_float_function(BinaryFn f, const MatrixBase& a, const MatrixBase& b, MatrixBase& out, DataType compute);

}  // namespace pycauset::detail
