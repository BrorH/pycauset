// Internal to src/math: + - * / between two matrices on the zip family (ZipFamily.hpp), compiled in
// ZipArithmetic.cpp (one unit: the four operators' loops for every compute type).
#pragma once

#include "pycauset/core/Types.hpp"
#include "pycauset/matrix/MatrixBase.hpp"

namespace pycauset::detail {

enum class Arith { Add, Sub, Mul, Div };

// out = a op b, computed in `compute` (promotion::compute_dtype_for) and stored as out's dtype,
// into out's class (created by the caller; structure::resolve_result_structure).
void zip_arithmetic(Arith op, const MatrixBase& a, const MatrixBase& b, MatrixBase& out, DataType compute);

}  // namespace pycauset::detail
