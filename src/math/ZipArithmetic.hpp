// Internal to src/math: the operations on the zip family (ZipFamily.hpp): + - * / (ZipArithmetic.cpp)
// and comparisons (ZipCompare.cpp), one unit each.
#pragma once

#include "pycauset/core/Types.hpp"
#include "pycauset/math/Compare.hpp"
#include "pycauset/matrix/MatrixBase.hpp"

namespace pycauset::detail {

enum class Arith { Add, Sub, Mul, Div };

// out = a op b, computed in `compute` (promotion::compute_dtype_for) and stored as out's dtype,
// into out's class (created by the caller; structure::resolve_result_structure).
void zip_arithmetic(Arith op, const MatrixBase& a, const MatrixBase& b, MatrixBase& out, DataType compute);

// out = a op b (a bool matrix: dense bits, an upper bit triangle or a bool diagonal), compared in
// `compute` (promotion::resolve_compare); ZipCompare.cpp.
void zip_compare(CompareOp op, const MatrixBase& a, const MatrixBase& b, MatrixBase& out, DataType compute);

}  // namespace pycauset::detail
