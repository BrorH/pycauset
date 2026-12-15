#pragma once

#include <memory>

#include "pycauset/matrix/MatrixBase.hpp"

namespace pycauset {

enum class BitwiseOp { And, Or, Xor };

// Element-wise a & b, a | b, a ^ b for bool and integer matrices of any structure and view, as
// NumPy computes them: bool op bool is bool; otherwise NumPy's integer promotion (bool counts
// as the smallest integer). NumPy broadcasting. Float/complex operands: pycauset::dtype_error (the
// binding raises TypeError, as NumPy does). The result keeps a triangle, a diagonal or a
// symmetric class where the operation keeps the operands' zeros or symmetry.
std::unique_ptr<MatrixBase> bitwise(const MatrixBase& a, const MatrixBase& b, BitwiseOp op);

// ~a: logical not for bool, two's-complement not for integers (NumPy). A symmetric integer
// matrix stays symmetric; every other result is dense.
std::unique_ptr<MatrixBase> bitwise_not(const MatrixBase& a);

}  // namespace pycauset
