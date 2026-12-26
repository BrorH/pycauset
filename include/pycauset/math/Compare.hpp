#pragma once

#include <memory>

#include "pycauset/matrix/MatrixBase.hpp"

namespace pycauset {

enum class CompareOp { Eq, Ne, Lt, Le, Gt, Ge };

// Element-wise a == b, a != b, a < b, a <= b, a > b, a >= b for any dtypes, structures and views,
// with NumPy's broadcasting (equal axes or 1): a bool matrix, dense or a triangle / diagonal where
// the zeros stay False (compare() in Compare.cpp). Values compare as NumPy does:
// integers exactly (signed with unsigned too), an integer with a float in float64, complex
// lexicographically (NumPy 2), NaN unequal to everything (`!=` true).
std::unique_ptr<MatrixBase> compare(const MatrixBase& a, const MatrixBase& b, CompareOp op);
// The truth values of m: m != 0 (a NaN is true).
std::unique_ptr<MatrixBase> nonzero(const MatrixBase& m);

}  // namespace pycauset
