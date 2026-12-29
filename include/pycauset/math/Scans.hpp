#pragma once
// Running sums and products (NumPy's cumsum, cumprod, nancumsum, nancumprod) on the once-through loop
// (src/math/StreamFamily.hpp; documentation/dev/design/STREAM_FAMILY.md).

#include <memory>

#include "pycauset/core/Types.hpp"

namespace pycauset {

class MatrixBase;
class VectorBase;

enum class ScanOp { Sum, Prod, NanSum, NanProd };

// The running value (the scan) `op` of m along `axis` (1: each row, 0: each column, -1: the C-order flattening, a
// 1 x rows*cols matrix), of dtype `dtype` (UNKNOWN: NumPy's, promotion::resolve_accumulate).
// Integers are exact: std::overflow_error where NumPy would wrap. Floats in NumPy's order, every
// prefix rounded to the result dtype. The result is dense, or an upper (lower) triangle along the
// rows (columns) of an upper (lower) triangle or a diagonal.
std::unique_ptr<MatrixBase> accumulate(const MatrixBase& m, ScanOp op, int axis, DataType dtype);
// A vector's scan (its one axis), a vector of the same orientation.
std::unique_ptr<VectorBase> accumulate(const VectorBase& v, ScanOp op, DataType dtype);

}  // namespace pycauset
