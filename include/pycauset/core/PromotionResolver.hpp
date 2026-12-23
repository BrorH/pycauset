#pragma once

#include "pycauset/core/ScalarArg.hpp"
#include "pycauset/core/Types.hpp"

#include <cstdint>

namespace pycauset::promotion {

enum class BinaryOp : uint8_t {
    Add,
    Subtract,
    ElementwiseMultiply,
    Divide,
    Matmul,
    MatrixVectorMultiply,
    VectorMatrixMultiply,
};

struct Decision {
    DataType result_dtype{DataType::UNKNOWN};

    // True when a mixed-float operation chooses the smaller float dtype.
    bool float_underpromotion{false};

    // If float_underpromotion is true, these describe the chosen target dtype.
    DataType chosen_float_dtype{DataType::UNKNOWN};
};

// The one promotion table: the result dtype of `a op b` for two operands (NumPy's, with
// PyCauset's within-float underpromotion). Every operation's result dtype comes from the
// functions below; an operation may narrow its choice further only by value bounds
// (ValueBounds.hpp: an integer result widened as far as its exact range needs, never wrapping).
Decision resolve(BinaryOp op, DataType a, DataType b);

// The dtype of a scalar operand s against a matrix of dtype a: a NumPy scalar (strong) its own, a
// Python one (weak) the matrix's kind (NEP 50; a Python int with a bool matrix is int8, widened
// by its value after; int64 where nothing widens it, `bounded` false).
DataType scalar_dtype(DataType a, const ScalarArg& s, bool bounded = true);

// The result dtype of `a op s`, the scalar an operand of the table: a NumPy scalar (strong) of its
// own dtype, a Python one (weak) of the matrix's kind (NEP 50).
DataType resolve_scalar(ScalarOpKind op, DataType a, const ScalarArg& s);

// a ** s and s ** a: the product's dtype (NumPy has no bool power loop: bool counts in int8).
DataType resolve_power(DataType a, const ScalarArg& s);

// A math function's (exp, sin, sqrt, ...) float result for an operand of dtype d: NumPy's
// (bool, int8, uint8: float16; int16, uint16: float32; wider integers float64); floats and
// complex keep their dtype.
DataType resolve_float(DataType d);

// A running sum's or product's dtype (cumsum, cumprod, and the sums along an axis): bool and signed
// integers accumulate in int64, unsigned ones in uint64; floats and complex keep their dtype (NumPy's
// add.accumulate / multiply.accumulate).
DataType resolve_accumulate(DataType d);

// The dtype a loop producing `result` from an operand of dtype `operand` runs in (TIERS.md: the
// compute types; the reader converts every operand into it):
//   - a storage-tier integer result in its compute dtype (uint8 in int16, uint16 in int32,
//     uint32 in int64; uint64 in itself), and from a float or complex operand uint8 / uint16
//     through int32, as NumPy on x86;
//   - half precision: + - * / of half values (Arithmetic) in single precision, whose one
//     rounding to half is then the correctly rounded result (single holds 2 x 11 + 2 bits);
//     with an operand of more precision (Mixed: an unrounded factor, a float32 scalar) in double,
//     rounded once to half; math functions in single precision, as NumPy computes float16; a
//     conversion in single precision from a half or single operand, else in double.
enum class Compute { Arithmetic, Mixed, Math, Convert };
DataType compute_dtype_for(DataType result, DataType operand, Compute kind);

// The dtype a comparison of a and b computes in: the narrowest compute dtype holding every value
// of both exactly (NumPy's comparison in the common dtype; an integer with a float in float64
// unless both fit float32). UNKNOWN for a signed integer with uint64, which no compute dtype
// holds: the caller decides by the operands' value ranges.
DataType resolve_compare(DataType a, DataType b);

} // namespace pycauset::promotion
