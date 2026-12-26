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

// The dtypes the engine's own answers have, whatever the operands':
inline constexpr DataType kTruth = DataType::BIT;    // a comparison's, a predicate's, a logical function's
inline constexpr DataType kInt = DataType::INT64;    // NumPy's default integer: positions, indices, a count, a Python int
inline constexpr DataType kCounted = DataType::INT8;     // bool taking part in arithmetic (0 / 1), before value bounds
inline constexpr DataType kBoolByte = DataType::UINT8;   // bool read as 0 / 1 bytes

// resolve, where signed with uint64 is int64: no dtype holds both, the values decide (ValueBounds.hpp:
// uint64_with_signed_dtype), and an element past the chosen type raises.
DataType resolve_exact(BinaryOp op, DataType a, DataType b);

// The 64-bit integer dtype holding a Python int's value (int64, uint64 from 2^63).
DataType python_int_dtype(const ScalarArg& s);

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

// NumPy's LAPACK dtype for operands of dtypes a and b (solve, inv, det, the decompositions, eig,
// expm / sqrtm): integers and bool in float64, float16 / float32 in float32, complex stays complex
// (complex64 when nothing needs double precision).
DataType resolve_linalg(DataType a, DataType b);
inline DataType resolve_linalg(DataType a) { return resolve_linalg(a, a); }
// The same in double precision whatever the operand (logm, as scipy's: float64 / complex128).
DataType resolve_linalg_double(DataType d);

// The dtype of M @ v for M of dtype d and a float64 v (the block solvers' products).
DataType resolve_product_with_double(DataType d);

// The real dtype of d's values (a norm, a variance, abs / real / imag of complex, a Hermitian
// matrix's eigenvalues): a float's or complex's part dtype (complex64: float32), float64 for
// integers and bool, which NumPy's float loops read as float64.
DataType resolve_real(DataType d);

// The complex dtype holding d's values (a Hermitian matrix of real input, the complex result of
// a real matrix function): complex stays, float16 / float32 in complex64 (NumPy has no half
// precision complex), float64, integers and bool in complex128.
DataType resolve_complex(DataType d);

// The float dtype a reduction of the real (or complex) kind works in: d itself where it is of that
// kind, else float64 (complex128).
DataType resolve_reduction(DataType d, bool complex);

// The dtype an integer loop of NumPy's runs in for an operand dtype d (reciprocal, square,
// conjugate, power, the divisions and shifts): NumPy has no bool loop for these, so bool counts in
// int8; every other dtype keeps its own.
DataType resolve_int_loop(DataType d);

// A binary function's dtype rule (BinaryFunctions.hpp: NumPy's loops, `np.<name>.types`):
//   Division   the promoted dtype, no complex (floor_divide, remainder, fmod)
//   Shift      integers only (left_shift, right_shift)
//   Power      the promoted dtype (bool counts as int8)
//   FloatPower float64, complex128 for a complex operand
//   Extremum   the promoted dtype, bool with bool bool (maximum, minimum, fmax, fmin)
//   Integer    integers only, bool with an integer (gcd, lcm)
//   Logical    bool, any operands (logical_and, logical_or, logical_xor)
//   Float      a real float: an integer as the float holding it, no complex (hypot, arctan2, ...)
//   Ldexp      x's float, y an integer that int64 holds
// An integer result is widened by value bounds where int_result_range gives its exact values.
enum class FnRule : uint8_t { Division, Shift, Power, FloatPower, Extremum, Integer, Logical, Float, Ldexp };

// NumPy's dtype of f(a, b) under its rule, before value bounds; UNKNOWN where NumPy has no loop
// (the caller raises its TypeError).
DataType resolve_binary_fn(FnRule rule, DataType a, DataType b);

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
