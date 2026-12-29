#pragma once

#include "pycauset/core/ScalarArg.hpp"
#include "pycauset/core/Types.hpp"
#include "pycauset/math/DtypeRules.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>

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

// One operand of common(): a dtype (a matrix, a vector, a NumPy scalar), or a plain Python number,
// which has none of its own.
struct Operand {
    DataType dtype = DataType::UNKNOWN;
    const ScalarArg* number = nullptr;
    Operand(DataType d) : dtype(d) {}
    Operand(const ScalarArg& s) : dtype(s.strong ? s.strong_dtype : DataType::UNKNOWN), number(s.strong ? nullptr : &s) {}
};

// Whether every value of operand k of the list (uint64) fits int64; asked only where it decides.
using FitsInt64 = std::function<bool(size_t k)>;

// The dtype any number of operands have together, whatever their order (where, clip, the blocks
// of a grid, a chain of products): the floats' common dtype first, then widened to hold each integer on its
// own (float32 with int16 and uint16 is float32; float32, float32 and int32 float64). Never a
// left fold: float32 with float64 stays float32, so a fold forgets which float an integer needed.
// Integers alone: the smallest dtype holding them all, bools alone bool. Signed with uint64: int64 where
// `fits` says that every uint64 value fits (std::overflow_error where one does not), and
// std::invalid_argument without `fits`. A plain number takes the others' dtype within its kind.
// Matrices with their values asked: ValueBounds.hpp's overload.
DataType common(std::span<const Operand> list, const FitsInt64& fits = {});

// Whether operands of common dtype d may be joined as `into`: what they promote into, or a wider float.
bool joins_as(DataType d, DataType into);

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

// The dtype such a function reads the scalar s in against an operand of dtype a: s is converted once,
// from its full value, to it. Logical: its truth value (1e-9 is true, whatever a). FloatPower: the
// loop's float64 / complex128. Float: NumPy's loop is chosen by a alone, so a Python int never widens
// it (copysign(uint16, -1) is float32). The others: scalar_dtype.
DataType resolve_number(FnRule rule, DataType a, const ScalarArg& s);

// A running sum's or product's dtype (cumsum, cumprod, and the sums along an axis): bool and signed
// integers accumulate in int64, unsigned ones in uint64; floats and complex keep their dtype (NumPy's
// add.accumulate / multiply.accumulate).
DataType resolve_accumulate(DataType d);

// The dtype a loop producing a result dtype from an operand's runs in, by its kind (the rulebook's:
// DtypeRules.hpp).
using rules::Compute;
using rules::compute_dtype_for;

// The dtype a comparison of a and b computes in: the narrowest compute dtype holding every value
// of both exactly (NumPy's comparison in the common dtype; an integer with a float in float64
// unless both fit float32). UNKNOWN for a signed integer with uint64, which no compute dtype
// holds: the caller decides by the operands' value ranges.
DataType resolve_compare(DataType a, DataType b);

} // namespace pycauset::promotion
