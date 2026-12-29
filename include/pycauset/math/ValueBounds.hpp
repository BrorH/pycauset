#pragma once
// Value bounds (documentation/dev/design/VALUE_BOUNDS.md): the exact range of an integer
// result chooses its dtype, so integer arithmetic never wraps silently.
// An operand's range is its exact extremes (Reductions.hpp: a derived value, kept
// until a write); a result's range follows by interval arithmetic. The dtype is the smallest
// integer type holding the range that is no narrower than NumPy's result dtype (`floor`); a
// result that needs a sign gets a signed type that also holds the floor's whole range. Past
// int64 / uint64: none (the caller computes in the 64-bit type and raises OverflowError on an
// actual overflow; a loose bound must not refuse a valid computation).
#include <cstdint>
#include <memory>
#include <optional>
#include <span>

#include "pycauset/core/Types.hpp"
#include "pycauset/core/Int128.hpp"

namespace pycauset {

class MatrixBase;
class VectorBase;
struct ScalarArg;

struct IntRange {
    int128 lo = 0, hi = 0;
};

// The exact range of an integer or bool operand's logical values (a scan when not kept); none
// for other kinds (float, complex, or an integer view with a non-integer factor).
std::optional<IntRange> int_range(const MatrixBase& m);
std::optional<IntRange> int_range(const VectorBase& v);
// A range holding every value of a pending integer product (factor 1), from its operands' ranges
// and its dtype, without computing it; none for anything else. A dtype that holds an op of it
// holds the op of the exact range too: -P or 2 * P of a lazy C @ C stays lazy (their exact range
// read the whole product first, before an element read).
std::optional<IntRange> pending_int_bound(const MatrixBase& m);
// A Python / NumPy integer scalar.
std::optional<IntRange> int_range(const ScalarArg& s);

IntRange range_add(IntRange a, IntRange b);
IntRange range_sub(IntRange a, IntRange b);
IntRange range_mul(IntRange a, IntRange b);
IntRange range_neg(IntRange a);
// k copies of a summed (the inner dimension of a product; k >= 0); saturates at +-2^126.
IntRange range_scale(IntRange a, uint64_t k);
// x ** e for x in base and e in exponent (0 <= exponent.lo), saturated at +-2^126: the extremes lie
// at the exponent range's two ends and next to them (|x| >= 2 grows with e, a negative x alternates
// sign; x in -1..1 takes at most two values).
IntRange range_power(IntRange base, IntRange exponent);

// The values an integer dtype holds ({0, 0} for the other dtypes).
IntRange dtype_range(DataType dt);

// The bounds-chosen dtype (see above), or none past 64 bits.
std::optional<DataType> bounded_int_dtype(IntRange r, DataType floor);

// A product of a uint64 operand with a signed one (ranges a, b; the result's bound): int64 when
// it holds both operands and the bound, else uint64 when the bound is non-negative, else UNKNOWN
// (no 64-bit type holds both operands and the result). NumPy computes these in float64.
DataType uint64_with_signed_dtype(IntRange a, IntRange b, IntRange bound);

// Past 64 bits a result is computed exactly in int64 or uint64 (guides/Value Bounds.md): int64
// when its range needs a sign, uint64 when it is non-negative past int64 (int64 [5, 7] + 2^63;
// it raised though every element fits uint64), otherwise NumPy's dtype's family.
inline bool past64_signed(IntRange r, DataType floor) {
    return r.lo < 0 || (!is_unsigned_int_dtype(floor) && r.hi <= static_cast<int128>(INT64_MAX));
}

// Whether int64 holds every value of r.
bool fits_int64(IntRange r);

// The dtype the operands' values have together (promotion::common), uint64 beside a signed one int64
// where its values, asked only then, fit.
namespace promotion {
DataType common(std::span<const MatrixBase* const> operands);
}

// Of int64 and uint64, whether a result of range r (uint64 with a signed operand) is computed in
// int64: when it fits, or needs a sign.
inline bool exact_in_int64(IntRange r) { return fits_int64(r) || r.lo < 0; }

// The bounds-chosen dtype, and past 64 bits the 64-bit type the result is computed exactly in
// (an element that leaves it raises OverflowError).
DataType exact_int_dtype(IntRange r, DataType floor);

// The smallest dtype holding a 1 x 1 operand's value exactly (so int8 A >= 2 compares in int8,
// float32 X < 0.5 in float32, and float32 X < 0.1 in float64).
DataType value_dtype(const MatrixBase& k);

// m's values in the wider integer dtype dt, structure kept (an identity stays one), its
// extremes carried over (no second scan).
std::unique_ptr<MatrixBase> widen(const MatrixBase& m, DataType dt);

}  // namespace pycauset
