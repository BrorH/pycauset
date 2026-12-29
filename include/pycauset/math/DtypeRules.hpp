#pragma once
// The dtype rulebook (documentation/dev/design/OPERATOR_LAYER.md, "Dtype rules"): every question a kernel
// has about its element type, answered once per type here. A kernel is written once over its
// compute type C and asks `Rules<C>` (or the functions below) for anything that differs by dtype;
// it holds no `if constexpr` on the type itself. tools/check_dispatch.py counts such branches
// outside the rulebook, the value reader, promotion and dtype dispatch, and the count only goes
// down.
//
// The types: the compute types (int8 .. int64, uint8 .. uint64, float32, float64, complex64,
// complex128; values::is_compute_v) and bool. Half precision is storage only: read as float32 / complex64, results rounded
// once (Values.hpp, StreamFamily.hpp).
//
// The arithmetic is ScalarUtils.hpp's (wrapping integers, NumPy's complex product and quotient);
// this header is where kernels reach it.

#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "pycauset/core/Float16.hpp"
#include "pycauset/core/Int128.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/core/Types.hpp"

namespace pycauset::rules {

enum class Kind { Bool, Signed, Unsigned, Real, Complex };

// (Half precision is storage: its kind is its values', its parts float16_t.)
template <typename T>
inline constexpr Kind kind_of =
    std::is_same_v<T, bool> ? Kind::Bool
    : std::is_same_v<T, std::complex<float>> || std::is_same_v<T, std::complex<double>>
        ? Kind::Complex
    : std::is_floating_point_v<T> || std::is_same_v<T, float16_t> ? Kind::Real
    : std::is_signed_v<T>                                         ? Kind::Signed
                                                                  : Kind::Unsigned;

// The types BLAS and LAPACK compute in: float32, float64, complex64, complex128.
template <typename T>
inline constexpr bool is_blas_v = std::is_same_v<T, float> || std::is_same_v<T, double> ||
                                  std::is_same_v<T, std::complex<float>> || std::is_same_v<T, std::complex<double>>;

template <typename T> struct real_of { using type = T; };
template <typename T> struct real_of<std::complex<T>> { using type = T; };

template <typename T>
struct Rules {
    static constexpr Kind kind = kind_of<T>;
    static constexpr bool is_bool = kind == Kind::Bool;
    static constexpr bool is_int = kind == Kind::Signed || kind == Kind::Unsigned;  // (not bool)
    static constexpr bool is_real = kind == Kind::Real;                             // a real float
    static constexpr bool is_complex = kind == Kind::Complex;
    static constexpr bool is_float = is_real || is_complex;  // has nan, inf and rounding
    // Half precision (float16): storage only, a result computed in single precision
    // and narrowed in bulk (StreamFamily.hpp).
    static constexpr bool is_half = std::is_same_v<T, float16_t>;
    // The reader hands a real factor view's storage with its factor (Values.hpp, scaled_row): a
    // kernel applies it in its own loop. Real floats only.
    static constexpr bool scaled_reads = is_real;
    // The magnitude type (|x|, a part of a complex value): complex64 -> float32.
    using Real = typename real_of<T>::type;
    static constexpr uint64_t parts = is_complex ? 2 : 1;  // Real values a T is stored as
    // Wide: the exact-enough type a value is accumulated in (double for reals, complex128 for
    // complex; integers keep their own, the accumulators choose int64 / int128).
    using Wide = std::conditional_t<is_complex, std::complex<double>, std::conditional_t<is_real, double, T>>;

    // (Comparisons take const T&: a std::complex by value cost the extremes scan 15% more
    // instructions.)
    // NumPy's isnan (false for integers and bool).
    static constexpr PYCAUSET_SCALAR_INLINE bool isnan(const T& x) {
        if constexpr (is_complex) return x.real() != x.real() || x.imag() != x.imag();
        else if constexpr (is_real) return x != x;
        else return false;
    }
    // NumPy's isfinite (true for integers and bool).
    static constexpr PYCAUSET_SCALAR_INLINE bool isfinite(const T& x) {
        if constexpr (is_complex) return std::isfinite(static_cast<double>(x.real())) && std::isfinite(static_cast<double>(x.imag()));
        else if constexpr (is_real) return std::isfinite(static_cast<double>(x));
        else return true;
    }
    // |x|^2 in double.
    static double abs2(T x) {
        if constexpr (is_complex) {
            const double re = static_cast<double>(x.real()), im = static_cast<double>(x.imag());
            return re * re + im * im;
        } else {
            const double v = static_cast<double>(x);
            return v * v;
        }
    }
    // |x| in double, as NumPy's absolute (a complex modulus by hypot: no overflow past
    // sqrt(DBL_MAX) parts).
    static PYCAUSET_SCALAR_INLINE double abs(T x) {
        if constexpr (is_complex) return std::hypot(static_cast<double>(x.real()), static_cast<double>(x.imag()));
        else return std::fabs(static_cast<double>(x));
    }
    // x as complex128 (a view factor, a scalar result).
    static std::complex<double> to_complex(T x) { return scalar::to_complex_double(x); }
    // v as T, as NumPy casts a complex128: a complex T keeps both parts (rounded), a real one the
    // real part, an integer the real part truncated (a negative one wraps into an unsigned T),
    // bool v != 0. (The inverse of to_complex.)
    static T from_complex(std::complex<double> v) {
        if constexpr (is_complex) return T(v);
        else if constexpr (is_bool) return v.real() != 0.0;
        else if constexpr (kind == Kind::Unsigned) return v.real() < 0.0 ? static_cast<T>(static_cast<int64_t>(v.real())) : static_cast<T>(v.real());
        else return static_cast<T>(v.real());
    }
    // x widened to Wide (exact).
    static constexpr Wide widen(T x) { return static_cast<Wide>(x); }
    // The value of stored x under a real factor k, as the reader gives it: C(double(x) * k)
    // rounded to T (Values.hpp's scaled_row rule). Real floats only.
    static T scaled(T x, double k) { return static_cast<T>(static_cast<double>(x) * k); }
    // NumPy's ordering: complex lexicographic (real part, then imaginary part); the real parts
    // decide only when neither imaginary part is nan ((1 + nan j) < 2 is False).
    static constexpr PYCAUSET_SCALAR_INLINE bool less(T x, T y) {
        if constexpr (is_complex) {
            const bool ordered = !std::isnan(x.imag()) && !std::isnan(y.imag());
            return (ordered & (x.real() < y.real())) | ((x.real() == y.real()) & (x.imag() < y.imag()));  // (no branches)
        } else {
            return x < y;
        }
    }
    // The same order for values known not to be nan (an extremes scan screens nans first).
    static constexpr PYCAUSET_SCALAR_INLINE bool less_no_nan(const T& x, const T& y) {
        if constexpr (is_complex) return x.real() < y.real() || (x.real() == y.real() && x.imag() < y.imag());
        else return x < y;
    }
    static constexpr PYCAUSET_SCALAR_INLINE bool less_equal(T x, T y) {
        if constexpr (is_complex) {
            const bool ordered = !std::isnan(x.imag()) && !std::isnan(y.imag());
            return (ordered & (x.real() < y.real())) | ((x.real() == y.real()) & (x.imag() <= y.imag()));  // (no branches)
        } else {
            return x <= y;
        }
    }
    // x + y, x - y, x * y as NumPy computes them: integers wrap (two's complement, no UB);
    // complex products are the plain formula (ScalarUtils.hpp).
    static PYCAUSET_SCALAR_INLINE T add(T x, T y) { return static_cast<T>(scalar::WrapPlus{}(x, y)); }
    static PYCAUSET_SCALAR_INLINE T sub(T x, T y) { return static_cast<T>(scalar::WrapMinus{}(x, y)); }
    static PYCAUSET_SCALAR_INLINE T mul(T x, T y) { return static_cast<T>(scalar::WrapMultiplies{}(x, y)); }
    // x + y and x * y into `out`, exact: false where an integer result does not fit T (NumPy
    // would wrap; PyCauset raises). Floats and complex always fit (inf is a value): add / mul.
    static PYCAUSET_SCALAR_INLINE bool add_checked(T x, T y, T& out) {
        out = add(x, y);
        if constexpr (kind == Kind::Signed) return ((x ^ out) & (y ^ out)) >= 0;
        else if constexpr (kind == Kind::Unsigned) return out >= x;
        else return true;
    }
    static PYCAUSET_SCALAR_INLINE bool mul_checked(T x, T y, T& out) {
        if constexpr (is_int) {
            int128 p;
            if (mul_overflow(static_cast<int128>(x), static_cast<int128>(y), &p)) return false;
            out = static_cast<T>(p);
            return p >= static_cast<int128>(std::numeric_limits<T>::min()) && p <= static_cast<int128>(std::numeric_limits<T>::max());
        } else {
            out = mul(x, y);
            return true;
        }
    }
    // x / y (floats only: an integer quotient is an operation's own declaration).
    static PYCAUSET_SCALAR_INLINE T div(T x, T y) {
        if constexpr (is_float) return scalar::true_divide(x, y);
        else throw std::logic_error("true division with an integer result");
    }
    // conj(x): a real value is its own.
    static constexpr PYCAUSET_SCALAR_INLINE T conj(const T& x) {
        if constexpr (is_complex) return T(x.real(), -x.imag());
        else return x;
    }
    // x * k for an integer view factor k: wrapping (integers); bool and floats are unchanged
    // (their factors are applied as values).
    static constexpr T scale_int(T x, int64_t k) { return scalar::wrap_scale(x, k); }
    // The real part (a real value itself): the value a complex number gives a real result.
    static constexpr Real real(T x) {
        if constexpr (is_complex) return x.real();
        else return static_cast<Real>(x);
    }
    // A Hermitian class's diagonal element (real) and a skew-Hermitian's (imaginary); a real
    // value is its own.
    static T hermitian_diagonal(T x, bool skew) {
        if constexpr (is_complex) return T(std::complex<double>(skew ? 0.0 : static_cast<double>(x.real()), skew ? static_cast<double>(x.imag()) : 0.0));
        else return x;
    }
};

// ------------------------------------------------------------------ the same, by dtype
// For code that holds a DataType, not a type: the answers Rules<T> gives, one place.

// The width in bits of a float dtype's parts (float16: 16; float32 and complex64: 32; float64 and complex128: 64), 0 for integers and bool: Rules<T>::Real's width.
constexpr int float_part_bits(DataType d) {
    switch (d) {
        case DataType::FLOAT16: return 16;
        case DataType::FLOAT32: case DataType::COMPLEX64: return 32;
        case DataType::FLOAT64: case DataType::COMPLEX128: return 64;
        default: return 0;
    }
}

// The width in bits of an integer dtype (8, 16, 32, 64), 0 for the others (bool included).
constexpr int int_bits(DataType d) {
    switch (d) {
        case DataType::INT8: case DataType::UINT8: return 8;
        case DataType::INT16: case DataType::UINT16: return 16;
        case DataType::INT32: case DataType::UINT32: return 32;
        case DataType::INT64: case DataType::UINT64: return 64;
        default: return 0;
    }
}

// The stored width in bits of one element (bool: 1; complex: both parts), 0 for UNKNOWN.
constexpr int element_bits(DataType d) {
    if (d == DataType::BIT) return 1;
    return int_bits(d) + float_part_bits(d) * (is_complex_dtype(d) ? 2 : 1);
}

// Whether a view factor scales the dtype's values (a scaled identity, a zero block): every dtype
// but bool, whose identity is I (bool * 0 is int8, NumPy's rule).
constexpr bool holds_factor(DataType d) { return d != DataType::BIT; }

// The integer dtype of a sign and a width (8, 16, 32, 64); UNKNOWN for another width.
constexpr DataType int_dtype(bool is_signed, int bits) {
    if (bits == 8) return is_signed ? DataType::INT8 : DataType::UINT8;
    if (bits == 16) return is_signed ? DataType::INT16 : DataType::UINT16;
    if (bits == 32) return is_signed ? DataType::INT32 : DataType::UINT32;
    if (bits == 64) return is_signed ? DataType::INT64 : DataType::UINT64;
    return DataType::UNKNOWN;
}

// The real or complex float dtype whose parts are at least `bits` wide (up to 16: float16, or
// complex64 as NumPy, which has no half-precision complex; up to 32: float32 / complex64; wider:
// float64 / complex128).
constexpr DataType float_dtype(int bits, bool complex) {
    if (bits <= 16 && !complex) return DataType::FLOAT16;
    if (bits <= 32) return complex ? DataType::COMPLEX64 : DataType::FLOAT32;
    return complex ? DataType::COMPLEX128 : DataType::FLOAT64;
}

// The dtype a storage-tier dtype computes in (documentation/dev/design/TIERS.md): an unsigned
// integer in the signed integer twice as wide (uint64 in int64: exact below 2^63), half precision
// in single; a fast-tier dtype in itself.
constexpr DataType compute_dtype(DataType d) {
    if (is_unsigned_int_dtype(d)) return int_dtype(true, int_bits(d) == 64 ? 64 : 2 * int_bits(d));
    if (float_part_bits(d) == 16) return float_dtype(32, is_complex_dtype(d));
    return d;
}

// The dtype a loop producing `result` from an operand of dtype `operand` runs in (TIERS.md: the
// compute types; the reader converts every operand into it):
//   - a storage-tier integer result in its compute dtype (uint8 in int16, uint16 in int32,
//     uint32 in int64; uint64 in itself), and from a float or complex operand uint8 / uint16
//     through int32, as NumPy on x86;
//   - half precision: + - * / of half values (Arithmetic) in single precision, whose one
//     rounding to half is then the correctly rounded result (single holds 2 x 11 + 2 bits);
//     with an operand of more precision (Mixed: an unrounded factor, a float32 scalar) in double,
//     rounded once to half; math functions in single precision, as NumPy computes float16;
//   - a conversion (Convert) straight into the result's type; a half one in single precision from
//     a half or single operand, else in double;
//   - a running sum or product (Running) of integers in the result's type (exact, checked).
// What a loop in one dtype may store is this function read backwards: stored_as (DTypeDispatch.hpp).
enum class Compute { Arithmetic, Mixed, Math, Convert, Running };
constexpr DataType compute_dtype_for(DataType result, DataType operand, Compute kind) {
    const bool half = result == DataType::FLOAT16;
    if (kind == Compute::Convert && !half) return result;
    if (kind == Compute::Running && is_integer_or_bit(result)) return result;
    if ((result == DataType::UINT8 || result == DataType::UINT16) && float_part_bits(operand) != 0) return DataType::INT32;
    // An unsigned result from integers: computed in it (the result fits; + - * and the casts are
    // exact modulo 2^bits).
    if (is_unsigned_int_dtype(result) && kind != Compute::Math && is_integer_or_bit(operand)) return result;
    if (result == DataType::UINT64) return result;
    const bool narrow_operand = operand == DataType::FLOAT16 || operand == DataType::FLOAT32 || operand == DataType::COMPLEX64;
    if (half && (kind == Compute::Mixed || (kind == Compute::Convert && !narrow_operand))) return DataType::FLOAT64;
    return compute_dtype(result);
}

// The narrowest float part width holding every value of an integer or bool dtype exactly
// (bool, 8 bits: 16; 16 bits: 32; 32 and 64 bits: 64, the widest), 0 for the other dtypes.
constexpr int float_bits_holding(DataType d) {
    if (d == DataType::BIT) return 16;
    const int w = int_bits(d);
    return w == 0 ? 0 : w <= 8 ? 16 : w <= 16 ? 32 : 64;
}

// x as a part of dtype d holds it (rounded to float16 / float32; unchanged for float64 and for
// integers): NumPy converts a Python scalar to the array's dtype first (float16 M ** 0.1 raises
// to float16(0.1)).
inline double held_as(double x, DataType d) {
    switch (float_part_bits(d)) {
        case 16: return static_cast<float>(float16_t(x));
        case 32: return static_cast<double>(static_cast<float>(x));
        default: return x;
    }
}

}  // namespace pycauset::rules
