#pragma once
#include <cmath>

#include "pycauset/core/Float16.hpp"

#include <complex>
#include <type_traits>

namespace pycauset::scalar {

inline std::complex<double> to_complex_double(double v) { return {v, 0.0}; }
inline std::complex<double> to_complex_double(float v) { return {static_cast<double>(v), 0.0}; }
inline std::complex<double> to_complex_double(pycauset::float16_t v) { return {static_cast<double>(v), 0.0}; }
inline std::complex<double> to_complex_double(int32_t v) { return {static_cast<double>(v), 0.0}; }
inline std::complex<double> to_complex_double(int16_t v) { return {static_cast<double>(v), 0.0}; }
inline std::complex<double> to_complex_double(bool v) { return {v ? 1.0 : 0.0, 0.0}; }
inline std::complex<double> to_complex_double(pycauset::complex_half v) { return static_cast<std::complex<double>>(v); }

template <typename T, typename = std::enable_if_t<std::is_integral_v<T> && !std::is_same_v<T, bool>>>
inline std::complex<double> to_complex_double(T v) {
    return {static_cast<double>(v), 0.0};
}

template <typename T>
inline std::complex<double> to_complex_double(const std::complex<T>& v) {
    return {static_cast<double>(v.real()), static_cast<double>(v.imag())};
}

template <typename T>
inline T from_double(double v) {
    if constexpr (std::is_same_v<T, pycauset::float16_t>) {
        return pycauset::float16_t(v);
    } else if constexpr (std::is_same_v<T, std::complex<float>>) {
        return std::complex<float>(static_cast<float>(v), 0.0f);
    } else if constexpr (std::is_same_v<T, std::complex<double>>) {
        return std::complex<double>(v, 0.0);
    } else {
        return static_cast<T>(v);
    }
}


// ---------------------------------------------------------------------------
// Wrapping arithmetic. Integer + - * use two's-complement wraparound,
// matching NumPy and the documented PyCauset policy, but WITHOUT signed-overflow
// undefined behaviour: the operation is carried out in the unsigned type of the
// (promoted) result, where wraparound is defined, then converted back (well
// defined modulo 2^N since C++20). This also covers small types promoted to int
// (e.g. uint16 * uint16). Floating-point and complex operands are unaffected.
// ---------------------------------------------------------------------------
namespace detail {
template <typename A, typename B, typename Op>
constexpr auto wrapping_apply(A a, B b, Op op) {
    using R = decltype(op(a, b));
    if constexpr (std::is_integral_v<R> && !std::is_same_v<R, bool>) {
        using U = std::make_unsigned_t<R>;
        return static_cast<R>(op(static_cast<U>(static_cast<R>(a)), static_cast<U>(static_cast<R>(b))));
    } else {
        return op(a, b);
    }
}
}  // namespace detail

#if defined(__GNUC__) || defined(__clang__)
#define PYCAUSET_SCALAR_INLINE inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#define PYCAUSET_SCALAR_INLINE __forceinline
#else
#define PYCAUSET_SCALAR_INLINE inline
#endif

// x / y as NumPy computes it. Complex: Smith's method with NumPy's zero-denominator branch
// (each part divided by |Re y|), so infinities and NaNs match NumPy where std::complex
// division differs, e.g. x / (-0 + 0j) (found by the atlas on skew-Hermitian operands). Real
// types: plain division. One definition; every division of matrix values uses it.
// Without branches: both of Smith's orders share their operations (the larger part of y is
// `big`; x's parts times the ratio are formed for either order) and the order and the zero case
// are picked by selects, so the same operations give the same bits and a loop of divisions
// vectorizes. Branching on |Re y| >= |Im y| mispredicted every other element of random values and
// the call was not inlined (complex64 2 / v of 2^20 elements 26 ms on one thread, NumPy 7.6).
template <typename T>
PYCAUSET_SCALAR_INLINE T true_divide(const T& x, const T& y) {
    if constexpr (std::is_same_v<T, std::complex<float>> || std::is_same_v<T, std::complex<double>>) {
        using V = typename T::value_type;
        const V ar = x.real(), ai = x.imag(), br = y.real(), bi = y.imag();
        const V abr = std::abs(br), abi = std::abs(bi);
        const bool p = abr >= abi;  // false when a part of y is NaN (then the second order, as before)
        const V big = p ? br : bi, low = p ? bi : br;
        const V rat = low / big, scl = V(1) / (big + low * rat);
        const V ar_r = ar * rat, ai_r = ai * rat;
        // p: (ar + ai rat, ai - ar rat); else (ar rat + ai, ai rat - ar).
        const V re = (p ? ar : ar_r) + (p ? ai_r : ai);
        const V im = (p ? ai : ai_r) - (p ? ar_r : ar);
        const bool zero = abr == V(0) && abi == V(0);
        return T(zero ? ar / abr : re * scl, zero ? ai / abr : im * scl);
    } else {
        return x / y;
    }
}

struct WrapPlus {
    template <typename A, typename B>
    constexpr auto operator()(A a, B b) const { return detail::wrapping_apply(a, b, [](auto x, auto y) { return x + y; }); }
};
struct WrapMinus {
    template <typename A, typename B>
    constexpr auto operator()(A a, B b) const { return detail::wrapping_apply(a, b, [](auto x, auto y) { return x - y; }); }
};
// x * y as NumPy computes it. Complex: the plain formula (ac - bd, ad + bc), as NumPy does;
// std::complex's operator* calls __muldc3 (C99 Annex G inf/NaN recovery) per element, 3-4x
// slower and different from NumPy for infinite operands. Real types: plain multiplication.
template <typename T>
constexpr T multiply(const T& x, const T& y) {
    if constexpr (std::is_same_v<T, std::complex<float>> || std::is_same_v<T, std::complex<double>>) {
        return T(x.real() * y.real() - x.imag() * y.imag(), x.real() * y.imag() + x.imag() * y.real());
    } else {
        return x * y;
    }
}

struct WrapMultiplies {
    template <typename A, typename B>
    constexpr auto operator()(A a, B b) const {
        if constexpr (std::is_same_v<A, B> && (std::is_same_v<A, std::complex<float>> || std::is_same_v<A, std::complex<double>>)) {
            return multiply(a, b);
        } else {
            return detail::wrapping_apply(a, b, [](auto x, auto y) { return x * y; });
        }
    }
};

// --- Integer scale factors on views ---------------------------------
// An integer view stores its factor k in the object's complex<double> scalar slot. It is
// only ever an integer with |k| <= 2^53, so the double is exact.
inline constexpr double kMaxExactIntFactor = 9007199254740992.0;  // 2^53

inline bool is_exact_int_factor(std::complex<double> s) {
    return s.imag() == 0.0 && s.real() == static_cast<double>(static_cast<int64_t>(s.real())) &&
           s.real() <= kMaxExactIntFactor && s.real() >= -kMaxExactIntFactor;
}

// x * k with NumPy's wrapping semantics for integer type U (mod 2^bits(U)), in unsigned
// arithmetic of 32 bits for types up to 32 bits (the same residue; it vectorizes where the 64-bit
// product does not), else 64.
template <typename U>
constexpr U wrap_scale(U x, int64_t k) {
    if constexpr (std::is_same_v<U, bool> || !std::is_integral_v<U>) {
        return x;  // only integer types carry integer view factors
    } else {
        using W = std::conditional_t<(sizeof(U) <= 4), uint32_t, uint64_t>;
        return static_cast<U>(static_cast<W>(x) * static_cast<W>(k));
    }
}

// Folds two integer factors (mod 2^64). Returns false when the result is not exactly
// representable as a view factor; the caller then computes eagerly.
inline bool fold_int_factors(std::complex<double> a, int64_t k, int64_t& out) {
    if (!is_exact_int_factor(a)) return false;
    const int64_t f = static_cast<int64_t>(static_cast<uint64_t>(static_cast<int64_t>(a.real())) * static_cast<uint64_t>(k));
    // Compared as integers: 2^53 + 1 as a double is 2^53, which passed (A * (2**53 + 1) was A * 2**53,
    // VERIFY 111).
    constexpr int64_t kMax = int64_t{1} << 53;
    if (f > kMax || f < -kMax) return false;
    out = f;
    return true;
}

} // namespace pycauset::scalar

#include <atomic>
namespace pycauset {
// Global switch for lazy results (views, closures). Off = everything computed eagerly; the
// test oracle (LAZY.md section 10) runs expressions both ways and compares. Defined in the core
// library (core/ProcessState.cpp), not here: a function-local static of an inline function is
// one per DLL on Windows, so the bindings switched their own copy and the engine never saw it.
std::atomic<bool>& lazy_enabled();
}  // namespace pycauset
