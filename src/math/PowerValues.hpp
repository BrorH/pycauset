// Internal to src/math: NumPy's power of one element (x ** e for floats and complex numbers, exact
// integer powers in 64-bit modular arithmetic), shared by the scalar powers (ElementwiseMath.cpp)
// and the power of two matrices (ZipFunctions.cpp). In an anonymous namespace: the units compile
// it with their own settings (CLAUDE.md).
#pragma once

#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>

#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/math/DtypeRules.hpp"

namespace pycauset {
namespace {

// b^k in 64-bit modular arithmetic: the exact value whenever it fits 64 bits (the callers' value
// bounds make it fit the result dtype).
inline uint64_t ipow_u64(uint64_t b, uint64_t k) {
    uint64_t r = 1;
    while (k) {
        if (k & 1) r *= b;
        k >>= 1;
        if (k) b *= b;
    }
    return r;
}
template <typename T>
inline uint64_t bits64(T x) {
    if constexpr (rules::Rules<T>::kind == rules::Kind::Signed) return static_cast<uint64_t>(static_cast<int64_t>(x));
    else return static_cast<uint64_t>(x);
}

// NumPy's complex power (npy_cpow): 1 for a zero exponent; 0 or nan for a zero base; an integer
// exponent below 100 in magnitude by repeated products (then 1 / r for a negative one, Smith's
// division); the C library's cpow otherwise.
template <typename C>
inline C cmul(C a, C b) { return scalar::multiply(a, b); }
template <typename C>
inline C cdiv(C a, C b) {
    using P = typename C::value_type;
    const P ar = a.real(), ai = a.imag(), br = b.real(), bi = b.imag();
    if (std::fabs(br) >= std::fabs(bi)) {
        if (br == P(0) && bi == P(0)) return C(ar / std::fabs(br), ai / std::fabs(bi));
        const P rat = bi / br, scl = P(1) / (br + bi * rat);
        return C((ar + ai * rat) * scl, (ai - ar * rat) * scl);
    }
    const P rat = br / bi, scl = P(1) / (bi + br * rat);
    return C((ar * rat + ai) * scl, (ai * rat - ar) * scl);
}
// a * b by C99 Annex G: as the plain formula, except that a nan + nan j from an infinite factor
// (or an overflowing partial product) is recomputed with the infinities as +-1 and the nans as 0.
template <typename C>
inline C cmul_c99(C x, C y) {
    using P = typename C::value_type;
    P a = x.real(), b = x.imag(), c = y.real(), d = y.imag();
    const P ac = a * c, bd = b * d, ad = a * d, bc = b * c;
    P re = ac - bd, im = ad + bc;
    if (!(std::isnan(re) && std::isnan(im))) return C(re, im);
    // (auto parameters: MSVC misresolves an enclosing alias in a nested lambda, CLAUDE.md)
    const auto unit = [](auto v) { return std::copysign(decltype(v)(std::isinf(v) ? 1 : 0), v); };
    const auto zero_nan = [](auto v) { return std::isnan(v) ? std::copysign(decltype(v)(0), v) : v; };
    bool again = false;
    if (std::isinf(a) || std::isinf(b)) {
        a = unit(a), b = unit(b), c = zero_nan(c), d = zero_nan(d), again = true;
    }
    if (std::isinf(c) || std::isinf(d)) {
        c = unit(c), d = unit(d), a = zero_nan(a), b = zero_nan(b), again = true;
    }
    if (!again && (std::isinf(ac) || std::isinf(bd) || std::isinf(ad) || std::isinf(bc))) {
        a = zero_nan(a), b = zero_nan(b), c = zero_nan(c), d = zero_nan(d), again = true;
    }
    if (!again) return C(re, im);
    constexpr P kInf = std::numeric_limits<P>::infinity();
    return C(kInf * (a * c - b * d), kInf * (a * d + b * c));
}

template <typename P>
inline std::complex<P> npy_cpow(std::complex<P> a, std::complex<P> b) {
    using C = std::complex<P>;
    const P br = b.real(), bi = b.imag();
    if (br == P(0) && bi == P(0)) return C(1, 0);
    if (a.real() == P(0) && a.imag() == P(0))
        return br > P(0) ? C(0, 0) : C(std::numeric_limits<P>::quiet_NaN(), std::numeric_limits<P>::quiet_NaN());
    if (bi == P(0) && std::fabs(br) < P(100) && br == std::trunc(br)) {
        int n = static_cast<int>(br);
        if (n == 1) return a;
        if (n == 2) return cmul(a, a);
        if (n == 3) return cmul(a, cmul(a, a));
        if (n < 0) n = -n;
        C aa(1, 0), p = a;
        for (int mask = 1;; mask <<= 1) {
            if (n & mask) aa = cmul(aa, p);
            if (n < (mask << 1)) break;
            p = cmul(p, p);
        }
        return br < P(0) ? cdiv(C(1, 0), aa) : aa;
    }
    // The C library's cpow, which is NumPy's on Linux: called, not copied. A copy of one glibc's
    // formula drifts from another's (Ubuntu 26.04's glibc moved the atlas's complex powers past
    // 4 ulp of NumPy's). MSVC has no C99 cpow and its std::pow(complex) takes another route, far
    // past 4 ulp of NumPy's for 1.5-0.5j: there exp(b log a), NumPy's own fallback, with C99's
    // product (Annex G: an infinite factor stays infinite where the plain formula gives nan). A
    // complex64 power goes through complex128 (exp(b log a) in single precision loses the bits of
    // b log a; the result is rounded once).
    const std::complex<double> ad(a), bd(b);
#if defined(__GNUC__) && !defined(_MSC_VER)
    _Complex double x, y;
    __real__ x = ad.real(), __imag__ x = ad.imag();
    __real__ y = bd.real(), __imag__ y = bd.imag();
    const _Complex double r = __builtin_cpow(x, y);
    return C(std::complex<double>(__real__ r, __imag__ r));
#else
    return C(std::exp(cmul_c99(bd, std::log(ad))));
#endif
}

template <typename T>
inline T pow_value(T x, T e) { return std::pow(x, e); }
template <typename P>
inline std::complex<P> pow_value(std::complex<P> x, std::complex<P> e) { return npy_cpow(x, e); }



}  // namespace
}  // namespace pycauset
