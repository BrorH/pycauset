#pragma once

#include <cmath>
#include <complex>
#include <cstdint>
#include <type_traits>

#include "pycauset/core/Float16.hpp"
#include "pycauset/core/ScalarUtils.hpp"

namespace pycauset {

// Complex element types of matrix storage (std::complex and the interleaved complex_half).
template <typename T>
inline constexpr bool is_complex_storage_v = std::is_same_v<T, std::complex<float>> ||
                                             std::is_same_v<T, std::complex<double>> ||
                                             std::is_same_v<T, complex_half>;

// MSVC leaves the rule a call per element in the readers' loops (GCC and Clang inline it there,
// asked by `flatten` where needed): a complex diagonal under a factor cost 9 ns an element. The
// rule is forced inline under MSVC only; the other compilers keep their own choice.
#if defined(_MSC_VER) && !defined(__clang__)
#define PYCAUSET_VIEW_INLINE __forceinline
#else
#define PYCAUSET_VIEW_INLINE inline
#endif

// The one definition of an element's logical value (see ViewRead.hpp):
//
//     value = conj?(raw * factor)
//
// Integer storage with an integer factor wraps like NumPy; real storage with a real
// factor multiplies in real arithmetic (0.0 * (-1 - 0j) must stay -0.0, as NumPy scales a
// real array). The conjugation applies to the scaled value: a conj view with a complex
// factor is NOT conj(raw) * factor (StridedReader did that: m.conj() * 2j + 0 gave -4-2j for
// 4+2j). Every typed reader calls this (or view_values, the same rule over a span); do not
// re-derive it.
namespace detail {
// A scaled value is the product rounded to the storage's precision, then widened: float32 and
// float16 storage (each part for complex64 and complex32) give the value the eager result and
// export hold, by every route (maintainer 2026-12-05, VERIFY 38: element reads, rows, max / min
// and comparisons used the unrounded double product). float64, complex128, bool and integers
// are returned as they are.
template <typename T>
struct storage_part { using type = T; };
template <typename P>
struct storage_part<std::complex<P>> { using type = P; };
template <>
struct storage_part<complex_half> { using type = pycauset::float16_t; };
template <typename T>
PYCAUSET_VIEW_INLINE double round_to_storage(double x) {
    using P = typename storage_part<T>::type;
    if constexpr (std::is_same_v<P, float>) return static_cast<double>(static_cast<float>(x));
    else if constexpr (std::is_same_v<P, pycauset::float16_t>) return scalar::to_complex_double(pycauset::float16_t(x)).real();
    else return x;
}
template <typename T>
PYCAUSET_VIEW_INLINE std::complex<double> round_to_storage(std::complex<double> z) {
    return {round_to_storage<T>(z.real()), round_to_storage<T>(z.imag())};
}

// Complex storage, one value z (as complex128), the factor classified once: Kind 0 the factor 1;
// 1 the factor -1, a componentwise negation (of the matrix, or an antisymmetric transpose), as
// NumPy negates (-(inf + 0j) is -inf - 0j); 2 any other factor, which comes from a
// multiplication: NumPy's complex product, the plain formula ((inf + 0j) * 2 is inf + nan j;
// 2 * (inf + inf j) is nan + nan j, where std::complex's *= recovers infinities, C99 Annex G).
// An explicit `A * -1` of an infinite element is therefore a negation here (documented).
inline int complex_factor_kind(std::complex<double> s) {
    return s == std::complex<double>(-1.0, 0.0) ? 1 : s != std::complex<double>(1.0, 0.0) ? 2 : 0;
}
template <int Kind, bool Conj, typename T>
PYCAUSET_VIEW_INLINE std::complex<double> complex_view(std::complex<double> z, std::complex<double> s) {
    if constexpr (Kind == 1) z = {-z.real(), -z.imag()};
    else if constexpr (Kind == 2) z = round_to_storage<T>(scalar::multiply(z, s));
    if constexpr (Conj) z = std::conj(z);
    return z;
}
template <int Kind, bool Conj, typename T, typename Out>
inline void complex_view_span(const T* raw, int64_t stride, uint64_t n, std::complex<double> s, Out* out) {
    for (uint64_t q = 0; q < n; ++q)
        out[q] = static_cast<Out>(complex_view<Kind, Conj, T>(scalar::to_complex_double(raw[static_cast<int64_t>(q) * stride]), s));
}
}  // namespace detail

template <typename T>
PYCAUSET_VIEW_INLINE std::complex<double> view_value(const T& raw, std::complex<double> s, bool conj) {
    std::complex<double> z;
    if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
        if (s == std::complex<double>(1.0, 0.0)) z = {static_cast<double>(raw), 0.0};
        else if (scalar::is_exact_int_factor(s))
            z = {static_cast<double>(scalar::wrap_scale(raw, static_cast<int64_t>(s.real()))), 0.0};
        else z = static_cast<double>(raw) * s;
    } else if constexpr (std::is_floating_point_v<T> || std::is_same_v<T, bool> ||
                         std::is_same_v<T, pycauset::float16_t>) {
        const double r = scalar::to_complex_double(raw).real();
        if (s == std::complex<double>(1.0, 0.0)) z = {r, 0.0};
        else z = s.imag() == 0.0 ? std::complex<double>(detail::round_to_storage<T>(r * s.real()), 0.0)
                                 : detail::round_to_storage<T>(r * s);
    } else {
        // Complex storage: detail::complex_view.
        z = scalar::to_complex_double(raw);
        switch (detail::complex_factor_kind(s)) {
            case 1: return conj ? detail::complex_view<1, true, T>(z, s) : detail::complex_view<1, false, T>(z, s);
            case 2: return conj ? detail::complex_view<2, true, T>(z, s) : detail::complex_view<2, false, T>(z, s);
            default: return conj ? detail::complex_view<0, true, T>(z, s) : detail::complex_view<0, false, T>(z, s);
        }
    }
    return conj ? std::conj(z) : z;
}

// The rule over a span: out[q] = Out(view_value(raw[q * stride], s, conj)) for q < n. For complex
// storage the factor's case and the conjugation are decided once, not per element (the tests per
// element kept the loops scalar: complex64 (2.5 * X) - (2.5 * Y) at n = 1024 2.9 ms, NumPy 1.0);
// the same operations per element as view_value.
template <typename T, typename Out>
inline void view_values(const T* raw, int64_t stride, uint64_t n, std::complex<double> s, bool conj, Out* out) {
    if constexpr (std::is_same_v<T, std::complex<float>> || std::is_same_v<T, std::complex<double>>) {
        switch (detail::complex_factor_kind(s) * 2 + (conj ? 1 : 0)) {
            case 0: detail::complex_view_span<0, false>(raw, stride, n, s, out); return;
            case 1: detail::complex_view_span<0, true>(raw, stride, n, s, out); return;
            case 2: detail::complex_view_span<1, false>(raw, stride, n, s, out); return;
            case 3: detail::complex_view_span<1, true>(raw, stride, n, s, out); return;
            case 4: detail::complex_view_span<2, false>(raw, stride, n, s, out); return;
            default: detail::complex_view_span<2, true>(raw, stride, n, s, out); return;
        }
    } else {
        for (uint64_t q = 0; q < n; ++q) out[q] = static_cast<Out>(view_value(raw[static_cast<int64_t>(q) * stride], s, conj));
    }
}

// The logical value of a structural zero: an element a class does not store (a diagonal
// matrix's off-diagonal, a triangle's empty part, an identity's zeros) under the view (s, conj).
// 0 times anything is 0 for a structural zero (maintainer decision; NumPy gives nan for
// 0 * inf and 0 * nan): a finite factor gives the view rule's value (its signed zero), a
// non-finite part of the factor counts as +-1 of its sign. Every reader uses this one value:
// export, M[i, j], the row readers and the structured results agreed only for finite factors.
template <typename T>
inline std::complex<double> structural_zero(std::complex<double> s, bool conj) {
    auto finite = [](double x) { return std::isfinite(x) ? x : std::copysign(1.0, x); };
    return view_value(T(0), std::complex<double>(finite(s.real()), finite(s.imag())), conj);
}

// The diagonal of a Hermitian matrix is real (skew-Hermitian: imaginary): its value under the
// view is that number times the factor (conjugated or not). The part the complex product gets
// from the diagonal's unstored part is a structural zero (maintainer decision 24b, R1.md): a
// real factor's 0 imaginary part, or an imaginary factor's 0 real part, gives a 0 part, where
// the complex product gives 0 * inf = nan (inf + 0i times 2 is inf + nan i in NumPy). The stored
// part times the factor follows NumPy as every stored value does: a real factor 0 times an inf
// diagonal is nan + 0i (it read 0, VERIFY 217), as `H * nan` and `M * 0` of every other class.
// `z` is the view rule's value of the stored diagonal element; only a nan part over a zero part
// of the factor is changed. Complex infinities in the factor are not handled (not R1).
template <typename C>
PYCAUSET_VIEW_INLINE C hermitian_diagonal(C z, std::complex<double> s, bool skew) {
    const double from_re = skew ? s.imag() : s.real();  // the factor's part the real part comes from
    const double from_im = skew ? s.real() : s.imag();
    // A real factor's real part (s itself) is no structural zero: d * s is the stored part's value.
    const bool re_is_value = !skew && s.imag() == 0.0, im_is_value = skew && s.imag() == 0.0;
    if (from_re == 0.0 && !re_is_value && std::isnan(z.real())) z.real(0);
    if (from_im == 0.0 && !im_is_value && std::isnan(z.imag())) z.imag(0);
    return z;
}

// Two view factors combined (A * s1 then * s2, the factors of a product's operands). Real
// factors multiply in real arithmetic: as complex numbers, (1 + 0i) * (inf + 0i) is inf + nan i,
// so `A * inf` of a real matrix got a complex factor. A factor 1 is the other factor as it is,
// and complex factors multiply by NumPy's plain formula: std::complex's * (C99 Annex G) gave
// 1 * (inf + 1i) = inf + nan i, and `M * (inf + 1j)` was nan + nan i everywhere (VERIFY 171).
inline std::complex<double> compose_factors(std::complex<double> a, std::complex<double> b) {
    if (a == std::complex<double>(1.0, 0.0)) return b;
    if (b == std::complex<double>(1.0, 0.0)) return a;
    if (a.imag() == 0.0 && b.imag() == 0.0) return {a.real() * b.real(), 0.0};
    return scalar::multiply(a, b);
}

}  // namespace pycauset
