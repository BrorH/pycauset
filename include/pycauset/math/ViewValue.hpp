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

// The one definition of an element's logical value (review PLAN N.2; see ViewRead.hpp):
//
//     value = conj?(raw * factor)
//
// Integer storage with an integer factor wraps like NumPy (F-042); real storage with a real
// factor multiplies in real arithmetic (0.0 * (-1 - 0j) must stay -0.0, as NumPy scales a
// real array). The conjugation applies to the scaled value: a conj view with a complex
// factor is NOT conj(raw) * factor (StridedReader did that: m.conj() * 2j + 0 gave -4-2j for
// 4+2j, F-086). Every typed reader calls this; do not re-derive it.
template <typename T>
inline std::complex<double> view_value(const T& raw, std::complex<double> s, bool conj) {
    std::complex<double> z;
    if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
        if (s == std::complex<double>(1.0, 0.0)) z = {static_cast<double>(raw), 0.0};
        else if (scalar::is_exact_int_factor(s))
            z = {static_cast<double>(scalar::wrap_scale(raw, static_cast<int64_t>(s.real()))), 0.0};
        else z = static_cast<double>(raw) * s;
    } else if constexpr (std::is_floating_point_v<T> || std::is_same_v<T, bool> ||
                         std::is_same_v<T, pycauset::float16_t>) {
        const double r = scalar::to_complex_double(raw).real();
        z = s.imag() == 0.0 ? std::complex<double>(r * s.real(), 0.0) : r * s;
    } else {
        // Complex storage. The factor -1 is a negation (of the matrix, or an antisymmetric
        // transpose): componentwise, as NumPy negates (-(inf + 0j) is -inf - 0j). Any other factor
        // comes from a multiplication: NumPy's complex product, the plain formula
        // ((inf + 0j) * 2 is inf + nan j, F-113; 2 * (inf + inf j) is nan + nan j, where
        // std::complex's *= recovers infinities, C99 Annex G; review session 10). An explicit
        // `A * -1` of an infinite element is therefore a negation here (documented).
        z = scalar::to_complex_double(raw);
        if (s == std::complex<double>(-1.0, 0.0)) z = {-z.real(), -z.imag()};
        else if (s != std::complex<double>(1.0, 0.0)) z = scalar::multiply(z, s);
    }
    return conj ? std::conj(z) : z;
}

// The logical value of a structural zero: an element a class does not store (a diagonal
// matrix's off-diagonal, a triangle's empty part, an identity's zeros) under the view (s, conj).
// 0 times anything is 0 for a structural zero (maintainer, session 12; NumPy gives nan for
// 0 * inf and 0 * nan): a finite factor gives the view rule's value (its signed zero), a
// non-finite part of the factor counts as +-1 of its sign. Every reader uses this one value:
// export, M[i, j], the row readers and the structured results agreed only for finite factors.
template <typename T>
inline std::complex<double> structural_zero(std::complex<double> s, bool conj) {
    auto finite = [](double x) { return std::isfinite(x) ? x : std::copysign(1.0, x); };
    return view_value(T(0), std::complex<double>(finite(s.real()), finite(s.imag())), conj);
}

// Two view factors combined (A * s1 then * s2, the factors of a product's operands). Real
// factors multiply in real arithmetic: as complex numbers, (1 + 0i) * (inf + 0i) is inf + nan i,
// so `A * inf` of a real matrix got a complex factor (review 3.6 C-4).
inline std::complex<double> compose_factors(std::complex<double> a, std::complex<double> b) {
    if (a.imag() == 0.0 && b.imag() == 0.0) return {a.real() * b.real(), 0.0};
    return a * b;
}

}  // namespace pycauset
