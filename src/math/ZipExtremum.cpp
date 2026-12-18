// maximum, minimum, fmax, fmin, gcd and lcm on the zip family (ZipFamily.hpp): NumPy's values.
// maximum / minimum propagate a NaN (x's where both are), fmax / fmin ignore one; complex numbers
// in NumPy's lexicographic order. gcd and lcm of the magnitudes (binary gcd), in the result's
// dtype, which the entry (BinaryFunctions.cpp) widens where they need it (gcd(-128, 0) is 128).
#include <bit>
#include <cmath>
#include <type_traits>
#include <utility>

#include "ZipArithmetic.hpp"
#include "ZipFamily.hpp"
#include "pycauset/math/DtypeRules.hpp"

namespace pycauset::detail {
namespace {

template <BinaryFn F>
struct ExtremumFn {
    static constexpr bool kMax = F == BinaryFn::Maximum || F == BinaryFn::Fmax;
    static constexpr bool kIgnoreNan = F == BinaryFn::Fmax || F == BinaryFn::Fmin;
    template <typename C>
    static constexpr bool accepts = !rules::Rules<C>::is_bool;
    template <typename C>
    PYCAUSET_SCALAR_INLINE C operator()(C x, C y) const {
        using R = rules::Rules<C>;
        if constexpr (R::is_complex) {
            const auto xr = x.real(), xi = x.imag(), yr = y.real(), yi = y.imag();
            auto nan = [](auto r, auto i) { return std::isnan(r) || std::isnan(i); };
            // NumPy's CGE / CLE: x before y in its order, a NaN part comparing false.
            const bool before = kMax ? (xr > yr && !std::isnan(xi) && !std::isnan(yi)) || (xr == yr && xi >= yi)
                                     : (xr < yr && !std::isnan(xi) && !std::isnan(yi)) || (xr == yr && xi <= yi);
            return before || (kIgnoreNan ? nan(yr, yi) : nan(xr, xi)) ? x : y;
        } else if constexpr (R::is_real) {
            const bool before = kMax ? x >= y : x <= y;
            return before || (kIgnoreNan ? y != y : x != x) ? x : y;
        } else {
            return (kMax ? x >= y : x <= y) ? x : y;
        }
    }
};

template <BinaryFn F>
struct GcdFn {
    template <typename C>
    static constexpr bool accepts = rules::Rules<C>::is_int;
    template <typename C>
    PYCAUSET_SCALAR_INLINE C operator()(C x, C y) const {
        using U = std::make_unsigned_t<C>;
        const U a = x < C(0) ? static_cast<U>(U(0) - static_cast<U>(x)) : static_cast<U>(x);
        const U b = y < C(0) ? static_cast<U>(U(0) - static_cast<U>(y)) : static_cast<U>(y);
        U g = gcd(a, b);
        if constexpr (F == BinaryFn::Gcd) return static_cast<C>(g);
        else return g ? static_cast<C>(static_cast<U>(a / g) * b) : C(0);
    }
    // Stein's binary gcd: shifts and subtractions, no division.
    template <typename U>
    static PYCAUSET_SCALAR_INLINE U gcd(U a, U b) {
        if (!a) return b;
        if (!b) return a;
        const int k = std::countr_zero(static_cast<U>(a | b));
        a = static_cast<U>(a >> std::countr_zero(a));
        do {
            b = static_cast<U>(b >> std::countr_zero(b));
            if (a > b) std::swap(a, b);
            b = static_cast<U>(b - a);
        } while (b);
        return static_cast<U>(a << k);
    }
};

}  // namespace

void zip_extremum(BinaryFn f, const MatrixBase& a, const MatrixBase& b, MatrixBase& out, DataType compute) {
    switch (f) {
        case BinaryFn::Maximum: return zip::binary(a, b, out, compute, ExtremumFn<BinaryFn::Maximum>{}, "zip.maximum");
        case BinaryFn::Minimum: return zip::binary(a, b, out, compute, ExtremumFn<BinaryFn::Minimum>{}, "zip.minimum");
        case BinaryFn::Fmax: return zip::binary(a, b, out, compute, ExtremumFn<BinaryFn::Fmax>{}, "zip.fmax");
        case BinaryFn::Fmin: return zip::binary(a, b, out, compute, ExtremumFn<BinaryFn::Fmin>{}, "zip.fmin");
        case BinaryFn::Gcd: return zip::binary(a, b, out, compute, GcdFn<BinaryFn::Gcd>{}, "zip.gcd");
        case BinaryFn::Lcm: return zip::binary(a, b, out, compute, GcdFn<BinaryFn::Lcm>{}, "zip.lcm");
        default: throw std::logic_error("zip_extremum: not an extremum, gcd or lcm");
    }
}

}  // namespace pycauset::detail
