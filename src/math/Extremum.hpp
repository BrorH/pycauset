// Internal to src/math: NumPy's maximum, minimum, fmax and fmin of two values in a compute type,
// the functor of the zip family (ZipExtremum.cpp) and the steps of clip (ElementwiseParams.cpp).
// maximum / minimum propagate a NaN (x's where both are), fmax / fmin ignore one; complex numbers
// in NumPy's lexicographic order (its CGE / CLE).
#pragma once

#include <cmath>

#include "pycauset/core/Types.hpp"
#include "pycauset/math/BinaryFunctions.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/math/DtypeRules.hpp"

namespace pycauset::detail {

template <BinaryFn F>
struct Extremum {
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

}  // namespace pycauset::detail
