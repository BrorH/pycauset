// Internal to src/math: a op s for one element, and the exact entry run_exact, shared by
// ScalarOps.cpp (its definition) and Conversions.cpp (a conversion is a multiply by one in the
// target dtype).
#pragma once

#include <cmath>
#include <complex>
#include <memory>
#include <stdexcept>
#include <type_traits>

#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/math/ScalarOps.hpp"

namespace pycauset::detail {

// Does `x op s` map 0 to 0?
inline bool preserves_zero(ScalarOpKind op, const ScalarArg& s) {
    const std::complex<double> c = s.as_complex();
    const bool finite = std::isfinite(c.real()) && std::isfinite(c.imag());
    switch (op) {
        case ScalarOpKind::Mul: return finite;
        case ScalarOpKind::TrueDiv: return finite && c != std::complex<double>(0.0, 0.0);
        case ScalarOpKind::Add:
        case ScalarOpKind::Sub:
        case ScalarOpKind::RSub: return c == std::complex<double>(0.0, 0.0);
        case ScalarOpKind::RTrueDiv: return false;
    }
    return false;
}

// Does `A op s` keep A's structural zeros? A structural zero times anything is 0 (R1.md §8;
// ViewValue.hpp's structural_zero), so a product always does, inf and nan factors included.
// Other operations: where 0 op s is 0.
inline bool keeps_structural_zeros(ScalarOpKind op, const ScalarArg& s) {
    return op == ScalarOpKind::Mul || preserves_zero(op, s);
}

// The scalar as the element type R (modulo 2^bits for integers: the callers' value bounds make the
// result exact).
template <typename R>
R scalar_as(const ScalarArg& s) {
    if constexpr (std::is_integral_v<R>) {
        return s.negative ? static_cast<R>(s.i) : static_cast<R>(s.u);
    } else if constexpr (std::is_floating_point_v<R>) {
        return static_cast<R>(s.as_complex().real());
    } else {
        using V = typename R::value_type;
        const auto c = s.as_complex();
        return R(static_cast<V>(c.real()), static_cast<V>(c.imag()));
    }
}

// x op s in R: integers wrap (NumPy), complex products and quotients are NumPy's (ScalarUtils.hpp).
template <typename R>
PYCAUSET_SCALAR_INLINE R apply(ScalarOpKind op, R x, R s) {
    if constexpr (std::is_integral_v<R>) {
        switch (op) {
            case ScalarOpKind::Add: return static_cast<R>(scalar::WrapPlus{}(x, s));
            case ScalarOpKind::Sub: return static_cast<R>(scalar::WrapMinus{}(x, s));
            case ScalarOpKind::RSub: return static_cast<R>(scalar::WrapMinus{}(s, x));
            case ScalarOpKind::Mul: return static_cast<R>(scalar::WrapMultiplies{}(x, s));
            default: throw std::logic_error("integer result for true division");
        }
    } else {
        switch (op) {
            case ScalarOpKind::Add: return x + s;
            case ScalarOpKind::Sub: return x - s;
            case ScalarOpKind::RSub: return s - x;
            // x * 1 is x. Not computed: complex (inf + 0j) * (1 + 0j) is inf + nan j, and
            // conversions are "multiply by 1".
            case ScalarOpKind::Mul: return s == R(1) ? x : scalar::multiply(x, s);
            case ScalarOpKind::TrueDiv: return scalar::true_divide(x, s);
            case ScalarOpKind::RTrueDiv: return scalar::true_divide(s, x);
        }
    }
    return x;
}

// A bool or real value as R (the closure views' cell values).
template <typename R, typename In>
R convert_in(In v) {
    if constexpr (std::is_same_v<In, bool>) {
        return static_cast<R>(v ? 1 : 0);
    } else if constexpr (std::is_arithmetic_v<R>) {
        return static_cast<R>(v);
    } else {
        using V = typename R::value_type;
        return R(static_cast<V>(v), V(0));
    }
}

// a op s computed in the dtype `out` (exact: no value bounds, no widening), through the map family
// (MapFamily.hpp); keep_structure keeps the operand's class where the op preserves it, else the
// result is dense and stored in its logical orientation.
std::unique_ptr<MatrixBase> run_exact(const MatrixBase& a, DataType out, ScalarOpKind op, const ScalarArg& s,
                                      bool keep_structure = true);

}  // namespace pycauset::detail
