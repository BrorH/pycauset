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
#include "pycauset/math/DtypeRules.hpp"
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
    if constexpr (rules::Rules<R>::is_int) return s.negative ? static_cast<R>(s.i) : static_cast<R>(s.u);
    else return rules::Rules<R>::from_complex(s.as_complex());
}

// x op s in R, by the rulebook: integers wrap (NumPy), complex products and quotients are NumPy's.
template <typename R>
PYCAUSET_SCALAR_INLINE R apply(ScalarOpKind op, R x, R s) {
    using D = rules::Rules<R>;
    switch (op) {
        case ScalarOpKind::Add: return D::add(x, s);
        case ScalarOpKind::Sub: return D::sub(x, s);
        case ScalarOpKind::RSub: return D::sub(s, x);
        // x * 1 is x. Not computed: complex (inf + 0j) * (1 + 0j) is inf + nan j, and
        // conversions are "multiply by 1".
        case ScalarOpKind::Mul: return s == R(1) ? x : D::mul(x, s);
        case ScalarOpKind::TrueDiv: return D::div(x, s);
        case ScalarOpKind::RTrueDiv: return D::div(s, x);
    }
    return x;
}

// A bool or real value as R (the closure views' cell values).
template <typename R, typename In>
R convert_in(In v) {
    if constexpr (rules::Rules<In>::is_bool) {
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
// result is dense and stored in its logical orientation. `view_only`: only as a view over a
// two-valued operand's bits (map::two_valued), null where that rule does not apply.
std::unique_ptr<MatrixBase> run_exact(const MatrixBase& a, DataType out, ScalarOpKind op, const ScalarArg& s,
                                      bool keep_structure = true, bool view_only = false);

}  // namespace pycauset::detail
