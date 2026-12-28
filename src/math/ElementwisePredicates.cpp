// The predicates of the element-wise math functions (isnan, isinf, isfinite, signbit, isposinf,
// isneginf, logical_not, isreal, iscomplex): one pass of the map family each, a bool result written
// as bits (MapFamily.hpp). Their own unit: nine loops over every compute type (ElementwiseMath.cpp
// holds the catalogue and the entry).
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#include "MapFamily.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/ElementwiseMath.hpp"

namespace pycauset::detail {
namespace {

constexpr bool real_only(MathFn f) { return f == MathFn::Signbit || f == MathFn::Isposinf || f == MathFn::Isneginf; }

// NumPy's predicates: a complex value is nan (infinite) when a part is, finite when both are;
// signbit, isposinf and isneginf have no complex loop; an integer is never nan or infinite, its
// sign bit is x < 0.
template <MathFn F>
struct Is {
    template <typename C>
    static constexpr bool accepts = !(rules::Rules<C>::is_complex && real_only(F));
    template <typename C>
    PYCAUSET_SCALAR_INLINE bool operator()(C x) const {
        using R = rules::Rules<C>;
        if constexpr (R::is_complex) {
            const auto re = x.real(), im = x.imag();
            if constexpr (F == MathFn::Isnan) return std::isnan(re) || std::isnan(im);
            else if constexpr (F == MathFn::Isinf) return std::isinf(re) || std::isinf(im);
            else if constexpr (F == MathFn::Isfinite) return std::isfinite(re) && std::isfinite(im);
            else if constexpr (F == MathFn::LogicalNot) return re == 0 && im == 0;
            else if constexpr (F == MathFn::Isreal) return im == 0;
            else return im != 0;  // Iscomplex
        } else if constexpr (R::is_real) {
            constexpr C inf = std::numeric_limits<C>::infinity();
            if constexpr (F == MathFn::Isnan) return std::isnan(x);
            else if constexpr (F == MathFn::Isinf) return std::isinf(x);
            else if constexpr (F == MathFn::Isfinite) return std::isfinite(x);
            else if constexpr (F == MathFn::Signbit) return std::signbit(x);
            else if constexpr (F == MathFn::Isposinf) return x == inf;
            else if constexpr (F == MathFn::Isneginf) return x == -inf;
            else if constexpr (F == MathFn::LogicalNot) return x == 0;
            else return F == MathFn::Isreal;
        } else {
            if constexpr (F == MathFn::Signbit) return x < C(0);
            else if constexpr (F == MathFn::LogicalNot) return x == C(0);
            else return F == MathFn::Isfinite || F == MathFn::Isreal;  // (never nan, infinite, complex)
        }
    }
};

// g(Is<F>{}) for the predicate f.
template <typename G>
std::unique_ptr<MatrixBase> with_predicate(MathFn f, G&& g) {
    switch (f) {
#define PYC_PRED_CASE(NAME) case MathFn::NAME: return g(Is<MathFn::NAME>{});
        PYC_PRED_CASE(Isnan) PYC_PRED_CASE(Isinf) PYC_PRED_CASE(Isfinite) PYC_PRED_CASE(Signbit)
        PYC_PRED_CASE(Isposinf) PYC_PRED_CASE(Isneginf) PYC_PRED_CASE(LogicalNot) PYC_PRED_CASE(Isreal)
        PYC_PRED_CASE(Iscomplex)
#undef PYC_PRED_CASE
        default: break;
    }
    throw std::logic_error(std::string("unary_math: no predicate ") + math_fn_name(f));
}

}  // namespace

std::unique_ptr<MatrixBase> map_predicate(const MatrixBase& a, MathFn f, pattern::Algebra alg, DataType compute) {
    return with_predicate(f, [&](auto fn) { return map::unary(a, alg, compute, promotion::kTruth, fn, "map.predicate"); });
}

}  // namespace pycauset::detail
