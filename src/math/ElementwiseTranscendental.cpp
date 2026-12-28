// The transcendental element-wise functions (exp, exp2, expm1, the logarithms, the trigonometric
// and hyperbolic functions and their inverses): one pass of the map family each, for the float and
// complex compute types (MapFamily.hpp). Their own unit: nineteen loops over every compute type,
// about half of the element-wise math's compile time (ElementwiseMath.cpp holds the catalogue,
// the other functions and the entry; Build System.md).
#include <cmath>
#include <complex>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "MapFamily.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/ElementwiseMath.hpp"

namespace pycauset::detail {
namespace {

// f(x) of a real x (NumPy's formulas are the C library's here).
template <MathFn F, typename T>
inline T real_fn(T x) {
    if constexpr (F == MathFn::Exp) return std::exp(x);
    else if constexpr (F == MathFn::Exp2) return std::exp2(x);
    else if constexpr (F == MathFn::Expm1) return std::expm1(x);
    else if constexpr (F == MathFn::Log) return std::log(x);
    else if constexpr (F == MathFn::Log2) return std::log2(x);
    else if constexpr (F == MathFn::Log10) return std::log10(x);
    else if constexpr (F == MathFn::Log1p) return std::log1p(x);
    else if constexpr (F == MathFn::Sin) return std::sin(x);
    else if constexpr (F == MathFn::Cos) return std::cos(x);
    else if constexpr (F == MathFn::Tan) return std::tan(x);
    else if constexpr (F == MathFn::Arcsin) return std::asin(x);
    else if constexpr (F == MathFn::Arccos) return std::acos(x);
    else if constexpr (F == MathFn::Arctan) return std::atan(x);
    else if constexpr (F == MathFn::Sinh) return std::sinh(x);
    else if constexpr (F == MathFn::Cosh) return std::cosh(x);
    else if constexpr (F == MathFn::Tanh) return std::tanh(x);
    else if constexpr (F == MathFn::Arcsinh) return std::asinh(x);
    else if constexpr (F == MathFn::Arccosh) return std::acosh(x);
    else if constexpr (F == MathFn::Arctanh) return std::atanh(x);
    else static_assert(F == MathFn::Exp, "not a transcendental function");
}

// f(z) of a complex z (NumPy's formulas where NumPy has its own).
template <MathFn F, typename C>
inline C complex_fn(C z) {
    using P = typename C::value_type;
    constexpr P kLog2E = P(1.442695040888963407359924681001892137);
    constexpr P kLog10E = P(0.434294481903251827651128918916605082);
    constexpr P kLn2 = P(0.693147180559945309417232121458176568);
    if constexpr (F == MathFn::Exp) return std::exp(z);
    else if constexpr (F == MathFn::Exp2) return std::exp(C(z.real() * kLn2, z.imag() * kLn2));
    else if constexpr (F == MathFn::Expm1) {
        const P a = std::sin(z.imag() / P(2));
        return C(std::expm1(z.real()) * std::cos(z.imag()) - P(2) * a * a, std::exp(z.real()) * std::sin(z.imag()));
    } else if constexpr (F == MathFn::Log) return std::log(z);
    else if constexpr (F == MathFn::Log2) { const C l = std::log(z); return C(l.real() * kLog2E, l.imag() * kLog2E); }
    else if constexpr (F == MathFn::Log10) { const C l = std::log(z); return C(l.real() * kLog10E, l.imag() * kLog10E); }
    else if constexpr (F == MathFn::Log1p) {
        const P l = std::hypot(z.real() + P(1), z.imag());
        return C(std::log(l), std::atan2(z.imag(), z.real() + P(1)));
    } else if constexpr (F == MathFn::Sin) return std::sin(z);
    else if constexpr (F == MathFn::Cos) return std::cos(z);
    else if constexpr (F == MathFn::Tan) return std::tan(z);
    else if constexpr (F == MathFn::Arcsin) return std::asin(z);
    else if constexpr (F == MathFn::Arccos) return std::acos(z);
    else if constexpr (F == MathFn::Arctan) return std::atan(z);
    else if constexpr (F == MathFn::Sinh) return std::sinh(z);
    else if constexpr (F == MathFn::Cosh) return std::cosh(z);
    else if constexpr (F == MathFn::Tanh) return std::tanh(z);
    else if constexpr (F == MathFn::Arcsinh) return std::asinh(z);
    else if constexpr (F == MathFn::Arccosh) return std::acosh(z);
    else if constexpr (F == MathFn::Arctanh) return std::atanh(z);
    else static_assert(F == MathFn::Exp, "not a transcendental function");
}

// The functor: a loop for every float and complex compute type (none for integers).
template <MathFn F>
struct Fn {
    template <typename C>
    static constexpr bool accepts = rules::Rules<C>::is_float;
    template <typename C>
    C operator()(C x) const {
        if constexpr (rules::Rules<C>::is_complex) return complex_fn<F>(x);
        else return real_fn<F>(x);
    }
};

}  // namespace

std::unique_ptr<MatrixBase> map_transcendental(const MatrixBase& a, MathFn f, pattern::Algebra alg, DataType compute,
                                               DataType result) {
    const auto go = [&](auto fn) { return map::unary(a, alg, compute, result, fn, "map.float"); };
    switch (f) {
#define PYC_TRANSCENDENTAL_CASE(NAME) case MathFn::NAME: return go(Fn<MathFn::NAME>{});
        PYC_TRANSCENDENTAL_CASE(Exp) PYC_TRANSCENDENTAL_CASE(Exp2) PYC_TRANSCENDENTAL_CASE(Expm1)
        PYC_TRANSCENDENTAL_CASE(Log) PYC_TRANSCENDENTAL_CASE(Log2) PYC_TRANSCENDENTAL_CASE(Log10)
        PYC_TRANSCENDENTAL_CASE(Log1p) PYC_TRANSCENDENTAL_CASE(Sin) PYC_TRANSCENDENTAL_CASE(Cos)
        PYC_TRANSCENDENTAL_CASE(Tan) PYC_TRANSCENDENTAL_CASE(Arcsin) PYC_TRANSCENDENTAL_CASE(Arccos)
        PYC_TRANSCENDENTAL_CASE(Arctan) PYC_TRANSCENDENTAL_CASE(Sinh) PYC_TRANSCENDENTAL_CASE(Cosh)
        PYC_TRANSCENDENTAL_CASE(Tanh) PYC_TRANSCENDENTAL_CASE(Arcsinh) PYC_TRANSCENDENTAL_CASE(Arccosh)
        PYC_TRANSCENDENTAL_CASE(Arctanh)
#undef PYC_TRANSCENDENTAL_CASE
        default: break;
    }
    throw std::logic_error(std::string("unary_math: ") + math_fn_name(f) + " is not a transcendental function");
}

}  // namespace pycauset::detail
