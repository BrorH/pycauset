#include "pycauset/math/BlockOps.hpp"
#include "pycauset/math/ElementwiseMath.hpp"

#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/Destination.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/Float16.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/ValueBounds.hpp"
#include "LinearAlgebraShared.hpp"
#include "MapFamily.hpp"
#include "PowerValues.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"

namespace pycauset {

namespace detail {
// f(a) of a predicate f, read in `compute` (ElementwisePredicates.cpp: its own unit, the nine
// predicates' loops over every compute type).
std::unique_ptr<MatrixBase> map_predicate(const MatrixBase& a, MathFn f, pattern::Algebra alg, DataType compute);
}  // namespace detail

namespace {

struct FnInfo {
    MathFn fn;
    const char* name;
    bool zero;   // f(0) = 0: a triangle, a diagonal keeps its class
    int parity;  // 1 odd (f(-x) = -f(x)), 2 even (f(-x) = f(x)), 0 neither
    bool conj;   // f(conj z) = conj f(z) and f maps reals to reals: a Hermitian matrix stays one
};

constexpr FnInfo kFns[] = {
    {MathFn::Abs, "absolute", true, 2, true},    {MathFn::Sign, "sign", true, 1, true},
    {MathFn::Sqrt, "sqrt", true, 0, false},      {MathFn::Cbrt, "cbrt", true, 1, false},
    {MathFn::Square, "square", true, 2, true},   {MathFn::Exp, "exp", false, 0, true},
    {MathFn::Exp2, "exp2", false, 0, true},      {MathFn::Expm1, "expm1", true, 0, true},
    {MathFn::Log, "log", false, 0, false},       {MathFn::Log2, "log2", false, 0, false},
    {MathFn::Log10, "log10", false, 0, false},   {MathFn::Log1p, "log1p", true, 0, false},
    {MathFn::Sin, "sin", true, 1, true},         {MathFn::Cos, "cos", false, 2, true},
    {MathFn::Tan, "tan", true, 1, true},         {MathFn::Arcsin, "arcsin", true, 1, false},
    {MathFn::Arccos, "arccos", false, 0, false}, {MathFn::Arctan, "arctan", true, 1, false},
    {MathFn::Sinh, "sinh", true, 1, true},       {MathFn::Cosh, "cosh", false, 2, true},
    {MathFn::Tanh, "tanh", true, 1, true},       {MathFn::Arcsinh, "arcsinh", true, 1, false},
    {MathFn::Arccosh, "arccosh", false, 0, false}, {MathFn::Arctanh, "arctanh", true, 1, false},
    {MathFn::Floor, "floor", true, 0, false},    {MathFn::Ceil, "ceil", true, 0, false},
    {MathFn::Trunc, "trunc", true, 1, false},    {MathFn::Rint, "rint", true, 1, true},
    {MathFn::Isnan, "isnan", true, 2, true},     {MathFn::Isinf, "isinf", true, 2, true},
    {MathFn::Isfinite, "isfinite", false, 2, true},  {MathFn::Signbit, "signbit", true, 0, false},
    {MathFn::Isposinf, "isposinf", true, 0, false},   {MathFn::Isneginf, "isneginf", true, 0, false},
    {MathFn::LogicalNot, "logical_not", false, 2, true}, {MathFn::Isreal, "isreal", false, 2, true},
    {MathFn::Iscomplex, "iscomplex", true, 2, true},
    {MathFn::Reciprocal, "reciprocal", false, 1, true}, {MathFn::Fabs, "fabs", true, 2, true},
    {MathFn::Deg2rad, "deg2rad", true, 1, true},  {MathFn::Rad2deg, "rad2deg", true, 1, true},
    {MathFn::Real, "real", true, 1, true},        {MathFn::Imag, "imag", true, 1, false},
};

const FnInfo& info(MathFn f) {
    for (const auto& x : kFns)
        if (x.fn == f) return x;
    throw std::logic_error("unary_math: unknown function");
}

// ---- the functions, per compute type (NumPy's formulas where NumPy has its own) -------------

template <MathFn F, typename T>
inline T real_fn(T x) {
    if constexpr (F == MathFn::Abs) return std::fabs(x);
    else if constexpr (F == MathFn::Sign) return x > T(0) ? T(1) : x < T(0) ? T(-1) : x == T(0) ? T(0) : x;
    else if constexpr (F == MathFn::Sqrt) return std::sqrt(x);
    else if constexpr (F == MathFn::Cbrt) return std::cbrt(x);
    else if constexpr (F == MathFn::Exp) return std::exp(x);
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
    else if constexpr (F == MathFn::Floor) return std::floor(x);
    else if constexpr (F == MathFn::Ceil) return std::ceil(x);
    else if constexpr (F == MathFn::Trunc) return std::trunc(x);
    else if constexpr (F == MathFn::Rint) return std::nearbyint(x);
    else if constexpr (F == MathFn::Reciprocal) return T(1) / x;
    else if constexpr (F == MathFn::Fabs) return std::fabs(x);
    // npy_deg2rad / npy_rad2deg: one product by the constant in T
    else if constexpr (F == MathFn::Deg2rad) return x * T(0.017453292519943295769236907684886127);
    else if constexpr (F == MathFn::Rad2deg) return x * T(57.295779513082320876798154814105170);
    else static_assert(F == MathFn::Abs, "not a real map");
}

template <MathFn F, typename C>
inline C complex_fn(C z) {
    using P = typename C::value_type;
    constexpr P kLog2E = P(1.442695040888963407359924681001892137);
    constexpr P kLog10E = P(0.434294481903251827651128918916605082);
    constexpr P kLn2 = P(0.693147180559945309417232121458176568);
    if constexpr (F == MathFn::Sign) {
        // NumPy's: an infinite part gives its sign alone (nan when both parts are infinite, or a
        // part is nan and none infinite); otherwise z / |z|, scaled first so that a modulus past
        // the range is not inf; 0 at 0.
        const P re = z.real(), im = z.imag();
        const bool inf_re = std::isinf(re), inf_im = std::isinf(im);
        if (inf_re != inf_im) return inf_re ? C(std::copysign(P(1), re), P(0)) : C(P(0), std::copysign(P(1), im));
        if (inf_re || std::isnan(re) || std::isnan(im))
            return C(std::numeric_limits<P>::quiet_NaN(), std::numeric_limits<P>::quiet_NaN());
        const P s = std::max(std::fabs(re), std::fabs(im));
        if (s == P(0)) return C(P(0), P(0));
        const P a = re / s, b = im / s, r = std::sqrt(a * a + b * b);
        return C(a / r, b / r);
    } else if constexpr (F == MathFn::Sqrt) return std::sqrt(z);
    else if constexpr (F == MathFn::Exp) return std::exp(z);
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
    else if constexpr (F == MathFn::Rint) return C(std::nearbyint(z.real()), std::nearbyint(z.imag()));
    else if constexpr (F == MathFn::Reciprocal) {
        // NumPy's (Smith's): no overflow in |z|^2.
        const P re = z.real(), im = z.imag();
        if (std::fabs(im) <= std::fabs(re)) {
            const P r = im / re, d = re + im * r;
            return C(P(1) / d, -r / d);
        }
        const P r = re / im, d = re * r + im;
        return C(r / d, P(-1) / d);
    } else static_assert(F == MathFn::Sign, "not a complex map");
}

// Integer maps (abs, sign, reciprocal) in a type that holds the result.
template <MathFn F, typename T>
inline T int_fn(T x) {
    if constexpr (F == MathFn::Reciprocal) {
        // NumPy's 1 / x in integers: 1 and -1 are their own, 0 for every other x (0 included).
        if constexpr (rules::Rules<T>::kind == rules::Kind::Signed) return x == T(1) || x == T(-1) ? x : T(0);
        else return x == T(1) ? T(1) : T(0);
    } else if constexpr (F == MathFn::Sign) {
        if constexpr (rules::Rules<T>::kind != rules::Kind::Signed) return x > 0 ? T(1) : T(0);
        else return static_cast<T>((x > 0) - (x < 0));
    } else if constexpr (F == MathFn::Abs) {
        // uint64 holds |int64| (the int64 values cast modulo 2^64: a "negative" one is 0 - it).
        if constexpr (std::is_same_v<T, uint64_t>) return x >= (uint64_t{1} << 63) ? uint64_t{0} - x : x;
        else if constexpr (rules::Rules<T>::kind != rules::Kind::Signed) return x;
        else return x < 0 ? rules::Rules<T>::sub(T(0), x) : x;  // (wraps at the minimum: NumPy's dtype tried first)
    } else static_assert(F == MathFn::Sign, "not an integer map");
}

// ---- the functors (the map family's operations: MapFamily.hpp) --------------------------------

// Complex functions with branch cuts (sqrt, the logarithms, the inverse trigonometric and
// hyperbolic functions): their parity is not used for complex operands (Pattern.hpp).
bool has_branch_cut(MathFn f) {
    switch (f) {
        case MathFn::Sqrt: case MathFn::Log: case MathFn::Log2: case MathFn::Log10: case MathFn::Log1p:
        case MathFn::Arcsin: case MathFn::Arccos: case MathFn::Arctan: case MathFn::Arcsinh:
        case MathFn::Arccosh: case MathFn::Arctanh: return true;
        default: return false;
    }
}

pattern::Algebra algebra_of(MathFn f) {
    const FnInfo& fi = info(f);
    return {fi.zero, fi.parity, fi.conj, has_branch_cut(f)};
}

// The predicates: a bool result, one pass of the map family (written as bits). NumPy's: a complex
// value is nan (infinite) when a part is, finite when both are; signbit, isposinf and isneginf
// have no complex loop; an integer is never nan or infinite, its sign bit is x < 0.
constexpr bool is_predicate(MathFn f) {
    return f == MathFn::Isnan || f == MathFn::Isinf || f == MathFn::Isfinite || f == MathFn::Signbit ||
           f == MathFn::Isposinf || f == MathFn::Isneginf || f == MathFn::LogicalNot || f == MathFn::Isreal ||
           f == MathFn::Iscomplex;
}
constexpr bool real_only(MathFn f) { return f == MathFn::Signbit || f == MathFn::Isposinf || f == MathFn::Isneginf; }

// Which functions have a loop for which compute types (NumPy's: no complex floor or cbrt, no
// integer exp; the integer maps are abs, sign and reciprocal; real and imag of a complex number
// are the ComplexPart functor's).
constexpr bool complex_loop(MathFn f) {
    return f != MathFn::Abs && f != MathFn::Cbrt && f != MathFn::Floor && f != MathFn::Ceil && f != MathFn::Trunc &&
           f != MathFn::Square && f != MathFn::Fabs && f != MathFn::Deg2rad && f != MathFn::Rad2deg &&
           f != MathFn::Real && f != MathFn::Imag && !is_predicate(f);
}
constexpr bool real_loop(MathFn f) {
    return f != MathFn::Square && f != MathFn::Real && f != MathFn::Imag && !is_predicate(f);
}

template <MathFn F>
struct Math {
    template <typename C>
    static constexpr bool accepts = values::is_complex_v<C> ? complex_loop(F)
                                    : std::is_floating_point_v<C> ? real_loop(F)
                                                                  : (F == MathFn::Abs || F == MathFn::Sign || F == MathFn::Reciprocal);
    template <typename C>
    C operator()(C x) const {
        if constexpr (rules::Rules<C>::is_complex) return complex_fn<F>(x);
        else if constexpr (rules::Rules<C>::is_real) return real_fn<F>(x);
        else return int_fn<F>(x);
    }
};

// |z| of a complex number: a real result.
struct ComplexAbs {
    template <typename C>
    static constexpr bool accepts = values::is_complex_v<C>;
    template <typename C>
    auto operator()(C z) const { return std::abs(z); }
};

// The real or the imaginary part of a complex number: a real result.
template <bool Imag>
struct ComplexPart {
    template <typename C>
    static constexpr bool accepts = values::is_complex_v<C>;
    template <typename C>
    auto operator()(C z) const { return Imag ? z.imag() : z.real(); }
};

// g(Math<F>{}) for the function f: the one place a function's name becomes its loop.
template <typename G>
std::unique_ptr<MatrixBase> with_math(MathFn f, G&& g) {
    switch (f) {
#define PYC_MATH_CASE(NAME) case MathFn::NAME: return g(Math<MathFn::NAME>{});
        PYC_MATH_CASE(Abs) PYC_MATH_CASE(Sign) PYC_MATH_CASE(Sqrt) PYC_MATH_CASE(Cbrt) PYC_MATH_CASE(Exp)
        PYC_MATH_CASE(Exp2) PYC_MATH_CASE(Expm1) PYC_MATH_CASE(Log) PYC_MATH_CASE(Log2) PYC_MATH_CASE(Log10)
        PYC_MATH_CASE(Log1p) PYC_MATH_CASE(Sin) PYC_MATH_CASE(Cos) PYC_MATH_CASE(Tan) PYC_MATH_CASE(Arcsin)
        PYC_MATH_CASE(Arccos) PYC_MATH_CASE(Arctan) PYC_MATH_CASE(Sinh) PYC_MATH_CASE(Cosh) PYC_MATH_CASE(Tanh)
        PYC_MATH_CASE(Arcsinh) PYC_MATH_CASE(Arccosh) PYC_MATH_CASE(Arctanh) PYC_MATH_CASE(Floor)
        PYC_MATH_CASE(Ceil) PYC_MATH_CASE(Trunc) PYC_MATH_CASE(Rint) PYC_MATH_CASE(Reciprocal)
        PYC_MATH_CASE(Fabs) PYC_MATH_CASE(Deg2rad) PYC_MATH_CASE(Rad2deg)
#undef PYC_MATH_CASE
        default: break;
    }
    throw std::logic_error(std::string("unary_math: no map for ") + math_fn_name(f));
}

DataType real_of_complex(DataType d) {
    return d == DataType::COMPLEX_FLOAT16 ? DataType::FLOAT16 : d == DataType::COMPLEX_FLOAT32 ? DataType::FLOAT32 : DataType::FLOAT64;
}

[[noreturn]] void no_loop(MathFn f, DataType d) {
    throw dtype_error(std::string("ufunc '") + math_fn_name(f) + "' not supported for the input dtype '" +
                      dtype_name(d) + "'");
}

// ---- the routes --------------------------------------------------------------------------------

// f(a) in the result's compute dtype (float16 in float32, as NumPy).
std::unique_ptr<MatrixBase> float_map(const MatrixBase& a, MathFn f, DataType result) {
    return with_math(f, [&](auto fn) { return map::unary(a, algebra_of(f), promotion::compute_dtype_for(result, a.get_data_type(), promotion::Compute::Math), result, fn, "map.float"); });
}

// abs and sign of integers; floor, ceil, trunc of integers and bool are their values.
std::unique_ptr<MatrixBase> int_route(const MatrixBase& a, MathFn f) {
    const DataType d = a.get_data_type();
    if (f == MathFn::Floor || f == MathFn::Ceil || f == MathFn::Trunc || (f == MathFn::Abs && (d == DataType::BIT || is_unsigned_int_dtype(d)))) {
        debug_trace::set_last("map.copy");
        return convert(a, d, Keep::Structure);
    }
    if (f == MathFn::Sign) {
        if (d == DataType::BIT) no_loop(f, d);
        return map::unary(a, algebra_of(f), promotion::compute_dtype_for(d, d, promotion::Compute::Arithmetic), d, Math<MathFn::Sign>{}, "map.int");
    }
    if (f == MathFn::Reciprocal) {  // (bool: NumPy's int8 loop)
        const DataType r = d == DataType::BIT ? DataType::INT8 : d;
        return map::unary(a, algebra_of(f), promotion::compute_dtype_for(r, r, promotion::Compute::Arithmetic), r, Math<MathFn::Reciprocal>{}, "map.int");
    }
    // abs of a signed integer: value bounds (|min| needs the next wider dtype; NumPy wraps), in
    // the operand's dtype first where its range would take a scan (`measured`, math/Reductions.hpp).
    auto go = [&](DataType dt) {
        const DataType c = promotion::compute_dtype_for(dt, d, promotion::Compute::Arithmetic);
        return map::unary(a, algebra_of(f), c, dt, Math<MathFn::Abs>{}, "map.int");
    };
    auto kept = measured({&a}, [&] { return go(d); });
    const auto r = int_range(a);
    if (!r) throw std::logic_error("unary_math: integer range");
    const int128 hi = std::max(r->hi < 0 ? -r->hi : r->hi, r->lo < 0 ? -r->lo : r->lo);
    const auto dt = bounded_int_dtype(IntRange{0, hi}, d);
    if (!dt) throw std::overflow_error("absolute: integer result does not fit int64 / uint64 (PyCauset does not wrap)");
    // (uint64 holds |int64|: the operand read modulo 2^64, a "negative" one is 0 - it.)
    return kept && *dt == d ? std::move(kept) : go(*dt);
}

// ---- power: a ** s, s ** a (OPERATOR_LAYER.md §3.5) -----------------------------------------

// x ** e, and the exponents NumPy's `**` gives their own loops (ndarray.__pow__): x * x, sqrt (the
// ufunc np.power takes pow / cpow for 0.5 too; x * x equals them for 2).
struct FloatPow {
    std::complex<double> e;
    template <typename C>
    static constexpr bool accepts = values::is_complex_v<C> || std::is_floating_point_v<C>;
    template <typename C>
    C operator()(C x) const { return pow_value(x, rules::Rules<C>::from_complex(e)); }
};
struct FloatSquare {
    template <typename C>
    static constexpr bool accepts = values::is_complex_v<C> || std::is_floating_point_v<C>;
    template <typename C>
    C operator()(C x) const {
        return rules::Rules<C>::mul(x, x);
    }
};
struct FloatSqrt {
    template <typename C>
    static constexpr bool accepts = values::is_complex_v<C> || std::is_floating_point_v<C>;
    template <typename C>
    C operator()(C x) const { return std::sqrt(x); }
};
// b ** x.
struct FloatRPow {
    std::complex<double> b;
    template <typename C>
    static constexpr bool accepts = values::is_complex_v<C> || std::is_floating_point_v<C>;
    template <typename C>
    C operator()(C x) const { return pow_value(rules::Rules<C>::from_complex(b), x); }
};
// Integers, exact under the callers' value bounds (64-bit modular arithmetic).
struct IntPow {
    uint64_t k;
    template <typename C>
    static constexpr bool accepts = std::is_integral_v<C>;
    template <typename C>
    C operator()(C x) const { return static_cast<C>(ipow_u64(bits64(x), k)); }
};
struct IntSquare {
    template <typename C>
    static constexpr bool accepts = std::is_integral_v<C>;
    template <typename C>
    C operator()(C x) const { return rules::Rules<C>::mul(x, x); }  // (wraps: NumPy's dtype tried first)
};
struct IntRPow {
    uint64_t b;  // the base modulo 2^64
    template <typename C>
    static constexpr bool accepts = std::is_integral_v<C>;
    template <typename C>
    C operator()(C x) const { return static_cast<C>(ipow_u64(b, bits64(x))); }
};

[[noreturn]] void negative_int_power() {
    throw std::invalid_argument("Integers to negative integer powers are not allowed.");
}

// An integer result: exact under value bounds (the dtype widens where a value needs it; NumPy
// wraps), computed in 64-bit modular arithmetic.
std::unique_ptr<MatrixBase> int_power(const MatrixBase& a, const ScalarArg& s, bool reflected, DataType floor) {
    const auto sr = int_range(s);
    if (!sr) throw std::logic_error("power: integer range");
    const int128 sv = sr->lo;
    if (!reflected && sv < 0) negative_int_power();
    const uint64_t sbits = static_cast<uint64_t>(sv);  // modulo 2^64
    const pattern::Algebra alg = reflected ? pattern::Algebra{false, 0, true, false}
                                           : pattern::Algebra{sbits > 0, sbits == 0 || (sbits & 1) == 0 ? 2 : 1, true, false};
    auto go = [&](DataType dt) {
        const DataType c = promotion::compute_dtype_for(dt, a.get_data_type(), promotion::Compute::Arithmetic);
        if (reflected) return map::unary(a, alg, c, dt, IntRPow{sbits}, "map.power.int");
        if (sbits == 2) return map::unary(a, alg, c, dt, IntSquare{}, "map.power.int");
        return map::unary(a, alg, c, dt, IntPow{sbits}, "map.power.int");
    };
    // (NumPy's dtype first where a's range would take a scan: `measured`, math/Reductions.hpp.)
    auto kept = measured({&a}, [&] { return go(floor); });
    const auto ar = int_range(a);
    if (!ar) throw std::logic_error("power: integer range");
    const bool empty = a.rows() * a.cols() == 0;
    if (reflected && !empty && ar->lo < 0) negative_int_power();
    const IntRange r = !reflected ? range_power(*ar, {sv, sv}) : !empty ? range_power({sv, sv}, *ar) : IntRange{1, 1};
    const auto dt = bounded_int_dtype(r, floor);
    if (!dt) throw std::overflow_error("power: integer result does not fit int64 / uint64 (PyCauset does not wrap)");
    return kept && *dt == floor ? std::move(kept) : go(*dt);
}

// A float or complex result, in its compute dtype (float16 in float32, as NumPy).
std::unique_ptr<MatrixBase> float_power(const MatrixBase& a, const ScalarArg& s, bool reflected, DataType result,
                                        bool operator_form) {
    const DataType c = promotion::compute_dtype_for(result, a.get_data_type(), promotion::Compute::Math);
    const bool cplx = is_complex_dtype(result);
    const std::complex<double> v0 = s.as_complex();
    const std::complex<double> v(rules::held_as(v0.real(), result), rules::held_as(v0.imag(), result));
    pattern::Algebra alg{false, 0, false, cplx};
    if (!reflected) {
        const double e = v.real();
        const bool integral = v.imag() == 0.0 && std::isfinite(e) && e == std::trunc(e);
        // Complex: an integer exponent below 100 is repeated products (odd / even, conjugation
        // compatible); others are the C library's cpow with its branch cut.
        const bool products = integral && (!cplx || std::fabs(e) < 100.0);
        const int parity = !integral ? 0 : std::fmod(e, 2.0) == 0.0 ? 2 : 1;
        alg = {e > 0.0, products ? parity : 0, products || !cplx, cplx && !products};
    } else {
        // s ** x = exp(x log s): conjugation compatible for a positive real s.
        alg.conj = v.imag() == 0.0 && v.real() > 0.0;
    }
    if (reflected) return map::unary(a, alg, c, result, FloatRPow{v}, "map.power");
    if (v == std::complex<double>(2.0, 0.0)) return map::unary(a, alg, c, result, FloatSquare{}, "map.power");
    if (operator_form && v == std::complex<double>(0.5, 0.0)) return map::unary(a, alg, c, result, FloatSqrt{}, "map.power");
    return map::unary(a, alg, c, result, FloatPow{v}, "map.power");
}

}  // namespace

std::optional<MathFn> math_fn_by_name(std::string_view name) {
    if (name == "abs") return MathFn::Abs;
    for (const auto& x : kFns)
        if (name == x.name) return x.fn;
    return std::nullopt;
}

const char* math_fn_name(MathFn f) { return info(f).name; }

std::unique_ptr<MatrixBase> scalar_power(const MatrixBase& a, const ScalarArg& s, bool reflected, bool operator_form) {
    if (auto g = block::tilewise(a, [&](const MatrixBase& x) { return scalar_power(x, s, reflected, operator_form); })) return g;  // a grid: per leaf (BlockOps.hpp)
    const DataType d = a.get_data_type();
    if (s.beyond_64_bits && (d == DataType::BIT || is_int_dtype(d)))
        throw std::overflow_error("Python integer out of bounds for " + std::string(dtype_name(d)));
    const DataType result = promotion::resolve_power(d, s);
    if (result == DataType::BIT || is_int_dtype(result)) return int_power(a, s, reflected, result);
    return float_power(a, s, reflected, result, operator_form);
}

namespace {
// abs of a whole float32 / float64 matrix (dense, a triangle or of the symmetric family; at least
// 2^16 elements): the eager result's class over pending storage (LAZY.md L5, as the lazy sums of
// Elementwise.cpp), so a product or a reduction reads |a| from a's rows (elementwise_rows: sum(abs(S)),
// abs(S) @ v of a packed file, one pass and nothing written). The first read of its elements
// computes it by the map family, once. Null otherwise (computed now).
std::unique_ptr<MatrixBase> lazy_abs(const MatrixBase& a) {
    const DataType d = a.get_data_type();
    const Structure st = a.get_structure();
    if (!lazy_enabled().load() || core::Destination::open() || (d != DataType::FLOAT32 && d != DataType::FLOAT64) ||
        a.is_subview() || cls::closure(a) || cls::bit_view(a) || std::min(a.rows(), a.cols()) < 16 ||
        a.rows() * a.cols() < (uint64_t{1} << 16) || (st != Structure::DENSE && st != Structure::TRIANGULAR && !is_symmetric_family(st)))
        return nullptr;
    if (a.is_transposed() && (st == Structure::DENSE || st == Structure::TRIANGULAR)) {  // (the map family's orientation)
        auto t = lazy_abs(*a.transpose());
        return t ? t->transpose() : nullptr;
    }
    const int depth = 1 + recipe_depth(a);
    if (depth > 8) return nullptr;
    auto recipe = std::make_shared<ElementwiseRecipe>();
    recipe->a = keep_operand(a);
    recipe->op = ElementwiseRecipe::Op::Abs;
    recipe->depth = depth;
    auto out = pending_result(std::move(recipe), pattern::unary_result(a, algebra_of(MathFn::Abs), d), d, a.rows(), a.cols(),
                              pattern::has_diagonal(a), "lazy abs",
                              [d](const ElementwiseRecipe& r) { return float_map(*r.a, MathFn::Abs, d); });
    debug_trace::set_last("lazy.abs");
    return out;
}
}  // namespace

std::unique_ptr<MatrixBase> unary_math(const MatrixBase& a, MathFn f) {
    if (auto g = block::tilewise(a, [&](const MatrixBase& x) { return unary_math(x, f); })) return g;  // a grid: per leaf (BlockOps.hpp)
    const DataType d = a.get_data_type();
    const bool cplx = is_complex_dtype(d);
    switch (f) {
        case MathFn::Isnan: case MathFn::Isinf: case MathFn::Isfinite: case MathFn::Signbit: case MathFn::Isposinf:
        case MathFn::Isneginf: case MathFn::LogicalNot: case MathFn::Isreal: case MathFn::Iscomplex:
            if (cplx && real_only(f)) no_loop(f, d);
            // Read in the operand's own dtype (an unsigned one too: uint64 past 2^63 has no sign
            // bit), bool as int8 and half precision as single.
            return detail::map_predicate(a, f, algebra_of(f),
                                         d == DataType::BIT ? DataType::INT8 : is_int_dtype(d) ? d : rules::compute_dtype(d));
        case MathFn::Square: {
            // NumPy's square of bool is int8 (bool * bool is bool).
            if (d == DataType::BIT) {
                const auto w = convert(a, DataType::INT8, Keep::Structure);
                return elementwise_multiply(*w, *w);
            }
            return elementwise_multiply(a, a);
        }
        case MathFn::Abs: case MathFn::Sign: case MathFn::Floor: case MathFn::Ceil: case MathFn::Trunc:
            if (d == DataType::BIT || is_int_dtype(d)) return int_route(a, f);
            if (cplx && f == MathFn::Abs)
                return map::unary(a, algebra_of(f), promotion::compute_dtype_for(d, d, promotion::Compute::Math), real_of_complex(d), ComplexAbs{}, "map.complex_abs");
            if (cplx && f != MathFn::Sign) no_loop(f, d);
            if (f == MathFn::Abs)
                if (auto out = lazy_abs(a)) return out;
            return float_map(a, f, d);
        case MathFn::Reciprocal:
            if (d == DataType::BIT || is_int_dtype(d)) return int_route(a, f);
            return float_map(a, f, d);
        case MathFn::Real: case MathFn::Imag: {
            // A real matrix is its own real part (NumPy's np.real returns it) and has zeros as
            // its imaginary part, in its dtype.
            if (!cplx) {
                if (f == MathFn::Real) return convert(a, d, Keep::Structure);
                debug_trace::set_last("map.imag");
                return ObjectFactory::create_matrix(a.rows(), a.cols(), d, Structure::DENSE, std::string());
            }
            const DataType c = promotion::compute_dtype_for(d, d, promotion::Compute::Math);
            if (f == MathFn::Real) return map::unary(a, algebra_of(f), c, real_of_complex(d), ComplexPart<false>{}, "map.real");
            return map::unary(a, algebra_of(f), c, real_of_complex(d), ComplexPart<true>{}, "map.imag");
        }
        case MathFn::Cbrt: case MathFn::Fabs: case MathFn::Deg2rad: case MathFn::Rad2deg:
            if (cplx) no_loop(f, d);
            return float_map(a, f, promotion::resolve_float(d));
        default: return float_map(a, f, promotion::resolve_float(d));
    }
}

}  // namespace pycauset
