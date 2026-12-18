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
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/Float16.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/math/Bitwise.hpp"
#include "pycauset/math/Compare.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/ValueBounds.hpp"
#include "MapFamily.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"

namespace pycauset {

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
    {MathFn::Isfinite, "isfinite", false, 2, true},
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
    else static_assert(F == MathFn::Sign, "not a complex map");
}

// Integer maps (abs, sign) in a type that holds the result.
template <MathFn F, typename T>
inline T int_fn(T x) {
    if constexpr (F == MathFn::Sign) {
        if constexpr (rules::Rules<T>::kind != rules::Kind::Signed) return x > 0 ? T(1) : T(0);
        else return static_cast<T>((x > 0) - (x < 0));
    } else if constexpr (F == MathFn::Abs) {
        // uint64 holds |int64| (the int64 values cast modulo 2^64: a "negative" one is 0 - it).
        if constexpr (std::is_same_v<T, uint64_t>) return x >= (uint64_t{1} << 63) ? uint64_t{0} - x : x;
        else if constexpr (rules::Rules<T>::kind != rules::Kind::Signed) return x;
        else return x < 0 ? static_cast<T>(-x) : x;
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

// Which functions have a loop for which compute types (NumPy's: no complex floor or cbrt, no
// integer exp; the integer maps are abs and sign).
constexpr bool complex_loop(MathFn f) {
    return f != MathFn::Abs && f != MathFn::Cbrt && f != MathFn::Floor && f != MathFn::Ceil && f != MathFn::Trunc &&
           f != MathFn::Square && f != MathFn::Isnan && f != MathFn::Isinf && f != MathFn::Isfinite;
}
constexpr bool real_loop(MathFn f) {
    return f != MathFn::Square && f != MathFn::Isnan && f != MathFn::Isinf && f != MathFn::Isfinite;
}

template <MathFn F>
struct Math {
    template <typename C>
    static constexpr bool accepts = values::is_complex_v<C> ? complex_loop(F)
                                    : std::is_floating_point_v<C> ? real_loop(F)
                                                                  : (F == MathFn::Abs || F == MathFn::Sign);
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
        PYC_MATH_CASE(Ceil) PYC_MATH_CASE(Trunc) PYC_MATH_CASE(Rint)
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
    // abs of a signed integer: value bounds (|min| needs the next wider dtype; NumPy wraps).
    const auto r = int_range(a);
    if (!r) throw std::logic_error("unary_math: integer range");
    const int128 hi = std::max(r->hi < 0 ? -r->hi : r->hi, r->lo < 0 ? -r->lo : r->lo);
    const auto dt = bounded_int_dtype(IntRange{0, hi}, d);
    if (!dt) throw std::overflow_error("absolute: integer result does not fit int64 / uint64 (PyCauset does not wrap)");
    // (uint64 holds |int64|: the operand read modulo 2^64, a "negative" one is 0 - it.)
    const DataType c = promotion::compute_dtype_for(*dt, d, promotion::Compute::Arithmetic);
    return map::unary(a, algebra_of(f), c, *dt, Math<MathFn::Abs>{}, "map.int");
}

// isnan, isinf, isfinite from comparisons (their classes and bit results come with them):
// x != x is nan; x - x == x - x is finite (inf - inf and nan - nan are nan).
std::unique_ptr<MatrixBase> predicate(const MatrixBase& a, MathFn f) {
    const DataType d = a.get_data_type();
    const bool exact = d == DataType::BIT || is_int_dtype(d);
    debug_trace::set_last("map.predicate");
    if (f == MathFn::Isnan) return compare(a, a, CompareOp::Ne);
    if (exact) return compare(a, a, f == MathFn::Isinf ? CompareOp::Ne : CompareOp::Eq);
    const auto diff = subtract(a, a);
    auto finite = compare(*diff, *diff, CompareOp::Eq);
    if (f == MathFn::Isfinite) return finite;
    if (is_complex_dtype(d)) {
        // NumPy: a part is infinite, nan + inf j too. |z| (hypot's rule) is inf then, and for
        // finite parts only past the range, which "not finite" rules out.
        const auto mag = unary_math(a, MathFn::Abs);
        const auto mag_inf = predicate(*mag, MathFn::Isinf);
        return bitwise(*mag_inf, *bitwise_not(*finite), BitwiseOp::And);
    }
    const auto not_nan = compare(a, a, CompareOp::Eq);
    const auto not_finite = bitwise_not(*finite);
    return bitwise(*not_nan, *not_finite, BitwiseOp::And);
}

// ---- power: a ** s, s ** a (OPERATOR_LAYER.md §3.5) -----------------------------------------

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
    // exp(b log a), as glibc's cpow (NumPy's on Linux) and NumPy's own fallback compute it;
    // MSVC's std::pow(complex) takes another route, far past 4 ulp of NumPy's for 1.5-0.5j. A
    // complex64 power goes through complex128 (exp(b log a) in single precision loses the bits of
    // b log a; the result is rounded once).
    // The product is C99's (Annex G, glibc's __muldc3: an infinite factor stays infinite where the
    // plain formula gives nan), as in glibc's cpow.
    const std::complex<double> ad(a), bd(b);
    return C(std::exp(cmul_c99(bd, std::log(ad))));
}

template <typename T>
inline T pow_value(T x, T e) { return std::pow(x, e); }
template <typename P>
inline std::complex<P> pow_value(std::complex<P> x, std::complex<P> e) { return npy_cpow(x, e); }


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
    C operator()(C x) const { return static_cast<C>(x * x); }
};
struct IntRPow {
    uint64_t b;  // the base modulo 2^64
    template <typename C>
    static constexpr bool accepts = std::is_integral_v<C>;
    template <typename C>
    C operator()(C x) const { return static_cast<C>(ipow_u64(b, bits64(x))); }
};

int128 ipow_sat(int128 b, uint64_t k) {
    int128 r = 1;
    while (k) {
        if (k & 1) r = range_mul({r, r}, {b, b}).lo;
        k >>= 1;
        if (k) b = range_mul({b, b}, {b, b}).lo;
    }
    return r;
}

// The exact range of x^k for x in r (k >= 0), saturated.
IntRange pow_range(IntRange r, uint64_t k) {
    if (k == 0) return {1, 1};
    if (k & 1) return {ipow_sat(r.lo, k), ipow_sat(r.hi, k)};
    const int128 alo = r.lo < 0 ? -r.lo : r.lo, ahi = r.hi < 0 ? -r.hi : r.hi;
    const int128 small_mag = (r.lo <= 0 && r.hi >= 0) ? int128(0) : std::min(alo, ahi);
    return {ipow_sat(small_mag, k), ipow_sat(std::max(alo, ahi), k)};
}

// The exact range of s^e for e in r (0 <= r.lo): its extremes are at the two ends of r and next
// to them (|s| >= 2 grows with e, a negative s alternates sign; s in -1..1 takes at most 2 values).
IntRange rpow_range(int128 s, IntRange r) {
    int128 lo = 0, hi = 0;
    bool first = true;
    const int128 es[4] = {r.lo, r.lo + 1, r.hi - 1, r.hi};
    for (const int128 e : es) {
        if (e < r.lo || e > r.hi) continue;
        const int128 v = ipow_sat(s, static_cast<uint64_t>(e));
        if (first || v < lo) lo = v;
        if (first || v > hi) hi = v;
        first = false;
    }
    return {lo, hi};
}

[[noreturn]] void negative_int_power() {
    throw std::invalid_argument("Integers to negative integer powers are not allowed.");
}

// An integer result: exact under value bounds (the dtype widens where a value needs it; NumPy
// wraps), computed in 64-bit modular arithmetic.
std::unique_ptr<MatrixBase> int_power(const MatrixBase& a, const ScalarArg& s, bool reflected, DataType floor) {
    const auto ar = int_range(a);
    const auto sr = int_range(s);
    if (!ar || !sr) throw std::logic_error("power: integer range");
    const int128 sv = sr->lo;
    IntRange r{};
    pattern::Algebra alg{false, 0, true, false};
    if (!reflected) {
        if (sv < 0) negative_int_power();
        const uint64_t k = static_cast<uint64_t>(sv);
        r = pow_range(*ar, k);
        alg = {k > 0, k == 0 || (k & 1) == 0 ? 2 : 1, true, false};
    } else {
        if (a.rows() * a.cols() > 0 && ar->lo < 0) negative_int_power();
        r = a.rows() * a.cols() > 0 ? rpow_range(sv, *ar) : IntRange{1, 1};
    }
    const auto dt = bounded_int_dtype(r, floor);
    if (!dt) throw std::overflow_error("power: integer result does not fit int64 / uint64 (PyCauset does not wrap)");
    const DataType c = promotion::compute_dtype_for(*dt, a.get_data_type(), promotion::Compute::Arithmetic);
    const uint64_t sbits = static_cast<uint64_t>(sv);  // modulo 2^64
    if (reflected) return map::unary(a, alg, c, *dt, IntRPow{sbits}, "map.power.int");
    if (sbits == 2) return map::unary(a, alg, c, *dt, IntSquare{}, "map.power.int");
    return map::unary(a, alg, c, *dt, IntPow{sbits}, "map.power.int");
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

std::unique_ptr<MatrixBase> unary_math(const MatrixBase& a, MathFn f) {
    if (auto g = block::tilewise(a, [&](const MatrixBase& x) { return unary_math(x, f); })) return g;  // a grid: per leaf (BlockOps.hpp)
    const DataType d = a.get_data_type();
    const bool cplx = is_complex_dtype(d);
    switch (f) {
        case MathFn::Isnan: case MathFn::Isinf: case MathFn::Isfinite: return predicate(a, f);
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
            return float_map(a, f, d);
        case MathFn::Cbrt:
            if (cplx) no_loop(f, d);
            return float_map(a, f, promotion::resolve_float(d));
        default: return float_map(a, f, promotion::resolve_float(d));
    }
}

}  // namespace pycauset
