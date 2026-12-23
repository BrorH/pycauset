// Element-wise functions with parameters (ElementwiseMath.hpp): np.round(a, decimals), np.clip
// with scalar bounds, np.nan_to_num and np.angle, on the map family (MapFamily.hpp; protocol:
// Adding Operations).
//
//   result:     NumPy's dtype (round, clip, nan_to_num keep a's, an integer one widened by value
//               bounds where a value needs it; clip's with its bounds' promotion; angle's float)
//   class:      the map's algebra (f(0) = 0 keeps a triangle or a diagonal; round is odd)
//   kernels:    one functor each, its parameters converted once per call into the compute type
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "Extremum.hpp"
#include "MapFamily.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/Float16.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/core/ScalarArg.hpp"
#include "pycauset/math/BinaryFunctions.hpp"
#include "pycauset/math/BlockOps.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/ElementwiseMath.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/ValueBounds.hpp"

namespace pycauset {
namespace {

DataType real_part_dtype(DataType d) {
    return d == DataType::COMPLEX_FLOAT16 ? DataType::FLOAT16 : d == DataType::COMPLEX_FLOAT32 ? DataType::FLOAT32 : DataType::FLOAT64;
}

// v as a value of a half result (each step of NumPy's half loops is rounded to half).
template <bool Half, typename P>
PYCAUSET_SCALAR_INLINE P held(P v) {
    if constexpr (Half) return static_cast<P>(static_cast<float>(float16_t(static_cast<float>(v))));
    else return v;
}

// ---- round --------------------------------------------------------------------------------------

// NumPy's PyArray_Round: x * f, rint, / f (d >= 0); x / f, rint, * f (d < 0); f = 10^|d| in the
// array's dtype, every step in it. Integers (d < 0) in float64, then cast.
template <bool Half>
struct RoundFn {
    double f;
    bool down;  // d < 0
    template <typename C>
    static constexpr bool accepts = !rules::Rules<C>::is_bool;
    template <typename P>
    PYCAUSET_SCALAR_INLINE P part(P x) const {
        const P g = held<Half>(static_cast<P>(f));
        const P y = std::nearbyint(held<Half>(down ? x / g : x * g));
        return held<Half>(down ? y * g : y / g);
    }
    template <typename C>
    PYCAUSET_SCALAR_INLINE C operator()(C x) const {
        using R = rules::Rules<C>;
        if constexpr (R::is_complex) return C(part(x.real()), part(x.imag()));
        else if constexpr (R::is_real) return part(x);
        else return static_cast<C>(std::nearbyint(static_cast<double>(x) / f) * f);
    }
};

// ---- clip ---------------------------------------------------------------------------------------

// A bound in the compute type: an integer saturated to it (a bound past the type's values clips
// nothing on that side: the entry widened the result where a value reaches it).
struct Bound {
    bool on = false;
    int128 i = 0;
    std::complex<double> z;
    template <typename C>
    PYCAUSET_SCALAR_INLINE C as() const {
        using R = rules::Rules<C>;
        if constexpr (R::is_int) {
            const int128 lo = static_cast<int128>(std::numeric_limits<C>::min()), hi = static_cast<int128>(std::numeric_limits<C>::max());
            return static_cast<C>(i < lo ? lo : i > hi ? hi : i);
        } else {
            return R::from_complex(z);
        }
    }
};

// NumPy's clip: minimum(maximum(x, lo), hi), a NaN in x or a bound propagated.
struct ClipFn {
    Bound lo, hi;
    template <typename C>
    static constexpr bool accepts = !rules::Rules<C>::is_bool;
    template <typename C>
    PYCAUSET_SCALAR_INLINE C operator()(C x) const {
        if (lo.on) x = detail::Extremum<BinaryFn::Maximum>{}(x, lo.as<C>());
        if (hi.on) x = detail::Extremum<BinaryFn::Minimum>{}(x, hi.as<C>());
        return x;
    }
};

Bound bound_of(const std::optional<ScalarArg>& s) {
    Bound b;
    if (!s) return b;
    b.on = true;
    b.z = s->as_complex();
    if (const auto r = int_range(*s)) b.i = r->lo;
    else b.i = static_cast<int128>(b.z.real());  // (an integer result has integer bounds only)
    return b;
}

// ---- nan_to_num, angle ----------------------------------------------------------------------------

struct NanToNumFn {
    double nan, posinf, neginf;
    template <typename C>
    static constexpr bool accepts = rules::Rules<C>::is_float;
    template <typename P>
    PYCAUSET_SCALAR_INLINE P part(P x) const {
        if (std::isnan(x)) return static_cast<P>(nan);
        if (std::isinf(x)) return static_cast<P>(x > P(0) ? posinf : neginf);
        return x;
    }
    template <typename C>
    PYCAUSET_SCALAR_INLINE C operator()(C x) const {
        if constexpr (rules::Rules<C>::is_complex) return C(part(x.real()), part(x.imag()));
        else return part(x);
    }
};

// np.angle: arctan2(imag, real) (a real x: arctan2(0, x), 0 or pi), times 180 / pi in the
// result's dtype for degrees.
template <bool Half>
struct AngleFn {
    bool deg;
    template <typename C>
    static constexpr bool accepts = rules::Rules<C>::is_float;
    template <typename C>
    PYCAUSET_SCALAR_INLINE auto operator()(C x) const {
        if constexpr (rules::Rules<C>::is_complex) {
            using P = typename C::value_type;
            const P a = held<Half>(std::atan2(x.imag(), x.real()));
            return deg ? held<Half>(a * held<Half>(P(57.295779513082320876798154814105170))) : a;
        } else {
            const C a = held<Half>(std::atan2(C(0), x));
            return deg ? held<Half>(a * held<Half>(C(57.295779513082320876798154814105170))) : a;
        }
    }
};

template <template <bool> class F, typename... Args>
std::unique_ptr<MatrixBase> half_or_not(const MatrixBase& a, pattern::Algebra alg, DataType compute, DataType result,
                                        const char* trace, Args... args) {
    if (result == DataType::FLOAT16 || result == DataType::COMPLEX_FLOAT16)
        return map::unary(a, alg, compute, result, F<true>{args...}, trace);
    return map::unary(a, alg, compute, result, F<false>{args...}, trace);
}

}  // namespace

std::unique_ptr<MatrixBase> round_decimals(const MatrixBase& a, int decimals) {
    if (auto g = block::tilewise(a, [&](const MatrixBase& x) { return round_decimals(x, decimals); })) return g;
    const DataType d = a.get_data_type();
    const pattern::Algebra alg{.zero = true, .parity = 1, .conj = 1};
    if (d == DataType::BIT) {  // NumPy: bool * 1.0 gives float16 for 0 decimals and no loop else
        if (decimals != 0) throw dtype_error("round: no loop for bool with decimals != 0");
        return convert(a, DataType::FLOAT16, Keep::Structure);
    }
    const double f = std::pow(10.0, decimals < 0 ? -decimals : decimals);
    if (is_int_dtype(d)) {
        if (decimals >= 0) return convert(a, d, Keep::Structure);
        // The values round(lo) .. round(hi) (monotone): the dtype widened where they need it.
        DataType r = d;
        if (a.rows() * a.cols() > 0) {
            const auto ra = int_range(a);
            if (!ra) throw std::logic_error("round: integer range");
            auto g = [f](int128 v) { return static_cast<int128>(std::nearbyint(static_cast<double>(v) / f) * f); };
            const auto dt = bounded_int_dtype({g(ra->lo), g(ra->hi)}, d);
            if (!dt) throw std::overflow_error("round: integer result does not fit int64 (PyCauset does not wrap)");
            r = *dt;
        }
        return map::unary(a, alg, promotion::compute_dtype_for(r, d, promotion::Compute::Arithmetic), r,
                          RoundFn<false>{f, decimals < 0}, "map.round");
    }
    return half_or_not<RoundFn>(a, alg, promotion::compute_dtype_for(d, d, promotion::Compute::Math), d, "map.round", f,
                                decimals < 0);
}

std::unique_ptr<MatrixBase> clip(const MatrixBase& a, const std::optional<ScalarArg>& lo, const std::optional<ScalarArg>& hi) {
    if (auto g = block::tilewise(a, [&](const MatrixBase& x) { return clip(x, lo, hi); })) return g;
    const DataType d = a.get_data_type();
    for (const auto* s : {&lo, &hi})
        if (*s && (*s)->beyond_64_bits && is_integer_or_bit(d))
            throw std::overflow_error("Python integer out of bounds for " + std::string(dtype_name(d)));
    // NumPy's dtype: a's promoted with each bound's (a Python scalar weak: a's kind).
    DataType r = d;
    for (const auto* s : {&lo, &hi})
        if (*s) {
            const DataType sd = promotion::scalar_dtype(d, **s);
            if (!(r == DataType::BIT && sd == DataType::BIT)) r = promotion::resolve(promotion::BinaryOp::Add, r, sd).result_dtype;
        }
    if (r == DataType::BIT) {  // bools: | and & of the bound (the larger of two bools is a bool)
        std::unique_ptr<MatrixBase> x = convert(a, d, Keep::Structure);
        if (lo) x = binary_function(*x, *scalar_operand(x->get_data_type(), *lo), BinaryFn::Maximum);
        if (hi) x = binary_function(*x, *scalar_operand(x->get_data_type(), *hi), BinaryFn::Minimum);
        return x;
    }
    const Bound bl = bound_of(lo), bh = bound_of(hi);
    if (is_int_dtype(r) && a.rows() * a.cols() > 0) {
        // The values clip(lo_a) .. clip(hi_a): wider than the promoted dtype only where a bound
        // past it is reached.
        const auto ra = int_range(a);
        if (!ra) throw std::logic_error("clip: integer range");
        auto c = [&](int128 v) {
            if (bl.on && v < bl.i) v = bl.i;
            if (bh.on && v > bh.i) v = bh.i;
            return v;
        };
        const auto dt = bounded_int_dtype({c(ra->lo), c(ra->hi)}, r);
        if (!dt) throw std::overflow_error("clip: integer result does not fit int64 (PyCauset does not wrap)");
        r = *dt;
    }
    // clip(0) = 0 where lo <= 0 <= hi: a triangle or a diagonal keeps its class.
    const bool keeps = (!bl.on || bl.z.real() <= 0.0) && (!bh.on || bh.z.real() >= 0.0) &&
                       !(bl.on && std::isnan(bl.z.real())) && !(bh.on && std::isnan(bh.z.real()));
    const DataType compute = promotion::compute_dtype_for(r, d, promotion::Compute::Arithmetic);
    return map::unary(a, {.zero = keeps}, compute, r, ClipFn{bl, bh}, "map.clip");
}

std::unique_ptr<MatrixBase> nan_to_num(const MatrixBase& a, double nan, std::optional<double> posinf, std::optional<double> neginf) {
    if (auto g = block::tilewise(a, [&](const MatrixBase& x) { return nan_to_num(x, nan, posinf, neginf); })) return g;
    const DataType d = a.get_data_type();
    if (!is_real_float_dtype(d) && !is_complex_dtype(d)) return convert(a, d, Keep::Structure);  // integers and bools have none
    const DataType p = is_complex_dtype(d) ? real_part_dtype(d) : d;
    const double big = p == DataType::FLOAT16 ? 65504.0 : p == DataType::FLOAT32 ? double(std::numeric_limits<float>::max())
                                                                                   : std::numeric_limits<double>::max();
    const NanToNumFn fn{nan, posinf.value_or(big), neginf.value_or(-big)};
    return map::unary(a, {.zero = true}, promotion::compute_dtype_for(d, d, promotion::Compute::Math), d, fn, "map.nan_to_num");
}

std::unique_ptr<MatrixBase> angle(const MatrixBase& a, bool deg) {
    if (auto g = block::tilewise(a, [&](const MatrixBase& x) { return angle(x, deg); })) return g;
    const DataType d = a.get_data_type();
    // NumPy's arctan2(0, x) for real x (a Python 0: bool's is int64, so float64), arctan2(im, re).
    const DataType r = is_complex_dtype(d) ? real_part_dtype(d) : d == DataType::BIT ? DataType::FLOAT64 : promotion::resolve_float(d);
    const DataType compute = promotion::compute_dtype_for(is_complex_dtype(d) ? d : r, d, promotion::Compute::Math);
    return half_or_not<AngleFn>(a, {.zero = true}, compute, r, "map.angle", deg);
}

}  // namespace pycauset
