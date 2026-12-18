// hypot, arctan2, copysign, logaddexp, logaddexp2, heaviside, nextafter and ldexp on the zip family
// (ZipFamily.hpp): real floats, NumPy's formulas (npy_math). A float16 result is computed in single
// precision and rounded once, as NumPy's half loops, but nextafter, which steps the half itself
// (npy_half_nextafter). ldexp's exponent is an integer read as the float it fits (exactly up to
// 2^24 in single precision; past that any count overflows or underflows alike), clamped to int.
#include <climits>
#include <cmath>
#include <cstdint>

#include "ZipArithmetic.hpp"
#include "ZipFamily.hpp"
#include "pycauset/core/Float16.hpp"
#include "pycauset/math/DtypeRules.hpp"

namespace pycauset::detail {
namespace {

// npy_half_nextafter on exact half values (held in a float).
PYCAUSET_SCALAR_INLINE float half_nextafter(float xf, float yf) {
    if (std::isnan(xf) || std::isnan(yf)) return xf + yf;
    if (xf == yf) return xf;
    const uint16_t x = float16_t(xf).bits, y = float16_t(yf).bits;
    uint16_t r;
    if (xf == 0.0f) r = static_cast<uint16_t>((y & 0x8000u) + 1);  // the smallest subnormal toward y
    else if (!(x & 0x8000u)) r = static_cast<uint16_t>(xf > yf ? x - 1 : x + 1);
    else r = static_cast<uint16_t>(xf < yf ? x - 1 : x + 1);
    return static_cast<float>(float16_t(r));
}

template <BinaryFn F, bool Half = false>
struct FloatFn {
    template <typename C>
    static constexpr bool accepts = rules::Rules<C>::is_real;
    template <typename C>
    PYCAUSET_SCALAR_INLINE C operator()(C x, C y) const {
        if constexpr (F == BinaryFn::Hypot) {
            return std::hypot(x, y);
        } else if constexpr (F == BinaryFn::Arctan2) {
            return std::atan2(x, y);
        } else if constexpr (F == BinaryFn::Copysign) {
            return std::copysign(x, y);
        } else if constexpr (F == BinaryFn::Logaddexp || F == BinaryFn::Logaddexp2) {
            // npy_logaddexp(2): x == y first (equal infinities), a NaN difference passes through.
            constexpr bool two = F == BinaryFn::Logaddexp2;
            if (x == y) return x + (two ? C(1) : C(0.693147180559945309417232121458176568L));
            const C t = x - y;
            auto tail = [](C d) {  // log(1 + e^d) or log2(1 + 2^d), d <= 0
                if constexpr (two) return C(1.442695040888963407359924681001892137L) * std::log1p(std::exp2(d));
                else return std::log1p(std::exp(d));
            };
            if (t > C(0)) return x + tail(-t);
            if (t <= C(0)) return y + tail(t);
            return t;
        } else if constexpr (F == BinaryFn::Heaviside) {
            if (std::isnan(x)) return x;
            return x == C(0) ? y : x < C(0) ? C(0) : C(1);
        } else if constexpr (F == BinaryFn::Nextafter) {
            if constexpr (Half) return half_nextafter(x, y);
            else return std::nextafter(x, y);
        } else {
            static_assert(F == BinaryFn::Ldexp);
            const int e = y >= C(INT_MAX) ? INT_MAX : y <= C(INT_MIN) ? INT_MIN : static_cast<int>(y);
            return std::ldexp(x, e);
        }
    }
};

template <BinaryFn F>
void run(const MatrixBase& a, const MatrixBase& b, MatrixBase& out, DataType compute, const char* trace) {
    zip::binary(a, b, out, compute, FloatFn<F>{}, trace);
}

}  // namespace

void zip_float_function(BinaryFn f, const MatrixBase& a, const MatrixBase& b, MatrixBase& out, DataType compute) {
    switch (f) {
        case BinaryFn::Hypot: return run<BinaryFn::Hypot>(a, b, out, compute, "zip.hypot");
        case BinaryFn::Arctan2: return run<BinaryFn::Arctan2>(a, b, out, compute, "zip.arctan2");
        case BinaryFn::Copysign: return run<BinaryFn::Copysign>(a, b, out, compute, "zip.copysign");
        case BinaryFn::Logaddexp: return run<BinaryFn::Logaddexp>(a, b, out, compute, "zip.logaddexp");
        case BinaryFn::Logaddexp2: return run<BinaryFn::Logaddexp2>(a, b, out, compute, "zip.logaddexp2");
        case BinaryFn::Heaviside: return run<BinaryFn::Heaviside>(a, b, out, compute, "zip.heaviside");
        case BinaryFn::Nextafter:
            if (out.get_data_type() == DataType::FLOAT16)  // (computed in single: the step is the half's)
                return zip::binary(a, b, out, compute, FloatFn<BinaryFn::Nextafter, true>{}, "zip.nextafter");
            return run<BinaryFn::Nextafter>(a, b, out, compute, "zip.nextafter");
        case BinaryFn::Ldexp: return run<BinaryFn::Ldexp>(a, b, out, compute, "zip.ldexp");
        default: throw std::logic_error("zip_float_function: not a float function");
    }
}

}  // namespace pycauset::detail
