#pragma once
#include <cmath>
#include <complex>

#include <cstdint>
#include <cstring>
#include <type_traits>

namespace pycauset {

namespace detail {

// The conversions are small and run per element in loops: forced inline (GCC left them as
// out-of-line calls through the PLT: a complex32 diagonal of 1024 spent ~10 us in them).
#if defined(_MSC_VER)
#define PYCAUSET_HALF_INLINE __forceinline
#else
#define PYCAUSET_HALF_INLINE inline __attribute__((always_inline))
#endif

inline uint32_t float_to_bits(float v) {
    uint32_t out;
    std::memcpy(&out, &v, sizeof(out));
    return out;
}

inline float bits_to_float(uint32_t v) {
    float out;
    std::memcpy(&out, &v, sizeof(out));
    return out;
}

// Branch-free conversions (masks, not branches: GCC keeps a float operation inside a branch,
// so a loop of them would not vectorize). Bit-exact with IEEE binary16 round-to-nearest-even
// (checked over every float and every half); a NaN keeps its payload's top bits
// (at least one).
PYCAUSET_HALF_INLINE uint16_t float_to_half_bits(float f) {
    uint32_t u = float_to_bits(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    u &= 0x7fffffffu;
    // NaN (payload kept, at least one mantissa bit), Inf, and overflow (Inf).
    const uint32_t nm = (u >> 13) & 0x3ffu;
    const uint32_t special = 0x7c00u | ((nm | uint32_t(nm == 0)) & (0u - uint32_t(u > 0x7f800000u)));
    // Subnormal or zero: a float add aligns the 10 mantissa bits (rounding to nearest even).
    const uint32_t dm = ((127u - 15u) + (23u - 10u) + 1u) << 23;
    const uint32_t sub = float_to_bits(bits_to_float(u) + bits_to_float(dm)) - dm;
    // Normal: rebias and round to nearest even (a carry into the exponent is correct, up to Inf).
    const uint32_t norm = (u + ((15u - 127u) << 23) + 0xfffu + ((u >> 13) & 1u)) >> 13;
    // (Not `small`: a macro for `char` in the Windows SDK, rpcndr.h.)
    const uint32_t overflow = 0u - uint32_t(u >= ((127u + 16u) << 23));
    const uint32_t subnormal = 0u - uint32_t(u < (113u << 23));
    return static_cast<uint16_t>((special & overflow) | (sub & subnormal & ~overflow) | (norm & ~subnormal & ~overflow) | sign);
}

// double -> float rounded to odd: the float nearest d toward zero, its last bit set when d is
// not exactly a float. Its half rounding (nearest even) is then d rounded once to half
// precision, NumPy's double -> float16: float's 24 bits exceed 2 x 11 + 2, so the odd bit keeps
// what the second rounding needs. A plain float cast rounds twice (1 + 2^-11 + 2^-40 gave 1.0,
// NumPy 1.001; VERIFY 128). Masks, not branches, as above.
PYCAUSET_HALF_INLINE float double_to_float_round_odd(double d) {
    const float f = static_cast<float>(d);
    const double back = static_cast<double>(f);
    uint32_t u = float_to_bits(f);
    u -= uint32_t(std::fabs(back) > std::fabs(d));  // rounded away from zero: one step back
    u |= uint32_t(back != d);                       // inexact: odd
    return bits_to_float(u);
}

PYCAUSET_HALF_INLINE float half_bits_to_float(uint16_t h) {
    const uint32_t o0 = static_cast<uint32_t>(h & 0x7fffu) << 13;
    const uint32_t e = o0 & (0x7c00u << 13);
    uint32_t o = o0 + ((127u - 15u) << 23);
    o += ((128u - 16u) << 23) & (0u - uint32_t(e == (0x7c00u << 13)));  // Inf / NaN
    // Zero / subnormal: m * 2^-24, exact in float.
    const uint32_t den = float_to_bits(bits_to_float(o + (1u << 23)) - bits_to_float(113u << 23));
    const uint32_t z = 0u - uint32_t(e == 0);
    o = (den & z) | (o & ~z);
    return bits_to_float(o | (static_cast<uint32_t>(h & 0x8000u) << 16));
}

} // namespace detail

struct float16_t {
    uint16_t bits{0};

    float16_t() = default;
    explicit constexpr float16_t(uint16_t raw_bits) : bits(raw_bits) {}

    // Avoid ambiguous conversions for integer literals (e.g. static_cast<float16_t>(0)).
    float16_t(int v) : bits(detail::float_to_half_bits(static_cast<float>(v))) {}
    float16_t(unsigned int v) : bits(detail::float_to_half_bits(static_cast<float>(v))) {}

    float16_t(float v) : bits(detail::float_to_half_bits(v)) {}
    float16_t(double v) : bits(detail::float_to_half_bits(detail::double_to_float_round_odd(v))) {}

    operator float() const { return detail::half_bits_to_float(bits); }
};

static_assert(sizeof(float16_t) == sizeof(uint16_t), "float16_t must be exactly 2 bytes");
static_assert(std::is_trivially_copyable_v<float16_t>, "float16_t must be trivially copyable");

inline float16_t operator+(float16_t a, float16_t b) { return float16_t(static_cast<float>(a) + static_cast<float>(b)); }
inline float16_t operator-(float16_t a, float16_t b) { return float16_t(static_cast<float>(a) - static_cast<float>(b)); }
inline float16_t operator*(float16_t a, float16_t b) { return float16_t(static_cast<float>(a) * static_cast<float>(b)); }
inline float16_t operator/(float16_t a, float16_t b) { return float16_t(static_cast<float>(a) / static_cast<float>(b)); }

// Negation flips the sign bit: exactly the round trip through float (NaN payloads included),
// without it (the antisymmetric mirror of a float16 row ran a conversion per element).
inline float16_t operator-(float16_t a) { return float16_t(static_cast<uint16_t>(a.bits ^ 0x8000u)); }

inline bool operator==(float16_t a, float16_t b) { return static_cast<float>(a) == static_cast<float>(b); }
inline bool operator!=(float16_t a, float16_t b) { return !(a == b); }

// Interleaved complex float16 element: the storage of every complex_float16 class
// (DenseMatrix<complex_half>, TriangularMatrix<complex_half>, ...: the
// dense class had split real / imaginary planes of its own). Values convert through
// std::complex; arithmetic happens in the readers and kernels, not here.
struct complex_half {
    float16_t re{}, im{};

    complex_half() = default;
    complex_half(int v) : re(v), im(0) {}  // T(0), T(1)
    complex_half(double v) : re(v), im(0) {}
    complex_half(float16_t r, float16_t i) : re(r), im(i) {}
    template <typename V>
    complex_half(const std::complex<V>& z) : re(static_cast<double>(z.real())), im(static_cast<double>(z.imag())) {}

    float real() const { return re; }
    float imag() const { return im; }
    operator std::complex<float>() const { return {static_cast<float>(re), static_cast<float>(im)}; }
    operator std::complex<double>() const { return {static_cast<double>(static_cast<float>(re)), static_cast<double>(static_cast<float>(im))}; }
};

static_assert(sizeof(complex_half) == 2 * sizeof(uint16_t), "complex_half must be exactly 4 bytes");

inline complex_half operator-(complex_half a) { return {-a.re, -a.im}; }
inline bool operator==(complex_half a, complex_half b) { return a.re == b.re && a.im == b.im; }
inline bool operator!=(complex_half a, complex_half b) { return !(a == b); }
inline complex_half conj(complex_half a) { return {a.re, -a.im}; }

} // namespace pycauset
