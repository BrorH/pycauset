#pragma once
// Exact sums of selected values (the order layer's fixed and count domains;
// documentation/internals/Order Layer.md, "Compute domains").
//
// A column of values (float64 or int64) is lifted onto a grid of `parts` signed int64 digits of
// `bits` bits each: value = sum_p digit_p 2^(low + bits (parts - 1 - p)), every digit of a value
// with the value's sign and below 2^bits in magnitude. `bits` leaves room for `max_terms` digits
// in an int64 sum, so any sum of at most max_terms lifted values, digit by digit, is exact and
// does not depend on the order of the adds. lower() turns the digit sums of one output into the
// exactly rounded result (one rounding, to float64, float32 or an integer type).
//
// The grid is chosen from the column's values (exact, not estimated): the fewest digits that hold
// every value exactly, at most max_parts (kMaxParts: exact sums; kOneDigit: the eigensolvers'
// products, order/families/Products.cpp). A float column whose values need more digits is cut: every value is
// rounded to the nearest multiple of the last digit's unit 2^low, which sits max_parts * bits - 1
// bits below the column's largest magnitude (one bit of room for a value rounding up). That is
// deterministic, with an error below 2^(low - 1) a value; with kMaxParts it only happens for
// magnitudes spanning more than about 2^73 to 2^82 (n up to 10^6), with one digit for most float
// vectors (about 13 significant digits against the column's largest value at n = 10^5).
// Values are finite: the products' entries hand the kernels finite values and add the non-finite
// terms by NumPy's rule themselves (LinearAlgebra.cpp, the non-finite rule).
#include <bit>
#include "pycauset/math/DtypeRules.hpp"
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace pycauset::exact {

inline constexpr int kMaxParts = 3;  // exact sums (cut only past ~2^73 .. 2^82, above)
inline constexpr int kOneDigit = 1;  // one digit a value: as fast as plain double sums

struct Grid {
    int parts = 1;         // digits per value (1 .. kMaxParts); 0 for a column of zeros only
    int bits = 62;         // digit width
    int low = 0;           // exponent of the last digit's unit
    bool cut = false;      // the values are rounded to multiples of 2^low (lift)
};

// Digit width for sums of up to max_terms values: max_terms * 2^bits <= 2^62.
inline int digit_bits(uint64_t max_terms) {
    const int b = 62 - static_cast<int>(std::bit_width(max_terms < 1 ? uint64_t{1} : max_terms));
    if (b < 16) throw std::invalid_argument("exact sums: too many terms per output");
    return b;
}

namespace detail {
// v = m 2^e, m a 53-bit (or shorter) non-negative integer; v finite and non-zero.
inline void split(double v, uint64_t& m, int& e) {
    int ex = 0;
    const double f = std::frexp(std::fabs(v), &ex);  // |v| = f 2^ex, 0.5 <= f < 1
    m = static_cast<uint64_t>(std::ldexp(f, 53));    // exact: 53 bits
    e = ex - 53;
    const int tz = std::countr_zero(m);
    m >>= tz;
    e += tz;
}
inline void split(int64_t v, uint64_t& m, int& e) {
    m = v < 0 ? uint64_t(0) - static_cast<uint64_t>(v) : static_cast<uint64_t>(v);
    const int tz = std::countr_zero(m);
    m >>= tz;
    e = tz;
}
// Bits [a, a + n) of m 2^s (m < 2^64), n < 64, as an integer; bits below 2^0 of m 2^s are cut.
inline uint64_t bits_of(uint64_t m, int s, int a, int n) {
    const int lo = a - s;  // position of bit a within m
    uint64_t r;
    if (lo >= 64) return 0;
    if (lo >= 0) r = m >> lo;
    else if (-lo >= 64) return 0;
    else r = m << (-lo);
    return r & ((uint64_t{1} << n) - 1);
}
}  // namespace detail

// The grid of a column x[0], x[stride], ... (n values) for sums of up to max_terms of them, at
// most max_parts digits a value (1 .. kMaxParts; integer columns always kMaxParts).
template <typename T>
Grid grid_of(const T* x, uint64_t n, uint64_t stride, uint64_t max_terms, int max_parts = kMaxParts) {
    if (max_parts < 1 || max_parts > kMaxParts) throw std::invalid_argument("exact sums: max_parts out of range");
    if constexpr (!rules::Rules<T>::is_float) max_parts = kMaxParts;
    Grid g;
    g.bits = digit_bits(max_terms);
    int hi = std::numeric_limits<int>::min(), lo = std::numeric_limits<int>::max();
    for (uint64_t k = 0; k < n; ++k) {
        const T v = x[k * stride];
        if constexpr (std::is_floating_point_v<T>) {
            if (!std::isfinite(v)) throw std::invalid_argument("exact sums: a value is not finite");
        }
        if (v == T(0)) continue;
        uint64_t m;
        int e;
        detail::split(v, m, e);
        hi = std::max(hi, e + static_cast<int>(std::bit_width(m)));  // |v| < 2^hi
        lo = std::min(lo, e);                                        // lowest set bit
    }
    if (hi == std::numeric_limits<int>::min()) {  // zeros only
        g.parts = 0;
        g.low = 0;
        return g;
    }
    const int need = hi - lo;
    if constexpr (!rules::Rules<T>::is_float) {
        if (need > kMaxParts * g.bits) throw std::invalid_argument("exact sums: integer values too wide for the grid");
    }
    g.parts = std::min(max_parts, (need + g.bits - 1) / g.bits);
    if (g.parts < 1) g.parts = 1;
    g.cut = need > g.parts * g.bits;
    g.low = hi + (g.cut ? 1 : 0) - g.parts * g.bits;
    return g;
}

// Lift one (finite) value onto its column's grid: g.parts int64 digits at out.
template <typename T>
inline void lift(T v, const Grid& g, int64_t* out) {
    for (int p = 0; p < g.parts; ++p) out[p] = 0;
    if constexpr (std::is_floating_point_v<T>) {
        // A cut grid: the nearest multiple of 2^low (ties to even; exact double arithmetic, as
        // |v| 2^-low < 2^183 and low lies above the lowest subnormal bit of the column).
        if (g.cut) v = static_cast<T>(std::ldexp(std::nearbyint(std::ldexp(static_cast<double>(v), -g.low)), g.low));
    }
    if (v == T(0) || g.parts == 0) return;
    uint64_t m;
    int e;
    detail::split(v, m, e);
    const bool neg = v < T(0);
    for (int p = 0; p < g.parts; ++p) {
        // digit p holds bits [bits (parts - 1 - p), + bits) of |v| 2^-low
        const uint64_t d = detail::bits_of(m, e - g.low, g.bits * (g.parts - 1 - p), g.bits);
        out[p] = neg ? -static_cast<int64_t>(d) : static_cast<int64_t>(d);
    }
}

// The exact value of one output's digit sums: a signed integer M (two's complement words, least
// significant first) times 2^low.
struct Exact {
    static constexpr int kWords = 5;  // up to kMaxParts * 62 + 64 bits
    uint64_t w[kWords] = {};
    int low = 0;
    bool negative() const { return static_cast<int64_t>(w[kWords - 1]) < 0; }
};

namespace detail {
inline void add_shifted(Exact& x, int64_t d, int shift) {  // x += d 2^shift
    uint64_t s[Exact::kWords];
    const uint64_t fill = d < 0 ? ~uint64_t{0} : 0;
    for (auto& v : s) v = fill;
    const uint64_t u = static_cast<uint64_t>(d);
    const int q = shift / 64, r = shift % 64;
    for (int k = 0; k < Exact::kWords; ++k) {
        // word k of (d sign-extended) << shift
        uint64_t lo_part, hi_part;
        const int src = k - q;  // the word of d sign-extended that lands here (before the bit shift)
        auto word = [&](int i) -> uint64_t { return i < 0 ? 0 : (i == 0 ? u : fill); };
        lo_part = word(src);
        hi_part = word(src - 1);
        s[k] = r ? (lo_part << r) | (hi_part >> (64 - r)) : lo_part;
    }
    uint64_t carry = 0;
    for (int k = 0; k < Exact::kWords; ++k) {
        const uint64_t a = x.w[k], b = s[k];
        const uint64_t t = a + b;
        const uint64_t c1 = t < a;
        const uint64_t t2 = t + carry;
        const uint64_t c2 = t2 < t;
        x.w[k] = t2;
        carry = c1 | c2;
    }
}
}  // namespace detail

// The exact sum of the digit sums sums[0 .. parts) on grid g (one output).
inline Exact combine(const int64_t* sums, const Grid& g) {
    Exact x;
    x.low = g.low;
    for (int p = 0; p < g.parts; ++p) detail::add_shifted(x, sums[p], g.bits * (g.parts - 1 - p));
    return x;
}

namespace detail {
// The magnitude of x (words, least significant first) and its sign.
inline bool magnitude(const Exact& x, uint64_t* m) {
    const bool neg = x.negative();
    uint64_t carry = 1;
    for (int k = 0; k < Exact::kWords; ++k) {
        if (neg) {
            const uint64_t v = ~x.w[k];
            m[k] = v + carry;
            carry = m[k] < carry ? 1 : 0;
        } else {
            m[k] = x.w[k];
        }
    }
    return neg;
}
inline int top_bit(const uint64_t* m) {  // -1 for zero
    for (int k = Exact::kWords - 1; k >= 0; --k)
        if (m[k]) return 64 * k + 63 - std::countl_zero(m[k]);
    return -1;
}
// 64 bits of m from bit `from` (>= 0) up; bits past the words read 0.
inline uint64_t window(const uint64_t* m, int from) {
    const int q = from / 64, r = from % 64;
    const uint64_t lo = q < Exact::kWords ? m[q] : 0;
    const uint64_t hi = q + 1 < Exact::kWords ? m[q + 1] : 0;
    return r ? (lo >> r) | (hi << (64 - r)) : lo;
}
// Whether any of bits [0, n) of m is set.
inline bool any_below(const uint64_t* m, int n) {
    const int q = n / 64, r = n % 64;
    for (int k = 0; k < q && k < Exact::kWords; ++k)
        if (m[k]) return true;
    return r && q < Exact::kWords && (m[q] & ((uint64_t{1} << r) - 1));
}
}  // namespace detail

// M 2^low rounded once to F (float or double): round half to even, subnormals and overflow as IEEE.
template <typename F>
F round_to(const Exact& x) {
    static_assert(std::is_floating_point_v<F>);
    constexpr int kP = std::numeric_limits<F>::digits;               // 53 / 24
    constexpr int kEmin = std::numeric_limits<F>::min_exponent - 1;  // -1022 / -126: the lowest normal exponent
    uint64_t m[Exact::kWords];
    const bool neg = detail::magnitude(x, m);
    const int top = detail::top_bit(m);
    if (top < 0) return F(0);
    const int e = top + x.low;  // the value is in [2^e, 2^(e + 1))
    int keep = top - (kP - 1);  // the lowest kept bit of M
    if (e < kEmin) keep += kEmin - e;  // a subnormal result keeps fewer bits
    F r;
    if (keep <= 0) {
        r = std::ldexp(static_cast<F>(detail::window(m, 0)), x.low);  // at most kP bits: exact
    } else if (keep > top + 1) {
        r = F(0);  // below half of the smallest subnormal
    } else {
        const int width = top - keep + 1;  // <= kP
        uint64_t q = detail::window(m, keep) & (width >= 64 ? ~uint64_t{0} : (uint64_t{1} << width) - 1);
        const bool half = (detail::window(m, keep - 1) & 1) != 0;
        const bool sticky = detail::any_below(m, keep - 1);
        if (half && (sticky || (q & 1))) ++q;
        r = std::ldexp(static_cast<F>(q), x.low + keep);  // q <= 2^kP: exact, inf past the range
    }
    return neg ? -r : r;
}

// The exact sum as an integer of type I (at most 64 bits, signed or up to uint32), or
// std::overflow_error when it does not fit I. The sum of integers is an integer: the bits of M
// below 2^-low are zero.
template <typename I>
I to_integer(const Exact& x) {
    static_assert(std::is_integral_v<I> && (std::is_signed_v<I> || sizeof(I) < 8));
    auto overflow = [] { return std::overflow_error("Integer matmul overflow: result does not fit in output dtype"); };
    uint64_t m[Exact::kWords];
    const bool neg = detail::magnitude(x, m);
    const int top = detail::top_bit(m);
    if (top < 0) return I(0);
    if (top + x.low >= 64) throw overflow();
    const uint64_t mag = x.low >= 0 ? detail::window(m, 0) << x.low : detail::window(m, -x.low);
    // I's range as magnitudes
    const uint64_t pos_max = static_cast<uint64_t>((std::numeric_limits<I>::max)());
    const uint64_t neg_max = std::is_signed_v<I> ? pos_max + 1 : 0;
    if (neg ? mag > neg_max : mag > pos_max) throw overflow();
    if (!neg) return static_cast<I>(mag);
    return static_cast<I>(static_cast<int64_t>(uint64_t(0) - mag));
}

// One output in F from its digit sums: the exactly rounded sum.
template <typename F>
F lower(const int64_t* lanes, const Grid& g) {
    if (g.parts == 0) return F(0);
    return round_to<F>(combine(lanes, g));
}

}  // namespace pycauset::exact
