#pragma once

// 128-bit integers for exact integer arithmetic (value bounds, exact sums, the checked integer
// matmul accumulators, save / load of 128-bit values).
//
// GCC and Clang on Linux / macOS: `int128` / `uint128` are the compiler's `__int128`, unchanged.
// MSVC has no 128-bit integer type, and clang-cl's `__int128` is miscompiled next to the MSVC
// STL (its headers cap member alignment at 8 while Clang loads `__int128` with 16-byte aligned
// moves: an access violation in `std::optional<IntRange>`). There the types below are used:
// two 64-bit words, two's complement, 8-byte aligned, with the operators the engine uses, all
// constexpr, on x64 using the MSVC intrinsics at run time.
//
// `add_overflow` / `mul_overflow` replace `__builtin_add_overflow` / `__builtin_mul_overflow`
// on these types (true on overflow; *out is then unspecified).
//
// Defining PYCAUSET_PORTABLE_INT128 selects the portable types on any compiler (tests).

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

#if defined(_MSC_VER) && defined(_M_X64) && !defined(__clang__)
#include <intrin.h>
#define PYCAUSET_INT128_MSVC_INTRINSICS 1
#endif

namespace pycauset {

#if defined(__SIZEOF_INT128__) && !defined(_MSC_VER) && !defined(PYCAUSET_PORTABLE_INT128)

using int128 = __int128;
using uint128 = unsigned __int128;
inline constexpr bool kNativeInt128 = true;

inline bool add_overflow(int128 a, int128 b, int128* out) { return __builtin_add_overflow(a, b, out); }
inline bool mul_overflow(int128 a, int128 b, int128* out) { return __builtin_mul_overflow(a, b, out); }

#else

inline constexpr bool kNativeInt128 = false;

namespace int128_detail {

struct Words {
    uint64_t lo, hi;
};

// The full 128-bit product of two 64-bit words.
constexpr Words mul64(uint64_t a, uint64_t b) {
#if defined(PYCAUSET_INT128_MSVC_INTRINSICS)
    if (!std::is_constant_evaluated()) {
        uint64_t hi = 0;
        const uint64_t lo = _umul128(a, b, &hi);
        return {lo, hi};
    }
#endif
    const uint64_t a0 = a & 0xffffffffu, a1 = a >> 32, b0 = b & 0xffffffffu, b1 = b >> 32;
    const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (p01 & 0xffffffffu) + (p10 & 0xffffffffu);
    return {(mid << 32) | (p00 & 0xffffffffu), p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32)};
}

}  // namespace int128_detail

template <bool Signed>
class basic_int128 {
public:
    uint64_t lo_ = 0, hi_ = 0;  // two's complement

    constexpr basic_int128() = default;
    constexpr basic_int128(uint64_t lo, uint64_t hi, std::nullptr_t) : lo_(lo), hi_(hi) {}

    template <typename I, std::enable_if_t<std::is_integral_v<I>, int> = 0>
    constexpr basic_int128(I v)  // NOLINT: implicit, as the built-in conversions
        : lo_(static_cast<uint64_t>(v)), hi_(sign_fill(v)) {}

    // The other signedness: the same bits (as static_cast between the built-in types).
    constexpr explicit basic_int128(const basic_int128<!Signed>& o) : lo_(o.lo_), hi_(o.hi_) {}

    // From a floating value: truncation toward zero (the value must fit).
    explicit basic_int128(double d) {
        const bool neg = d < 0;
        const double m = std::trunc(neg ? -d : d);
        const double two64 = 18446744073709551616.0;
        const uint64_t hi = m >= two64 ? static_cast<uint64_t>(m / two64) : 0;
        const uint64_t lo = static_cast<uint64_t>(m - static_cast<double>(hi) * two64);
        *this = basic_int128(lo, hi, nullptr);
        if (neg) *this = -*this;
    }
    explicit basic_int128(float f) : basic_int128(static_cast<double>(f)) {}
    explicit basic_int128(long double d) : basic_int128(static_cast<double>(d)) {}

    constexpr explicit operator bool() const { return (lo_ | hi_) != 0; }
    template <typename I, std::enable_if_t<std::is_integral_v<I> && !std::is_same_v<I, bool>, int> = 0>
    constexpr explicit operator I() const { return static_cast<I>(lo_); }  // the low bits, as the built-in conversion
    explicit operator double() const {
        const bool neg = Signed && static_cast<int64_t>(hi_) < 0;
        const basic_int128<false> m(neg ? -*this : *this);  // |v| (2^127 for the minimum: exact)
        return neg ? -m.to_double_unsigned() : m.to_double_unsigned();
    }
    explicit operator float() const { return static_cast<float>(static_cast<double>(*this)); }
    explicit operator long double() const { return static_cast<long double>(static_cast<double>(*this)); }

    constexpr bool is_negative() const { return Signed && static_cast<int64_t>(hi_) < 0; }

    // Arithmetic (wrapping, as the built-in types).
    friend constexpr basic_int128 operator+(basic_int128 a, basic_int128 b) {
        const uint64_t lo = a.lo_ + b.lo_;
        return {lo, a.hi_ + b.hi_ + (lo < a.lo_ ? 1u : 0u), nullptr};
    }
    friend constexpr basic_int128 operator-(basic_int128 a, basic_int128 b) {
        return {a.lo_ - b.lo_, a.hi_ - b.hi_ - (a.lo_ < b.lo_ ? 1u : 0u), nullptr};
    }
    constexpr basic_int128 operator-() const { return basic_int128{} - *this; }
    constexpr basic_int128 operator+() const { return *this; }
    friend constexpr basic_int128 operator*(basic_int128 a, basic_int128 b) {
        const int128_detail::Words p = int128_detail::mul64(a.lo_, b.lo_);
        return {p.lo, p.hi + a.lo_ * b.hi_ + a.hi_ * b.lo_, nullptr};
    }
    friend constexpr basic_int128 operator/(basic_int128 a, basic_int128 b) { return divmod(a, b).q; }
    friend constexpr basic_int128 operator%(basic_int128 a, basic_int128 b) { return divmod(a, b).r; }

    friend constexpr basic_int128 operator&(basic_int128 a, basic_int128 b) { return {a.lo_ & b.lo_, a.hi_ & b.hi_, nullptr}; }
    friend constexpr basic_int128 operator|(basic_int128 a, basic_int128 b) { return {a.lo_ | b.lo_, a.hi_ | b.hi_, nullptr}; }
    friend constexpr basic_int128 operator^(basic_int128 a, basic_int128 b) { return {a.lo_ ^ b.lo_, a.hi_ ^ b.hi_, nullptr}; }
    constexpr basic_int128 operator~() const { return {~lo_, ~hi_, nullptr}; }

    friend constexpr basic_int128 operator<<(basic_int128 a, int s) {
        s &= 127;
        if (s == 0) return a;
        if (s >= 64) return {0, a.lo_ << (s - 64), nullptr};
        return {a.lo_ << s, (a.hi_ << s) | (a.lo_ >> (64 - s)), nullptr};
    }
    friend constexpr basic_int128 operator>>(basic_int128 a, int s) {  // arithmetic when signed
        s &= 127;
        if (s == 0) return a;
        const uint64_t fill = a.is_negative() ? ~uint64_t{0} : 0;
        if (s >= 64) {
            const uint64_t hi_shifted = Signed ? static_cast<uint64_t>(static_cast<int64_t>(a.hi_) >> (s - 64))
                                               : a.hi_ >> (s - 64);
            return {s == 64 ? a.hi_ : hi_shifted, fill, nullptr};
        }
        const uint64_t hi = Signed ? static_cast<uint64_t>(static_cast<int64_t>(a.hi_) >> s) : a.hi_ >> s;
        return {(a.lo_ >> s) | (a.hi_ << (64 - s)), hi, nullptr};
    }

    constexpr basic_int128& operator+=(basic_int128 b) { return *this = *this + b; }
    constexpr basic_int128& operator-=(basic_int128 b) { return *this = *this - b; }
    constexpr basic_int128& operator*=(basic_int128 b) { return *this = *this * b; }
    constexpr basic_int128& operator/=(basic_int128 b) { return *this = *this / b; }
    constexpr basic_int128& operator%=(basic_int128 b) { return *this = *this % b; }
    constexpr basic_int128& operator&=(basic_int128 b) { return *this = *this & b; }
    constexpr basic_int128& operator|=(basic_int128 b) { return *this = *this | b; }
    constexpr basic_int128& operator<<=(int s) { return *this = *this << s; }
    constexpr basic_int128& operator>>=(int s) { return *this = *this >> s; }
    constexpr basic_int128& operator++() { return *this += 1; }
    constexpr basic_int128& operator--() { return *this -= 1; }

    friend constexpr bool operator==(basic_int128 a, basic_int128 b) { return a.lo_ == b.lo_ && a.hi_ == b.hi_; }
    friend constexpr bool operator!=(basic_int128 a, basic_int128 b) { return !(a == b); }
    friend constexpr bool operator<(basic_int128 a, basic_int128 b) {
        if (a.hi_ != b.hi_) {
            if constexpr (Signed) return static_cast<int64_t>(a.hi_) < static_cast<int64_t>(b.hi_);
            else return a.hi_ < b.hi_;
        }
        return a.lo_ < b.lo_;
    }
    friend constexpr bool operator>(basic_int128 a, basic_int128 b) { return b < a; }
    friend constexpr bool operator<=(basic_int128 a, basic_int128 b) { return !(b < a); }
    friend constexpr bool operator>=(basic_int128 a, basic_int128 b) { return !(a < b); }
    constexpr bool operator!() const { return (lo_ | hi_) == 0; }

private:
    template <typename I>
    static constexpr uint64_t sign_fill(I v) {
        if constexpr (std::is_signed_v<I>) return v < 0 ? ~uint64_t{0} : 0;
        else return 0;
    }

    // |v| / 2^k etc. for unsigned values only (called on basic_int128<false>).
    double to_double_unsigned() const {
        if (hi_ == 0) return static_cast<double>(lo_);
        // The top 64 significant bits with a sticky bit for the rest: one correct rounding.
        const int shift = 64 - std::countl_zero(hi_);  // 1 .. 64
        const uint64_t top = shift == 64 ? hi_ : (lo_ >> shift) | (hi_ << (64 - shift));
        const bool lost = shift == 64 ? lo_ != 0 : (lo_ & ((uint64_t{1} << shift) - 1)) != 0;
        return std::ldexp(static_cast<double>(top | (lost ? 1u : 0u)), shift);
    }
    template <bool>
    friend class basic_int128;

    struct DivMod {
        basic_int128 q, r;
    };
    // Truncating division (the quotient rounds toward zero, the remainder has the dividend's
    // sign), as the built-in types. Division by zero is undefined, as there.
    static constexpr DivMod divmod(basic_int128 a, basic_int128 b) {
        const bool na = a.is_negative(), nb = b.is_negative();
        basic_int128<false> n(na ? -a : a), d(nb ? -b : b);
        basic_int128<false> q, r;
        if (n.hi_ == 0 && d.hi_ == 0) {
            q = basic_int128<false>(n.lo_ / d.lo_);
            r = basic_int128<false>(n.lo_ % d.lo_);
        } else if (d.hi_ == 0 && d.lo_ != 0 && !std::is_constant_evaluated()) {
            // A 64-bit divisor: two 128 / 64 steps.
            const uint64_t qh = n.hi_ / d.lo_;
            uint64_t rem = n.hi_ % d.lo_;
            uint64_t ql = 0;
#if defined(PYCAUSET_INT128_MSVC_INTRINSICS)
            ql = _udiv128(rem, n.lo_, d.lo_, &rem);
#else
            for (int i = 63; i >= 0; --i) {  // rem < d: shift in one bit at a time
                const bool carry = (rem >> 63) != 0;
                rem = (rem << 1) | ((n.lo_ >> i) & 1u);
                if (carry || rem >= d.lo_) { rem -= d.lo_; ql |= uint64_t{1} << i; }
            }
#endif
            q = basic_int128<false>(ql, qh, nullptr);
            r = basic_int128<false>(rem);
        } else {
            // Shift-subtract long division.
            const int nbits = n.hi_ ? 128 - std::countl_zero(n.hi_) : 64 - std::countl_zero(n.lo_);
            for (int i = nbits - 1; i >= 0; --i) {
                r = r << 1;
                r.lo_ |= (i >= 64 ? (n.hi_ >> (i - 64)) : (n.lo_ >> i)) & 1u;
                if (r >= d) {
                    r -= d;
                    if (i >= 64) q.hi_ |= uint64_t{1} << (i - 64);
                    else q.lo_ |= uint64_t{1} << i;
                }
            }
        }
        basic_int128 qs(q), rs(r);
        if (na != nb) qs = -qs;
        if (na) rs = -rs;
        return {qs, rs};
    }
};

using int128 = basic_int128<true>;
using uint128 = basic_int128<false>;

inline constexpr bool add_overflow(int128 a, int128 b, int128* out) {
    *out = a + b;
    // Overflow: both operands of one sign and the result of the other.
    return !a.is_negative() == !b.is_negative() && out->is_negative() != a.is_negative();
}

inline constexpr bool mul_overflow(int128 a, int128 b, int128* out) {
    *out = a * b;
    const bool neg = a.is_negative() != b.is_negative();
    const uint128 x(a.is_negative() ? -a : a), y(b.is_negative() ? -b : b);  // magnitudes
    if (x == 0 || y == 0) return false;
    if (x.hi_ != 0 && y.hi_ != 0) return true;
    const uint128& s = x.hi_ == 0 ? x : y;  // the operand below 2^64
    const uint128& t = x.hi_ == 0 ? y : x;
    const int128_detail::Words upper = int128_detail::mul64(s.lo_, t.hi_);
    if (upper.hi != 0) return true;
    const int128_detail::Words low = int128_detail::mul64(s.lo_, t.lo_);
    const uint64_t hi = low.hi + upper.lo;
    if (hi < low.hi) return true;  // carry out of 128 bits
    // |product| = (hi, low.lo): at most 2^127 - 1, or exactly 2^127 for a negative product.
    if ((hi >> 63) == 0) return false;
    return !(neg && hi == (uint64_t{1} << 63) && low.lo == 0);
}

#endif

}  // namespace pycauset
