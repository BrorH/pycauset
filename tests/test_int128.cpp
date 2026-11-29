// The portable 128-bit integers (core/Int128.hpp): the type MSVC and clang-cl builds use.
// Where the compiler has __int128 (GCC, Clang: the Linux CI), every operation is compared with
// it on random and edge-case operands; elsewhere, identities and known values.
#define PYCAUSET_PORTABLE_INT128 1  // this test only: the portable types on any compiler
#include "pycauset/core/Int128.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <string>

using P = pycauset::int128;
using PU = pycauset::uint128;

namespace {

constexpr P make(uint64_t lo, uint64_t hi) { return P(lo, hi, nullptr); }
constexpr P kMin = make(0, uint64_t{1} << 63);

uint64_t word(std::mt19937_64& g) {
    static const uint64_t edges[] = {0, 1, 2, 3, 10, 0x7fffffffffffffffull, 0x8000000000000000ull, ~0ull,
                                     ~0ull - 1, 0xffffffffull, 0x100000000ull};
    switch (g() % 6) {
        case 0: return edges[g() % 11];
        case 1: return g() & 0xff;
        case 2: return g() >> (g() % 64);
        default: return g();
    }
}
P operand(std::mt19937_64& g) {
    const uint64_t lo = word(g);
    switch (g() % 4) {
        case 0: return make(lo, 0);
        case 1: return make(lo, (lo >> 63) ? ~0ull : 0);  // a sign-extended 64-bit value
        default: return make(lo, word(g));
    }
}

}  // namespace

#if defined(__SIZEOF_INT128__)

using N = __int128;
using NU = unsigned __int128;

static N native(P v) { return static_cast<N>((static_cast<NU>(v.hi_) << 64) | v.lo_); }
static void expect_same(P got, N want, const char* what) {
    EXPECT_TRUE(native(got) == want) << what;
}

TEST(Int128, MatchesNativeInt128) {
    std::mt19937_64 g(12345);
    for (int it = 0; it < 300000; ++it) {
        const P a = operand(g), b = operand(g);
        const N x = native(a), y = native(b);
        const NU ux = static_cast<NU>(x), uy = static_cast<NU>(y);
        const int s = static_cast<int>(g() % 128);
        expect_same(a + b, static_cast<N>(ux + uy), "+");
        expect_same(a - b, static_cast<N>(ux - uy), "-");
        expect_same(a * b, static_cast<N>(ux * uy), "*");
        expect_same(-a, static_cast<N>(-ux), "neg");
        expect_same(a << s, static_cast<N>(ux << s), "<<");
        expect_same(a >> s, x >> s, ">>");
        expect_same(a & b, x & y, "&");
        expect_same(a | b, x | y, "|");
        EXPECT_EQ(a < b, x < y);
        EXPECT_EQ(a == b, x == y);
        if (y != 0 && !(a == kMin && y == -1)) {
            expect_same(a / b, x / y, "/");
            expect_same(a % b, x % y, "%");
            const PU q = PU(a) / PU(b), r = PU(a) % PU(b);
            expect_same(P(q), static_cast<N>(ux / uy), "u/");
            expect_same(P(r), static_cast<N>(ux % uy), "u%");
        }
        P out;
        N nout;
        EXPECT_EQ(pycauset::add_overflow(a, b, &out), __builtin_add_overflow(x, y, &nout));
        EXPECT_EQ(pycauset::mul_overflow(a, b, &out), __builtin_mul_overflow(x, y, &nout));
        EXPECT_EQ(static_cast<double>(a), static_cast<double>(x));
        EXPECT_EQ(static_cast<int64_t>(a), static_cast<int64_t>(x));
        const double d = std::ldexp(static_cast<double>(g() >> 11), static_cast<int>(g() % 74)) * ((g() & 1) ? -1 : 1);
        expect_same(P(d), static_cast<N>(d), "from double");
    }
}

#endif

TEST(Int128, KnownValues) {
    constexpr P cap = P(1) << 126;
    static_assert((cap >> 126) == 1);
    static_assert((P(1) << 127) == kMin && kMin < 0);
    static_assert(P(-7) / 2 == -3 && P(-7) % 2 == -1 && P(7) / -2 == -3);
    const P big = P(std::numeric_limits<uint64_t>::max()) * P(std::numeric_limits<uint64_t>::max());
    EXPECT_EQ(big.hi_, 0xfffffffffffffffeull);  // (2^64 - 1)^2 = 2^128 - 2^65 + 1
    EXPECT_EQ(big.lo_, 1u);
    EXPECT_EQ(static_cast<double>(P(1) << 100), std::ldexp(1.0, 100));
    EXPECT_EQ(static_cast<double>(-(P(1) << 100)), -std::ldexp(1.0, 100));
    EXPECT_EQ(static_cast<double>(kMin), -std::ldexp(1.0, 127));
    // Decimal digits of 2^127 - 1 (the save / load round trip of bind_core.cpp).
    PU u(~kMin);
    std::string digits;
    do { digits.insert(digits.begin(), static_cast<char>('0' + static_cast<int>(u % 10))); u /= 10; } while (u);
    EXPECT_EQ(digits, "170141183460469231731687303715884105727");
    P out;
    EXPECT_FALSE(pycauset::mul_overflow(-(P(1) << 63), P(1) << 64, &out));  // -2^127 fits
    EXPECT_TRUE(out == kMin);
    EXPECT_TRUE(pycauset::mul_overflow(P(1) << 63, P(1) << 64, &out));      // +2^127 does not
    EXPECT_TRUE(pycauset::add_overflow(~kMin, P(1), &out));
    EXPECT_FALSE(pycauset::add_overflow(kMin, ~kMin, &out));
    EXPECT_TRUE(out == -1);
}
