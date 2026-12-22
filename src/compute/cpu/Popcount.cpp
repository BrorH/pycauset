// Set-bit counts over spans of 64-bit words: one copy per instruction set (AVX-512 VPOPCNTDQ,
// POPCNT, portable), picked once per process. The baseline build (x86-64 v1) has no POPCNT, so
// std::popcount there is libgcc's __popcountdi2, a call per word: 0.5 G words/s on a Sapphire
// Rapids core against 2.0 with POPCNT and 6-7 with VPOPCNTDQ (perf.md P1). tools/check_isa.py
// keeps that call out of the built module.

#include "Popcount.hpp"

#include <algorithm>

#include "CpuKernelsCommon.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#endif

namespace pycauset::cpu_detail {
namespace {

using SpanFn = uint64_t (*)(const uint64_t*, const uint64_t*, uint64_t);

// Word k of the span: a[k], or a[k] & b[k] for the AND forms.
template <bool And>
PYCAUSET_SCALAR_INLINE uint64_t word_at(const uint64_t* a, const uint64_t* b, uint64_t k) {
    if constexpr (And) return a[k] & b[k];
    else return a[k];
}

template <bool And>
uint64_t count_portable(const uint64_t* a, const uint64_t* b, uint64_t n) {
    uint64_t c = 0;
    for (uint64_t k = 0; k < n; ++k) c += popcount_word(word_at<And>(a, b, k));
    return c;
}

#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER) && !defined(__clang__)
#define PYCAUSET_TARGET_POPCNT
#define PYCAUSET_TARGET_VPOPCNT
#define PYCAUSET_POPCNT64(x) __popcnt64(x)
#else
#define PYCAUSET_TARGET_POPCNT __attribute__((target("popcnt")))
#define PYCAUSET_TARGET_VPOPCNT __attribute__((target("avx512f,avx512vpopcntdq")))
#define PYCAUSET_POPCNT64(x) __builtin_popcountll(x)
#endif

// Four sums: POPCNT has a latency of 3 cycles and a throughput of 1.
template <bool And>
PYCAUSET_TARGET_POPCNT uint64_t count_popcnt(const uint64_t* a, const uint64_t* b, uint64_t n) {
    uint64_t c0 = 0, c1 = 0, c2 = 0, c3 = 0, k = 0;
    for (; k + 4 <= n; k += 4) {
        c0 += static_cast<uint64_t>(PYCAUSET_POPCNT64(word_at<And>(a, b, k)));
        c1 += static_cast<uint64_t>(PYCAUSET_POPCNT64(word_at<And>(a, b, k + 1)));
        c2 += static_cast<uint64_t>(PYCAUSET_POPCNT64(word_at<And>(a, b, k + 2)));
        c3 += static_cast<uint64_t>(PYCAUSET_POPCNT64(word_at<And>(a, b, k + 3)));
    }
    for (; k < n; ++k) c0 += static_cast<uint64_t>(PYCAUSET_POPCNT64(word_at<And>(a, b, k)));
    return c0 + c1 + c2 + c3;
}

// Eight words a step, two sums; the last 1-7 words through a masked load.
template <bool And>
PYCAUSET_TARGET_VPOPCNT inline __m512i load8(const uint64_t* a, const uint64_t* b, uint64_t k, __mmask8 m) {
    __m512i v = _mm512_maskz_loadu_epi64(m, static_cast<const void*>(a + k));
    if constexpr (And) v = _mm512_and_si512(v, _mm512_maskz_loadu_epi64(m, static_cast<const void*>(b + k)));
    return v;
}
template <bool And>
PYCAUSET_TARGET_VPOPCNT uint64_t count_vpopcnt(const uint64_t* a, const uint64_t* b, uint64_t n) {
    __m512i s0 = _mm512_setzero_si512(), s1 = _mm512_setzero_si512();
    constexpr __mmask8 kAll = 0xFF;
    uint64_t k = 0;
    for (; k + 16 <= n; k += 16) {
        s0 = _mm512_add_epi64(s0, _mm512_popcnt_epi64(load8<And>(a, b, k, kAll)));
        s1 = _mm512_add_epi64(s1, _mm512_popcnt_epi64(load8<And>(a, b, k + 8, kAll)));
    }
    if (k + 8 <= n) {
        s0 = _mm512_add_epi64(s0, _mm512_popcnt_epi64(load8<And>(a, b, k, kAll)));
        k += 8;
    }
    if (k < n) {
        const __mmask8 m = static_cast<__mmask8>((1u << (n - k)) - 1u);
        s1 = _mm512_add_epi64(s1, _mm512_popcnt_epi64(load8<And>(a, b, k, m)));
    }
    return static_cast<uint64_t>(_mm512_reduce_add_epi64(_mm512_add_epi64(s0, s1)));
}

bool has_popcnt_instruction() {
#if defined(_MSC_VER) && !defined(__clang__)
    int r[4];
    __cpuid(r, 1);
    return (r[2] & (1 << 23)) != 0;
#else
    return cpu_has_popcnt();
#endif
}
#endif

struct Picks {
    SpanFn words;
    SpanFn ands;
};

Picks pick() {
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu_has_avx512_vpopcntdq()) return {&count_vpopcnt<false>, &count_vpopcnt<true>};
    if (has_popcnt_instruction()) return {&count_popcnt<false>, &count_popcnt<true>};
#endif
    return {&count_portable<false>, &count_portable<true>};
}

const Picks& picks() {
    static const Picks p = pick();
    return p;
}

inline uint64_t tail_mask(uint64_t nbits) { return (uint64_t{1} << (nbits % 64)) - 1; }

}  // namespace

uint64_t popcount_words(const uint64_t* w, uint64_t n) { return picks().words(w, nullptr, n); }

uint64_t popcount_and(const uint64_t* a, const uint64_t* b, uint64_t n) { return picks().ands(a, b, n); }

uint64_t popcount_bits(const uint64_t* w, uint64_t nbits) {
    const uint64_t full = nbits / 64;
    uint64_t c = picks().words(w, nullptr, full);
    if (nbits % 64) c += popcount_word(w[full] & tail_mask(nbits));
    return c;
}

uint64_t popcount_and_bits(const uint64_t* a, const uint64_t* b, uint64_t nbits) {
    const uint64_t full = nbits / 64;
    uint64_t c = picks().ands(a, b, full);
    if (nbits % 64) c += popcount_word(a[full] & b[full] & tail_mask(nbits));
    return c;
}

uint64_t popcount_and_until(const uint64_t* a, const uint64_t* b, uint64_t n, uint64_t limit) {
    // Chunks of 32 words (four AVX-512 steps): a bounded count stops within a chunk of the limit.
    constexpr uint64_t kChunk = 32;
    const SpanFn f = picks().ands;
    uint64_t c = 0;
    for (uint64_t k = 0; k < n && c <= limit; k += kChunk) c += f(a + k, b + k, std::min(kChunk, n - k));
    return c;
}

}  // namespace pycauset::cpu_detail
