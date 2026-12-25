// The paths family (documentation/internals/Order Layer.md, "Families"): the path counts of two
// relations, (A B)_ij = the k with bit (i, k) of A and bit (k, j) of B (Families.hpp). For a causal
// order C, (C C)_ij is |I(i, j)| for a related pair and the number of common elements between
// otherwise. Integers: exact on every route. Schedule: A's rows in label order (one pass), B's
// rows on demand (the rows of A's set bits): the intervals' schedule without the columns.
#include <algorithm>
#include <bit>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/Stored.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/order/Families.hpp"
#include "../../compute/cpu/CpuKernelsCommon.hpp"

namespace pycauset::order {

namespace {

using cpu_detail::cpu_has_avx2;

// dst[b] += 1 for every set bit b of an nbits-bit row (padding bits masked). The full words
// are a branchless loop that the AVX2 build vectorises (4-5x the set-bit walk at densities
// 0.05-0.5); the walk is the baseline and the MSVC path (no per-function target there).
inline void add_bits_walk(int32_t* dst, const uint64_t* w, uint64_t nbits) {
    for (uint64_t q = 0; q * 64 < nbits; ++q) {
        uint64_t bits = w[q];
        if (nbits - q * 64 < 64) bits &= (uint64_t{1} << (nbits - q * 64)) - 1;
        int32_t* d = dst + q * 64;
        while (bits) {
            ++d[std::countr_zero(bits)];
            bits &= bits - 1;
        }
    }
}
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#define PYCAUSET_HAS_AVX2_BIT_ADD 1
__attribute__((target("avx2"))) static void add_bits_avx2(int32_t* __restrict dst, const uint64_t* w, uint64_t nbits) {
    const uint64_t full = nbits / 64;
    for (uint64_t q = 0; q < full; ++q) {
        const uint32_t lo = static_cast<uint32_t>(w[q]), hi = static_cast<uint32_t>(w[q] >> 32);
        int32_t* __restrict d = dst + q * 64;
        for (int b = 0; b < 32; ++b) d[b] += static_cast<int32_t>((lo >> b) & 1u);
        for (int b = 0; b < 32; ++b) d[32 + b] += static_cast<int32_t>((hi >> b) & 1u);
    }
    if (nbits > full * 64) add_bits_walk(dst + full * 64, w + full, nbits - full * 64);
}
#elif defined(_MSC_VER) && defined(_M_X64)
// MSVC has no per-function target, but compiles AVX2 intrinsics in any function (only this one
// uses AVX2 instructions; it runs only when cpu_has_avx2()). The same loop by hand: each 32-bit
// half of a word broadcast, shifted by lane (vpsrlvd) and masked to 0 / 1, added to 8 counts at a
// time. Without it the path-count product ran 6x slower than the clang-cl / GCC build (n = 3000).
#define PYCAUSET_HAS_AVX2_BIT_ADD 1
static void add_bits_avx2(int32_t* __restrict dst, const uint64_t* w, uint64_t nbits) {
    const uint64_t full = nbits / 64;
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i s0 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i s1 = _mm256_add_epi32(s0, _mm256_set1_epi32(8));
    const __m256i s2 = _mm256_add_epi32(s0, _mm256_set1_epi32(16));
    const __m256i s3 = _mm256_add_epi32(s0, _mm256_set1_epi32(24));
    for (uint64_t q = 0; q < full; ++q) {
        int32_t* d = dst + q * 64;
        for (int half = 0; half < 2; ++half) {
            const __m256i v = _mm256_set1_epi32(static_cast<int>(static_cast<uint32_t>(w[q] >> (32 * half))));
            __m256i* p = reinterpret_cast<__m256i*>(d + 32 * half);
            _mm256_storeu_si256(p + 0, _mm256_add_epi32(_mm256_loadu_si256(p + 0), _mm256_and_si256(_mm256_srlv_epi32(v, s0), one)));
            _mm256_storeu_si256(p + 1, _mm256_add_epi32(_mm256_loadu_si256(p + 1), _mm256_and_si256(_mm256_srlv_epi32(v, s1), one)));
            _mm256_storeu_si256(p + 2, _mm256_add_epi32(_mm256_loadu_si256(p + 2), _mm256_and_si256(_mm256_srlv_epi32(v, s2), one)));
            _mm256_storeu_si256(p + 3, _mm256_add_epi32(_mm256_loadu_si256(p + 3), _mm256_and_si256(_mm256_srlv_epi32(v, s3), one)));
        }
    }
    if (nbits > full * 64) add_bits_walk(dst + full * 64, w + full, nbits - full * 64);
}
#endif

}  // namespace

template <typename O>
void path_counts(const Relation& a, const Relation& b, TriangularMatrix<O>& out) {
    const BitRows &La = a.layout(), &Lb = b.layout();
    for (const BitRows* L : {&La, &Lb})
        if (!L->triangle() || L->diag || L->rows != L->cols || L->rows != out.rows())
            throw std::logic_error("path counts: strict upper triangles (natural labelling) of one size only");
    const uint64_t n = La.rows;
    if (n < 2) return;
#ifdef PYCAUSET_HAS_AVX2_BIT_ADD
    auto* add_bits = cpu_has_avx2() ? add_bits_avx2 : add_bits_walk;
#else
    auto* add_bits = add_bits_walk;
#endif
    // A read once, B's rows about once per set bit of A: declared as two passes over each.
    const core::Plan plan = family_plan("path counts", a, b, 0, 2.0);
    // Contiguous ranges of A's rows of about equal work (row i costs about (n - i)^2: its set bits'
    // rows of B), ~16 per thread, each read front to back from A's pass; the result through its
    // stored-data object (core/Stored.hpp: each row once, explicit past the memory).
    const uint64_t threads = std::max<uint64_t>(ThreadPool::get_num_threads(), 1);
    const uint64_t parts = std::min<uint64_t>(n - 1, 16 * threads);
    std::vector<uint64_t> cut{0};
    {
        const double total = double(n) * double(n) * double(n) / 3.0;
        double acc = 0.0;
        for (uint64_t i = 0, k = 1; i + 1 < n && k < parts; ++i) {
            acc += double(n - 1 - i) * double(n - 1 - i);
            if (acc * double(parts) >= total * double(k)) {
                cut.push_back(i + 1);
                while (k < parts && acc * double(parts) >= total * double(k)) ++k;
            }
        }
        if (cut.back() != n) cut.push_back(n);
    }
    io::Stored res(out, true);
    io::Rows<O> rows = res.template rows<O>();
    const std::unique_ptr<RowPass> pass = a.pass();  // on the calling thread (stored bits: the read route)
    const std::atomic<bool>* stop = core::stop_flag();
    ParallelFor(0, cut.size() - 1, [&](size_t p) {
        InOrderRows arows(*pass, cut[p], cut[p + 1]);
        const std::unique_ptr<RowCursor> brows = b.cursor();
        core::PoolScratch<int32_t> acc_buf(n);
        int32_t* acc = acc_buf.get();
        for (uint64_t i = cut[p]; i < cut[p + 1]; ++i) {
            core::throw_if_stopped(stop);  // a row is up to n^2 / 64 word additions
            const uint64_t na = n - 1 - i;  // columns i + 1 .. n - 1
            if (na == 0) continue;
            std::fill(acc, acc + na, 0);
            const uint64_t* aw = arows.words(i);
            for (uint64_t q = 0; q * 64 < na; ++q) {
                uint64_t bits = aw[q];
                if (na - q * 64 < 64) bits &= (uint64_t{1} << (na - q * 64)) - 1;
                while (bits) {
                    const uint64_t k = i + 1 + q * 64 + static_cast<uint64_t>(std::countr_zero(bits));
                    bits &= bits - 1;
                    if (k + 1 >= n) continue;  // row n - 1 of B is empty
                    add_bits(acc + (k - i), brows->words(k), n - 1 - k);  // B's row k: columns k + 1 ..
                }
            }
            O* o = rows.get(i, i + 1, n, i + 1);
            for (uint64_t j = 0; j < na; ++j) o[i + 1 + j] = static_cast<O>(acc[j]);  // <= n - 2: fits the dtype chosen
            rows.put(o, i, i + 1, n, i + 1);
        }
    });
    res.finish();
}
template void path_counts<int8_t>(const Relation&, const Relation&, TriangularMatrix<int8_t>&);
template void path_counts<int16_t>(const Relation&, const Relation&, TriangularMatrix<int16_t>&);
template void path_counts<int32_t>(const Relation&, const Relation&, TriangularMatrix<int32_t>&);

}  // namespace pycauset::order
