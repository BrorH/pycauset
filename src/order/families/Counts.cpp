// The counts family (documentation/internals/Order Layer.md, "Families"): popcounts over a
// Relation's rows, in integers (Families.hpp). Any order: the sums are integers.
#include <algorithm>
#include <bit>
#include <memory>
#include <vector>

#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/order/Families.hpp"
#include "Sweeps.hpp"
#include "../../compute/cpu/CpuKernelsCommon.hpp"

namespace pycauset::order {

using cpu_detail::cpu_has_popcnt;

namespace {

// A bool vector times a bit matrix: the vector's bits against the rows' bits. M x counts
// popcount(row_i & x) per row; M^T x adds the rows selected by x into bit-sliced column counters
// (plane k holds bit k of every column's count; adding a row is a carry chain, about two word
// operations). n = 1024: ~10 us, against 0.18 / 0.26 ms through the byte tables over x as int64.
// x: nx bits, LSB first (DenseVector<bool>); y: ny counts.
inline uint64_t bits_at(const uint64_t* x, uint64_t nwords, uint64_t pos) {  // 64 bits from bit pos
    const uint64_t k = pos / 64, s = pos % 64;
    if (k >= nwords) return 0;
    uint64_t w = x[k] >> s;
    if (s && k + 1 < nwords) w |= x[k + 1] << (64 - s);
    return w;
}
// popcount(r & x) over a row of nb bits, x aligned with the row; the POPCNT copy where the CPU
// has it (the baseline build's std::popcount is a libgcc call per word).
inline int64_t and_count_sw(const uint64_t* r, const uint64_t* x, uint64_t nb) {
    const uint64_t full = nb / 64, rest = nb % 64;
    int64_t c = 0;
    for (uint64_t q = 0; q < full; ++q) c += std::popcount(r[q] & x[q]);
    if (rest) c += std::popcount(r[full] & x[full] & ((uint64_t{1} << rest) - 1));
    return c;
}
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
__attribute__((target("popcnt"))) int64_t and_count_hw(const uint64_t* r, const uint64_t* x, uint64_t nb) {
    const uint64_t full = nb / 64, rest = nb % 64;
    int64_t c = 0;
    for (uint64_t q = 0; q < full; ++q) c += __builtin_popcountll(r[q] & x[q]);
    if (rest) c += __builtin_popcountll(r[full] & x[full] & ((uint64_t{1} << rest) - 1));
    return c;
}
#endif
// Worth the thread pool from n ~ 4096 (a pass is ~n^2 / 64 word operations).
inline bool count_parallel(const BitRows& b) { return b.rows * b.cols >= (uint64_t{1} << 24); }

}  // namespace

void count_product(const Relation& m, bool transposed, const uint64_t* x, uint64_t nx, int64_t* y) {
    const BitRows* all = m.resident();
    if (!all) {
        // Rows made on demand (embedded points): the products family's row pass over x as 0 / 1
        // integers, one pass over the rows in either direction (the bit-sliced counters below
        // read each selected row once per block of output words). The same integers.
        std::vector<int64_t> xi(nx);
        for (uint64_t k = 0; k < nx; ++k) xi[k] = static_cast<int64_t>((x[k / 64] >> (k % 64)) & 1);
        product_int<int64_t>(m, transposed, xi.data(), y);
        return;
    }
    const BitRows& b = *all;  // every row in place
    const uint64_t xwords = (nx + 63) / 64;
    if (!transposed) {
        // Rows of a triangle start at column first(i): x shifted by each of the 64 offsets
        // (n words in all), so every row reads aligned words.
        std::vector<uint64_t> shifted;
        if (b.triangle()) {
            shifted.resize(64 * xwords);
            for (uint64_t k = 0; k < 64; ++k)
                for (uint64_t w = 0; w < xwords; ++w) shifted[k * xwords + w] = bits_at(x, xwords, w * 64 + k);
        }
        auto count = and_count_sw;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        if (cpu_has_popcnt()) count = and_count_hw;
#endif
        auto one_row = [&](uint64_t i) {
            const uint64_t f = b.first(i);
            const uint64_t* xs = b.triangle() ? shifted.data() + (f % 64) * xwords + f / 64 : x;
            y[i] = count(b.words(i), xs, b.nbits(i));
        };
        if (count_parallel(b)) ParallelFor(0, b.rows, one_row);
        else for (uint64_t i = 0; i < b.rows; ++i) one_row(i);
        return;
    }
    // Output words [c0, c1) (columns 64 c0 ..): the selected rows' words that reach them added into
    // bit-sliced counters (plane k holds bit k of every column's count; adding is a carry chain,
    // about two word operations). Blocks of words are independent (parallel without a merge). The
    // rows a band at a time (below: 256 KB of stored rows, a multiple of 8 selected ones), every
    // block through each band before the next: blocks each walking every row read a word strip of
    // each stored row's page per block, the storage 8 times through the read gate's window for a
    // bool `A.T @ x` (ACCESS_PLANNER.md §2; past the memory, a pass per block).
    const uint64_t ny = b.cols, ywords = (ny + 63) / 64, rows = std::min<uint64_t>(b.rows, nx);
    if (ywords == 0) return;  // no columns (an empty set): nothing to count
    const uint64_t planes = std::max<uint64_t>(4, static_cast<uint64_t>(std::bit_width(rows)));
    std::vector<uint64_t> sel;  // the selected rows
    for (uint64_t i = 0; i < rows; ++i)
        if ((x[i / 64] >> (i % 64)) & 1) sel.push_back(i);
    const bool par = count_parallel(b) && ywords >= 32;
    const uint64_t block = par ? (ywords + 31) / 32 : ywords;
    const uint64_t blocks = (ywords + block - 1) / std::max<uint64_t>(block, 1);
    // Each block's counters: plane k of word c at p[(c - c0) * planes + k], and the carry-save
    // adders' ones, twos, fours per word (kept from band to band).
    struct Counters {
        std::vector<uint64_t> p, ones, twos, fours;
    };
    std::vector<Counters> state(blocks);
    // Rows are taken eight at a time through a carry-save adder tree (Harley-Seal: ones, twos,
    // fours per word; only the eights ripple into the counters), since a ripple per row runs as
    // deep as the deepest of 64 lanes (~7 levels).
    auto one_block = [&](size_t blk, size_t s0, size_t s1, bool last) {
        const uint64_t c0 = blk * block, c1 = std::min(ywords, c0 + block), width = c1 - c0;
        if (width == 0) return;
        Counters& st = state[blk];
        if (st.p.empty()) st.p.assign(planes * width, 0), st.ones.assign(width, 0), st.twos.assign(width, 0), st.fours.assign(width, 0);
        uint64_t* const p = st.p.data();
        uint64_t *const ones = st.ones.data(), *const twos = st.twos.data(), *const fours = st.fours.data();
        auto ripple = [&](uint64_t c, uint64_t w, uint64_t k) {  // add w at level k
            uint64_t* pc = p + (c - c0) * planes;
            for (; w && k < planes; ++k) {
                const uint64_t carry = pc[k] & w;
                pc[k] ^= w;
                w = carry;
            }
        };
        // Row i's word reaching output word c: its word c - first / 64 shifted up by first % 64,
        // with the top bits of the word before (disjoint bits: one word).
        auto reach = [&](uint64_t i, uint64_t c) -> uint64_t {
            const uint64_t nb = b.nbits(i), f = b.first(i), s = f % 64, rc = f / 64;
            if (c < rc) return 0;
            const uint64_t q = c - rc, nw = (nb + 63) / 64;
            const uint64_t* r = b.words(i);
            auto word = [&](uint64_t t) {
                uint64_t w = r[t];
                if (nb - t * 64 < 64) w &= (uint64_t{1} << (nb - t * 64)) - 1;
                return w;
            };
            uint64_t w = q < nw ? word(q) << s : 0;
            if (s && q >= 1 && q - 1 < nw) w |= word(q - 1) >> (64 - s);
            return w;
        };
        auto csa = [](uint64_t& h, uint64_t& l, uint64_t a, uint64_t b2, uint64_t c) {
            const uint64_t u = a ^ b2;
            h = (a & b2) | (u & c);
            l = u ^ c;
        };
        const size_t groups = (s1 - s0) / 8;
        for (size_t g = 0; g < groups; ++g) {
            const uint64_t* rows8 = sel.data() + s0 + 8 * g;
            for (uint64_t c = c0; c < c1; ++c) {
                const uint64_t k = c - c0;
                uint64_t d[8];
                for (int t = 0; t < 8; ++t) d[t] = reach(rows8[t], c);
                uint64_t twosA, twosB, foursA, foursB, eights;
                csa(twosA, ones[k], ones[k], d[0], d[1]);
                csa(twosB, ones[k], ones[k], d[2], d[3]);
                csa(foursA, twos[k], twos[k], twosA, twosB);
                csa(twosA, ones[k], ones[k], d[4], d[5]);
                csa(twosB, ones[k], ones[k], d[6], d[7]);
                csa(foursB, twos[k], twos[k], twosA, twosB);
                csa(eights, fours[k], fours[k], foursA, foursB);
                ripple(c, eights, 3);
            }
        }
        for (size_t t = s0 + 8 * groups; t < s1; ++t)
            for (uint64_t c = c0; c < c1; ++c) ripple(c, reach(sel[t], c), 0);
        if (!last) return;
        for (uint64_t c = c0; c < c1; ++c) {
            const uint64_t k = c - c0;
            ripple(c, ones[k], 0);
            ripple(c, twos[k], 1);
            ripple(c, fours[k], 2);
            const uint64_t j0 = c * 64, j1 = std::min(ny, j0 + 64);
            for (uint64_t j = j0; j < j1; ++j) y[j] = 0;
            const uint64_t* pc = p + k * planes;
            for (uint64_t lv = 0; lv < planes; ++lv)
                for (uint64_t w = pc[lv]; w; w &= w - 1) {
                    const uint64_t j = j0 + static_cast<uint64_t>(std::countr_zero(w));
                    if (j < j1) y[j] += int64_t{1} << lv;
                }
        }
        st = Counters{};
    };
    // The bands: selected rows whose stored bytes reach 256 KB, a multiple of 8 of them (only the
    // last band has a partial group), at least 64 rows. One round of the pool: each worker its
    // share of the blocks through every band in order, so the workers go down the stored rows
    // together (a round per band, a barrier each, cost 1.4x the time).
    constexpr uint64_t kBandBytes = uint64_t{256} << 10;
    std::vector<size_t> cuts{0};
    for (size_t t = 0, bytes = 0; t < sel.size(); ++t) {
        bytes += b.row_end(sel[t]) - b.offset(sel[t]);
        const size_t since = t + 1 - cuts.back();
        if (since % 8 == 0 && since >= 64 && bytes >= kBandBytes) cuts.push_back(t + 1), bytes = 0;
    }
    if (cuts.back() != sel.size() || cuts.size() == 1) cuts.push_back(sel.size());
    const uint64_t workers = par ? std::min<uint64_t>(blocks, std::max<size_t>(1, ThreadPool::get_num_threads())) : 1;
    auto worker = [&](size_t t) {
        for (size_t q = 0; q + 1 < cuts.size(); ++q)
            for (uint64_t blk = blocks * t / workers; blk < blocks * (t + 1) / workers; ++blk)
                one_block(blk, cuts[q], cuts[q + 1], q + 2 == cuts.size());
    };
    if (workers > 1) ParallelForFew(workers, worker);
    else worker(0);
}


// Row popcounts over contiguous row ranges of about equal bytes, each read front to back through a
// row source (stored bits out of core: explicit reads with read-ahead). The relation count of a
// 10^6-element causal set read its 62.5 GB file row by row through the mapping at ~1.55 GB/s.
uint64_t relation_count(const Relation& m) {
    const BitRows& b = m.layout();
    const uint64_t n = b.rows;
    if (n == 0) return 0;
    if (const SparseRows* s = m.sparse()) return s->edges();  // the lists' length
    if (const DominanceChart* ch = m.dominance()) {  // the sweep with x = 1: the futures' sizes
        const std::vector<int64_t> ones(n, 1);
        std::vector<int64_t> up(n);
        if (dominance_sums(m, *ch, ones.data(), 1, up.data(), nullptr)) {
            uint64_t out = 0;
            for (const int64_t v : up) out += static_cast<uint64_t>(v);
            return out;
        }
    }
    const uint64_t total = b.row_end(n - 1);
    // Ranges: ~16 per thread for files (a range is ~16 MB-250 MB at n = 10^6); one below ~32K words.
    const uint64_t parts = total / 8 < (uint64_t{1} << 15) ? 1 : std::min<uint64_t>(n, 256);
    std::vector<uint64_t> cut{0};
    for (uint64_t i = 0, k = 1; i < n && k < parts; ++i) {
        if (b.row_end(i) * parts >= total * k) {
            cut.push_back(i + 1);
            while (k < parts && b.row_end(i) * parts >= total * k) ++k;
        }
    }
    if (cut.back() != n) cut.push_back(n);
    const uint64_t P = cut.size() - 1;
    const std::unique_ptr<RowPass> pass = m.pass();
    std::vector<uint64_t> partial(P, 0);
    auto range = [&](size_t p) {
        const std::unique_ptr<RowSource> src = pass->rows(cut[p], cut[p + 1], 1);
        BitRows blk;
        uint64_t r0 = 0, r1 = 0, cnt = 0;
        while (src->next(blk, r0, r1)) {
            for (uint64_t i = r0; i < r1; ++i) {
                const uint64_t len = blk.nbits(i);
                if (len == 0) continue;
                const uint64_t* w = blk.words(i);
                const uint64_t words = (len + 63) / 64;
                cnt += cpu_detail::popcount_words(w, words - 1);
                const uint64_t tail = len % 64;
                cnt += static_cast<uint64_t>(std::popcount(tail ? (w[words - 1] & ((uint64_t{1} << tail) - 1)) : w[words - 1]));
            }
        }
        partial[p] = cnt;
    };
    if (P == 1) range(0);
    else ParallelFor(0, P, range);
    uint64_t out = 0;
    for (uint64_t v : partial) out += v;
    return out;
}

}  // namespace pycauset::order
