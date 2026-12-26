// The intervals family (documentation/internals/Order Layer.md, "Families"): the size of the
// interval of every related pair, |I(i, j)| = |future(i) AND past(j)|, counted into abundances and
// split into layer relations (Families.hpp). Integers: exact on every route.
//
// Schedule "rows and columns": the columns (pasts) are made once from the rows, as bits at
// absolute positions (column j: rows 0 .. j - 1, ceil(j / 64) words), n^2 / 16 bytes; then each
// row i, written at absolute positions too, meets the column of every j in its future with one
// AND and popcount per word of (i, j): no masks (row i holds only bits above i, column j only bits
// below j). With a bound kmax a pair stops counting once it passes kmax. That schedule reads every
// related pair whatever kmax; a small kmax on a dense relation takes schedule "walk" (below).
#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "../../compute/cpu/Popcount.hpp"
#include "pycauset/core/WorkCount.hpp"
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/order/Edges.hpp"
#include "pycauset/order/Families.hpp"

namespace pycauset::order {

namespace {

// Row i (first(i) = i + 1, nbits(i) bits from w) ORed into `abs` at absolute column positions;
// padding bits masked.
inline void row_to_absolute(const uint64_t* w, uint64_t i, uint64_t nbits, uint64_t* abs) {
    const uint64_t s = i + 1, sw = s >> 6, sh = s & 63;
    for (uint64_t p = 0; p * 64 < nbits; ++p) {
        uint64_t v = w[p];
        const uint64_t rest = nbits - p * 64;
        if (rest < 64) v &= (uint64_t{1} << rest) - 1;
        if (!v) continue;
        abs[sw + p] |= v << sh;
        if (sh != 0) abs[sw + p + 1] |= v >> (64 - sh);
    }
}

// The columns: column j's words at off[j] .. off[j] + ceil(j / 64), bit i for i precedes j.
struct Columns {
    std::vector<uint64_t> off;
    std::vector<uint64_t> bits;
    const uint64_t* col(uint64_t j) const { return bits.data() + off[j]; }
};

Columns columns_of(const Relation& m, const RowPass& pass) {
    const uint64_t n = m.rows();
    Columns c;
    c.off.resize(n + 1);
    for (uint64_t j = 0; j < n; ++j) c.off[j + 1] = c.off[j] + (j + 63) / 64;
    c.bits.assign(c.off[n], 0);
    // One pass over the rows, in ranges of whole 64-row groups: row i sets bit i of word i / 64 of
    // each column in its future, so ranges of different groups write different words (no merge).
    // (Each of 16 column slices walked every row through raw cursor reads: up to 16 reads of the
    // stored bits' pages, no read-ahead.)
    const std::atomic<bool>* stop = core::stop_flag();
    ParallelForRange(0, (n + 63) / 64, [&](size_t g0, size_t g1) {
        const uint64_t i0 = g0 * 64, i1 = std::min<uint64_t>(n, g1 * 64);
        InOrderRows rows(pass, i0, i1);
        for (uint64_t i = i0; i < i1; ++i) {
            if ((i & 255) == 0) core::throw_if_stopped(stop);
            const uint64_t nb = n - 1 - i;
            if (!nb) continue;
            const uint64_t* w = rows.words(i);
            const uint64_t bit = uint64_t{1} << (i & 63), word = i >> 6;
            for (uint64_t q = 0; q * 64 < nb; ++q) {
                uint64_t v = w[q];
                if (nb - q * 64 < 64) v &= (uint64_t{1} << (nb - q * 64)) - 1;
                while (v) {
                    const uint64_t j = i + 1 + q * 64 + static_cast<uint64_t>(std::countr_zero(v));
                    v &= v - 1;
                    c.bits[c.off[j] + word] |= bit;
                }
            }
        }
    }, 4);
    return c;
}

// Schedule "walk" (a small bound kmax on a dense relation: walk_is_cheaper): row i's future in increasing order, each j
// counted against the futures of the elements of i's future met so far that hold at most kmax
// (the links walk, Reduction.cpp, is kmax = 0 with one plane). Plane k (1 .. kmax + 1) holds, at
// absolute positions, the columns below which at least k such elements lie: adding row j is
// plane k |= plane k - 1 & row j. A j outside plane kmax + 1 has |I(i, j)| = the planes it is in;
// one inside it holds more than kmax: every element of I(i, j) precedes j, and if fewer than
// kmax + 1 of them were counted, an uncounted one had more than kmax of its own below it, which
// all precede j too (the least such one's are all counted). Cost: kmax + 1 word operations per
// word of each counted element's row, against one AND-popcount per word of every related pair's
// interval in the rows and columns schedule (which reads every related pair whatever kmax: the
// abundances to kmax = 0 of a 2D set of 150,000 took 46 s there, links() 0.2 s; catalog 640).
// The walk needs a transitive relation (the counted elements' futures inside i's): it checks that
// as the links walk does (Reduction.cpp), plane 1 inside row i's future, and on a violation sets
// not_transitive and stops. Every link of i is counted (no counted element lies below it), so
// plane 1 holds the links' futures, which is the links walk's check.
void walk_rows(const Relation& m, const RowPass& pass, uint64_t i0, uint64_t i1, uint64_t kmax, uint64_t layers,
               std::vector<uint64_t>& hist, std::vector<EdgesBuilder::Range>& ranges, std::atomic<bool>& not_transitive) {
    const uint64_t n = m.rows(), nw = (n + 63) / 64 + 1, K = kmax + 1;
    InOrderRows rows(pass, i0, i1);                       // row i, in order
    const std::unique_ptr<RowCursor> futures = m.cursor();  // the counted elements' rows, on demand
    const std::atomic<bool>* stop = core::stop_flag();
    core::PoolScratch<uint64_t> planes(K * nw);  // plane k - 1 at planes + (k - 1) * nw
    uint64_t* const U = planes.get();
    std::fill(U, U + K * nw, uint64_t{0});
    const auto bit = [&](uint64_t k, uint64_t j) { return (U[(k - 1) * nw + (j >> 6)] >> (j & 63)) & 1ULL; };
    for (uint64_t i = i0; i < i1; ++i) {
        if ((i & 63) == 0) core::throw_if_stopped(stop);
        std::vector<uint64_t> found(layers, 0);
        const uint64_t nbits = n - 1 - i;
        const uint64_t* row = nbits ? rows.words(i) : nullptr;
        uint64_t lo = ~uint64_t{0}, hi = 0;  // the planes' words written for this row
        for (uint64_t q = 0; q * 64 < nbits; ++q) {
            uint64_t bits = row[q];
            const uint64_t rem = nbits - q * 64;
            if (rem < 64) bits &= (uint64_t{1} << rem) - 1;
            while (bits) {
                const uint64_t j = i + 1 + q * 64 + static_cast<uint64_t>(std::countr_zero(bits));
                bits &= bits - 1;
                if (bit(K, j)) continue;  // more than kmax
                uint64_t size = 0;
                while (size < kmax && bit(size + 1, j)) ++size;  // (plane k + 1 inside plane k)
                ++hist[size];
                if (size < layers) {
                    ranges[size].cols.push_back(static_cast<uint32_t>(j));
                    ++found[size];
                }
                const uint64_t jb = n - 1 - j;
                if (jb == 0) continue;
                const uint64_t* rj = futures->words(j);
                const uint64_t s0 = j + 1, sw = s0 >> 6, sh = s0 & 63, np = (jb + 63) / 64;
                lo = std::min(lo, sw), hi = std::max(hi, sw + np);
                for (uint64_t p = 0; p <= np; ++p) {  // row j's word at absolute word sw + p
                    uint64_t w = p < np ? rj[p] : 0;
                    if (p < np && jb - p * 64 < 64) w &= (uint64_t{1} << (jb - p * 64)) - 1;
                    uint64_t v = sh ? w << sh : w;
                    if (sh && p > 0) {
                        uint64_t prev = rj[p - 1];
                        if (jb - (p - 1) * 64 < 64) prev &= (uint64_t{1} << (jb - (p - 1) * 64)) - 1;
                        v |= prev >> (64 - sh);
                    }
                    if (!v) continue;
                    uint64_t* const at = U + sw + p;
                    for (uint64_t k = K; k > 1; --k) at[(k - 1) * nw] |= at[(k - 2) * nw] & v;
                    at[0] |= v;
                }
            }
        }
        for (uint64_t q = 0; q * 64 < nbits; ++q) {  // transitivity: plane 1 inside row i
            const uint64_t s = i + 1 + q * 64, sw = s >> 6, sh = s & 63;
            uint64_t w = U[sw] >> sh;
            if (sh != 0) w |= U[sw + 1] << (64 - sh);
            const uint64_t rem = nbits - q * 64;
            if (rem < 64) w &= (uint64_t{1} << rem) - 1;
            if (w & ~row[q]) {
                not_transitive.store(true, std::memory_order_relaxed);
                return;
            }
        }
        for (uint64_t k = 0; k < layers; ++k) ranges[k].counts.push_back(static_cast<uint32_t>(found[k]));
        if (lo <= hi)
            for (uint64_t k = 0; k < K; ++k) std::fill(U + k * nw + lo, U + k * nw + std::min(nw, hi + 1), uint64_t{0});
    }
}

// The walk against the rows and columns schedule, from the relation's density rho (its related
// pairs over n^2 / 2; one popcount of the rows): the walk while kmax + 1 <= 16 rho. Measured
// (4 cores, sprinkled diamonds, both exact): 2D (rho ~0.5) the walk is faster to kmax ~10 (n =
// 80,000: kmax 0 1.3 s vs 9.9 s, kmax 8 5.3 s vs 10.6 s), 3D (~0.2) to kmax ~3, 4D (~0.1) level
// at kmax 0 (0.26 s vs 0.28 s) and slower above.
bool walk_is_cheaper(const Relation& m, const RowPass& pass, uint64_t kmax) {
    const uint64_t n = m.rows();
    if (n < 2 || kmax >= 16) return false;
    if (const SparseRows* s = m.sparse()) {  // the lists' length: no rows
        return static_cast<double>(kmax + 1) * static_cast<double>(n) * static_cast<double>(n) <=
               32.0 * static_cast<double>(s->edges());
    }
    std::atomic<uint64_t> related{0};
    ParallelForRange(0, n, [&](size_t i0, size_t i1) {
        InOrderRows rows(pass, i0, i1);
        uint64_t c = 0;
        for (uint64_t i = i0; i < i1; ++i) {
            const uint64_t nb = n - 1 - i;
            if (!nb) continue;
            const uint64_t* w = rows.words(i);
            for (uint64_t q = 0; q * 64 < nb; ++q) {
                uint64_t v = w[q];
                if (nb - q * 64 < 64) v &= (uint64_t{1} << (nb - q * 64)) - 1;
                c += cpu_detail::popcount_word(v);
            }
        }
        related += c;
    }, 64);
    // kmax + 1 <= 16 rho = 32 related / n^2
    return static_cast<double>(kmax + 1) * static_cast<double>(n) * static_cast<double>(n) <= 32.0 * static_cast<double>(related.load());
}

}  // namespace

IntervalCounts intervals(const Relation& m, uint64_t kmax, uint64_t layers) {
    const BitRows& L = m.layout();
    if (!L.triangle() || L.diag || L.rows != L.cols)
        throw std::logic_error("intervals: a strict upper triangle (natural labelling) only");
    const uint64_t n = L.rows;
    if (kmax != UINT64_MAX && layers > kmax + 1) throw std::invalid_argument("intervals: layers beyond kmax + 1");
    if (n >= 2 && kmax > n - 2) kmax = n - 2;  // no interval holds more (layers above it are empty)
    if (n < 2) kmax = 0;
    // The rows (and the columns made from them, or the walk's rows on demand): about two reads.
    const core::Plan plan = family_plan("intervals", m, 0, 2.0);
    work::add(double(m.layout().stored()), work::Route::order);  // (a pair each: core/WorkCount.hpp)
    IntervalCounts out;
    out.abundances.assign(kmax + 1, 0);
    std::vector<std::unique_ptr<EdgesBuilder>> builders;
    for (uint64_t k = 0; k < layers; ++k) builders.push_back(std::make_unique<EdgesBuilder>(n));
    if (n < 2) {
        for (auto& b : builders) {
            b->add({0, std::vector<uint32_t>(n, 0), {}});
            out.layers.push_back(b->finish());
        }
        return out;
    }
    const std::unique_ptr<RowPass> pass = m.pass();  // on the calling thread (stored bits: the read route)
    if (walk_is_cheaper(m, *pass, kmax)) {
        std::mutex merge_walk;
        std::atomic<bool> not_transitive{false};
        ParallelForRange(0, n, [&](size_t i0, size_t i1) {
            if (not_transitive.load(std::memory_order_relaxed)) return;
            std::vector<uint64_t> hist(kmax + 1, 0);
            std::vector<EdgesBuilder::Range> ranges(layers);
            for (auto& r : ranges) r.i0 = i0;
            walk_rows(m, *pass, i0, i1, kmax, layers, hist, ranges, not_transitive);
            if (not_transitive.load(std::memory_order_relaxed)) return;
            for (uint64_t k = 0; k < layers; ++k) builders[k]->add(std::move(ranges[k]));
            const std::lock_guard<std::mutex> lock(merge_walk);
            for (uint64_t k = 0; k <= kmax; ++k) out.abundances[k] += hist[k];
        }, 8);
        if (not_transitive.load(std::memory_order_relaxed))
            throw std::invalid_argument(
                "interval_abundances: the causal matrix is not transitive (a relation i -> k -> j without i -> j: it was "
                "passed with validate=False, or written into); CausalSet.validate() names one");
        for (auto& b : builders) out.layers.push_back(b->finish());
        return out;
    }
    const Columns cols = columns_of(m, *pass);
    const uint64_t nw = (n + 63) / 64 + 1;
    std::mutex merge;
    // Rows in blocks of kRows: each column j is read once for every row of the block whose future
    // holds j (a column is up to n / 8 bytes at a random place: read once a row, the pairs waited
    // on memory, ~175 ns each at n = 30,000 in 4D).
    constexpr uint64_t kRows = 64;
    const std::atomic<bool>* stop = core::stop_flag();
    ParallelForRange(0, n, [&](size_t i0, size_t i1) {
        InOrderRows rows(*pass, i0, i1, kRows);
        std::vector<uint64_t> abs(kRows * nw), any(nw);
        std::vector<uint64_t> hist(kmax + 1, 0);
        std::vector<EdgesBuilder::Range> ranges(layers);
        for (auto& r : ranges) r.i0 = i0;
        std::vector<std::vector<uint32_t>> found(kRows * layers);  // per row of the block and layer
        for (uint64_t b0 = i0; b0 < i1; b0 += kRows) {
            const uint64_t b1 = std::min<uint64_t>(i1, b0 + kRows);
            core::throw_if_stopped(stop);
            std::fill(abs.begin(), abs.end(), uint64_t{0});
            std::fill(any.begin(), any.end(), uint64_t{0});
            for (uint64_t i = b0; i < b1; ++i) {
                const uint64_t nb = n - 1 - i;
                if (!nb) continue;
                uint64_t* a = abs.data() + (i - b0) * nw;
                row_to_absolute(rows.words(i), i, nb, a);
                for (uint64_t q = (i + 1) >> 6; q < nw; ++q) any[q] |= a[q];
            }
            for (uint64_t q = (b0 + 1) >> 6; q * 64 < n; ++q) {
                uint64_t v = any[q];
                while (v) {
                    const uint64_t j = q * 64 + static_cast<uint64_t>(std::countr_zero(v));
                    v &= v - 1;
                    const uint64_t* cj = cols.col(j);
                    const uint64_t qe = (j - 1) >> 6;  // the last word holding a row below j
                    for (uint64_t i = b0; i < b1 && i < j; ++i) {
                        const uint64_t* a = abs.data() + (i - b0) * nw;
                        if (!((a[q] >> (j & 63)) & 1)) continue;
                        const uint64_t q0 = (i + 1) >> 6;
                        // From the middle of (i, j) out: a sprinkle's interval is widest half way
                        // (label order is time), so a bounded count passes kmax soonest there.
                        // The same total in any order.
                        // (qe < q0: j = i + 1 across a word boundary, an empty interval.)
                        const uint64_t mid = qe < q0 ? q0 : q0 + (qe - q0) / 2;
                        uint64_t size = qe < mid ? 0 : cpu_detail::popcount_and_until(a + mid, cj + mid, qe + 1 - mid, kmax);
                        if (size <= kmax) size += cpu_detail::popcount_and_until(a + q0, cj + q0, mid - q0, kmax - size);
                        if (size > kmax) continue;
                        ++hist[size];
                        if (size < layers) found[(i - b0) * layers + size].push_back(static_cast<uint32_t>(j));
                    }
                }
            }
            for (uint64_t i = b0; i < b1; ++i)
                for (uint64_t k = 0; k < layers; ++k) {
                    std::vector<uint32_t>& f = found[(i - b0) * layers + k];
                    ranges[k].counts.push_back(static_cast<uint32_t>(f.size()));
                    ranges[k].cols.insert(ranges[k].cols.end(), f.begin(), f.end());
                    f.clear();
                }
        }
        for (uint64_t k = 0; k < layers; ++k) builders[k]->add(std::move(ranges[k]));
        const std::lock_guard<std::mutex> lock(merge);
        for (uint64_t k = 0; k <= kmax; ++k) out.abundances[k] += hist[k];
    }, std::max<uint64_t>(kRows, (kmax / 64 + kRows - 1) / kRows * kRows));
    for (auto& b : builders) out.layers.push_back(b->finish());
    return out;
}

}  // namespace pycauset::order
