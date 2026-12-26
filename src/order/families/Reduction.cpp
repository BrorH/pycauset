// The reduction family (documentation/internals/Order Layer.md, "Families"): the links of a
// transitively closed strict upper triangle (Families.hpp), rows on demand, as an edges relation.
#include <atomic>
#include <bit>
#include <memory>
#include <stdexcept>
#include <vector>

#include "pycauset/core/WorkCount.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/order/Edges.hpp"
#include "pycauset/order/Families.hpp"
#include "Sweeps.hpp"

namespace pycauset::order {

// Row i: walk future(i) in increasing order; j is a link iff it is not yet covered by the futures
// of the links found so far (transitivity makes that equivalent to "no k with i < k < j, C_ik and
// C_kj"). Cost per row ~ (#links) * n/64 word ORs instead of an n^3 product; no n^2 integer
// counts. Rows start on 64-bit boundaries, so rows are independent and processed in parallel, each
// task reading its rows and their links' rows on demand (stored bits: pointers into the storage).
// A relation that is not transitive raises: the walk gave neither the links nor C & ~(C @ C > 0)
// for it. The check is a by-product: the futures of row i's links must lie inside future(i), n/64
// words a row.
namespace {

// The same walk where the relation has a probe (points): row i made once, and whether a link
// found so far precedes j asked of the pair test instead of ORing the links' rows (each a row
// made from points, n pair tests). Oldest links first (the space tests eight at a time and stops
// at the first hit): an early link has the largest future, so a j inside the cone is answered
// after a few tests, and only the links themselves (and the pairs near the cone) are tested
// against the whole list. No stored bits; measured in benchmarks/links_large.py. Exactly the
// walk's links. The transitivity check needs the whole cover and stays with the bits route: a
// space's pair test is a partial order by contract (Order Layer.md, "Spaces").
std::shared_ptr<const Edges> probe_links(const Relation& m) {
    debug_trace::log_only("order.links: probe");
    const uint64_t n = m.rows();
    EdgesBuilder out(n);
    const std::unique_ptr<RowPass> pass = m.pass();  // on the calling thread
    ParallelForRange(0, n, [&](size_t i0, size_t i1) {
        InOrderRows rows(*pass, i0, i1);
        const std::unique_ptr<PairProbe> found = m.probe();
        EdgesBuilder::Range range;
        range.i0 = i0;
        range.counts.reserve(i1 - i0);
        for (size_t i = i0; i < i1; ++i) {
            const uint64_t nbits = n - 1 - i, before = range.cols.size();
            found->clear();
            const uint64_t* row = nbits ? rows.words(i) : nullptr;
            for (uint64_t q = 0; q * 64 < nbits; ++q) {
                uint64_t bits = row[q];
                const uint64_t rem = nbits - q * 64;
                if (rem < 64) bits &= (uint64_t{1} << rem) - 1;
                while (bits) {
                    const uint64_t j = i + 1 + q * 64 + static_cast<uint64_t>(std::countr_zero(bits));
                    bits &= bits - 1;
                    if (found->any_precedes(0, found->size(), j)) continue;
                    range.cols.push_back(static_cast<uint32_t>(j));
                    found->add(j);
                }
            }
            range.counts.push_back(static_cast<uint32_t>(range.cols.size() - before));
        }
        out.add(std::move(range));
    }, 16);
    return out.finish();
}

}  // namespace

std::shared_ptr<const Edges> links_without_rows(const Relation& m) {
    const DominanceChart* ch = m.dominance();  // the chart's staircase sweep (Sweeps.hpp)
    return ch ? dominance_links(m, *ch) : nullptr;
}

std::shared_ptr<const Edges> links_by_probe(const Relation& m) {
    return !m.resident() && m.rows() >= 2 && m.probe() ? probe_links(m) : nullptr;
}

std::shared_ptr<const Edges> links(const Relation& m) {
    const BitRows& L = m.layout();
    if (!L.triangle() || L.diag || L.rows != L.cols)
        throw std::logic_error("links: a strict upper triangle (natural labelling) only");
    work::add(double(m.layout().stored()), work::Route::order);  // (a pair each: core/WorkCount.hpp)
    if (auto e = links_without_rows(m)) return e;
    if (auto e = links_by_probe(m)) return e;  // rows on demand from points: never their whole rows
    // The rows in order and the links' rows on demand: the stored bits read about twice.
    const core::Plan plan = family_plan("links", m, 0, 2.0);
    const uint64_t n = L.rows;
    EdgesBuilder out(n);
    if (n < 2) {
        out.add({0, std::vector<uint32_t>(n, 0), {}});
        return out.finish();
    }
    std::atomic<bool> not_transitive{false};
    const uint64_t full_words = (n + 63) / 64 + 1;
    const std::unique_ptr<RowPass> pass = m.pass();  // on the calling thread (stored bits: the read route)
    ParallelForRange(0, n, [&](size_t i0, size_t i1) {
        InOrderRows rows(*pass, i0, i1);                       // row i, in order
        const std::unique_ptr<RowCursor> futures = m.cursor();  // the links' rows, on demand
        std::vector<uint64_t> covered(full_words);  // absolute column bitset
        EdgesBuilder::Range range;
        range.i0 = i0;
        range.counts.reserve(i1 - i0);
        for (size_t i = i0; i < i1; ++i) {
            if (not_transitive.load(std::memory_order_relaxed)) return;
            const uint64_t before = range.cols.size();
            const uint64_t nbits = n - 1 - i;
            if (nbits == 0) {
                range.counts.push_back(0);
                continue;
            }
            const uint64_t* row = rows.words(i);
            std::fill(covered.begin(), covered.end(), uint64_t{0});
            for (uint64_t q = 0; q * 64 < nbits; ++q) {
                uint64_t bits = row[q];
                const uint64_t rem = nbits - q * 64;
                if (rem < 64) bits &= (uint64_t{1} << rem) - 1;
                while (bits) {
                    const uint64_t t = static_cast<uint64_t>(std::countr_zero(bits));
                    bits &= bits - 1;
                    const uint64_t j = i + 1 + q * 64 + t;
                    if ((covered[j >> 6] >> (j & 63)) & 1ULL) continue;
                    range.cols.push_back(static_cast<uint32_t>(j));  // (i, j) is a link (j increasing)
                    // covered |= future(j): row j bit b is column j + 1 + b.
                    const uint64_t jb = n - 1 - j;
                    if (jb == 0) continue;
                    const uint64_t* rj = futures->words(j);
                    const uint64_t s = j + 1, sw = s >> 6, sh = s & 63;
                    for (uint64_t p = 0; p * 64 < jb; ++p) {
                        uint64_t w = rj[p];
                        const uint64_t r2 = jb - p * 64;
                        if (r2 < 64) w &= (uint64_t{1} << r2) - 1;
                        covered[sw + p] |= w << sh;
                        if (sh != 0) covered[sw + p + 1] |= w >> (64 - sh);
                    }
                }
            }
            // Transitivity: a column of `covered` outside future(i) is a path i -> l -> j without
            // i -> j. Every non-transitive order shows one in some row: of the violations
            // i -> k -> j (no i -> j) take one with k - i least; k is a link of i (so j is
            // covered), or is covered by a link l of i with l -> k, and then l -> j (else
            // l -> k -> j were a violation with k - l < k - i), so j is covered.
            for (uint64_t q = 0; q * 64 < nbits; ++q) {
                const uint64_t s = i + 1 + q * 64, sw = s >> 6, sh = s & 63;
                uint64_t w = covered[sw] >> sh;
                if (sh != 0) w |= covered[sw + 1] << (64 - sh);
                const uint64_t rem = nbits - q * 64;
                if (rem < 64) w &= (uint64_t{1} << rem) - 1;
                if (w & ~row[q]) {
                    not_transitive.store(true, std::memory_order_relaxed);
                    return;
                }
            }
            range.counts.push_back(static_cast<uint32_t>(range.cols.size() - before));
        }
        out.add(std::move(range));
    }, 8);
    if (not_transitive.load(std::memory_order_relaxed)) {
        throw std::invalid_argument(
            "links: the causal matrix is not transitive (a relation i -> k -> j without i -> j: it was passed "
            "with validate=False, or written into); CausalSet.validate() names one");
    }
    return out.finish();
}

}  // namespace pycauset::order
