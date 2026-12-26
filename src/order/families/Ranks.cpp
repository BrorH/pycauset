// The ranks family (documentation/internals/Order Layer.md, "Families"): chain ranks of a strict
// upper triangle in label order (Families.hpp). Integers: exact on every route.
#include <algorithm>
#include <bit>
#include <memory>
#include <stdexcept>
#include <vector>

#include "pycauset/core/BitWords.hpp"
#include "pycauset/core/WorkCount.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/order/Families.hpp"
#include "Sweeps.hpp"

namespace pycauset::order {

// Pushed in label order, so a rank is final before its element pushes. Row blocks front to back
// (stored bits out of core: explicit reads, the next block read while this one is pushed), each in
// sub-blocks of 256 rows: within the sub-block in order, then its rows push to the columns after
// it, column ranges in parallel (each range's ranks written by one task). The column tasks read
// the block, which stays valid until the source's next block.
std::vector<uint32_t> chain_ranks(const Relation& m) {
    const BitRows& L = m.layout();
    if (!L.triangle() || L.diag || L.rows != L.cols)
        throw std::logic_error("chain ranks: a strict upper triangle (natural labelling) only");
    const uint64_t n = L.rows;
    std::vector<uint32_t> r(n, 1);
    if (n == 0) return r;
    const core::Plan plan = family_plan("chain_ranks", m, 0);
    work::add(double(m.layout().stored()), work::Route::order);  // (a pair each: core/WorkCount.hpp)
    if (const DominanceChart* ch = m.dominance())  // the chart's sweeps (Sweeps.cpp), the same ranks
        if (dominance_ranks(m, *ch, r.data())) return r;
    if (const SparseRows* s = m.sparse()) {  // the lists in label order: O(edges), the same pushes
        for (uint64_t i = 0; i < n; ++i)
            for (uint64_t k = s->ptr[i]; k < s->ptr[i + 1]; ++k) r[s->cols[k]] = std::max(r[s->cols[k]], r[i] + 1);
        return r;
    }
    BitRows blk;
    // Push row i's relations in columns [c0, c1) (c0 > i).
    auto push = [&](uint64_t i, uint64_t c0, uint64_t c1) {
        const uint64_t* w = blk.words(i);
        const uint64_t nw = (L.nbits(i) + 63) / 64;
        const uint32_t ri = r[i] + 1;
        for (uint64_t c = c0; c < c1; c += 64) {
            uint64_t v = bits64_at(w, nw, c - i - 1);
            v &= low_bits(c1 - c);
            while (v) {
                const uint64_t j = c + static_cast<uint64_t>(std::countr_zero(v));
                if (r[j] < ri) r[j] = ri;
                v &= v - 1;
            }
        }
    };
    constexpr uint64_t kBlock = 256;
    const std::unique_ptr<RowPass> pass = m.pass();
    const std::unique_ptr<RowSource> src = pass->rows(0, n, kBlock);
    uint64_t p0 = 0, p1 = 0;
    while (src->next(blk, p0, p1)) {
        for (uint64_t i0 = p0; i0 < p1; i0 += kBlock) {
            const uint64_t i1 = std::min(p1, i0 + kBlock);
            for (uint64_t i = i0; i + 1 < i1; ++i) push(i, i + 1, i1);
            if (i1 == n) break;
            // ~64 column ranges of whole words (ParallelFor runs fewer than 32 items serially).
            const uint64_t width = std::max<uint64_t>(64, ((n - i1) / 64 + 63) / 64 * 64);
            ParallelFor(0, (n - i1 + width - 1) / width, [&](size_t k) {
                const uint64_t c0 = i1 + k * width, c1 = std::min(n, c0 + width);
                for (uint64_t i = i0; i < i1; ++i) push(i, c0, c1);
            });
        }
    }
    return r;
}

}  // namespace pycauset::order
