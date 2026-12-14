#pragma once
// The dominance shortcuts of the families (Sweeps.cpp; DominanceChart in order/Relation.hpp).
#include <cstdint>

#include "pycauset/order/Relation.hpp"

namespace pycauset::order {

// up_i = sum of x_j over the j that i precedes (M x), down_j = sum of x_i over the i that precede
// j (M^T x), for x of n rows of L int64 lanes (row-major); either output may be null, each is
// written whole. The pairs the chart decides come from two sweeps (over a, a Fenwick tree over b);
// the pairs near the cone from rel.pair. Integer sums: exactly the bits' sums. False (nothing
// written) when the chart leaves too many pairs near the cone to pay (degenerate point sets): the
// caller takes the rows.
bool dominance_sums(const Relation& rel, const DominanceChart& ch, const int64_t* x, uint64_t L, int64_t* up,
                    int64_t* down);

// rank[j]: the length of the longest chain ending at j (chain_ranks), from the chart: decided
// pairs by divide and conquer over the labels with sweeps (O(n log^2 n)), near-cone pairs by the
// pair test. False (nothing written) when the chart does not pay, as for dominance_sums.
bool dominance_ranks(const Relation& rel, const DominanceChart& ch, uint32_t* rank);

}  // namespace pycauset::order
