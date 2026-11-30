// Causal-matrix kernels on the packed bits (a causal matrix is TriangularMatrix<bool>,
// strictly upper triangular).
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "pycauset/matrix/TriangularBitMatrix.hpp"

namespace pycauset {

// Link matrix (transitive reduction) of a transitively closed causal matrix: (i, j) is a link
// iff C_ij and no k with C_ik and C_kj. Bit kernel, ~(#links) * n/64 word ORs per row.
std::unique_ptr<MatrixBase> transitive_reduction(const TriangularMatrix<bool>& c);

// rank[j]: the length of the longest chain ending at j (1 for a minimal element), of the strict
// order a bool causal matrix holds, in any labelling. A causal triangle (time-labelled) by an
// in-order push over its bits, rows on the pool; any other bool matrix by the futures of the
// ranks' level sets on dense bits. Raises invalid_argument for a cycle.
std::vector<uint32_t> chain_ranks(const MatrixBase& c);

// A longest chain, in order: the first element of the largest rank, then at each step back the
// first (by index) predecessor one rank below.
std::vector<uint64_t> longest_chain(const MatrixBase& c);

}  // namespace pycauset
