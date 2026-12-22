// Causal-matrix kernels on the packed bits (a causal matrix is TriangularMatrix<bool>,
// strictly upper triangular).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "pycauset/matrix/TriangularBitMatrix.hpp"

namespace pycauset {

// Link matrix (transitive reduction) of a transitively closed causal matrix: (i, j) is a link
// iff C_ij and no k with C_ik and C_kj. Bit kernel, ~(#links) * n/64 word ORs per row.
std::unique_ptr<MatrixBase> transitive_reduction(const TriangularMatrix<bool>& c);

// Interval abundances of a causal matrix (strict upper bool triangle): counts[k], k = 0 .. kmax
// (clamped to n - 2), the related pairs with k elements between them; and the layer relations
// k = 0 .. layers - 1 (the pairs with exactly k between them; layer 0 is the links), each a
// read-only bool triangle over an edges relation.
std::pair<std::vector<uint64_t>, std::vector<std::unique_ptr<MatrixBase>>> interval_counts(
    const TriangularMatrix<bool>& c, uint64_t kmax, uint64_t layers);

// rank[j]: the length of the longest chain ending at j (1 for a minimal element), of the strict
// order a bool causal matrix holds, in any labelling. A causal triangle (time-labelled) by an
// in-order push over its bits, rows on the pool; any other bool matrix by the futures of the
// ranks' level sets on dense bits. Raises invalid_argument for a cycle.
std::vector<uint32_t> chain_ranks(const MatrixBase& c);

// A longest chain, in order: the first element of the largest rank, then at each step back the
// first (by index) predecessor one rank below.
std::vector<uint64_t> longest_chain(const MatrixBase& c);

// A natural labelling of the strict relation a bool matrix b holds (a DenseMatrix<bool> or
// TriangularMatrix<bool>, a view of one written out first; a zero diagonal): `labels` lists the elements in an order
// where every relation goes forward (a topological order; among the elements free to come next,
// the smallest index first, so a matrix already in natural labelling keeps its order), and
// `matrix` is b relabelled, C(a, c) = b(labels[a], labels[c]): a strictly upper triangle.
// O(n^2 / 64 + relations). std::invalid_argument naming a cycle when b holds one (no labelling
// is natural); transitivity is not checked.
struct NaturalLabelling {
    std::unique_ptr<TriangularMatrix<bool>> matrix;
    std::vector<uint64_t> labels;
};
NaturalLabelling natural_labelling(const MatrixBase& b);

}  // namespace pycauset
