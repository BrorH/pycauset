#pragma once
// The order layer's families (documentation/internals/Order Layer.md, "Families"): one kernel
// each, consuming a Relation's tiles. Values never depend on the route, the tiling or the thread
// count (invariant 3): products sum exactly (math/ExactSum.hpp), counts, ranks and links are
// integers.
#include <cstdint>
#include <memory>
#include <vector>

#include "pycauset/core/MemoryPlan.hpp"
#include "pycauset/math/ExactSum.hpp"
#include "pycauset/order/Relation.hpp"

namespace pycauset {
template <typename T>
class TriangularMatrix;
}

namespace pycauset::order {

class Edges;

// ---- the plan every family makes first (core/MemoryPlan.hpp; the order layer's entry_plan) -------
// On the calling thread, before the family's first allocation: the relation's storage (stored bits,
// Relation::storage(); none for points and lists, which are in RAM) as the operand, read `passes`
// times, and a result of `result` bytes (a new causal matrix: triangle_bytes(n); 0 for counts,
// ranks and lists). The operand's residency, the result's place and its disk-room check (a file
// past the memory) are then the plan's, decided once for the call. The trivial plan when nothing
// is past budget::kSmallBytes, as entry_plan's. A family called inside another operation's plan
// (an eigensolver's products) nests in it.
core::Plan family_plan(const Relation& in, uint64_t result, double passes = 1.0);
core::Plan family_plan(const Relation& a, const Relation& b, uint64_t result, double passes = 1.0);
core::Plan family_plan(uint64_t result);  // a family reading no relation (percolation)
// The buffers of a pass whose rows are made, a piece of about `piece` bytes of layout L in each source (whole rows, up to a
// family's block of them), granted while the plan lives.
core::Plan made_pieces_plan(const BitRows& L, uint64_t piece);
// The bytes of a new n x n causal matrix (stored bits, a strict upper triangle).
uint64_t triangle_bytes(uint64_t n);

// ---- the ranges a family's workers read (each its own range of the pass, front to back) ---------
// Boundaries cut[0] = 0 < ... < cut.back() = rows of up to `parts` contiguous row ranges of about
// equal weight (weight(i, rows) of row i; none: its stored bytes). On a pass with explicit reads
// each range but the last holds at least a scan piece of stored bytes (io::kScanPieceBytes): a
// range is read on its own, rounded out to whole sectors at both ends, and ranges of a few KB read
// the file twice (the relation count at n = 4097: 256 ranges of ~4 KB, 1.98 reads; PR 782's read
// check). In memory any size (a compute-bound family keeps its threads busy).
std::vector<uint64_t> row_ranges(const RowPass& pass, const BitRows& b, uint64_t parts,
                                 double (*weight)(uint64_t i, uint64_t rows) = nullptr);

// ---- products (any order): src/order/families/Products.cpp ----------------------------------------
// y = M x (transposed = false: the gather over rows) or M^T x (true: the scatter), for w real
// columns x (row-major: x[k * w + c]; nx = M's cols, or its rows when transposed), each output
// the sum of the selected values summed exactly and rounded once. Every x is finite (the
// entries' non-finite rule adds those terms; std::invalid_argument otherwise). T: double or float.
//
// max_parts: exact::kMaxParts for exact sums (every product a caller asks for), or
// exact::kOneDigit, which rounds each value to one digit of its column (about 13 significant
// digits against the column's largest value at n = 10^5, 11 at 10^7) and runs as fast as plain
// double sums: the eigensolvers' products only (matrix_block_multiply with BlockSums::OneDigit),
// whose vectors are normalized (CpuBlockKrylov.cpp bounds the effect). Both are route-independent.
template <typename T>
void product(const Relation& m, bool transposed, const double* x, uint64_t w, T* y,
             int max_parts = exact::kMaxParts);

// y = M x + sign M^T x (a square M; sign +-1) for w real columns, rounded once: the closures
// C +- C^T, from one pass over the bits. max_parts as for product.
void closure_product(const Relation& m, int sign, const double* x, uint64_t w, double* y,
                     int max_parts = exact::kMaxParts);

// y = M x or M^T x for one integer vector, exact; std::overflow_error when an output does not fit
// I (int8 .. int64, uint8 .. uint32).
template <typename I>
void product_int(const Relation& m, bool transposed, const int64_t* x, I* y);

// ---- counts (any order): src/order/families/Counts.cpp ---------------------------------------------
// y = M x or M^T x for a bool vector x (nx bits, LSB first): counts of the selected relations,
// popcount(row_i & x) per row or bit-sliced column counters over resident rows; for rows made on
// demand, the products family's row pass over x as 0 / 1 integers. y: ny int64 counts.
void count_product(const Relation& m, bool transposed, const uint64_t* x, uint64_t nx, int64_t* y);

// The number of set bits (the relation count R of a causal order).
uint64_t relation_count(const Relation& m);

// ---- ranks (label order): src/order/families/Ranks.cpp ---------------------------------------------
// rank[j]: the length of the longest chain ending at j (1 for a minimal element), for a strict
// upper triangle (natural labelling): pushed in label order, a rank final before it pushes.
std::vector<uint32_t> chain_ranks(const Relation& m);

// ---- reduction (rows on demand): src/order/families/Reduction.cpp ----------------------------------
// The links (transitive reduction) of a transitively closed strict upper triangle, as an edges
// relation (Edges.hpp): (i, j) is a link iff i precedes j and no k with i < k < j between them.
// Raises std::invalid_argument when the order is not transitive (a by-product of the walk).
std::shared_ptr<const Edges> links(const Relation& m);
// The same links from a shortcut that reads no rows (a dominance chart's sweep), or null where
// none applies: links() tries it first; a caller that would build the bits for the walk asks first.
std::shared_ptr<const Edges> links_without_rows(const Relation& m);
// The same links for a relation that makes its rows on demand and has a probe (points, any
// dimension), with no stored bits: each row made once, the cover asked of the pair test; null
// otherwise. links() takes it rather than the rows on demand; the planner (CausalMatrix.cpp)
// takes it rather than building the bits from kProbeLinksFrom elements.
std::shared_ptr<const Edges> links_by_probe(const Relation& m);
// Measured (benchmarks/links_large.py): against bits built and walked, the probe is level at
// n = 50,000 in 4D and 2.5x faster (5x less memory) at 200,000; in 3D slower to n ~ 10^5, 1.5x
// faster at 200,000. 2D sets use their chart.
inline constexpr uint64_t kProbeLinksFrom = uint64_t{1} << 16;

// ---- intervals (rows and columns): src/order/families/Intervals.cpp -----------------------------
// For every related pair i < j of a strict upper triangle, the interval size |I(i, j)|: the k with
// i precedes k precedes j. abundances[k] counts the pairs of size k, for k = 0 .. kmax (kmax
// clamped to n - 2; pairs above kmax are not counted); layers[k], k < `layers` (at most kmax + 1),
// the pairs of size k as an edges relation (layer 0: the links, for a transitive order).
struct IntervalCounts {
    std::vector<uint64_t> abundances;
    std::vector<std::shared_ptr<const Edges>> layers;
};
IntervalCounts intervals(const Relation& m, uint64_t kmax, uint64_t layers);

// ---- restriction: src/order/families/Restriction.cpp ---------------------------------------------
// The sub-order on the elements idx (strictly increasing, so natural labelling is kept) as stored
// bits: bit (a, b) of the result is bit (idx[a], idx[b]) of the relation.
std::unique_ptr<TriangularMatrix<bool>> restriction(const Relation& m, const std::vector<uint64_t>& idx);
// One element's line of a strict upper triangle as n bools: its future (row i) or its past (column i),
// O(n), by one row or n pair tests (a representation without its bits builds none).
void line(const Relation& m, uint64_t i, bool column, bool* y);

// ---- closure (rows back to front): src/order/families/Closure.cpp ----------------------------------
// The transitive closure of a strict upper triangle of direct relations (natural labelling), as
// stored bits: row i is its direct successors and their rows, ORing only successors not already
// reached (about links x n / 64 words).
std::unique_ptr<TriangularMatrix<bool>> closure(const Relation& direct);

// Transitive percolation (the random graph order): every pair i < j of n elements is direct with
// probability p (rounded down to a multiple of 2^-64), independently, then closed as `closure`.
// Pair (i, j)'s draw is a pure function of (key, i, j) (SplitMix64, integer arithmetic only), so
// a key gives the same order on every machine and for every schedule.
std::unique_ptr<TriangularMatrix<bool>> percolation(uint64_t n, double p, uint64_t key);

// ---- paths (A's rows in order, B's on demand): src/order/families/Paths.cpp --------------------------
// The path counts A B of two strict upper triangles of one size (C @ C of a causal order: for a
// related pair the interval size), into out (a strict upper triangle of O = int8 / int16 / int32,
// the dtype the entry chose by value bounds: a count is at most n - 2), each row written once.
// The matrix product's entry (CpuMatmul.cpp) asks relation_of for both operands: points, lists or
// stored bits, so a points-backed set builds no bits unless the planner's rows-on-demand rule does.
template <typename O>
void path_counts(const Relation& a, const Relation& b, TriangularMatrix<O>& out);

// ---- materialise (any order: rows written in place): src/order/families/Materialise.cpp ----------
// The relation as stored bits (a strict upper triangle in natural labelling): its row blocks
// copied into a new TriangularMatrix<bool> (RAM or a file by size, as any new matrix). Ranges of
// rows in parallel, each from its own source: points run their row tests in parallel too.
std::unique_ptr<TriangularMatrix<bool>> materialise(const Relation& m);

}  // namespace pycauset::order
