# R2: the order layer (design record)

The architecture is `documentation/internals/Order Layer.md` (with its procedure, "Extending
it"); the work is GitHub issues #8-#14 (label `order layer`, milestone R2). This page keeps only
what neither holds: why it is built this way, the decisions, the evidence.

## 1. How it started

R2 moves causal sets off sprinkling-first code and onto coordinates (R2.md §0, the maintainer's
order of work). Two prototypes answered "are products faster from the points?": in 2D yes, by
far (a dominance sweep, O(n log n), 0.03x the stored pass); from 3D up no, per pass (every pair
is still tested: 6.1x the stored pass in RAM at n = 10^5 in 4D), though points win one-off work,
small n and sizes beyond the disk (documentation/dev/design/POINTS_VS_BITS.md). Adding the 4D case showed
the problem with the approach: each prototype was one cell of a representation x question table,
and the two prototypes already summed in a different order from the stored kernel, so the same
set gave slightly different numbers depending on how it was held. The maintainer (2026-12-13):

> "I don't want this to be hyper specific solutions ... think about how to build for the future
> in a manner that can be extended and built upon ... We are rewriting a fundamental part of
> this repo."

## 2. Decisions (maintainer)

- **2026-12-13, on the proposal (PR 7):** "I trust you on this one", accepting the four
  recommendations:
  1. Exact sums for products (fixed-point, §4), so every route gives the same answer, **subject
     to M1**: adopted if the real threaded kernel stays within about 1.3x of today's float64 pass
     on the in-RAM workloads; otherwise the fallback of §3 C comes back to the maintainer.
  2. Cost may choose the route where the answer cannot change. CLAUDE.md's rule now reads
     "Guesses (sampling, heuristics, cost estimates) may warn, never decide a value", with the
     order-layer exception stated; Adding Operations §5 has the same exception.
  3. Every causal set is read-only (an edit makes a new set from `c.C.copy()`), not only
     points-backed ones.
  4. Spaces written in Python build stored bits once, announced; fast spaces are C++.
- Same day, with it: the architecture must be "solidly documented ... in the internal
  documentation" and must "work together" with whatever replaces the dtype x structure x view
  machinery later (§5).
- **Earlier, 2026-12-13 (documentation/dev/design/CAUSAL_SETS_R2.md §6):** `st.sprinkle(n)` replaces
  `pc.causet(n=..., spacetime=...)`; user labels kept as `c.labels`; a sprinkled set stores its
  points, with stored bits as a derived value built when a many-pass job finishes sooner with
  them, announced, which the user can force or forbid.
- **2026-12-13, on M1's measurements (PR 15):** exact sums missed the 1.3x gate for float
  vectors (two digits a value: `C @ x` 1.1-1.4x, closures and blocks 1.5-2.3x, whole eigenvalue
  calls 1.5-1.7x). The maintainer chose exact sums for every product a caller asks for, and one
  digit a value (rounded, then summed exactly) for the iterative eigensolver's products and the
  check of its answers: eigenvalue calls at today's speed (1.0-1.06x), every route still
  identical. ("Doing eigenvalue calculations is one of the most important parts and something
  that we want to do quickly. So we cannot have big compromises on it.")

## 3. Alternatives considered

| | alternative | why not |
|---|---|---|
| A | every representation implements every question | N x M kernels that drift apart; the matrix engine's dtype x structure x view history in a new place |
| B | a `PointsCausalMatrix` special case in the matrix engine (CAUSAL_SETS_R2.md §4 as first written) | special-cases one representation everywhere the engine meets it; does not extend to links, 2-orders or edges; products only |
| C | a canonical summation order shared by all routes, float64 sums as today | no cost, but every shortcut that visits pairs in another order (2D sweep, cell tiles, GPU reductions) gives slightly different answers, so the planner could not switch routes by cost; kept as the fallback if M1 fails |
| D | always stored bits | the storage wall (R2.md §2): n = 10^6 is 62 GB; 2D products are 30x slower than the sweep |
| E | always points, never stored bits | 4D many-pass work (eigensolvers) ~4.5x slower end to end than bits teed once (POINTS_VS_BITS.md) |

The chosen design (the reference page) is A's opposite: a narrow waist (tiles), one consumer per
question, capabilities for shortcuts, and exact arithmetic so that representation and route are
questions of speed only.

## 4. Exact sums

The scheme (the fewest int64 digits that hold a column exactly, at most three, one rounding at the end; one digit inside the eigensolvers) is in the reference, "Compute domains". The toy numbers below assumed two fixed parts of 31 bits; M1's measurements are on PR 15.

**Checked numerically** (a throwaway script, 300 random trials with values spread over 600
decades, n up to 3,000, random subsets summed in two orders): the split was exact every time,
the two orders gave the same integers, and every output was within n 2^(E−62) plus half an ulp of
the exact rational sum of the unrounded inputs (worst error 3.8e-18 of n max|x|).

**Cost, measured on a toy** of the stored kernel's innermost loop (`benchmarks/exact_sums_pass.cpp`;
one thread, GCC -O3, AVX2, a noisy 4-core VM, n = 12,000 to 30,000, three to four runs each):

| vectors per pass (w) | relation density 5% | 30% |
|---|---|---|
| 1 | 1.0x to 1.15x the float64 pass | 1.0x to 1.2x |
| 4 (the eigensolvers' block) | 1.1x to 1.7x (one run 2.7x) | 1.4x to 2.1x |

At w = 8 the toy ran 3x to 4.7x slower, which looks like GCC failing to vectorise 16 int64 lanes
rather than a real cost. Out of core the stored pass waits on the disk, so the adds should be
free there; points passes spend most of their time in the pair test (0.8 ns per pair in 4D
against 0.2 to 0.3 ns of adds per pair at 5% density). The real price is in-RAM eigensolves on
stored bits, up to about 2x per pass in the toy. M1 measures the threaded kernel at every width.

Implementation pitfalls (rounding once, subnormals, per-column scales): issue #8.

**What it buys:** one products kernel for stored bits, points, the 2D sweep, cell tiles and a
GPU, with identical answers; a planner that may choose by cost; exact equality tests between
routes, which replace most NumPy comparisons in this area (the maintainer's question in R2.md
§4); and the stored pass's "range boundaries fixed by the matrix" stops being a correctness
constraint (it stays where it saves memory traffic).

## 5. How it fits the dtype x structure x view work

**The R1 problem, restated.** Every operation was made fast and correct cell by cell: dtype (16)
x structure (about 10 classes) x view (factor, transposition, conjugation, window) x storage (RAM,
file) x lazy forms, with NumPy's corner semantics on top. The normaliser (NORMALISER.md) and the
two tiers (TIERS.md) already cut it down: a kernel states a contract and the normaliser brings
operands to it; storage-tier dtypes compute in a compute dtype and convert back. R2.md §3.2 asks
for a dedicated redesign later; the maintainer's requirement here is that the order layer must
work together with it, whatever it becomes.

**How the order layer is cut.** Each axis of the cell table has one owner and one test:

| axis | owner in the order layer | tested by |
|---|---|---|
| dtype | the edge: result dtype from the engine's rules; lift into a compute domain (bits, count, fixed); lower once | the edge tests, once per dtype, independent of families |
| structure / representation | the producer: tiles | conformance against the scalar definition |
| view | at the edge and the producer: transposition picks gather or scatter (C^T x is the scatter), a window clips tiles, a factor or conjugation is applied at lowering by the view rule | the edge and producer tests |
| storage (RAM, file) | the producer's reads (explicit reads out of core) | the out-of-core workloads |
| operation | the family: one kernel per domain | routes equality and the oracle |

So the cases to test add up rather than multiply, and no kernel exists per dtype.

**The three seams to the matrix engine** (all that couples the two, and all a dtype redesign must
keep):
1. The result dtype of an operation on `c.C` comes from the engine's rules (`promotion::resolve`,
   value bounds), decided at the entry before a family runs. The order layer has no dtype rules.
2. Inputs are read through the engine's readers (`read_rows` today), so any structure, view and
   storage-tier dtype of the operand is handled where it is handled for every other kernel.
3. Every operation on `c.C` that is not a family materialises stored bits, an ordinary
   `TriangularMatrix<bool>`, through `BitView::materialized_copy`, and the matrix engine takes it
   from there with whatever dtype machinery it has.

**What the dtype redesign may change freely:** promotion rules, value bounds, the tiers, the
readers' internals, the normaliser, the atlas. None of these is re-implemented in the order layer.

**What the dtype redesign may reuse from it** (offered, not imposed): the same three-part cut for
matrices, with structure-and-view producers making tiles in a compute dtype (the normaliser's
`rows_operand` and the bulk reads of `math/TileRead.hpp` are already a start), one kernel per family per compute
domain, and the dtype only at the edge. That is the tiers rule (compute in c(s), convert back)
generalised from six storage dtypes to all of them. Where exact arithmetic is cheap (integers,
0/1 products) the redesign can also make answers route-independent; where it is not (dense float
products through BLAS, LAPACK), it keeps a fixed route per class, dtype and view, as today. The
order layer does not depend on the redesign taking this shape: it holds with the "plain values"
direction of R2.md §3.2 too, since seam 2 is then simply "read as int64 or float64".

**The atlas.** `RelationMatrix` joins the atlas as a bool structure (one row per representation).
Its cells are of two kinds by construction: the families (proven by the order layer's own
suites) and "materialise, then the matrix engine" (proven by the matrix engine's cells). It adds
rows, not a new dimension.

## 6. Measurements behind the planner, and what it would decide

From POINTS_VS_BITS.md (4-core VM; the maintainer's PC is faster per pass in both routes):

| case | from points | from stored bits | the planner would pick |
|---|---|---|---|
| 2D, any n | sweep, 0.03x a stored pass | stored pass | points (sweep) |
| 4D, n = 10^5, in RAM, one product | 2.27 s a pass | 0.37 s a pass, after a 1.47 s sprinkle into bits | points (no bits to build) |
| 4D, n = 3 x 10^5, from disk, top-10 eigenvalues | ~400 s | 32 s to write the bits + 55 s | stored bits, teed on the first pass, announced (~4.5x sooner) |
| 4D, larger than the disk | the only route | impossible | points, announced as slow |
| Schwarzschild | 13,000 to 56,000 ns a pair | one build | stored bits at sprinkle time |

Cell tiles (M6) enter these decisions only once measured. They are the route that could make 4D
from points beat stored bits per pass: with exact sums the pairs no longer have to be visited in
time order, so points can be grouped by place and whole groups decided by box bounds. A rough
estimate (undecided fraction of order h, the cell size, about n^(−1/4) m^(1/4) for m points per
cell) says a few times fewer pair tests at n = 10^6; this is a hypothesis to measure, and the
design does not depend on it.

### Cell pruning, measured (M6, #13, 2026-12-14)

A prototype (`benchmarks/cell_pruning_4d.cpp`): `C x` over 4D diamond points by a dual-tree walk
over kd cells (leaves of m points; pairs of cells decided by box bounds as empty, full or mixed;
mixed leaf pairs tested pair by pair, scalar code), checked equal to the plain pair test. 4-core
VM, int64 sums, one vector:

| n | pairs tested (m = 32) | decided full | dual-tree walk | engine, rows from points | engine, stored bits |
|---|---|---|---|---|---|
| 50,000 | 21% | 0.7% | 0.23 s | 0.25 s | 0.045 s |
| 200,000 | 13.5% | 2.2% | 2.3 s | 6.4 s | 0.73 s |

Leaves of 16 test fewer pairs (16% at 50,000) but cost more in bookkeeping; 32-64 is best. Almost
every pruned pair is pruned as *empty*: full cells are rare, so the gain is "test only pairs near
the cone", not "add whole blocks". The walk scales as about n^1.66 (the untested fraction falls
like n^-0.3), stored bits as n^2.

**Reading.** In RAM, stored bits stay 3x faster at 200,000; with the leaf tests vectorised like
the engine's row test (2-2.5x faster than this scalar loop) the walk would cross a stored pass
near n ~ 10^6, which is about where the bits leave RAM (62.5 GB). So cell pruning is a route for
sets beyond memory or disk: there it would replace rows made from points (about 3x faster at
200,000, more as n grows), not stored bits. Not built into the engine yet: a vectorised leaf
test, the proven box margin (the space's `box_relation`) and a cell-tile producer are the work;
the planner would choose it only where bits cannot be built.

## 7. Work, risks, open questions

- The work: #8 (M1, exact sums; the gate for decision 1) -> #9 (M2, the waist) -> #10 (M3,
  points and spaces) -> #11 (M4, causal sets on relations) -> #12 (M5, remaining families);
  #13 (M6, cell pruning, a measurement) and #14 (M7, more spaces) after #10.
- What would change the design: a space whose row test cannot match its pair test (the row
  test becomes the definition); 4D links dense enough that edges cost more than bits (reduction
  produces stored bits instead).
- Open, none blocking: per-tile fill summaries for stored bits (only if measured to pay); how
  much of a links relation to save; the names of the policy and plan-inspection calls (M4's API
  review); the GPU stack (R2.md §5).
