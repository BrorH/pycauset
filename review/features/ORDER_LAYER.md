# R2: the order layer (design record)

The architecture itself, as a reference, is `documentation/internals/Order Layer.md`; the
procedure for changing it is `documentation/project/protocols/Adding to the Order Layer.md`.
This page is the record behind them: the question that started it, the decisions, the
alternatives that were rejected and why, the measurements, how it fits the dtype work, and the
migration plan. When the reference and this page disagree, the reference is updated by a
decision recorded here.

Status: designed, decisions taken (§2); nothing built beyond the prototypes (PR 4: the 2D sweep
and the `BlockOperator` seam; PR 6: the 3D+ points operator and POINTS_VS_BITS.md). Work starts
with M1 (§7).

## 1. How it started

R2 moves causal sets off sprinkling-first code and onto coordinates (R2.md §0, the maintainer's
order of work). Two prototypes answered "are products faster from the points?": in 2D yes, by
far (a dominance sweep, O(n log n), 0.03x the stored pass); from 3D up no, per pass (every pair
is still tested: 6.1x the stored pass in RAM at n = 10^5 in 4D), though points win one-off work,
small n and sizes beyond the disk (review/features/POINTS_VS_BITS.md). Adding the 4D case showed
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
- **Earlier, 2026-12-13 (review/features/CAUSAL_SETS_R2.md §6):** `st.sprinkle(n)` replaces
  `pc.causet(n=..., spacetime=...)`; user labels kept as `c.labels`; a sprinkled set stores its
  points, with stored bits as a derived value built when a many-pass job finishes sooner with
  them, announced, which the user can force or forbid.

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

**The scheme.** For each column of X: E with max|x| < 2^E; scale by 2^(31−E); split each value
into hi = trunc(x 2^(31−E)) and lo = trunc((x 2^(31−E) − hi) 2^31), both below 2^31 in
magnitude; the remainder (below 2^(E−62)) is dropped. Every step is exact in float64. Sums of up
to 2^31 parts fit in int64 with no rounding, so any order gives the same integers. The output
S = hi_sum 2^31 + lo_sum is exact in int128 and is converted to the result dtype once.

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

**Pitfalls for the implementation:**
- Lowering must round once, directly to the target type. `pycauset::int128` converts to double
  with one correct rounding (`to_double_unsigned`), but its float conversion goes through double,
  which rounds twice; float32 results need their own conversion. A result in the subnormal range
  must not be rounded and then scaled.
- A column whose largest value is 0 needs no pass; non-finite values are counted separately
  (count domain) and only when present, picked once per call.
- The scale is per column: a block's columns differ in magnitude (Krylov vectors).
- Integer vectors keep the count domain (today's `bit_matvec`: exact int64 with an int128 retry).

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

## 7. Migration, each step shippable

Each step is its own PR into r2, with the suites green and the workloads as the speed gate.

| step | content | deletes or replaces | gate |
|---|---|---|---|
| M1 | exact sums in today's stored pass (`bit_rows_pass`, `bit_gather`, `bit_scatter`, the closures' block products); `math/ExactSum.hpp` | float64 accumulation in bit products | threaded timing at w = 1, 4, 8, 16, in RAM and out of core; decision 1's 1.3x |
| M2 | `Relation`, row-block tiles, the stored-bits producer; products and counts families; ranks and reduction moved onto tiles | `bit_rows_pass` becomes the products consumer plus a schedule; `CausalMatrix.cpp`'s kernels become families | values identical to M1; no workload slower |
| M3 | spaces (the contract on `CausalSpacetime`), the conformance suite, the points producer (PR 6's bits-then-tiles code, sorted on the way in), the 2D dominance shortcuts (PR 4's sweep, now exact) | `CoordinateOperator.*` prototypes | routes equality: points equal stored bits bit for bit |
| M4 | `RelationMatrix`, `BitView` and closures over relations, `st.sprinkle` returning a points-backed set, points saved and loaded, `c.labels`, the planner's first rules, announcements, policy, the last plan | `CausalSet` holding a `TriangularMatrix<bool>`; `_unchanged()`; the paused branch claude/r2-points-causet is redone here | suites green (its 10 failing tests were symptoms of bolting points onto a bits-shaped class) |
| M5 | intervals, restriction, links as an edges relation, the 4D Pauli-Jordan over links | the Python-side link handling in `_pauli_jordan_of` | routes equality; workloads |
| M6 | box bounds for Minkowski and periodic spaces, the cell producer, fills in the consumers | nothing | measured against stored bits in 4D; adopted by the planner only where faster |
| M7 | more spaces from experimental/physics (de Sitter and FLRW by their conformal chart, the cylinder, anti-de Sitter), k-orders; later a GPU producer and consumer pair | the parked Python spacetimes, as each is ported | conformance; workloads |

`pc.causet(n=..., spacetime=...)` is removed with M4, after R1's docs land on main (250 uses in
71 files, most in documentation).

## 8. Risks, and what would change the design

- **M1 costs more than 1.3x in RAM.** Then decision 1 goes back to the maintainer with the
  measurements; the fallback (§3 C) keeps the waist and the families but restricts route
  switching to routes that share one summation order.
- **Row blocks add overhead to the stored pass.** The stored producer must hand out pointers
  into the storage, as `BitRows` does today; M2's gate is "no workload slower".
- **A space's row test cannot match its pair test bit for bit** (vector and scalar code rounding
  differently). Then the row test is the definition and the scalar test is generated from it;
  conformance catches the mismatch either way.
- **Cell pruning does not pay in 4D.** Nothing else depends on it.
- **Links in 4D are dense enough that edges cost more than bits.** The reduction family can
  produce stored bits instead; the representation choice is the planner's.

## 9. Open questions (none blocks M1 to M4)

- Whether stored bits should keep per-tile fill summaries (only if a measurement shows a win in
  natural labelling, where tiles of one time slab span the whole space).
- How much of a derived links relation to save in a file.
- The names of the user-facing policy and inspection calls (`bits=` policy, forcing a route,
  reading the last plan): decided with M4's API review.
- The first GPU vendor stack (R2.md §5).

## Appendix: today's CausalSet methods and their families

| method | family / part |
|---|---|
| `c.C`, `c.causal_matrix` | `RelationMatrix` of the relation |
| `c.L`, `links()` | reduction (an edges relation, or stored bits) |
| `past(x)`, `future(x)` | one column or row block |
| `interval(x, y)` | rows and columns, or restriction for the set itself |
| `is_chain`, `is_antichain` | pair queries |
| `longest_chain()`, `layers()` | ranks |
| `relation_fraction()`, `myrheim_meyer_dimension()` | counts |
| `pauli_jordan()` | products over C ± C^T (2D) or over the links (4D) |
| `coordinates()`, `plot_embedding()`, `plot_hasse()` | the embedding (and links) |
| `plot_causal_matrix()` | materialise for small sets |
| `save()`, `load()`, pickling | the representation's payload |
| `validate()` | not needed for relations made by the layer (strict and natural by construction); kept for user-given matrices at input |
