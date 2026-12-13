# R2: the order layer (architecture proposal, for review)

Status: proposal. Nothing here is built except the prototypes it learns from (PR 4: the 2D
sweep; PR 6: the 3D+ points operator and review/features/POINTS_VS_BITS.md). The maintainer
decides; §10 lists the decisions. It supersedes the engine half of
review/features/CAUSAL_SETS_R2.md (§4 and §5 there). The user-facing half (st.sprinkle,
c.labels, natural labelling) stands.

> "I don't want this to be hyper specific solutions ... think about how to build for the future
> in a manner that can be extended and built upon ... We are rewriting a fundamental part of
> this repo." (maintainer, 2026-12-13)

## 0. The problem in one paragraph

A causal set can be held in several ways: points in a spacetime, a bit matrix, two
permutations, a list of links. It must answer many questions: products for the eigensolvers,
past and future sizes, relation counts, chains and layers, links, intervals and their sizes.
Written naively, every representation implements every question. That is a table of N x M
kernels that grows in both directions and drifts apart, the same trap the matrix engine fell
into with dtype x structure x view (R2.md §3.2). The prototypes so far are two cells of that
table (2D points x products, 4D points x products), and they already sum in a different order
from the stored kernel, so the same set gives slightly different numbers depending on how it is
held. This proposal replaces the table with a narrow waist: representations make one thing,
questions consume that one thing, and a few deliberate shortcuts are allowed where they change
the complexity, under rules that keep every answer the same.

## 1. Words used here

| word | meaning |
|---|---|
| **relation** | a strict relation on elements 0 .. n-1 with i R j only for i < j (natural labelling). A causal order is a transitive relation. Its links are another relation on the same elements. |
| **representation** | how a relation is held: coordinates in a space, stored bits, or a list of edges. |
| **tile** | the waist: the bits of the relation for a group of rows against a group of columns. |
| **family** | a group of questions answered by one kernel that consumes tiles (products, counts, ranks, ...). |
| **route** | one way to answer a family's question for one representation: the generic tile route, or a shortcut. |
| **planner** | the code that picks the route (and whether to build a derived value first) for each call. |

## 2. Principles

1. **One definition per representation.** Each representation has a scalar reference for "does
   i precede j": the space's pair test on two stored points, one stored bit, one edge lookup.
   Every fast form (a vectorised row test, a sweep, a GPU kernel) must give exactly that
   answer, and a shared conformance suite checks it. This is ViewValue.hpp's rule applied to
   orders.
2. **A narrow waist.** Every representation can produce tiles. Every family has one generic
   kernel that consumes tiles. Adding a representation is one producer and every family works.
   Adding a family is one consumer and every representation works: N + M, not N x M.
3. **Answers do not depend on the route.** Every family's arithmetic is associative and exact:
   integers for counts, ranks and links, and exact fixed-point sums for products with float
   vectors (§6). So a value depends on the relation and the inputs only, never on the
   representation, the tile order, the thread count, the machine, a GPU, or a planner decision.
   This one property is what lets everything else be extended freely.
4. **Shortcuts are optional, bounded and proven.** A representation may offer a capability (a 2D
   dominance chart, conservative box bounds) that a family can use for a faster route. A
   shortcut exists only where it changes the complexity (n log n instead of n^2, or skipping most
   pairs), never for constant factors. CI checks its answer against the generic route for exact
   equality.
5. **Relations are immutable.** A causal set never changes its order. An edit makes a new set.
   Derived values (bits of a points set, its links, a cell index) are computed at most once and
   held in the derived-value cache (DerivedCache.hpp), which never needs invalidating here.
6. **Decisions are visible and overridable.** The planner announces anything that allocates
   large memory or disk or will take long. The user can force or forbid each choice, and can ask
   what ran (`c.explain()`, §7).

## 3. The pieces

```
 Python      CausalSet: labels, embedding (space + coordinates), seed, user API
               |  c.C, c.L are read-only matrix views of relations (§8)
 ------------- | ----------------------------------------------------------------
 engine      Relation (immutable, natural labels, has a derived-value cache)
               |-- representation ----------> producer: pair(i, j), tiles, capabilities
               |      embedded points (in a Space)       \
               |      stored bits (RAM or file)            > §4
               |      edges (sparse lists)                /
               |
             planner: family call -> route (+ maybe "build bits first") (§7)
               |
             families (consumers): products, counts, ranks, reduction, materialise,
                                   intervals, restriction (§5)
 ------------- | ----------------------------------------------------------------
             Space (the extension point for physics): pair test, sampling, time key,
                   optional box bounds, optional dominance chart (§4.1)
```

### 3.1 The tile (the waist)

A tile is the relation's bits for a group of rows against a group of columns, in one of two
forms, picked once per call as a template argument of the consumer's innermost loop (the
CompareKernels pattern):

- **Row block:** rows r0 .. r1-1 in label order, each row as the words of the triangle layout
  that stored bits already use (row i's bit 0 is column i + 1, `first(i)`, `nbits(i)`,
  `words(i)`, as `BitRows` in CpuSolverMatvec.cpp), clipped to a column window. For stored bits
  this is a pointer into the storage: no copy, so today's stored pass loses nothing. For points
  it is a scratch buffer the row test fills (PoolScratch, per thread).
- **Cell tile:** an arbitrary list of rows against an arbitrary list of columns, with a fill
  flag: empty, full, or mixed (with bits). Only families whose sums commute accept these (§5).
  This is how a producer that groups points by place, not by time, skips most pairs (§4.1).

Every producer must make row blocks. Cell tiles are optional. A fill flag is a promise: "empty"
means no bit is set, "full" means every bit is set. Consumers skip empty tiles and add a block sum
for full ones (one sum of the rows' x, added to every column), which with exact sums (§6) gives
the same value as adding bit by bit.

Families also say which schedule they need:

- **any order** (commutative): products, counts, row and column sums. Row blocks or cell tiles,
  any order, any thread split.
- **label order** (a sweep through a linear extension): ranks, longest chain, layers,
  materialising bits. Row blocks only, front to back, with the earlier rows done.
- **rows and columns** (row i against column j): transitive reduction and interval sizes, which
  need C's rows and C^T's rows. Points make columns as cheaply as rows (the pair test is
  symmetric in cost); stored bits need the transposed bits as a derived value, or a row-only
  formulation of the family.

## 4. Representations

| kind | holds | pair(i, j) | tiles | capabilities | payload in the file |
|---|---|---|---|---|---|
| **embedded points** | n x d float64 in natural order, the Space, its parameters, the seed | the Space's pair test | row test per block (Space.row_test); cell tiles if the Space has box bounds | from the Space: dominance chart (2D sweeps), box bounds (pruning) | the points, the Space's name and parameters, the seed |
| **stored bits** | the strict upper triangle, n^2 / 16 bytes, in RAM or a file | one bit | pointers into the storage; read ahead out of core (EXPLICIT_READS.md) | none needed; per-tile fill summaries later if they pay | today's bit payload |
| **edges** | sorted adjacency lists (CSR), for sparse relations such as links or data posets | a binary search | rows expanded from the lists | sparse rows (counts and products in O(edges)) | the lists |

Notes:
- **Permutations are points.** A 2-order is points in the dominance space of R^2 (i before j
  when both coordinates are smaller); a k-order (dimension-k posets) is points in R^k under the
  same test. A chain is a 1-order. So random 2-orders, product orders and the 2D light-cone form
  all share one representation and one sweep. No separate "permutations" kind.
- **An embedding is not a representation.** Any set can carry coordinates (for plots,
  `c.coordinates()`, the field code) whatever holds its relation. A Schwarzschild sprinkle keeps
  its points as an embedding and its relation as stored bits, computed once, because its pair
  test has no closed form (POINTS_VS_BITS.md: 13,000 to 56,000 ns per pair).
- **Natural labelling is applied on the way in**, once: points are sorted by the Space's time
  key (stable), a matrix or a poset string is topologically sorted, and the set keeps the map
  to the user's labels (`c.labels`). The engine never sees another labelling. The prototype's
  `order_` / `rank_` arrays (PR 6) go away.

### 4.1 Spaces: the extension point for physics

A Space is what a physicist adds to get a new kind of sprinkle. The contract:

| | what | why |
|---|---|---|
| required | `dimension`, `volume`, `sample(rng, n)` (with its volume element) | sprinkling at a density |
| required | `precedes(u, v)`: the scalar pair test on stored float64 coordinates | the definition (principle 1) |
| required | a time key: a coordinate or function with `precedes(u, v)` implying `key(u) < key(v)` in floating point; best written into the test itself (Minkowski's starts with dt > 0) | natural labelling by a sort, and only j > i is ever tested |
| required (has a slow default) | `row_test(points, i, j0, j1, bits)`: the pair test for one row against a column range, vectorised | the row producer; the default loops `precedes` and is correct but slow |
| optional | `box_relation(box_a, box_b)` -> empty / full / unknown: conservative, with a margin for the rounding of the pair test ("unknown" is always allowed) | cell tiles: whole groups of pairs decided without testing them |
| optional | a dominance chart: two null coordinates in which the relation is "both larger" | 2D sweeps, O(n log n) |
| optional | a chart in which the relation is Minkowski's (conformally flat spaces: de Sitter in conformal time, FLRW) | points are stored in that chart and Minkowski's row test, box bounds and sweeps are reused; `c.coordinates()` maps back for the user |
| declared | the pair test's cost (ns per pair, measured by the conformance suite on the build machine) | the planner (§7) |

The conformance suite runs every Space through the same tests: `row_test` equals `precedes` bit
for bit on random and near-null pairs, box bounds are never wrong, the time key holds, sampling
is uniform in the volume element (fixed seeds, statistical bounds), and a save and load round
trip gives the same relation. A Space that passes needs no other test to work with every family.

Which spaces get which routes (from POINTS_VS_BITS.md and the parked library,
experimental/physics):

| space | pair test | capabilities | default holding |
|---|---|---|---|
| Minkowski diamond / box, 2D | light-cone form, two compares | dominance chart, box bounds | points |
| Minkowski, 3D+ | dt > 0 and dt^2 > dx^2, ~0.8 ns | box bounds | points (bits derived for many-pass work, §7) |
| de Sitter, FLRW (conformally flat) | Minkowski's in conformal time | Minkowski's | points |
| cylinder / periodic directions | the nearest image, ~1 ns | box bounds (with images) | points |
| dominance orders (2-orders, k-orders) | coordinate-wise, integers | dominance chart in 2D, box bounds | points |
| Schwarzschild, a generic metric | geodesics, 10^4+ ns | none | bits computed once, points kept as the embedding |

A Space written in Python (user code) is allowed: its row test is called once per row block with
the GIL held, which is slow, so its sprinkle computes stored bits once and announces it
(decision 4, §10). Fast spaces are C++.

## 5. Families

Each family is one consumer kernel over tiles, templated on the tile form and the vector width,
with an optional shortcut per capability.

| family | answers | schedule | generic route | shortcuts |
|---|---|---|---|---|
| **products** | C X, C^T X, (C +- C^T) X for n x w blocks (the eigensolvers, Pauli-Jordan, `c.C @ x`) | any order | gather and scatter per set bit, exact sums (§6) | 2D dominance chart: Fenwick sweep, O(n log n w); box bounds: cell tiles with empty and full skipped |
| **counts** | relation count, past and future sizes (row and column sums), the relation fraction | any order | popcounts | dominance chart: inversion counting, O(n log n); box bounds: full tiles counted without testing |
| **ranks** | longest chain, chain ranks, layers (antichains by height) | label order | rank_j = 1 + max over i before j of rank_i, row block by row block | dominance chart: patience sorting, O(n log n) |
| **reduction** | links (the transitive reduction), as a derived relation (edges) | rows and columns | i to j is a link when no k in future(i) is in past(j) | dominance chart: 2D sweeps for links |
| **materialise** | the stored bits of any relation (a derived value, or a save as bits) | label order | write the row blocks out | tee: written while another pass consumes the same tiles |
| **intervals** | interval sizes and their counts (the abundances N_k, Benincasa-Dowker layers L_k) | rows and columns | popcount(row_i & col_j) for related pairs | dominance chart: 2D range counting |
| **restriction** | a sub-order: an interval I(x, y), a past, any subset, as a new relation | per representation | the bits of the subset | points: the subset of the points (no bits at all) |

Products with the Pauli-Jordan operator in 4D (i a (L - L^T)) are products with the links
relation: the same family over the edges representation. A Benincasa-Dowker operator, a sum of
c_k L_k, is products with each layer relation, combined in a fixed order.

Integer families (counts, ranks, reduction, intervals) are exact whatever the order, so their
shortcuts agree with the generic route by construction. Products need §6.

## 6. Exact sums: why products can be summed in any order

A product with a 0/1 relation adds subsets of the input vector's values. In floating point the
result depends on the order of the adds, which is why today's stored kernel fixes its row ranges
"by the matrix, never the thread count", and why the 2D sweep and the 4D prototype give slightly
different numbers from the stored kernel for the same set.

The fix: before a pass, scale each column of X by a power of two from its largest finite
magnitude and split each value into two int64 parts of 31 bits (exact operations), so a value is
held to 62 bits below the column's largest value. Sums of up to 2^31 such parts fit in int64 with
no rounding at all, so they are exact and associative. Each output is converted to float64 (or
the output dtype) once at the end, from the exact integer sum. Infinities and nans are counted
per output (three more integer sums, only when X has any, picked once per call) and give IEEE's
answer. Integer vectors keep today's checked integer sums, which are already exact.

What it costs, measured (a toy of the stored kernel's innermost loop, one thread, GCC -O3, AVX2,
this 4-core VM, which is noisy; benchmarks/exact_sums_pass.cpp; n = 12,000 to 30,000, three to
four runs each):

| vectors per pass (w) | relation density 5% | 30% |
|---|---|---|
| 1 | 1.0x to 1.15x the float64 pass | 1.0x to 1.2x |
| 4 (the eigensolvers' block) | 1.1x to 1.7x (one run 2.7x) | 1.4x to 2.1x |

At w = 8 the toy ran 3x to 4.7x slower, which looks like GCC failing to vectorise 16 int64 lanes
in the toy rather than a real cost; M1 measures the real kernel, threaded, at every width.

Out of core the stored pass waits on the disk, so the extra adds are free there. Points passes
spend most of their time in the pair test (0.8 ns per pair in 4D against about 0.2 to 0.3 ns per
pair of adds at 5% density), so they notice less. In RAM an eigensolver pass over stored bits may
get up to about 2x slower; that is the real price of this design, and the threaded kernel has to
be measured before it is adopted (step M1, §9).

Accuracy: each term is cut to 62 bits below the largest value, so the error of an output is at
most n 2^-62 max|x| before the final rounding (2^-42 max|x| at n = 10^6), well below what a
float64 sum in any order gives (about n 2^-53 max|x| in the worst case). So results get more
accurate, not less. NumPy stays the oracle within the usual tolerance.

What it buys:
- one product kernel whose answer is the same for stored bits, points, a 2D sweep, cell tiles,
  any tiling, any thread count and a GPU (integer adds are associative there too, so even
  atomics are allowed);
- a planner free to choose by cost (§7) without breaking "guesses may warn, never decide";
- exact tests: the routes of §5 are compared for equality, not within a tolerance, which also
  replaces most of the NumPy comparisons the maintainer questioned (R2.md §4);
- the scatter buffers summed "in range order" stop being a constraint on the stored pass (they
  stay where they save memory traffic, not for determinism).

The alternative, a canonical summation order shared by all routes, keeps today's float sums but
forbids every shortcut that visits pairs in another order (the 2D sweep, cell tiles, GPU
reductions). Their answers would then differ from the stored route's within rounding, so the
planner could not swap between them by cost. Recommended against (decision 1).

## 7. The planner

For each family call the planner lists the routes the representation's capabilities allow, plus
"build derived bits first, or while the first pass runs (tee), then use the stored route", and
picks the cheapest. Its inputs:

- the family, n, the vector width, the number of passes the caller expects (the block
  eigensolver knows its restart bounds; a single product says 1);
- the representation, its capabilities and the derived values already built;
- costs: the Space's measured pair cost, the machine's bit-pass rate in RAM and from its disk
  (measured once per process, cheap), the expected fraction of pairs a cell route must still
  test (from a small fixed sample of cell pairs);
- the budgets: memory and disk (MemoryGovernor), and the user's policy.

Rules that hold whatever it picks:
- the answer is the same (principle 3), so a cost estimate deciding the route is a performance
  choice, not a guess deciding a value (decision 2 asks to write this reading into CLAUDE.md);
- the route for a given call, machine and policy is deterministic (no timing inside a call
  changes it);
- anything above the announcement thresholds (building bits of 1 GiB or more, a pass expected to
  take minutes) prints one line saying what, how big and why, as `PyCausetPerformanceWarning`;
- the user's policy wins: `bits="auto" | "never" | "always"` per set or globally, and a route
  can be forced for tests and benchmarks (`pc.order_route(...)`, a context manager);
- `c.explain()` (or `pc.last_plan()`) shows the last plan: the routes considered, their
  estimates and the choice.

What it would decide for the cases measured in POINTS_VS_BITS.md: 2D, always the sweep (it is
faster than any stored pass); 4D one-off products, points; a 4D top-k eigensolve at n = 10^5 in
RAM, bits teed on the first pass, about 4.5x sooner end to end; a set too large for the disk,
points, announced as slow; Schwarzschild, bits at sprinkle time. Cell tiles enter these decisions
only once measured (step M6): they are the route that could make 4D from points beat stored bits
outright, because with exact sums the pairs no longer have to be visited in time order.

## 8. How c.C meets the matrix engine

- `c.C` and `c.L` are read-only `RelationMatrix` views (bool, strict upper triangular,
  `MatrixBase`), holding a relation handle. For a stored-bits relation the bits are today's
  `TriangularMatrix<bool>` storage, so every R1 kernel keeps working on it unchanged.
- The Normaliser routes products, transposes, the closures C +- C^T, scalings and reductions of
  a `RelationMatrix` to the families. Everything else (C @ C, inv, a dense eig, an element
  write) materialises bits first, through the derived-value cache, under the memory guard and the
  announcement rule. `RelationMatrix` implements `BitView` (BitClosureMatrix.hpp), whose
  `materialized_copy` the ~15 existing call sites already use, so no new special cases appear in
  the Normaliser, Conversions, ScalarOps or Reductions.
- `BitClosureMatrix` holds a relation handle instead of C's mapper, so `C - C.T` of a points set
  is a closure over points with no bits in sight.
- The products family is a `BlockOperator` (PR 4), so the block Krylov-Schur solver runs on any
  relation already. When the operator layer of R2.md §3.2 is designed, `RelationMatrix` becomes
  one of its leaf nodes; nothing here fixes that design.
- Writing into `c.C` raises and says to take `c.C.copy()` (plain bits) and make a new set from it
  (decision 3).

Derived values (bits of a points set, transposed bits, links, a cell index, layer relations) live
in the derived-value cache of the relation's storage (the points' mapper for embedded points),
keyed on the quantity. A relation never changes, so they never go stale. Saving writes the
representation's payload; a derived value is saved only when it is the expensive part (stored
bits of a set whose space has no closed-form test are its representation, not a derived value).

## 8a. Against the project rules (CLAUDE.md)

| rule | how the design keeps it |
|---|---|
| one definition of semantics | one scalar pair test per representation; every fast form tested equal to it (§2.1, §4.1) |
| no silent fallbacks | materialising bits, a slow Python space and a pass expected to take minutes are announced; the generic tile route is the definition, not a fallback |
| no NumPy behind a PyCauset call | all routes are engine code; NumPy only checks the stored route in tests |
| no result caching outside the derived-value cache | bits, links, a cell index and layer relations all live in it (§8) |
| guesses may warn, never decide | a cost estimate chooses only between routes with the same answer (decision 2) |
| one code path per operation, one templated kernel per family | one consumer per family, templated on tile form and width (picked once per call); shortcuts are the bounded exception of principle 4, only where they change the complexity, and tested equal |
| results independent of machine and thread count | exact sums make every family associative (§6) |
| Windows rules | nothing new: the consumers are today's kernels reshaped; int64 lanes have SSE2 / AVX forms like `fused_lanes` |

## 9. Migration, each step shippable

Each step lands as its own PR into r2 with the suite green. The speed gate is the workloads
(R2.md §4), not cell grids.

- **M1. Exact sums in today's stored pass** (`bit_rows_pass`, `bit_gather`, `bit_scatter`):
  measured on the real kernel in RAM and out of core at w = 1, 4, 8, 16. Adopt only if the
  workload timings hold up (decision 1). No API change.
- **M2. The waist in the engine.** `Relation`, the row-block tile, the stored-bits producer, the
  products and counts families. `bit_rows_pass` becomes the products consumer plus a schedule;
  `_transitive_reduction`, `_chain_ranks` and `_longest_chain` (CausalMatrix.cpp) become the
  reduction and ranks families. Values identical to M1.
- **M3. Embedded points.** The Space contract (§4.1) on `CausalSpacetime`, the conformance suite,
  the points producer (the prototype's bits-then-tiles code from PR 6, sorted on the way in), the
  2D dominance shortcuts (PR 4's sweep, now over exact sums, so equal to the stored route bit
  for bit). Tests: every family x representation x route equal to the stored-bits route, exactly.
- **M4. The causal set on relations.** `RelationMatrix`, `BitView` and closures over relations,
  `st.sprinkle` returning a points-backed set, points saved and loaded, `c.labels`, the planner's
  first rules (tee bits for many-pass work, announcements, policy, `c.explain()`). The paused
  branch (claude/r2-points-causet) is redone on top of this; its 10 failing tests were symptoms
  of bolting points onto a bits-shaped class.
- **M5. The remaining families**: intervals, restriction, links as an edges relation, the 4D
  Pauli-Jordan over links.
- **M6. Cell tiles.** Box bounds for Minkowski and periodic spaces, the cell producer, full and
  empty tiles in the consumers, measured against stored bits in 4D. This is the bet on 4D from
  points; the architecture does not depend on it winning.
- **M7. More spaces** from experimental/physics (de Sitter and FLRW by their conformal chart,
  the cylinder), k-orders, and later a GPU producer and consumer pair (the same exact sums, so
  the same answers as the CPU).

PRs 4 and 6 are prototypes for M3: merging them into r2 now is harmless (they add classes and
tests, nothing user-facing), and M2 / M3 then reshape them. PR 5's user-facing design stands.

## 10. Decisions for the maintainer

1. **Exact sums for products** (§6): every route gives the same answer, at a cost of 1.0x to
   1.2x per single-vector pass and 1.1x to 2.1x per 4-wide pass in RAM in the toy (free out of
   core), to be confirmed in M1. If the real cost is too high, the fallback is a canonical
   summation order: no cost, but the shortcuts then give slightly different answers and the
   planner may not switch between them by cost.
   Recommended: yes, if M1's real kernel stays within about 1.3x on the in-RAM workloads.
2. **Cost may choose the route when the answer cannot change.** Proposed CLAUDE.md wording:
   "Guesses (sampling, heuristics, cost estimates) may warn, never decide a value. A route chosen
   by cost gives the same answer as every other route (the order layer's exact families)."
   Recommended: yes.
3. **Every causal set is read-only** (an edit makes a new set from `c.C.copy()`), not only
   points-backed ones. It makes derived values free of invalidation and removes today's
   `_unchanged()` bookkeeping. Recommended: yes.
4. **Spaces written in Python** compute stored bits once (announced); fast spaces are C++.
   Recommended: yes for R2; a compiled plug-in route can come later if anyone needs it.

Open questions that do not block M1 to M4: whether stored bits should keep per-tile fill
summaries (only if a measurement shows a win in natural labelling); how much of the links
relation to save with a file; the first GPU vendor stack (R2.md §5).

## 11. How the design is meant to be extended (checks of the design)

| to add | what changes |
|---|---|
| a spacetime with a closed-form test | one Space class (sampling, pair test, time key, row test); passes the conformance suite; every family works, saved and loaded |
| a faster route for one space (box bounds, a chart) | the capability on the Space; the families' existing shortcut routes pick it up; equality tests come free |
| a new question (say, the Benincasa-Dowker action) | one family consumer over tiles (or a combination of existing families); every representation answers it |
| a new holding (say, a compressed bit format) | one producer (pair, row blocks, payload); every family works |
| a GPU | a producer and consumer pair behind the same tile contract; exact sums give the CPU's answers |
| a data poset (a citation graph) | `pc.causet(links=...)`: an edges relation, its closure as derived bits when a family needs C |
