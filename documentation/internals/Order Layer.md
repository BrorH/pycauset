# Order Layer

How PyCauset holds a causal set's order and answers questions about it: products for the
eigensolvers, past and future sizes, chains and layers, links, intervals. Read this before
changing causal-set code; "Extending it" is the procedure for adding a spacetime, a question, a
way of holding a relation or a faster route. Why it is built this way (decisions, rejected
alternatives, measurements) is in `documentation/dev/design/ORDER_LAYER.md`.

Box in the engine map: [[internals/engine-map/Order layer and causal sets|Order layer and causal sets]]
([[internals/Architecture|Architecture]], section 5.4).

**Status.** The layer is built; the parts still planned are in italics in "Where it lives", and
the work is tracked as GitHub issues (label `order layer`). The causal-matrix kernels in
`src/math/CausalMatrix.cpp` and the bit products in `src/compute/cpu/CpuSolverMatvec.cpp` call it.

## The idea

A causal set can be held in several ways: as points in a spacetime, as a bit matrix, or as
lists of edges. It must answer many kinds of question. If every way of holding it implemented
every question, the code would be a table of N x M kernels that grows in both directions, and
the same set would give different answers depending on how it was held. The matrix engine paid
for that shape with its dtype x structure x view cells.

The order layer has a narrow waist instead:

```
 representations (how the order is held)            families (what is asked)
   embedded points  ─┐                          ┌─  products   C X, C^T X, (C ± C^T) X
   stored bits      ─┼──>  tiles of the   ──>───┼─  counts     relations, past / future sizes
   edges            ─┘     relation's bits      ├─  ranks      longest chain, layers
                                                ├─  reduction  links
   (a new one: one producer)                    ├─  intervals  interval sizes, abundances
                                                ├─  materialise / restriction
                                                └─  (a new one: one consumer)
```

Every representation produces tiles. Every family is one kernel that consumes tiles. A new
representation is one producer, and every family works with it; a new family is one consumer,
and every representation answers it.

## Invariants

These hold for every part of the layer. A change that breaks one is wrong even if its tests
pass.

1. **One definition per representation.** Each representation has a scalar reference for
   "does i precede j": the space's pair test on two stored points, one stored bit, one edge
   lookup. Every faster form (a vectorised row test, a sweep, a GPU kernel) gives exactly that
   answer; the conformance tests check it. This is the rule of `math/ViewValue.hpp` applied to
   orders.
2. **Natural labelling.** Elements are 0 .. n-1 and i precedes j only if i < j. Input in another
   labelling is relabelled once on the way in (points sorted by the space's time key, a matrix
   or a poset string sorted topologically), and the set keeps the map to the user's labels.
   Nothing below the Python layer sees another labelling.
3. **Answers do not depend on the route.** Every family computes exactly: counts, ranks and
   links in integers, products with floating-point vectors in exact fixed-point sums ("Compute
   domains" below). A value depends on the relation and the inputs only, never on the
   representation, the order in which tiles are visited, the thread count, the machine, or any
   decision of the planner.
4. **Shortcuts are bounded and proven.** A family may have a faster route that uses a capability
   of the representation (a 2D dominance chart, box bounds). A shortcut exists only where it
   changes the complexity (n log n instead of n², or skipping most pairs), never for a constant
   factor, and its answer is tested for exact equality with the generic route.
5. **Relations are immutable.** A causal set never changes its order; an edit makes a new set.
   Derived values (the bits of a points-backed set, its links, a cell index) are computed at most
   once, held in the derived-value cache, and never go stale.
6. **Decisions are visible and can be overridden.** The planner announces anything that
   allocates much memory or disk or will take long, the user can force or forbid each choice,
   and the last plan can be inspected.

## Relations and representations

A **relation** is a strict relation on 0 .. n-1 in natural labelling. A causal order is a
transitive relation; its links are another relation on the same elements, as are the layer
relations of the Benincasa-Dowker operators. Families work on relations, so they answer
questions about links as readily as about the order.

| representation | holds | pair (i, j) | tiles | payload in a file |
|---|---|---|---|---|
| **embedded points** | n x d float64 in natural order, the space, its parameters, the seed | the space's pair test | the space's row test, per block of rows; cell tiles when the space has box bounds | the points, the space's name and parameters, the seed |
| **stored bits** | the strict upper triangle, n²/16 bytes, in RAM or a file | one bit | pointers into the storage, read ahead out of core | the bit payload |
| **edges** | sorted adjacency lists (CSR, uint32 columns), for sparse relations such as links, layer relations or data posets; the transposed lists made once on first use | a binary search | rows expanded from the lists; the lists themselves as a capability (`sparse()`) | the lists (*not saved yet*) |

- **Permutations are points.** A 2-order is a set of points in the plane under the dominance
  test (both coordinates smaller); a k-order is points in R^k under the same test; a chain is a
  1-order. Random 2-orders, product orders and the 2D light-cone form share one representation
  and one sweep.
- **An embedding is not a representation.** Any set may carry coordinates for plots, for
  `coordinates()` and for field code, whatever holds its relation. A sprinkle into a spacetime
  whose pair test has no closed form (Schwarzschild) keeps its points as an embedding and its
  relation as stored bits, computed once.
- A relation's representation is fixed when it is made. Other forms are derived values.

## Tiles

A tile is the relation's bits for a group of rows against a group of columns. It comes in two
forms, picked once per call as a template argument of a family's innermost loop:

- **Row block:** rows r0 .. r1-1 in label order, each as the words of the triangle layout stored
  bits use (row i's bit 0 is column i + 1: `first(i)`, `nbits(i)`, `words(i)`: `BitRows` in
  `order/Relation.hpp`), clipped to a column window. For stored bits it points into the
  storage, so the stored route copies nothing. For points, the producer fills a per-thread
  scratch buffer (`core::PoolScratch`) with the space's row test. Every producer makes row
  blocks.
- **Cell tile:** a list of rows against a list of columns, in any grouping, with a fill flag:
  empty, full, or mixed (with its bits). A producer that groups points by place rather than time
  uses these to decide whole groups of pairs without testing them. Optional.

The fill flag is a promise: "empty" means no bit is set and "full" means every bit is set.
Consumers skip empty tiles and add one block sum for a full tile. With exact sums this gives the
same value as adding bit by bit, so a producer that can promise fills makes every family faster
without changing an answer.

The bit tile is not specific to causal sets: a `DenseMatrix<bool>` produces row blocks with
`first(i) = 0`, so the products family serves every bit matrix, as the bit kernels of the
matrix engine do.

Each family states the schedule it needs:

| schedule | meaning | families |
|---|---|---|
| any order | tiles in any order and grouping, any thread split | products, counts, materialise |
| label order | row blocks front to back, earlier rows finished first | ranks |
| rows on demand | any row by index, besides the rows being visited | reduction |
| rows and columns | rows of C and rows of C^T (the past of j) | intervals |

In the code (`include/pycauset/order/Relation.hpp`) a `Relation` serves the schedules through
these calls (beside them: `layout()`, the row table every family indexes, and the capabilities
`dominance`, `sparse`, `sparse_transposed` and `probe`), and a family uses only these:

- `pass()`, made once per call on the calling thread (stored bits choose their read route there),
  then `pass->rows(i0, i1, min_rows)` on any thread: a `RowSource` whose `next()` hands out row
  blocks of rows [i0, i1) front to back, each at least `min_rows` rows (the last may be shorter).
  One source per range of rows is the any-order schedule; one source over all rows is the label
  order. `from_memory(i0, i1)` says which ranges a file's resident part serves, so a family
  can interleave them with ranges read from disk.
- `cursor()`, one per thread: `words(i)` for any row i, the rows-on-demand schedule.
- `resident()`: every row at once, for a representation that holds them (stored bits in RAM or
  mapped), or null. The routes that visit rows in no particular order (the products family's byte
  tables and its serial loop) read it; for a producer without it the planner takes the row pass.
- `pair(i, j)`: the scalar definition every faster form must reproduce (invariant 1).

Points make columns as cheaply as rows (a space tests in both directions), but a row on demand
costs a row test each time it is asked for, so a family that asks for the same rows many times
is planned over stored bits. Stored bits make columns from the transposed bits, a derived value,
or the family uses a row-only formulation.

## Spaces

A **space** is what a physicist adds to get a new kind of sprinkle (a spacetime, or a dominance
space for k-orders). Its contract:

| | member | used for |
|---|---|---|
| required | dimension, volume, `sample(rng, n)` with its volume element | sprinkling at a density |
| required | `precedes(u, v)`: the scalar pair test on stored float64 coordinates, a partial order (transitive) on the points it is given | the definition (invariant 1); the probe's links rely on transitivity, which only the walk over bits checks |
| required | a time key, with `precedes(u, v)` implying `key(u) < key(v)` in floating point; safest written into the test itself (Minkowski's begins with dt > 0) | natural labelling by a sort; only pairs i < j are tested |
| required, slow default | `row_test(points, i, j0, j1, direction, bits)`: one point against a range, as the earlier or the later point, vectorised | row blocks and columns; the default loops `precedes` |
| optional, slow default | `any_precedes(list, p0, p1, v)`: whether some point of a list precedes v, a few at a time, stopping at the first hit | the links of points (the reduction's probe); the default loops `precedes` (built for Minkowski: eight points a block) |
| optional, *planned* | *`box_relation(box_a, box_b)`*: empty, full or unknown, conservative with a margin for the pair test's rounding ("unknown" is always allowed) | cell tiles |
| optional | a dominance chart: two coordinates in which the relation is "both larger", and a margin delta: a pair whose two differences both exceed delta is related, and one with a difference below -delta is not, exactly as the pair test says; every other pair (near the cone) gets the pair test | 2D sweeps in O(n log n) (built for 2D Minkowski: the null coordinates, delta = 64 ulps of the largest coordinate; the proof in `Spacetime.cpp`) |
| optional | a chart in which the relation is Minkowski's (conformally flat spaces: de Sitter in conformal time, FLRW) | points stored in that chart reuse Minkowski's row test, box bounds and sweeps (built, M7: `ConformalDiamond` derives from `MinkowskiDiamond` and changes only volume and sampling; `coordinates()` gives the conformal chart) |
| measured | the pair test's cost per pair | the planner |

In the C++ (`include/pycauset/causet/Spacetime.hpp`, `CausalSpacetime`) the members are named
differently: `sample(rng, n)` is `generate_point(rng)`, one point per call (the sprinkler,
`src/causet/Sprinkler.cpp`, draws n); `precedes(u, v)` is `causality(u, v)`; the time key is
coordinate 0, by which the sprinkler sorts. `row_test`, `any_precedes` and `dominance_chart` keep
their names. `box_relation` is not built yet: cell tiles are a planned route.

A space passes the **conformance suite** before it is used: `row_test` equals `precedes` bit for
bit on random and near-null pairs, in both directions; box bounds are never wrong; the time key
holds; sampling is uniform in the volume element (fixed seeds, statistical bounds); a save and
load gives the same relation. A space that passes works with every family without further tests.

Spaces are C++: no binding lets a Python class override `CausalSpacetime` (`bind_causet.cpp`);
the Python classes of `spacetime.py` each wrap a native space.

## Families

| family | answers | schedule | generic route | shortcuts |
|---|---|---|---|---|
| products | C X, C^T X, (C ± C^T) X for n x w blocks: the eigensolvers, Pauli-Jordan products, `C @ x` | any order | per set bit, a gather into the row's sum and a scatter into the column's | dominance chart: a Fenwick sweep, O(n w log n) (built); box bounds: cell tiles |
| counts | the relation count, past and future sizes, the relation fraction | any order | popcounts | dominance chart: the products' sweep with x = 1 (built); box bounds: full tiles counted untested |
| ranks | longest chain, chain ranks, layers | label order | rank(j) = 1 + max rank(i) over i before j, block by block | dominance chart: divide and conquer over the labels with sweeps of maxima, O(n log² n) (built; exact with the near-cone pairs) |
| reduction | the links, as an edges relation | rows on demand (points: each row once, with a probe) | walk the future of i in label order; j is a link when no earlier link's future covers it, and then j's future joins the cover (built: edges out, `order::links`) | dominance chart: the minimal elements of each quadrant, a staircase swept over a with a tree over b's ranks, O((n + links) log n), no rows (built: `Sweeps.cpp`, `dominance_links`; exact where the chart's order is the pair test's on every near-cone pair, else the rows); a probe (points in any dimension): each row made once and the walk's cover asked of the pair test, oldest link first, no stored bits (built: `links_by_probe`) |
| intervals | interval abundances up to a bound, the layer relations (edges) | rows and columns | the columns made once from the rows (n²/16 bytes); then, 64 rows at a time, popcount(row i AND column j) for each related pair from the middle of (i, j) out, stopping past the bound; a small bound on a dense relation (kmax + 1 ≤ 16 × its related pairs over n²/2) walks each row's future instead, the links walk with kmax + 1 bit planes counting the elements of at most kmax met so far (2D n = 80,000, kmax 0: 1.3 s against 9.9 s) (built: `order::intervals`) | *dominance chart: 2D range counting* |
| materialise | stored bits of any relation | any order (rows written in place) | the row blocks written out (built: `order::materialise`, as fast as the sprinkler) | written while another pass reads the same tiles |
| closure | the transitive closure of direct relations, as stored bits: `poset`, `chain`, `product_order` (the grid's covers), poset strings, transitive percolation (its pair draws made as the walk asks) | rows back to front, claimed by every thread; a row waits for the rows it ORs | row i: its direct successors in increasing order, each not yet reached ORed in with its row, so only links cost n/64 words (built: `order::closure`, `order::percolation`) | |
| restriction | a sub-order (an interval, a past, any subset) as a new relation | per representation | the bits of the subset, a row on demand per element (built: `order::restriction`) | points: the subset of the points (built, in `CausalSet.restrict`) |

**The lists capability (edges, M5).** A relation that holds its lists answers products in
O(edges x w) (each output a sum over its row's list, or its column's transposed list), the
relation count as the lists' length, and chain ranks by one push per edge, with the same
integers as over bits: these change the complexity (invariant 4). Every other family reads the
row blocks expanded from the lists.

The Pauli-Jordan operator in four dimensions, i a (L − L^T), is a product with the links
relation; a Benincasa-Dowker operator, Σ c_k L_k, is a product with each layer relation,
combined in a fixed order.

**Plans and reads (2026-12-24).** Every family makes its plan first (`order::family_plan`, the
order layer's form of `entry_plan`, `MemoryPlan.hpp`): the relation's storage (`Relation::storage()`:
stored bits; points and lists are in RAM) is its operand with the passes it makes (2 for links,
intervals and paths: rows in order and rows on demand), and a new causal matrix (closure,
percolation, materialise, restriction) its result, so the result's place and the disk-room check
are the plan's. Rows visited in order come from the relation's pass (`InOrderRows` over
`pass()`: stored bits front to back with read-ahead, explicit past the memory); `cursor()` is
only for rows truly on demand (the links' and counted elements' futures, B's rows in paths,
closure's rows above). A restriction's chosen rows come from `ChosenRows`: out of core, ranges of
the pass around them (rows less than 1 MB apart share a range), else one row on demand. The
ranges a family's workers read are `order::row_ranges` (counts, materialise, products, paths):
about equal weight, and on the explicit route each at least a scan piece (4 MB), because each
range is read on its own, rounded out to whole sectors at both ends (the relation count at
n = 4097 read its 256 ranges of ~4 KB twice over, 1.98 reads; 2026-12-25). Long loops check for
Ctrl-C (counts per band, intervals per row block). Left outside the families on purpose:
`C @ C.T` / `C.T @ C` (common futures and pasts, `bit_gram` in CpuMatmul.cpp) write the triangle out
as dense bits and popcount its rows. Their result is n^2 int32, 32 times the relation's bits, so
the result bounds the size they can run at long before the bits' build or reads matter (n = 10^6:
a 4 TB result against 62.5 GB of bits), and the entry's matmul plan already declares it.

Every family follows the engine's kernel rules: one kernel per family, templated on the tile
form and the vector width (picked once per call); loops run through `ParallelFor` or call
`core::check_interrupt`, so Ctrl-C and the progress line work; scratch buffers come from
`core::PoolScratch`; Windows rules apply (wide integer lanes have SSE2 and AVX forms chosen at
run time, as `fused_lanes`).

## Compute domains (and how dtypes reach the layer)

A family never sees a dtype. It computes in one of three **compute domains**, and the dtype is
handled at the edge, once per call:

| domain | values | families |
|---|---|---|
| **bits** | the relation itself; AND, OR, AND NOT, popcount | reduction, materialise, restriction |
| **count** | int64, exact (integer vectors on the fixed domain's digit lanes; bool vectors by popcount) | counts, ranks, intervals; products with integer or bool vectors |
| **fixed** | exact sums of floating-point values on int64 digit lanes | products with float or complex vectors |

**The fixed domain** (`include/pycauset/math/ExactSum.hpp`, built in M1, #8). Before a pass, each
column of X (a complex column is two real columns) is put on a grid of int64 digits of
`62 − bit_width(n)` bits, so n digits add without overflow. The grid has the fewest digits that
hold every value of the column exactly, at most three: most float vectors need two, integer-valued
ones one. Digit sums are exact and associative: any order, grouping or thread count gives the same
integers. Each output is then formed exactly and converted to the result dtype with **one**
correctly rounded conversion. A column whose magnitudes span more than about 2^73 to 2^82 is rounded
to the third digit's unit (deterministic, error below half that unit a value). Infinities and nans
never reach the domain: the product entry hands the kernels finite values and adds the non-finite
terms by NumPy's rule.

**One digit for the eigensolvers.** Two digits cost two int64 lanes where a double sum costs one:
exact products measured 1.1 to 1.4x slower than float64 for `C @ x` and `x @ C`, and 1.5 to 1.7x for
whole eigenvalue calls (PR 15). So the iterative eigensolver's products, the check of its answers
included (`matrix_block_multiply`, `BlockSums::OneDigit`), first round each value to one digit of
its column (about 13 significant digits of the column's largest value at n = 10^5, 11 at 10^7),
then sum exactly: still route-independent, and as fast as float64 sums (eigenvalue calls 1.0 to 1.06x
today's). Its top Pauli-Jordan eigenvalues agree with float64 sums and with dense LAPACK to about
14 digits. Everything else multiplies exactly: one digit is wrong for a vector that mixes very
large and very small values (rows that select only the small ones kept 3 digits in a test).

**The edge, in three steps, around every family call:**

1. **The result dtype** is decided at the operation's entry, by the engine's rules
   (`promotion::resolve`, value bounds; [[internals/DType System|DType System]]). The order layer
   has no dtype rules of its own: `C @ x` gives the dtype it gives for any bool matrix.
2. **Lift:** the operand is read into its domain: integer and bool vectors into count, float and
   complex vectors (storage-tier dtypes through their compute dtype) into fixed. The reading goes
   through the engine's readers (`read_rows`), so every structure and view of the operand is
   handled once, there.
3. **Lower:** the exact result is converted to the result dtype with one correctly rounded
   conversion (directly to the target: an int128 rounded to float64 and then to float32 would round
   twice), checked narrowing for integers, and the relation matrix's view factor applied by the
   view rule.

So the order layer adds no cells to the dtype x structure x view table: its kernels exist per
domain (three), not per dtype (sixteen). Whatever the matrix engine's dtype handling becomes, the
layer depends on it only through these three steps.

## The planner

For each family call, the planner lists the routes the representation's capabilities allow (the
generic tile route always; shortcuts where a capability exists), plus "build the stored bits
first, then read them", and picks the one it expects to finish first. Because every route gives
the same answer (invariant 3), choosing by cost is a choice of speed, never of value, and the
choice is a fixed function of the call, the representation and the memory budget (no timing
samples).

**Built (M4, #11): the first rules.**

- *Many passes without a shortcut* (`order::build_for_passes`, `RelationMatrix.hpp`): a caller
  that will make `passes` passes over a relation that makes its rows on demand and has no
  dominance chart builds the stored bits first when `passes >= 4` and the bits take at most half
  the free memory (`MemoryGovernor`). Measured at n = 40,000: a pass over rows made from points
  costs 1.6x (2D without its chart), 2.0x (3D) and 3.2x (4D) a pass over stored bits, and
  building the bits about one pass over the points, so from four passes the bits pay. The block
  Krylov-Schur eigensolver calls it with the passes its first basis takes (`mcap / w`). With a
  chart the points are faster than bits (2D: about 8x for the eigensolver's block product) and
  are kept.
- *A dense copy anyway*: an operation whose working input is a dense copy of the matrix (LAPACK's
  input, `lapack_input` in `Decompositions.cpp`) builds the bits as planned: the copy takes 64 to
  128 times their memory.
- *Rows on demand* (`order::build_for_rows_on_demand`): the reduction and intervals families ask
  for rows (and columns) many times; a row made from points costs n pair tests each time, and the
  dominance chart does not help one row. The links of points with a chart come from its sweep
  first (`order::links_without_rows`: 2D, n = 10^6 in 2 s on 4 threads, 4 x 10^6 in 20 s, where
  the bits would take 62.5 GB and 1 TB). Otherwise a pending relation of points builds its bits first,
  as planned, when they take at most half the room (`core::Plan::derived_fits`: `budget::room() / 2`; links at n = 20,000: 3x faster in 2D,
  11x in 4D than walking the points). Edges expand a row from their lists and are never built for.
  The links are the exception from `kProbeLinksFrom` (2^16) elements, or when the bits do not fit:
  the reduction's probe (`order::links_by_probe`) makes each row once and asks the space's
  `any_precedes` whether a link found so far precedes j, with no bits (benchmarks/links_large.py,
  4 threads: 4D n = 10^5 in 6.0 s against 8.9 s and 1.5 GB for the bits; 2 x 10^5 in 25.9 s and
  0.7 GB against 57.7 s and 5.6 GB; 3D 2 x 10^5 in 23.8 s against 31.4 s; below about 5 x 10^4
  the bits are level or faster). A forced `"points"` route takes it at any size.
- *Everything else that reads the storage* builds the bits once, unplanned, and announces it (see
  below).

**Announcements and policy.** An unplanned build of at least 64 MiB of bits (about 32,000
elements) is announced once per set by a `PyCausetPerformanceWarning` naming the size and the
operation. The policy is Python's warning filter: `warnings.simplefilter("error",
pc.PyCausetPerformanceWarning)` forbids unplanned builds (the warning becomes an error, which
stops the build; the set stays on its points). The notice is given on the thread that first
reads the storage, before the build; a thread of the pool, which cannot warn, queues it, and the
calling thread gives it when its operation ends (it can no longer stop that build).
`save(..., keep_matrix=True)` requires the bits (built as planned).

**Forcing and reading back (M4, #11).** `pc.set_order_route` (`order::Route`, process-wide)
forces a route: `"points"` never builds the bits by choice, `"points-rows"` does the same and also
hides the dominance chart and the pair probe, `"bits"` builds them (planned) the first time the order layer reads the
relation, and `"auto"` gives the choice back. For an edges relation `"points-rows"` hides the
lists (the generic rows route) and `"bits"` builds its bits. The switch acts only where the route is decided
(`relation_of`, `build_for_passes`), so no family knows it exists. Each decision is a kernel-log
entry, read by `pc.last_io_trace()["kernels"]`: `order.route: ...` where a call read the points,
`order.plan: ...` where the planner built, and `order.build: bits, planned` or `order.build: bits,
on read`. Stored bits log nothing. Every route gives the same values, bit for bit
(`tests/engine/test_order_routes.py`).

*Not built yet:* costs from a cell route's sample; the disk budget (bits built out of core).

## Derived values

A points-backed set's stored bits are not a cache entry: they are the causal matrix's own storage,
deferred. The matrix is a `TriangularMatrix<bool>` whose storage is pending
(`MemoryMapper::pending`, the mechanism of lazy products, LAZY.md L3); its recipe is the relation,
its producer `order::materialise`. Building the bits realises that storage once (thread-safe,
retried after a failure) and changes neither the storage version nor the derived values: the
values are the same. So the project rule "no result caching outside the derived-value cache" holds:
the bits are a representation of the value, not a result.

Results (eigenvalues, sums, extremes) are ordinary derived values in the derived-value cache
(`math/DerivedCache.hpp`) of the matrix's storage, shared by its views and closures as for stored
bits; they need no bits. A file of a points-backed set saves the points (the payload), the
spacetime, the seed and those derived values; the bits only with `keep_matrix=True` (then the
points are a section beside them).

**Built (M5):** the links (`transitive_reduction`, key `links`) and the interval counts with their
layer relations (`interval_counts`, key `intervals|kmax|layers`) are derived values of the causal
matrix's storage: an edges relation (or the counts) held in its cache, behind a new read-only
`relation_matrix` on each call. The links are saved with a file (an edges section); the interval
counts are not. *Planned:* transposed bits and
a cell index.

## The causal matrix as a matrix

**Built (M4, #11).** There is no second matrix class. `c.C` of a points-backed set is a
`TriangularMatrix<bool>` with pending storage over the relation (`order::relation_matrix`,
`RelationMatrix.hpp`), so every view the engine makes of a causal matrix works unchanged: `C.T`,
the closures `C ± C^T` (`BitClosureMatrix`) and the cast views `k * C` share the pending storage
as they share stored bits.

- **One question decides the route:** `order::relation_of(m)` gives the relation behind a bool
  matrix's storage: the relation itself while the bits are not built, stored bits after (or for
  any stored matrix). It never builds. The engine's order-layer entries ask it: the bit and
  closure products (`CpuSolverMatvec.cpp`, the eigensolvers' block products included), the
  relation count (`Reductions.cpp`), links, chain ranks and the longest chain (`CausalMatrix.cpp`),
  element reads (`TriangularMatrix<bool>::get`: the pair test), and a set's rows and columns
  (`_order_line`).
- **Built bits keep the relation's shortcuts.** When the bits of a relation with a dominance chart or
  lists are built (by `save(C)`, or any reader of the storage), the relation stays in the storage's
  derived-value cache (`RelationRecipe::realized`, the `LazyRecipe` hook called as the storage takes
  its values; dropped by any write, like every derived value). `relation_of` then answers the
  stored bits for rows and the relation for its pair test, chart and lists, so products, counts,
  ranks and links keep their sweeps. Before, the recipe was dropped with the build: the
  Pauli-Jordan top-10 eigenvalues of a 2D set at n = 10^6 read the 62.5 GB of bits in each of
  about 125 block products (4 h 13 min, 7.8 TB; catalog 854) where the chart's sweep reads none.
- **Anything else** touches the storage, which builds the bits (the planner's rules above).

**The Christmas miracle (24 December 2026).** That is the name for the night these routes were
made to hold end to end. Take `pc.eigvals_skew(c.pauli_jordan(), 10)` of a 2D sprinkle at
n = 1,000,000 on the maintainer's PC (20 threads, the causal bits 62.5 GB, twice the RAM). It took
4 h 13 min and read 7.8 TB from the disk. 3 h 45 min of that was a skew-symmetry check reading P
element by element, which PR 776 removed for a closure that is antisymmetric by construction.
The other 28 min were about 125 block products, each streaming the whole file, because `save(C)`
had built the bits and the build dropped the dominance chart. PR 779 fixed that ("Built bits keep
the relation's shortcuts" above). After both, the same call took **13.9 s and read 0 bytes**, and
the top 100 took 110.6 s, with the same eigenvalues. Against NumPy / SciPy on a causal matrix built
from the coordinates outside the engine, the top 10 agreed to about 1e-14 (n = 5,000-20,000, several
seeds; `test_pauli_jordan_top_eigenvalues_match_a_reference_outside_the_engine`). The lesson for
every route: a cheaper form of the same values is never thrown away, and a call that makes many
passes says so to its plan.
- **Read-only:** a per-object flag at the write gate (`PersistentObject::ensure_unique`). Every
  causal set's `c.C` has it (sprinkled, points-backed or given as a matrix: a read-only view of
  the user's storage, which stays writable for them); views and copies do not, and write to their
  own storage (copy on write).
- **The block operator:** the block Krylov-Schur eigensolver already reaches every relation through
  the closures' block product; no separate seam was needed.

## Where it lives

Built parts and their files; planned parts in italics. This table changes with the code.

| part | location |
|---|---|
| relation, row blocks (`BitRows`), passes, sources, cursors | `include/pycauset/order/Relation.hpp` (M2, #16) |
| stored bits (the first representation) | `include/pycauset/order/StoredBits.hpp`, `src/order/StoredBits.cpp` (M2) |
| families: products, counts, ranks, reduction, materialise, intervals, restriction, closure and percolation, paths | `include/pycauset/order/Families.hpp`, `src/order/families/{Products,Counts,Ranks,Reduction,Materialise,Intervals,Restriction,Closure,Paths}.cpp` (M2; materialise M3, #18; intervals, restriction M5, #12; paths: `C @ C`, 2026-12-24) |
| each family's plan (`family_plan`: the relation's storage as its operand, its passes, its result) | `Families.hpp`, `src/order/RelationMatrix.cpp` (over `pycauset::entry_plan`'s operand form) |
| edges (the third representation), the lists capability, `EdgesBuilder` | `include/pycauset/order/Edges.hpp`, `src/order/Edges.cpp` (M5, #12); `SparseRows` in `Relation.hpp` |
| the dominance shortcuts (sums, ranks; the near-cone pairs; rows when the chart does not pay); the sweep plan (keys, queries, insertion ends and related near-cone pairs, independent of x) made by the first pass and kept with the chart | `src/order/families/Sweeps.cpp` (M3, #18) |
| fixed and count domains: lift, lower | `include/pycauset/math/ExactSum.hpp` (M1) |
| the matrix engine's calls into the layer | `CpuSolverMatvec.cpp` (bit products), `CausalMatrix.cpp` (links and the links route, interval counts, chain ranks, natural labelling), `Reductions.cpp` (also `count_nonzero`), `CpuMatmul.cpp` (`C @ C`: the paths family), `ReduceFamily.hpp`, `ReductionsAxis.cpp` (relation count, value counts, axis sums), `MatVec.cpp` (`closure_block_product`), `CpuBlockKrylov.cpp`, `Decompositions.cpp`, `MatrixFunctions.cpp` (planned builds), `TriangularBitMatrix.cpp` (element reads), `matrix_indexing.cpp` (checked writes), `bind_persistence.cpp` (the links in a file); every caller: [[internals/engine-map/Order layer and causal sets|Order layer and causal sets]] |
| *cell tiles* | *`include/pycauset/order/Relation.hpp`* |
| embedded points (the second representation) | `include/pycauset/order/EmbeddedPoints.hpp`, `src/order/EmbeddedPoints.cpp` (M3, #17) |
| the space contract: pair test, time key, row test in both directions, list test (`any_precedes`), dominance chart | `CausalSpacetime` in `include/pycauset/causet/Spacetime.hpp` (M3, #17, #18); *box bounds* |
| spaces | `MinkowskiDiamond`; `ConformalDiamond` (de Sitter's flat patch, flat FLRW; M7, #14); `DominanceCube` (k-orders; M7); Python classes in `spacetime.py`, saved by class name and arguments (`_file_args`) |
| test hooks: a family on a chosen representation, the row test, the list test | `src/bindings/bind_order.cpp` (`_order_family`, `_EmbeddedPoints`, `_Edges`, `_edges_lists`, `_row_test`, `_any_precedes`) |
| the causal matrix of a relation (pending storage), `relation_of`, the planner's first rules, the build notice | `include/pycauset/order/RelationMatrix.hpp`, `src/order/RelationMatrix.cpp` (M4, #11); the notice and the end-of-operation hook in `src/bindings/bind_order.cpp`, `core/LongRun.hpp` |
| forced routes (`Route`), the decisions in the kernel log | `src/order/RelationMatrix.cpp`; `pc.set_order_route` in `_internal/api/settings.py` |
| Python: `st.sprinkle`, sets of stored points, save / load | `spacetime.py`, `causet.py`, `_internal/persistence.py` (M4) |
| tests | `tests/engine/test_order_points.py` (the conformance suite, route equality), `tests/engine/test_order_edges.py` (edges against stored bits, the links' lists, 4D Pauli-Jordan), `tests/engine/test_order_intervals.py`, `tests/engine/test_order_restriction.py` (M5), `tests/engine/test_points_causet.py` (sets of stored points against the stored-bits sprinkle; M4); the families through the public calls in `tests/engine` |

## Extending it

| you want | you add | you do not touch |
|---|---|---|
| sprinkling into a new spacetime | a space | families, producers, the planner |
| a new question about causal sets | a family | spaces, producers |
| a new way of holding a relation | a representation and its producer | families, spaces |
| a faster route for a family | a capability and a shortcut | the generic route, other families |

If an addition seems to need changes in two rows at once, a capability is probably missing:
write down why in the design record before writing code.

- **A space:** the scalar pair test first (begin it with the time-key comparison); sampling,
  volume, dimension; the row test in both directions with the same floating-point operations in
  the same order; optional capabilities ("unknown" whenever a box bound is unsure); a name and
  parameters for the file. It joins the conformance suite and must pass it. A space without a
  closed-form test is still a space: its sprinkle builds stored bits once, announced.
- **A family:** the question written down exactly (ties, empty sets) with a plain reference for
  small sets; its domain (bits, count, fixed) and schedule; one generic consumer over row blocks
  (and cell tiles for "any order"), templated on tile form and width; lift and lower through the
  shared domain functions. A question whose arithmetic is not exact in a domain does not belong
  here. Tests: the reference on small exhaustive and random sets, every representation.
- **A representation:** its scalar `pair(i, j)`; row blocks (required), cell tiles (optional),
  the file payload, `restrict` if cheaper than through bits; its capabilities and costs. The
  routes-equality suite then runs every family on it.
- **A shortcut:** only where it changes the complexity; the capability goes on the space or
  representation, not the family; its answer equals the generic route's exactly; it joins the
  routes-equality suite and the planner's route list with a cost estimate, measured on the
  workloads.

**Gates:** conformance; routes equality (every family x representation x route equals the
generic stored route exactly); the generic route against NumPy on small sets; `tests/engine` (`test_order_*.py`) and `tests/blockmatrix` in both lazy modes; the workloads no slower; this page's
tables updated.

**Forbidden:** a kernel per representation x question; a dtype-specific route or a family that
reads dtypes; a second definition of a relation; floating-point accumulation in a family; a route
chosen by cost that can change a value; writing into a relation; caching outside the
derived-value cache; building the bits unplanned and silently above the announcement threshold.

## Testing

Because answers do not depend on the route, the tests are mostly exact comparisons inside the
layer, and the table of cases is a sum, not a product:

- each space and producer against its scalar definition (conformance);
- each family's every route against its generic route on the stored representation, for exact
  equality, over small exhaustive sets and random ones;
- the generic route against NumPy on small sets (the oracle, within the usual tolerance);
- the edge (lift and lower) per dtype, once, independent of the families;
- the workloads (sprinkle, eigensolve, links, chains at scale) for speed, in RAM and out of core.

## Debugging

- A route disagrees with the generic route: the shortcut or the producer is wrong (invariants 1
  and 3). Force each route on the smallest failing set and compare tiles.
- A space fails conformance near the light cone: the row test rounds differently from the pair
  test. Write both with the same operations in the same order (`-ffp-contract=off` is already the
  build's setting).
- A call is slower than expected: read its route in the IO trace, then force the other routes
  (`pc.set_order_route`) to see their real times; a wrong estimate costs speed, never correctness.

## See also

- [[internals/Architecture|Architecture]]
- [[internals/DType System|DType System]]
- [[internals/Compute Architecture|Compute Architecture]]
- [[internals/Out of Core|Out of Core]]
- [[project/protocols/Adding Operations|Adding Operations]]
