# Order layer and causal sets

Chapter of the [[internals/Architecture|engine map]]. The order layer (`include/pycauset/order`, `src/order`, the spaces in `src/causet`) holds and
answers a causal set's order. One waist (`Relation`) serves three representations (stored bits,
points in a space, edge lists) as tiles, passes, cursors and capabilities (a dominance chart, a pair
probe, sparse rows); one family kernel per question (products, counts, ranks, reduction, intervals,
restriction, closure, materialise, sweeps) consumes them and computes exactly, so every route gives
the same answer and the planner may choose by cost. This chapter shows the waist, the planner's
decisions, a sprinkle-then-links sequence, every engine caller of `order::`, and how each family
uses the shared layers.

## Charts and components

### The waist: producers, capabilities, families

```mermaid
flowchart LR
    subgraph producers["representations (producers)"]
        spr["Sprinkler::sprinkle_points (causet/Sprinkler.cpp)"] --> ep["EmbeddedPoints: points in RAM, a space"]
        sp["CausalSpacetime: causality, row_test, any_precedes, dominance_chart (causet/Spacetime.hpp)"] --> ep
        sb["StoredBits: a DenseMatrix bool or TriangularMatrix bool, RAM or file"]
        eb["EdgesBuilder"] --> ed["Edges: CSR lists in RAM"]
        wc["WithoutChart: Route PointsRows wrapper"]
    end
    subgraph waist["Relation (order/Relation.hpp)"]
        pair["pair(i, j): the scalar definition"]
        pass["pass(): RowPass, then rows(i0, i1, min): RowSource of BitRows blocks"]
        cur["cursor(): RowCursor, any row by index"]
        res["resident(): every row in place, or null"]
        dom["dominance(): DominanceChart + SweepPlan"]
        spa["sparse(), sparse_transposed(): SparseRows"]
        prb["probe(): PairProbe"]
    end
    ep --> pair & pass & cur & dom & prb
    sb --> pair & pass & cur & res
    ed --> pair & pass & cur & spa
    wc --> pair & pass & cur & res
    sb -.-> srows["io::StoredRows cursor + choose_read_route"]
    subgraph fams["families (src/order/families)"]
        prod["products: product, product_int, closure_product"]
        cnt["counts: count_product, relation_count"]
        rk["ranks: chain_ranks"]
        red["reduction: links, links_without_rows, links_by_probe"]
        itv["intervals: intervals"]
        mat["materialise"]
        rst["restriction"]
        clo["closure, percolation"]
        swp["Sweeps: dominance_sums, dominance_ranks, dominance_links"]
    end
    dom --> swp
    swp --> prod & cnt & rk & red
    spa --> prod & cnt & rk
    res --> prod & cnt
    pass --> prod & cnt & rk & mat
    cur --> red & itv & rst & clo
    prb --> red
    exact["ExactSum.hpp: grid_of, lift, lower, to_integer"] --> prod
    red --> ed
    itv --> ed
    mat --> sink["io::Stored sink: a new TriangularMatrix bool"]
    rst --> sink
    clo --> sink
    prod --> ybuf["caller's buffer (y)"]
    cnt --> ybuf
```

### The planner's decisions

```mermaid
flowchart TD
    call["an engine entry asks for C's relation"] --> pend{"pending_relation(C): storage pending with a RelationRecipe?"}
    pend -- no --> sbits["StoredBits::of(C): stored bits (or null: not a bool matrix)"]
    pend -- yes --> route{"order::route()"}
    route -- Bits --> bp["build_planned(C): PlannedBuild, mapper.ensure(), materialise"] --> sbits
    route -- PointsRows --> wcr["WithoutChart(r): no chart, lists, probe"]
    route -- "Auto or Points" --> rel["the relation itself: points or edges (kernel log order.route)"]
    rel --> fam{"which family?"}
    fam -- "products in Krylov" --> bfp{"build_for_passes: Auto, rows from points, no chart, passes at least 4, derived_fits?"}
    bfp -- yes --> bp
    bfp -- no --> keep["stay on points"]
    fam -- "links (CausalMatrix.cpp)" --> lk{"Auto and pending?"}
    lk -- yes --> chart{"links_without_rows: chart pays?"}
    chart -- yes --> edges["Edges from the staircase sweep"]
    chart -- no --> big{"n at least kProbeLinksFrom (65,536) and a probe?"}
    big -- yes --> probe["links_by_probe: Edges, no bits"]
    big -- no --> brod
    lk -- no --> brod{"build_for_rows_on_demand: Auto, not resident, not lists, derived_fits?"}
    fam -- intervals --> brod
    brod -- yes --> bp
    brod -- no --> walk["the family over the relation's cursor (Points: links() still tries chart, then probe)"]
    fam -- "LAPACK input, slab LU and Cholesky, expm sqrtm logm" --> bp
    fam -- "any other reader of the storage" --> notice["MemoryMapper::ensure: before_realize, build notice at 64 MiB or more, materialise"]
```

### One sequence: `c = st.sprinkle(n); c.links()`

```mermaid
sequenceDiagram
    participant U as user
    participant Py as causet.py / spacetime.py
    participant B as bind_order.cpp / bind_math.cpp
    participant S as Sprinkler + CausalSpacetime
    participant EP as EmbeddedPoints
    participant RM as RelationMatrix.cpp
    participant CM as CausalMatrix.cpp
    participant DC as DerivedCache
    participant F as Reduction / Sweeps
    U->>Py: st.sprinkle(n, seed)
    Py->>Py: _resolve_seed, _stream_seed(seed, n, space)
    Py->>B: _sprinkle_points(native space, n, key)
    B->>S: sprinkle_points (without the GIL)
    S-->>B: coordinate-major points, time-sorted
    B->>EP: EmbeddedPoints(space, coords) (checks time order, builds the chart in 2D)
    Py->>B: _relation_matrix(points)
    B->>RM: relation_matrix(r): TriangularMatrix bool over MemoryMapper::pending(materialise), ReadOnly
    U->>Py: c.links()
    Py->>Py: _require_order (ReadOnly: nothing to check)
    Py->>B: _transitive_reduction(C) (watched)
    B->>CM: transitive_reduction(C)
    CM->>DC: cached(C, "links")
    alt first call
        CM->>RM: route() Auto and pending_relation(C)
        CM->>F: links_without_rows (2D: dominance_links)
        opt no chart or it does not pay
            CM->>F: links_by_probe when n is at least 65,536
            opt below that, or no probe
                CM->>RM: build_for_rows_on_demand (derived_fits: materialise the bits)
                CM->>F: links(relation_of(C)): the cursor walk with the transitivity check
            end
        end
        F-->>DC: Edges (EdgesBuilder)
    end
    DC-->>CM: shared Edges
    CM->>RM: relation_matrix(Edges): a new read-only L, pending
    RM-->>Py: L (lists answer products, sums, ranks, closures; anything else builds L's bits)
```

### Components

| Component | Files | Owns or decides | Key entry points | Called by | Calls | Deeper doc |
|---|---|---|---|---|---|---|
| Relation waist | `include/pycauset/order/Relation.hpp` | the tile form (`BitRows`), the four schedules, the capabilities | `Relation::pair/pass/cursor/resident/dominance/sparse/probe`, `RowPass::rows`, `RowSource::next`, `parallel_size` | every family, `edit_violation`, `natural_labelling`, `_order_line` | (interfaces) | `documentation/internals/Order Layer.md` "Tiles" |
| StoredBits | `include/pycauset/order/StoredBits.hpp`, `src/order/StoredBits.cpp` | the stored representation; the read route of a pass | `StoredBits::of`, `pass`, `cursor`, `resident` | `relation_of` | `cls::bit_triangle`, `cls::dense_bits`, `access::packed_layout`, `core::choose_read_route`, `io::StoredRows`, `io::pieces_by_bytes` | Order Layer.md; `core/StoredRows.hpp` |
| EmbeddedPoints | `include/pycauset/order/EmbeddedPoints.hpp`, `src/order/EmbeddedPoints.cpp` | points in natural labelling; rows by the row test; chart; probe | constructor, `pair`, `pass`, `cursor`, `probe`, `coords` | `_EmbeddedPoints`, `_sprinkle_points`, `relation_matrix` | `CausalSpacetime::row_test/causality/any_precedes/dominance_chart`, `DominanceChart::build`, `PoolScratch`, `ParallelFor` | Order Layer.md "Spaces" |
| Edges, EdgesBuilder | `include/pycauset/order/Edges.hpp`, `src/order/Edges.cpp` | sparse relations; transposed lists once | `Edges(n, ptr, cols)`, `sparse`, `sparse_transposed`, `EdgesBuilder::add/finish` | reduction, intervals, sweeps (`dominance_links`), `_Edges`, the derived-cache import | `PoolScratch`, `triangular_layout` | Order Layer.md "lists capability" |
| WithoutChart | `src/order/RelationMatrix.cpp:33-43` | the PointsRows route (no chart, lists, probe) | (internal) | `relation_of` | the wrapped relation | Order Layer.md "Forcing" |
| DominanceChart, SweepPlan | `Relation.hpp:153-171`, `src/order/families/Sweeps.cpp` | sorted orders by a, b; the per-chart sweep plan; whether the chart pays | `DominanceChart::build`, `sweep_plan`, `dominance_sums`, `dominance_ranks`, `dominance_links` | products, counts, ranks, reduction | `ParallelBlocks`, `long_run_check_interrupt`, `Relation::pair` (near-cone pairs) | Order Layer.md "Spaces", `Spacetime.cpp` (the margin proof) |
| Products family | `src/order/families/Products.cpp` | the route by size and density; waves | `product<T>`, `closure_product`, `product_int<I>`, `lanes_product`, `rows_pass` | `bit_matvec`, closure matvec, `closure_block_multiply`, `closure_block_product`, `count_product`, `_order_family` | `exact::grid_of/lift/lower`, `core::Plan` (scatter only), `RowPass`, `PoolScratch`, `ParallelForFew`, sweeps | Order Layer.md "Families", "Compute domains" |
| Counts family | `src/order/families/Counts.cpp` | popcount routes, bit-sliced counters | `count_product`, `relation_count` | `bit_matvec`, `count_ones`, `relation_extremes`, `ReduceFamily` value counts | `product_int`, `dominance_sums`, `RowPass` | Order Layer.md |
| Ranks family | `src/order/families/Ranks.cpp` | label-order pushes | `chain_ranks(Relation)` | `pycauset::chain_ranks`, `_order_family` | `dominance_ranks`, `RowPass`, `ParallelFor` | Order Layer.md |
| Reduction family | `src/order/families/Reduction.cpp` | links walk, probe walk, transitivity check | `links`, `links_without_rows`, `links_by_probe`, `kProbeLinksFrom` | `transitive_reduction`, `_order_family` | cursor, probe, `dominance_links`, `EdgesBuilder` | Order Layer.md |
| Intervals family | `src/order/families/Intervals.cpp` | walk vs rows-and-columns schedule | `intervals`, `walk_is_cheaper`, `columns_of`, `walk_rows` | `interval_counts`, `_order_family` | `InOrderRows` (pass), cursor (futures), `family_plan`, `PoolScratch`, `popcount_and_until`, `EdgesBuilder` | Order Layer.md |
| Materialise family | `src/order/families/Materialise.cpp` | bits of any relation | `materialise` | the pending producer, `_order_family` | `RowPass`, `io::Stored` | Order Layer.md "Derived values" |
| Restriction family | `src/order/families/Restriction.cpp` | sub-orders as bits | `restriction` | `_restrict_bits` | `ChosenRows` (pass around the chosen rows out of core; else cursor), `io::Stored` | Order Layer.md |
| Paths family | `src/order/families/Paths.cpp` | path counts A B (`C @ C`): A's rows in order, B's on demand | `path_counts<O>` | `bit_triangular_kernel` (CpuMatmul.cpp) | `InOrderRows`, cursor, `family_plan`, `io::Rows`, `PoolScratch`, `throw_if_stopped`, AVX2 adders | Order Layer.md |
| Closure family | `src/order/families/Closure.cpp` | transitive closure; percolation draws | `closure`, `percolation`, `close_rows` | `_closure`, `_percolation` | cursor, `io::Stored` (read back), `io::Bits`, `throw_if_stopped` | Order Layer.md |
| Exact sums | `include/pycauset/math/ExactSum.hpp` | fixed and count domains | `grid_of`, `lift`, `combine`, `lower<F>`, `to_integer<I>`, `kMaxParts`, `kOneDigit` | products family; `MatVec.cpp` (parts), `CpuSolverMatvec.cpp` | | Order Layer.md "Compute domains" |
| Relation matrix and planner | `include/pycauset/order/RelationMatrix.hpp`, `src/order/RelationMatrix.cpp` | pending storage; the route; planned builds; the build notice hook; edits; moved points | `relation_matrix`, `pending_relation`, `relation_of`, `Route`, `set_route`, `PlannedBuild`, `build_planned`, `build_for_passes`, `build_for_rows_on_demand`, `edit_violation`, `moved_matrix`, `bits_bytes`, `set_build_notice`, `family_plan`, `triangle_bytes`, `row_ranges` (the families' worker ranges), `RelationRecipe::realized` (built bits keep the chart and lists) | every engine caller below; bindings | `MemoryMapper::pending/ensure`, `core::Plan::derived_fits`, `debug_trace::log_only`, `materialise`, `io::Stored` | Order Layer.md "The planner", "The causal matrix as a matrix"; `LAZY.md` L3 |
| Causal-matrix kernels | `include/pycauset/math/CausalMatrix.hpp`, `src/math/CausalMatrix.cpp` | the links planner rule; derived-value keys; non-natural ranks; natural labelling | `transitive_reduction`, `interval_counts`, `chain_ranks(MatrixBase)`, `longest_chain`, `natural_labelling` | `bind_math.cpp`, `bind_order.cpp` | `cached`, `relation_of`, families, `write_out`, `io::Stored` | Order Layer.md |
| Spaces | `include/pycauset/causet/Spacetime.hpp`, `src/causet/Spacetime.cpp` | the pair test, row test, list test, chart, sampling, volume | `CausalSpacetime`, `MinkowskiDiamond`, `ConformalDiamond`, `DominanceCube`, `uniform01` | sprinkler, EmbeddedPoints | | Order Layer.md "Spaces" |
| Sprinkler | `include/pycauset/causet/Sprinkler.hpp`, `src/causet/Sprinkler.cpp` | block seeds, time sort | `Sprinkler::sprinkle_points` | `_sprinkle_points` | `generate_point`, `long_run_check_interrupt` | `causet.py` `_stream_seed` |
| Bindings: order | `src/bindings/bind_order.cpp` | the notice queue; private hooks | `_EmbeddedPoints`, `_Edges`, `_relation_matrix`, `_sprinkle_points`, `_order_line`, `_restrict_bits`, `_edges_lists`, `_moved_matrix`, `_natural_labelling`, `_closure`, `_percolation`, `_points_matrix`, `_build_bits`, `_set_order_route`, `_set_build_notice_bytes`, `_take_build_notices`, `_row_test`, `_any_precedes`, `_order_family` | Python | the order layer, `core::set_operation_end_hook` | Order Layer.md "Where it lives" |
| Bindings: spaces and math | `src/bindings/bind_causet.cpp`, `src/bindings/bind_math.cpp:21-62` | | `_MinkowskiDiamond`, `_ConformalDiamond`, `_DominanceCube`; `_transitive_reduction`, `_interval_counts`, `_chain_ranks`, `_longest_chain` | `spacetime.py`, `causet.py` | `CausalMatrix.cpp` | |
| CausalSet (Python) | `python/pycauset/causet.py` | the user flows; write policy choice; validation | `CausalSet`, `_from_points`, `_sprinkled`, `links`, `interval_*`, `layers`, `longest_chain`, `past/future/interval`, `restrict`, `coordinates`, `_move`, `save/load` | users, `persistence.py`, `synthetic.py`, `vis.py` | bindings above | `documentation/guides/Causal Sets.md` |
| Spaces (Python) | `python/pycauset/spacetime.py` | the registry `_SPACES`; sampler version | `MinkowskiDiamond`, `DeSitter`, `FLRW`, `KOrder`, `sprinkle` | users | `_native` spaces, `CausalSet._sprinkled` | |
| Synthetic orders | `python/pycauset/synthetic.py` | generators | `chain`, `antichain`, `transitive_percolation`, `product_order`, `poset`, `_closed` | users | `_Edges`, `_closure`, `_percolation` | |

## How it works

### The waist (`Relation.hpp`)
- The `Relation` interface has nine virtual or inline members, `pair`, `pass`, `cursor`, `resident`, `dominance`, `sparse`, `sparse_transposed`,
  `probe`, plus `layout()` (the row table every family indexes even when it reads no rows)
  (`include/pycauset/order/Relation.hpp:111-144`). `PairProbe` (`:87-95`) and `SparseRows`
  (`:101-106`) are capabilities next to `DominanceChart` (`:153-171`).
- Every producer lays its rows out in the causal matrix's own triangle table:
  `Relation::strict_triangle` calls `triangular_layout(n, false, 1, 64)` (defined in
  `src/order/RelationMatrix.cpp:46-51`, not in a file of the waist), so a row block of points or
  edges is byte-compatible with stored bits and `materialise` is one `memcpy` per piece
  (`src/order/families/Materialise.cpp:46`).
- `parallel_size` (`Relation.hpp:174`, 2^20 bits) is the waist's one size rule; Counts has its
  own (`count_parallel`, 2^24, `Counts.cpp:31`) and Products its own (`kRowPassCols = 32768`,
  `Products.cpp:484`).
- `DominanceChart::build` lives in `src/order/families/Sweeps.cpp:22-38`; the header comment
  that names "Dominance.cpp" is stale (`Relation.hpp:152`). The chart's `SweepPlan` (six n-long
  `uint64` arrays plus up to 2^24 near-cone pairs, about 256 MB) is memoised on the chart by a
  `once_flag` (`Relation.hpp:168-170`, `Sweeps.cpp:168-208`), outside the derived-value cache
  and undeclared to any plan.

### The three representations
- **StoredBits** (`src/order/StoredBits.cpp`): `of()` accepts a `DenseMatrix<bool>` (rectangular
  rows, `stride`) or a `TriangularMatrix<bool>` (offsets, `diag`) through
  `cls::bit_triangle` / `cls::dense_bits` (`:15-35`). Its `pass()` asks
  `core::choose_read_route(*mapper)` itself (`:87`) and serves each range through an
  `io::StoredRows` cursor with `io::pieces_by_bytes(..., io::kScanPieceBytes, ...)` and
  `Passes::once` (`:58-63`), read ahead one piece (`:68`). `from_memory` reports the resident
  prefix of a file on the explicit route (`:92-94`). `cursor()` and `resident()` are raw
  pointers into the mapping (`:102-109`, `StoredBits.hpp:28`): every rows-on-demand family (reduction,
  intervals, restriction, closure input, `edit_violation`, `natural_labelling`) and the
  products' byte tables, serial loop and `count_product` read a file-backed matrix through the
  mapping, with no read-ahead and no stored-rows source.
- **EmbeddedPoints** (`src/order/EmbeddedPoints.cpp`): always in RAM (`std::vector<double>`
  coordinate-major, `:14-34`); the constructor checks time order and builds the chart when the
  space offers one (`:27-33`). Row blocks are made by `space.row_test` into a
  `core::PoolScratch<uint64_t>` of about 4 MB (`kPiece`, `:84`), rows of a piece tested by
  `ParallelFor` (`:75`); a cursor row costs n pair tests every call (`:103-115`). `pair(i, j)`
  allocates two `std::vector<double>` per call (`:36-46`), which every scalar caller pays
  (`TriangularMatrix<bool>::get`, `_order_line`'s column, `edit_violation`, `longest_chain`,
  `moved_matrix`, the sweeps' near-cone pairs). The probe copies listed points into a growing
  `PoolScratch<double>` (`:118-152`).
- **Edges** (`src/order/Edges.cpp`): CSR in RAM only (`std::vector`), `n < 2^32` (`:16`); the
  constructor validates every row (`:14-34`); the transposed lists are made on first call under
  a `once_flag` (`:43-58`); rows are expanded into `PoolScratch` (`:77-96`). `EdgesBuilder`
  joins ranges made in parallel (`:142-167`). `Edges::bytes()` (`:60-63`) has no caller.
- Edges are made by three producers: the
  reduction (`links`, `links_by_probe`, `dominance_links`), the intervals family (layer
  relations), and the bindings (`_Edges`, `bind_order.cpp:146-157`) for `synthetic._closed`
  and the tests. A synthetic set itself is never edges: `_closed` closes the lists into stored
  bits (`synthetic.py:59-68`, `bind_order.cpp:290-300`), and `transitive_percolation` makes bits
  directly (`Closure.cpp:133-162`).
- A fourth relation class exists: `WithoutChart` (`RelationMatrix.cpp:33-43`), the
  `Route::PointsRows` wrapper. It forwards `pair`, `pass`, `cursor`, `resident` only, so it hides
  the probe as well as the chart and the lists.

### Families: questions, routes, reads, writes
- **products** (`Products.cpp`): one entry `lanes_product` (`:513-530`) picks, in order, the
  sweeps (`dominance_sums`), the lists (`sparse_sums`, `:488-505`), the serial loop
  (`!parallel_size`, resident only), the byte tables (one direction, `w <= 2`, `cols < 32768`,
  set fraction at least 5% by a 1-in-16 row sample `tables_pay`, `:469-482`; resident only), else
  the row pass (`rows_pass<G, S>`, `:221-332`). The row pass makes a `core::Plan` only when it
  scatters (`S`): route `order.rows_pass`, working bytes a constant 1 GiB for one lane or 4 GiB
  (`:249-266`); gather-only passes (`C @ x`) and every other route make no plan. The wave
  buffer is `new int64_t[]` (`:274`). The lifted operand (`Lifted::lanes`, n x L int64) and the
  outputs (`out`, or `up` and `down` for the closure) are `std::vector`s of n x L x 8 bytes each
  (`:539`, `:568`, `:584`), none declared to a plan: at n = 10^6 and 16 lanes that is three
  128 MB buffers beside the plan's 4 GiB.
- `product_int` lifts an int64 vector with `exact::kMaxParts` and converts with
  `exact::to_integer<I>` (throws `std::overflow_error`) (`:601-611`); its instantiations stop at
  `uint32` (no `uint64`) (`:612-618`).
- **counts** (`Counts.cpp`): `count_product` (a bool vector) takes `resident()` (popcount of
  row AND shifted x, or Harley-Seal bit-sliced column counters in 256 KB bands, `:35-184`);
  without `resident` (points, edges) it converts x to int64 and calls `product_int`, which then
  takes the sweeps or the lists (`:37-45`). `relation_count` takes the lists' length, then the
  sweep with x = 1, then a `pass()` in up to 256 ranges (`:190-236`). Only `relation_count` streams
  files; `count_product` reads a file through the mapping.
- **ranks** (`Ranks.cpp`): chart (`dominance_ranks`, `Sweeps.cpp:322`), lists (a serial loop over
  edges, `:30-34`), else one `pass()` front to back in 256-row sub-blocks with column ranges by
  `ParallelFor` (`:51-67`). Not cached by any caller.
- **reduction** (`Reduction.cpp`): `links()` tries `links_without_rows` (chart staircase,
  `dominance_links`), then `links_by_probe` (any relation with `probe()` and no `resident`, at
  any size), then the cursor walk with a per-range `std::vector<uint64_t> covered` and the
  transitivity check (`:79-159`). The probe route skips the transitivity check (`:33-34`); the
  chart route checks its exactness by the pair test.
- **intervals** (`Intervals.cpp`): two schedules picked by `walk_is_cheaper` (`:175-196`), which
  is itself a full cursor pass over every row (n^2 / 2 pair tests for points left unbuilt). The
  walk keeps `K = kmax + 1` bit planes in `PoolScratch` (`:108`) and checks transitivity; the
  rows-and-columns schedule builds `Columns` (n^2 / 16 bytes, a `std::vector`, `:46-87`) and does
  **not** check transitivity. No chart, lists or probe shortcut.
- **materialise** (`Materialise.cpp`): up to 256 byte-balanced ranges (`row_ranges`), one `pass()` source
  each, written through `io::Stored` (`res.write`, `res.done`). The result is a
  `TriangularMatrix<bool>(n, "")` whose RAM or file placement is the object factory's
  (initialize_storage). Schedule: any order.
- **restriction** (`Restriction.cpp`): the kept elements' rows through `ChosenRows` (out of core:
  ranges of the pass around them; else a cursor row each), m^2 / 2 bit reads, rows written
  through `io::Stored`.
- **closure / percolation** (`Closure.cpp:41-99`): one kernel `close_rows`, rows claimed back
  to front by an atomic counter, a row waiting (spin and `yield`) for rows it ORs; written
  through `io::Stored(..., read_back = true)` and read back through `io::Bits::row` (the range
  writer's stripe or the mapping). Ctrl-C by `core::throw_if_stopped` every 256 rows
  (`:63`). The `done` flags are a raw `new std::atomic<bool>[n]` (`:49`). Percolation's draws are
  SplitMix64 of (key, i, j), a pure function (`:133-162`).
- **sweeps** (`Sweeps.cpp`): three shortcuts over the chart: `dominance_sums` (Fenwick trees,
  one task per sweep and lane group, `std::vector` trees, `:226-300`), `dominance_ranks`
  (divide and conquer, `:322`), `dominance_links` (staircase, `:460`). Each first asks
  `sweep_plan(...).pays` (near-cone windows at most 2^16 + n^2 / 128, `:174`) and returns false
  (the caller takes the rows) when the chart does not pay, logging `order.rows: near-cone pairs`
  (`:219-224`).
- Progress and Ctrl-C come from `ParallelFor*`'s `long_run_tick` (`src/core/ParallelUtils.cpp:260,
  328, 390`) and the sweeps' `long_run_check_interrupt`. Serial loops have neither:
  `natural_labelling` (`CausalMatrix.cpp:140-227`), `chain_ranks` over lists (`Ranks.cpp:30`),
  `edit_violation` (`RelationMatrix.cpp:144-192`), the predecessor walk of `longest_chain`
  (`CausalMatrix.cpp:128-135`), `_order_line` (`bind_order.cpp:237-262`) and the sprinkler's
  generation loop (one thread, `Sprinkler.cpp:35-48`, which polls only between blocks of 10,000).

### The planner and `core::Plan`
- The planner is split over two files. `RelationMatrix.cpp` holds `relation_of`, `Route`,
  `build_planned`, `build_for_passes` (`:250-257`) and `build_for_rows_on_demand`
  (`:259-264`). The links route (chart sweep first, the probe from `kProbeLinksFrom = 2^16`
  elements, else build-then-walk) is decided in `transitive_reduction`
  (`src/math/CausalMatrix.cpp:36-48`), outside the planner, and only under `Route::Auto`.
- The planner's only contact with `core::Plan` is `Plan::derived_fits(bytes)`, which is
  `bytes <= budget::room() / 2` (`src/core/MemoryPlan.cpp:326`): a static question that does not
  see an open plan's claim. The build it orders (`materialise`) makes a new
  `TriangularMatrix<bool>` through the object factory with no `Cost` of its own.
- Four engine entries call `build_planned` unconditionally, after their plan is made and with
  no `derived_fits` check: `lapack_input` (`Decompositions.cpp:94`), `slab_cholesky`'s compute
  (`:198`), `slab_factor` (`:228`), and `kernel_input` of the matrix functions
  (`MatrixFunctions.cpp:131`). The bits are not named in those plans' Costs.
- `build_for_passes` is asked once, by the block Krylov-Schur eigensolver, with
  `mcap / w` passes, before its plan (`CpuBlockKrylov.cpp:469-471`).
- `kPaysFromPasses = 4` is a file-local constant (`RelationMatrix.cpp:124`), not in the header.

### `RelationMatrix`: pending storage
- `relation_matrix(r)` makes `TriangularMatrix<bool>(n, MemoryMapper::pending(producer,
  RelationRecipe))`; the producer captures the relation (not the recipe) and runs
  `materialise(*r)` (`RelationMatrix.cpp:74-89`). `RelationRecipe::before_realize` logs
  `order.build: bits, planned|on read` and calls the build notice once per recipe unless a
  `PlannedBuild` is open on the thread (`:65-72`); the notice threshold (64 MiB) and the
  queueing for pool threads live in the bindings (`bind_order.cpp:84-140`), shared with other
  notices through `pycauset_bindings::notice`.
- What realizes it: any `MemoryMapper::ensure()`, i.e. any reader that asks for the data:
  `access::layout_of(...).stored_row` (the path-count and Gram kernels in `CpuMatmul.cpp:974-999,
  1018`, `BitClosure::packed` in `BitClosureMatrix.hpp:302`), `write_out` and `convert` (the
  `chain_ranks` / `longest_chain` route for non-causal input, LAPACK inputs), exports, the save
  payload, element-wise operations, `StoredBits::of` (`StoredBits.cpp:31`), and explicitly
  `build_planned` (`RelationMatrix.cpp:242-248`).
- `pending_relation` tells recipes apart by `std::dynamic_pointer_cast<const RelationRecipe>`
  (`:95`, `:244`).
- A links or layer matrix is a **new** `relation_matrix` object on every call
  (`CausalMatrix.cpp:49`, `:63`): the edges are cached on C's storage, but each `c.links()`
  returns a matrix with a fresh pending mapper. Derived values of L (its eigenvalues, the 4D
  Pauli-Jordan operator's, which is a closure over L) and any bits built for L are not shared
  between two calls of `c.links()` or `c.pauli_jordan(4)` (`construct.py:751-752`).
- Write policy has three values, not one flag: `Free`, `ReadOnly`, `Order`
  (`PersistentObject.hpp:59-81`). Sprinkled sets, loaded point sets and seeded synthetic sets
  (`transitive_percolation`) get `ReadOnly` (`causet.py:423`, `synthetic.py:55`); a set made
  from a matrix, a poset string, `chain`, `poset`, `product_order`, `antichain` or `restrict`
  of a matrix set gets `Order` (`bind_matrix.cpp:647-653`, `causet.py:404`): single element
  writes pass `order::edit_violation` (`matrix_indexing.cpp:810-821`), other writes clear
  `order_checked` and `_require_order` revalidates before the next order question
  (`causet.py:605-614`). `moved_matrix` and `relation_matrix` results are `ReadOnly`
  (`RelationMatrix.cpp:87`, `:238`).
- `moved_matrix` reads the old bits through `t->data()` (the mapping, `RelationMatrix.cpp:217`)
  and writes every row through `io::Stored` (`:218-237`); no plan.

### Derived values
- Cached on C's storage through `cached<T>` (`DerivedCache.hpp:101`): `links` (an
  `shared_ptr<const order::Relation>`, `CausalMatrix.cpp:36`) and `intervals|kmax|layers` (an
  `order::IntervalCounts`, `:57`). The sum (relation count) through
  `derived_algebra::scalar(... "sum")` (`Reductions.cpp:142-144`).
- Not cached: chain ranks, `longest_chain` (which computes ranks again), `relation_extremes`
  (`Reductions.cpp:444-470`, a full count each call), `natural_labelling`, `_order_line`.
- `interval_abundances(kmax)` asks `(kmax, 0)` and `interval_layers(k)` asks `(k - 1, k)`
  (`causet.py:677`, `:694`): different keys, so the two calls compute the family twice.
- The links are saved with a file: `_derived_cache_export_objects` writes an edges relation as
  signature `E` (ptr `uint64`, cols `uint32`) and `_derived_cache_import_objects` rebuilds the
  `Edges` (`bind_persistence.cpp:227-240`, `:280-284`). Interval counts are not saved (no
  `any_cast` matches `IntervalCounts`). Cached entries have no size gate: a 4D links relation at
  n = 10^6 (about 600 MB of lists) is held in RAM, unaccounted by the budget.

### Engine callers of `order::` outside `src/order`
- `CpuSolverMatvec.cpp`: `bit_matvec` (`:45-79`: bool vector to `count_product`, integer vector to
  `product_int`, float to `product`), `closure_product_ok` / `closure_block_multiply`
  (`:93-120`), the closure matvec (`:204-222`) and the cast view `k * C` (`:226-258`). The `k * C`
  route rounds the product to double and then multiplies by L (`:252-255`): two roundings where
  L is not a power of two, not one correctly rounded conversion.
- `MatVec.cpp`: `closure_block_product` (`:1260-1345`): `C @ X`, `X @ C`, `iD @ X` for up to 64
  columns, in chunks of 16 columns (`kChunk`, `:1326`), each chunk a separate pass over the
  relation; `matrix_block_multiply` (`:1235-1241`) routes `BlockSums::OneDigit` to
  `closure_block_multiply`. `closure_int_matvec` (`:278-305`) makes two matvecs (one on a
  `transposed_clone`), not one closure pass.
- `Reductions.cpp`: `count_ones` (`:75-77`) and `relation_extremes` (`:444-470`, only for
  pending relations); `StreamFamily.hpp` `whole_total` (value counts of a two-valued triangle from
  `relation_count`); `ReductionsAxis.cpp:82`, `:190` (axis sums of a pending relation refuse
  the line readers and go to the caller's product route, `ones @ C`). Every other axis
  reduction of a pending C (`any`, `max`, `count_nonzero` along an axis) reads the storage and
  builds the bits.
- `TriangularBitMatrix.cpp:150-153`: `get` asks `pending_relation` (not `relation_of`) and
  answers by `pair`.
- `matrix_indexing.cpp:810-821`: `element_set_checked` asks `edit_violation`.
- `bind_persistence.cpp:227`, `:283`: the links' lists in a file.
- `CpuBlockKrylov.cpp:470`, `Decompositions.cpp:94, 198, 228`, `MatrixFunctions.cpp:131`: the
  planned builds above.
- **Bypasses** (verified): the path count `C @ C` (`bit_triangular_kernel`,
  `CpuMatmul.cpp:959-1006`) reads `access::layout_of(*A).stored_row` and so builds the bits of a
  points set or of an edges L; its per-thread row buffer is a `std::vector<int32_t>` (`:980`);
  the Gram products `C @ C.T` / `C.T @ C` (`bit_x_bit_kernel`, `:1008-1030`) write the triangle
  out dense first. `validate_causal_matrix` uses this `M @ M` (`causet.py:73-77`), so matrix
  sets are validated outside the layer, beside the reduction walk's and `edit_violation`'s own
  transitivity checks.
- `natural_labelling` (`CausalMatrix.cpp:140-227`) is an order-layer client (cursor over
  `relation_of`, writes through `io::Stored` + `io::Bits`) that lives in `src/math`; `ranks_dense` (`:71-103`) is a second chain-rank algorithm over a
  `write_out` dense copy read through `d.data()`, for bool matrices not in natural labelling.

### Spaces, sprinkler, Python
- `bind_causet.cpp` binds the space classes only (`_MinkowskiDiamond`, `_ConformalDiamond`,
  `_DominanceCube`; no trampoline for `CausalSpacetime`); the sprinkler and the representations
  are bound in `bind_order.cpp` (`_sprinkle_points`, `:224-233`; `_EmbeddedPoints`, `:190-210`).
  So a space written in Python cannot reach the engine. Python spaces (`spacetime.py`) wrap a native one each and
  register in `_SPACES` by class name for files and pickles (`spacetime.py:25, 56-58, 44-46`).
- The sprinkler stores every point as its own `std::vector<double>` (n heap blocks) before
  sorting by time and copying coordinate-major (`Sprinkler.cpp:28-76`); serial, unplanned.
- `_points_matrix` (the saved payload of a point set) writes n x d values by `DenseMatrix::set`
  one at a time (`bind_order.cpp:319-329`), not through the sink.
- NumPy after the engine: `layers()` (`argsort`, `bincount`, `split`, `causet.py:809-812`),
  `past` / `future` / `interval` (`flatnonzero`, `:719-732`), `_move`'s relabelling (`argsort`,
  `:970`), `_poset_string` builds an n x n NumPy bool matrix (`:244`), `synthetic._closed` builds
  CSR with `np.unique` / `bincount` (`synthetic.py:59-68`), `validate_causal_matrix` takes a
  non-PyCauset input through `np.asarray` (`causet.py:52`). `is_chain` / `is_antichain` loop over
  `C[i, j]` element reads, one binding call each (`causet.py:769-789`).

## Adoption

Cells: dtype, class, reads, plan, sizes, writes, scratch, progress, lazy. "yes" = the shared
layer; "part" = some of it; "no" = local; "n/a" = not applicable.

| Routine | dtype | class | reads | plan | sizes | writes | scratch | progress | lazy / derived |
|---|---|---|---|---|---|---|---|---|---|
| `C @ x`, `C.T @ x`, float x (`bit_matvec` then `product`) | yes (the entry's promotion; one rounding) | yes (`cls::expect`, `relation_of`) | part: `read_rows` for x; the row pass through StoredRows; resident through the mapping for small or byte-table routes (`Products.cpp:520-526`) | part: none in the gather pass; the entry's matvec plan only | part: lane and tile constants (`kRB = 128`, `tile_cols`) | n/a (caller's vector) | part: `std::vector` lifted x and outputs (`Products.cpp:554, 568`) | yes (`ParallelForFew`) | yes: reads pending relations, no bits built |
| `C @ x` integer x (`product_int`) | part: `exact::to_integer` overflow rule beside the promotion | yes | as above | as above | as above | n/a | part: `std::vector` (`CpuSolverMatvec.cpp:65`) | yes | yes |
| `C @ x` bool x (`count_product`) | part: int64 counts narrowed in `bit_matvec` (`CpuSolverMatvec.cpp:59-63`) | yes | part: resident (mapping) only, file without read-ahead (`Counts.cpp:36-46`) | no | own (`kBandBytes = 256 KB`, 2^24 threshold) | n/a | no: `std::vector` counters | yes | yes (points and edges go to `product_int`) |
| `(C +- C.T) @ x`, `k (C - C.T) @ x` (closure matvec) | yes | yes (`cls::lazy_closure`) | part: row pass, StoredRows | part: the scatter makes `core::Plan` (`Products.cpp:248-266`) | part: waves from `plan.working()` with constant 1 or 4 GiB asks | n/a | part: wave buffer `new int64_t[]` (`:274`); `up`, `down` vectors (`:584`) | yes | yes |
| `k * C @ x` (cast view) | part: double then times L, two roundings (`CpuSolverMatvec.cpp:252-255`) | yes (`with_view<BitScaledMatrix>`) | as products | as products | as products | n/a | `std::vector` | yes | yes |
| integer closure `(C +- C.T) @ v` (`closure_int_matvec`) | part: local integer bound rules (`MatVec.cpp:285-291`) | yes | part: two passes, one over `transposed_clone` (`MatVec.cpp:296-297`) | no | n/a | raw loop into a DenseVector | n/a | yes | yes |
| `C @ X`, `X @ C`, `iD @ X`, w at most 64 (`closure_block_product`) | yes (`promotion::resolve` Matmul) | yes | part: `read_rows` of X into a `std::vector<complex>`; a relation pass per 16 columns (`MatVec.cpp:1326-1340`) | no own plan | own (`kChunk = 16`) | part: result built from a `std::vector` (`:1324`) | no: `std::vector` | yes | yes |
| eigensolver block product (`closure_block_multiply`, OneDigit) | yes (`kOneDigit`) | yes | as products | part: Krylov's `krylov_cost` plan; `build_for_passes` before it (`CpuBlockKrylov.cpp:469-471`) | part | n/a | as products | yes | yes: builds bits when 4+ passes, no chart, `derived_fits` |
| `sum(C)`, `relation_fraction` (`count_ones` then `relation_count`) | yes (int128) | yes | yes: `pass()` with StoredRows, lists' length, or the sweep | no | own (256 ranges) | n/a | `std::vector` partials | yes | yes: cached as `sum` (`Reductions.cpp:142`) |
| value counts of a two-valued triangle (`StreamFamily.hpp` `whole_total`) | yes | yes | yes (`relation_count`) | no | n/a | n/a | n/a | yes | not cached separately |
| `min` / `max` of C or `k * C` (`relation_extremes`) | part: int128 cells | yes | yes (`relation_count`) | no | n/a | n/a | n/a | yes | part: pending only, not cached (`Reductions.cpp:444-470`) |
| axis `sum` of a pending C (`ReductionsAxis.cpp:190`) | yes | yes | yes (product route) | caller's | caller's | caller's | caller's | yes | yes; other axis reductions build the bits |
| `c.links()` (`transitive_reduction`, `links`) | n/a (bits) | yes (`cls::causal`) | part: cursor through the mapping (no StoredRows); probe; chart | no (`derived_fits` only) | own (`kProbeLinksFrom`, ranges of 8) | part: `EdgesBuilder` (`std::vector`), no sink | no: `std::vector covered` per range (`Reduction.cpp:95`) | yes | yes: cached `links`; a new L object per call (`CausalMatrix.cpp:49`) |
| `interval_abundances`, `interval_layers` (`intervals`) | n/a (counts) | yes | part: cursor through the mapping; `walk_is_cheaper` is a full pass | no: the n^2 / 16-byte `Columns` copy is undeclared | own (`kRows = 64`, 16 kmax limit) | part: `EdgesBuilder` | part: planes in `PoolScratch`; `Columns`, `abs`, `found` in `std::vector` | yes | part: cached per `kmax|layers` key, two keys for the two calls; not saved |
| `layers()`, chain ranks (`chain_ranks`) | n/a | part: `cls::causal` else `write_out` dense and `ranks_dense` (`CausalMatrix.cpp:109-115`) | part: `pass()` (StoredRows); `ranks_dense` reads `d.data()` | no | own (`kBlock = 256`) | n/a (vector) | `std::vector` | part: the lists route is serial | no: not cached; NumPy argsort after (`causet.py:809-812`) |
| `longest_chain` | n/a | part (as ranks) | part: `pair` per candidate | no | n/a | n/a | n/a | no: serial walk (`CausalMatrix.cpp:128-135`) | no: ranks computed again |
| `past`, `future`, `interval` (`_order_line`) | n/a | yes (`cls::causal`) | part: row by cursor; column by n `pair` calls (`bind_order.cpp:251`) | no | n/a | NumPy array | n/a | no (serial, GIL released) | yes (no bits built) |
| `C[i, j]` read (`TriangularMatrix<bool>::get`) | n/a | yes | yes (`pending_relation` then `pair`) | n/a | n/a | n/a | part: `pair` allocates two vectors (`EmbeddedPoints.cpp:40`) | n/a | yes |
| `C[i, j] = v` on a matrix set (`edit_violation`) | n/a | yes | part: cursor and `pair` | no | n/a | the element write | `std::vector F` | no (serial) | n/a |
| `c.restrict(idx)` (points) | n/a | yes | n/a (NumPy row selection) | no | n/a | a new EmbeddedPoints | n/a | n/a | yes (no bits) |
| `c.restrict(idx)` (bits, `restriction`) | n/a | yes | part: cursor through the mapping | no | own (ranges of 16) | yes: `io::Stored` | n/a | yes | n/a |
| materialise (the pending producer, `_build_bits`) | n/a | yes | yes: `pass()` | part: `derived_fits` by the caller; LAPACK, slab and function entries build inside their plan with no Cost for the bits | own (256 ranges) | yes: `io::Stored` | n/a | yes | yes: realizes the pending storage, no version change |
| `_closure`, `synthetic.chain/poset/product_order`, poset strings | n/a | yes | part: cursor (edges expand rows) | no | own | yes: `io::Stored` with read back | part: `PoolScratch` rows; raw `new atomic<bool>[n]` (`Closure.cpp:49`) | yes (`throw_if_stopped`) | n/a |
| `transitive_percolation` (`percolation`) | n/a | n/a | n/a | no | own | yes: `io::Stored` | as closure | yes | n/a |
| `natural_labelling` | n/a | part: views written out first (`CausalMatrix.cpp:143`) | part: cursor | no | n/a | yes: `io::Stored` + `io::Bits` | `std::vector` indeg, heap | no (serial) | no |
| coordinate edit (`moved_matrix`) | n/a | yes (`cls::causal`) | part: old bits through `t->data()` (mapping) | no | own (ranges of 16) | yes: `io::Stored` | n/a | yes | yes: pending stays pending |
| sprinkle (`sprinkle_points`, `EmbeddedPoints`) | n/a | n/a | n/a | no | own (`BLOCK_SIZE = 10000`) | n/a (vectors) | no: a `std::vector` per point | part: polls between blocks, serial | yes (no bits) |
| save of a point set (`_points_matrix`, payload) | n/a | n/a | n/a | no | n/a | no: `DenseMatrix::set` per value (`bind_order.cpp:326`) | n/a | no | part: links saved as `E`, intervals not |
| `validate_causal_matrix` | part: `M @ M` int32 path counts | no: generic ops | no: `bit_triangular_kernel` reads `stored_row` (bypass) | no | n/a | n/a | `std::vector<int32_t>` per thread | yes | no: builds the bits of a pending input |
| `C @ C`, `C @ C.T` | part | no: outside the families | no: `access::layout_of` stored rows | no | own (256 chunks) | raw `writable_row` | `std::vector` | yes | no: builds bits of points and edges |
| `is_chain`, `is_antichain` | n/a | no | no: k^2 element reads from Python | no | n/a | n/a | n/a | no | yes (no bits) |

## Key call paths

- **`c = st.sprinkle(n)`**: `CausalSet._sprinkled` -> `_sprinkle_points` (`Sprinkler.cpp`) ->
  `_EmbeddedPoints` (chart built when the space offers one) -> `order::relation_matrix` (a
  `TriangularMatrix<bool>` over pending storage, `RelationRecipe`).
- **`c.links()`**: `transitive_reduction` (`CausalMatrix.cpp`) -> `cached<Held>` on C's storage ->
  chart staircase (`dominance_links`), the probe from 2^16 elements, or build-then-walk
  (`Reduction.cpp`) -> Edges -> a new `relation_matrix` over the lists.
- **`C @ x`**: `bit_matvec` (`CpuSolverMatvec.cpp`) -> `order::product` / `product_int` /
  `count_product` -> `lanes_product` (`Products.cpp`): sweeps, lists, serial loop, byte tables or the
  row pass (`order.rows_pass` plan when it scatters).
- **`c.interval_abundances(k)`**: `interval_counts` (`CausalMatrix.cpp`) -> `cached` ->
  `order::intervals` (`Intervals.cpp`): the walk or the rows-and-columns schedule.
- **A first read of a points set's bits**: `MemoryMapper::ensure` -> `RelationRecipe::before_realize`
  (the build notice) -> `order::materialise` (256 ranges, `io::Stored`).
- **`c.restrict(idx)`**: `_restrict_bits` (`bind_order.cpp`) -> `order::restriction` -> `io::Stored`.

## Where to read more

- `documentation/internals/Order Layer.md`: the design and its invariants, spaces, families,
  domains, planner, derived values, "Extending it". Read first for causal-set code.
- `documentation/dev/design/ORDER_LAYER.md`: decisions, rejected alternatives, measurements.
- `include/pycauset/order/Relation.hpp`, `Families.hpp`, `RelationMatrix.hpp`: the contracts,
  with the measurements behind `kProbeLinksFrom` and `kPaysFromPasses`.
- `include/pycauset/math/ExactSum.hpp`: the fixed domain (digits, grids, one rounding).
- `include/pycauset/causet/Spacetime.hpp` and `src/causet/Spacetime.cpp`: the space contract,
  the vectorised row tests, the chart's margin proof.
- `include/pycauset/math/DerivedCache.hpp`, `documentation/dev/design/DERIVED_CACHE.md`: the
  cache that holds links and intervals.
- `include/pycauset/core/PersistentObject.hpp:59-81`: the write policies.
- `python/pycauset/_internal/api/settings.py:723-774` (`set_order_route`).
- Tests: `tests/engine/test_order_points.py`, `test_order_edges.py`, `test_order_intervals.py`,
  `test_order_restriction.py`, `test_order_routes.py`, `test_points_causet.py`.
