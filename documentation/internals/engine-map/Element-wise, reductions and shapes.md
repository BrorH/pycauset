# Element-wise, reductions and shapes

Chapter of the [[internals/Architecture|engine map]]. The operator layer's routines: element-wise arithmetic, scalar operations, comparisons,
bitwise operations, binary functions, `where` / `clip`, conversions, reductions (whole and along
an axis), scans, gathers and shapes, structure checks, `kron` / `outer` and the vector products.
Most of them are one entry function over one of four families (map, zip, reduce, scan): the entry
resolves the dtype (promotion table, value bounds) and the result class (structure algebra), makes
the entry plan, and the family loops over the value reader and writes through the sink. This
chapter shows the machinery from an entry to the bytes, and for every routine how much of each
shared layer it uses.

## Charts and components

### The operator layer inside: from an entry to the bytes

```mermaid
flowchart TB
    subgraph ENTRY["Entry (src/math)"]
        e1["elementwise_entry, compare, bitwise, binary_function, where, clip"]
        e2["unary_math, scalar_op, negate, scalar_power, round, nan_to_num, angle, convert"]
        e3["sum, prod, extremes, count, contains, arg_extreme, reduce_axis"]
        e4["accumulate (cumsum, cumprod)"]
        e5["gathers, reshape, band, flip, ravel, scatters"]
    end
    subgraph PRE["Steps every zip entry takes (ZipEntry.hpp)"]
        tw["block::tilewise: grid lowered to leaves"]
        lz["lazy_zip / lazy_abs / lazy_cast: pending_result"]
        bs["broadcast_shape"]
        rt["runs_transposed: f(A^T, B^T) = f(A, B)^T"]
        rc["result_class: algebra, 1 x 1 operand as a map"]
    end
    subgraph DT["Dtype layer"]
        pr["promotion::resolve, resolve_scalar, resolve_power, resolve_float, resolve_compare, resolve_accumulate, compute_dtype_for"]
        vb["ValueBounds: int_range, bounded_int_dtype"]
        ms["measured / MeasuredReads / ReadProbe: bounds on the op's own read"]
        ex["extremes(): a reduce pass, kept in the storage cache"]
        dr["DtypeRules: Rules of T (wrap, complex order, isnan)"]
        dd["DTypeDispatch: visit_dtype, visit_matrix; ClassQuestions: cls::"]
    end
    subgraph CLS["Structure algebra"]
        sr["StructureResolver: resolve_result_structure, writable"]
        pt["Pattern.hpp: unary_result, stored_columns, StructuralRule, zero_result"]
    end
    subgraph RUN["Result creation (zip::run, map::run, scan result, gathered)"]
        ep["entry_plan: core::Plan, route rows, work 0"]
        dst["Destination::take: out= and A += x"]
        of["ObjectFactory::create_matrix"]
        op["zip::operand: bit view or bool symmetric packed first"]
    end
    subgraph FAM["Families (one loop, functor as template argument)"]
        zf["zip::binary / zip::nary: flat, diagonal, bit words, square, tiled"]
        mf["map::unary / into / two_valued: flat, diagonal, packed, bands"]
        rf["reduce::run / each_row / each_column: accumulators"]
        sf["stream::run: rows, columns, one line"]
        gl["gather loops (Gather.cpp)"]
    end
    subgraph RD["Readers"]
        rdr["values::Reader: segment, rows, block, piece, bit_run, diagonal"]
        acc["access planner: layout_of, plan, read, bands"]
        raw["RawRows: raw_rows, planned_rows, bit_words"]
        vv["ViewValue: view_value, logical_of"]
        fw["map::flat_walk: io::StoredRows::together"]
        sro["io::StoredRows + ReadRoute (explicit reads)"]
        mp["the mapping (MemoryMapper)"]
    end
    subgraph WR["Writes and keeping"]
        snk["io::Stored sink: rows, bits, flat, put"]
        wrr["io::write_rows (gathers)"]
        bnd["zip::Bounds: result extremes"]
        dc["derived cache: sum, trace (derived_algebra); extremes, magnitudes (cache_put)"]
    end
    e1 --> tw
    e2 --> tw
    e1 --> lz
    e1 --> bs --> rt --> rc
    rc --> sr
    rc --> pt
    e2 --> pt
    e1 --> pr
    e2 --> pr
    e3 --> pr
    e4 --> pr
    e1 --> vb
    e2 --> vb
    vb --> ms
    vb --> ex
    ex --> rf
    e1 --> ep
    e2 --> ep
    e3 --> ep
    e4 --> ep
    e5 --> ep
    ep --> dst
    dst --> of
    ep --> op
    op --> zf
    e2 --> mf
    e3 --> rf
    e4 --> sf
    e5 --> gl
    zf --> dr
    mf --> dr
    rf --> dr
    zf --> rdr
    mf --> rdr
    rf --> rdr
    sf --> rdr
    gl --> rdr
    zf --> fw
    mf --> fw
    rf --> sro
    fw --> sro
    rdr --> acc
    rdr --> raw
    rdr --> vv
    raw --> acc
    acc --> mp
    sro --> mp
    rdr --> ms
    acc --> ep
    zf --> snk
    mf --> snk
    sf --> snk
    gl --> wrr
    gl --> snk
    zf --> bnd --> dc
    e3 --> dc
```

### One call, in order: `A + B` of two dense float64 matrices

```mermaid
sequenceDiagram
    participant B as bind_matrix.cpp
    participant E as add / elementwise_entry
    participant L as lazy_zip
    participant Z as ZipEntry steps
    participant P as entry_plan
    participant D as Destination / ObjectFactory
    participant F as zip::run (family)
    participant R as values::Reader / flat_walk
    participant S as io::Stored sink
    B->>E: add(x, y) under without_gil (bind_matrix.cpp:277)
    E->>L: lazy_zip(Add) first (Elementwise.cpp:805)
    L-->>E: pending result (one class, 2^16 elements, no destination) or null
    E->>E: block::tilewise, zero_result, bool diagonal rows, bounded_elementwise
    E->>Z: runs_transposed, identity_pair, bit closure, bit_shift
    E->>E: promotion::resolve(Add), view_rounds_values write-out
    E->>Z: result_class(algebra[Add])
    E->>P: zip::run makes the plan (ZipEntry.hpp:172)
    P->>D: Destination::take, else ObjectFactory::create_matrix
    E->>F: zip::binary(compute_dtype_for(Arithmetic), ArithFn)
    F->>R: flat route: StoredRows::together (explicit or mapped)
    F->>S: dst.flat / put_flat, finish
    F->>F: Bounds.record: integer extremes to the cache
    E->>E: * only: NaN patch at structural zeros, serial
```

### Components

| Component | Files | What it owns or decides | Key entry points | Who calls it | What it calls | Deeper doc |
|---|---|---|---|---|---|---|
| Zip entry steps | `src/math/ZipEntry.hpp` | broadcast, orientation, result class with a 1 x 1 operand as a map, result creation, operand packing | `broadcast_shape`, `runs_transposed`, `result_class`, `operand`, `run` | Elementwise, Compare, Bitwise, BinaryFunctions, Select | StructureResolver, Pattern, entry_plan, Destination, ObjectFactory, `values::bit_words` | `OPERATOR_LAYER.md` §3.3 |
| Entry plan | `src/math/EntryPlan.cpp`, `include/pycauset/math/EntryPlan.hpp` | the one plan of a family entry: operands' storages (a pending operand's sources), result bytes, disk check; no working memory | `entry_plan`, `result_bytes_of` | `zip::run`, `map::run`, `reduce::run`, `accumulate`, `gathered`, save | `core::Plan`, `ObjectFactory::storage_bytes`, `elementwise_rows` | `MEMORY_PLAN.md` §3.2 |
| Zip family | `src/math/ZipFamily.hpp`, `ZipArithmetic.cpp`, `ZipCompare.cpp`, `ZipBitwise.cpp`, `ZipDivision.cpp`, `ZipShiftPower.cpp`, `ZipExtremum.cpp`, `ZipFloatFunctions.cpp`, `Extremum.hpp`, `PowerValues.hpp` | one loop for f(a, b) and f(a, b, c): routes identity, diagonal, bit words, flat, square tiles, tiled rows; stored type per compute type; integer extremes kept | `zip::binary`, `zip::nary`, `zip::dispatch`, `zip::Side`, `zip::Bounds` | the `detail::zip_*` units; reduce and scan reuse `zip::Side` | Reader, `flat_walk`, `access::bands`, `io::ask_band`, sink, `record_extremes` | `OPERATOR_LAYER.md` §3.4 |
| Map family | `src/math/MapFamily.hpp` | one loop for f(a): flat, diagonal, packed bool, dense copy bands; two-valued O(1) views; zero result | `map::unary`, `map::into`, `map::dense`, `map::two_valued`, `map::flat_walk`, `map::Identity` | ElementwiseMath / Transcendental / Predicates / Params, ScalarOps (and so `convert`), zip's flat route (`flat_walk`) | Pattern, entry_plan, Destination, ObjectFactory, Reader, sink, StoredRows | `OPERATOR_LAYER.md` §3.4, §5 |
| Reduce family | `src/math/ReduceFamily.hpp`, `ReduceAccumulators.hpp` | one value per matrix or per line; mirrored halves, bits by counts, lanes, positions; pending rows | `reduce::run`, `each_row`, `each_column`, `run_rows`, `lines_of`, accumulators `SumOf ProdOf ExtremesOf Count Seen ArgOf SqDev SquareSum Magnitudes` | Reductions.cpp, ReductionsAxis*.cpp, Decompositions (norms) | entry_plan (`run` only), Reader, StoredRows, `choose_read_route`, `access::bands` | `OPERATOR_LAYER.md` §3.4 |
| Once-through loop | `src/math/StreamFamily.hpp` | every element once along its lines (rows, columns or one line) with a running value; result class (triangle kept when zeros stay) | `stream::run`, `stream::result_class` | Scans.cpp | `Plan::loop`, Destination, ObjectFactory, Reader, sink, `long_run_check_interrupt` | `STREAM_FAMILY.md` |
| Value reader | `src/math/Values.hpp`, `Values{Int,UInt,Real,Complex}.cpp`, `include/pycauset/math/ViewRead.hpp`, `src/math/ViewReadKernels.hpp` | an operand's logical values in the compute type; per class read functions bound once; probe for `measured` | `values::Reader<C>`, `read_rows`, `read_diagonal`, `read_pieces`, `two_values_of`, `bit_words` | every family, Gather, StructureChecks, Kron, VectorOps, VectorProducts | access planner, RawRows, ViewValue, the mapping | `OPERATOR_LAYER.md` §3.1 |
| View rule | `include/pycauset/math/ViewValue.hpp` | `conj?(raw * factor)`, storage rounding, structural zero | `view_value`, `view_values`, `compose_factors` | Reader, Reductions, Conversions, ScalarOps | (none) | `OPERATOR_LAYER.md` §3.1 |
| Raw rows | `include/pycauset/math/RawRows.hpp` | stored values of packed storage in bulk, runs of bits | `raw_rows`, `planned_rows`, `for_each_bit` (the set bits of a row, in order); bits to bytes or values and back in `core/BitWords.hpp` (`unpack_bits`, `pack_bytes`, `select_words`) | Reader, Conversions, Kron | access planner | `ACCESS_PLANNER.md` |
| Access planner | `include/pycauset/math/Access.hpp` | where a stored element lies; pieces in stored order; band height (with a nested plan step) | `layout_of`, `plan`, `read`, `bands`, `ask_band`, `kTile` | Reader, zip / map / reduce families, Gather, Conversions, StructureChecks | `core::Plan::step`, `read_soon_runs`, `DebugTrace` | `ACCESS_PLANNER.md` |
| Structure algebra | `include/pycauset/core/StructureResolver.hpp`, `src/math/Pattern.hpp` | the result class of f(a), f(a, b), f(a, b, c) from declared algebras | `resolve_result_structure`, `writable`, `pattern::unary_result`, `stored_columns`, `StructuralRule`, `zero_result`, `keeps_class` | ZipEntry, MapFamily, Select, Elementwise, ScalarOps, lazy entries | ClassQuestions | `OPERATOR_LAYER.md` §3.2 |
| Promotion table | `include/pycauset/core/PromotionResolver.hpp` | result and compute dtypes | `resolve`, `scalar_dtype`, `resolve_scalar`, `resolve_power`, `resolve_float`, `resolve_accumulate`, `resolve_compare`, `compute_dtype_for` | every entry here | DtypeRules | `DType System.md`, `TIERS.md` |
| Value bounds | `include/pycauset/math/ValueBounds.hpp`, `src/math/ValueBounds.cpp`, `include/pycauset/math/Reductions.hpp` (`measured`) | integer results widened by exact range; ranges from kept extremes or measured on the op's read | `int_range`, `bounded_int_dtype`, `pending_int_bound`, `widen`, `measured`, `MeasuredReads` | Elementwise, ScalarOps, ElementwiseMath, BinaryFunctions, Kron, Select, Compare, VectorProducts, MatVec | `extremes` (a reduce pass), Reader probes | `VALUE_BOUNDS.md` |
| Rulebook | `include/pycauset/math/DtypeRules.hpp` | per-type arithmetic inside functors | `rules::Rules<T>`, `float_dtype`, `float_part_bits`, `compute_dtype` | every functor | (none) | `OPERATOR_LAYER.md` §3.6 |
| Dispatch and class questions | `include/pycauset/core/DTypeDispatch.hpp`, `include/pycauset/core/ClassQuestions.hpp` | tag to C++ type; which (class, dtype) exist; tag-checked class questions | `visit_dtype`, `visit_dtype_in`, `visit_matrix`, `make_matrix`, `is_offered`, `cls::expect`, `cls::bit_view`, `cls::closure`, `cls::stored_diagonal`, `cls::holds_structure` | every entry | (none) | `Adding Types.md` |
| Grid lowering | `include/pycauset/math/BlockOps.hpp`, `src/math/BlockOps.cpp` | an element-wise op of grids per leaf; mirrored tile pairs; the grid's dtype | `block::tilewise`, `block::mirrored_tiles`, `block::cut` | element-wise entries, StructureChecks | each entry on its leaves, `promote_dtypes`, `extremes` | `BLOCK_MATRICES.md` §6 |
| Element-wise entries | `src/math/Elementwise.cpp`, `Compare.cpp`, `Bitwise.cpp`, `BinaryFunctions.cpp`, `Select.cpp` | dtype, O(1) rules, exact 64-bit path, lazy sums | `add`, `subtract`, `elementwise_multiply`, `elementwise_divide`, `compare`, `bitwise`, `bitwise_not`, `binary_function`, `scalar_operand`, `where`, `clip` | `bind_matrix.cpp`, `bind_math.cpp`, `bind_vector.cpp`, `operand.hpp` | ZipEntry, promotion, ValueBounds, `pending_result` | `Adding Operations.md` |
| Map entries | `src/math/ElementwiseMath.cpp`, `ElementwiseTranscendental.cpp`, `ElementwisePredicates.cpp`, `ElementwiseParams.cpp`, `ScalarOps.cpp`, `ScalarOpsDetail.hpp`, `Conversions.cpp` | function tables (zero, parity, conj), int routes, powers, scalar rules, factor views, casts, packing | `unary_math`, `scalar_power`, `round_decimals`, `clip`, `nan_to_num`, `angle`, `scalar_op`, `negate`, `run_exact`, `convert`, `pack_as`, `write_out` | `bind_math.cpp`, `bind_matrix.cpp`, `bind_core.cpp` (`_cast`, `_pack_as`) | map family, promotion, ValueBounds, `measured`, lazy recipes | `OPERATOR_LAYER.md` §5 |
| Reduction entries | `src/math/Reductions.cpp`, `ReductionsAxis.cpp`, `ReductionsAxisOrder.cpp` | compute kind, cached scalars, product shortcuts, order-layer counts | `sum`, `trace`, `prod`, `extremes`, `nanextremes`, `count`, `contains`, `nansum`, `sq_deviations`, `arg_extreme`, `frobenius_norm`, `reduce_axis`, `vector_norms` | `bind_core.cpp:100-200`, Python `reductions.py` | reduce family, derived cache, order layer (`count_ones`, `pending_relation`) | `DERIVED_CACHE.md` |
| Gathers and shapes | `src/math/Gather.cpp`, `include/pycauset/math/Gather.hpp` | index reads and writes, reshape, band, flip, ravel, nonzero | `gather_dense*`, `gather_rows*`, `gather_reshaped`, `gather_band`, `gather_flipped`, `gather_flat`, `scatter_dense*`, `index_positions`, `window_copy`, `packed_principal_window` | `matrix_indexing.cpp`, `bind_core.cpp:248-263`, Python `shapes.py`, `indexing.py` | entry_plan (gathers), Reader, StoredRows, `io::write_rows`, sink | `ACCESS_PLANNER.md`, `EXPLICIT_IO.md` |
| Structure checks | `src/math/StructureChecks.cpp` | symmetric / antisymmetric / Hermitian by tolerance or exactly; causal input checks | `has_structure`, `has_exact_structure`, `causal_input_check` | `bind_matrix.cpp`, constructors, eigensolvers | Reader, `block::mirrored_tiles`, `elementwise_rows` | `OPERATOR_LAYER.md` |
| Kron and outer | `src/math/Kron.cpp` | dtype by value bounds; tiled outer product | `kron`, `outer_product` | `bind_math.cpp:253-258` | `read_rows`, `pack_bytes`, ObjectFactory | none |
| Vector ops and products | `src/math/VectorOps.cpp`, `VectorProducts.cpp` | vectors as 1 x n rows; diagonal; dot, cross, norm | `as_row_matrix`, `as_vector`, `binary_op`, `diagonal_of`, `dot`, `cross_product`, `norm` | `bind_vector.cpp`, `bind_core.cpp:280`, `bind_math.cpp` | the matrix entries, `read_rows`, `read_diagonal`, `dispatch_matmul`, BLAS `zdotc` | `VECTORS_AS_MATRICES.md` |
| Lazy element-wise | `src/math/Elementwise.cpp:513-800`, `ElementwiseMath.cpp:429-452`, `Conversions.cpp:116-135` | pending `A + B`, `A - B`, `A * B`, `abs(A)`, `A.astype(dt)`; rows made for readers by panels | `lazy_zip`, `lazy_abs`, `lazy_cast`, `elementwise_rows`, `make_rows`, `made_rows` | the entries; `entry_plan` (storages), reduce `run_rows`, matvec, structure checks | `pending_result`, `choose_read_route`, StoredRows | `LAZY.md` L3.4, L5 |

## How it works

### The operator layer's own machinery

- **`entry_plan` declares no working memory, so no family can take a size from the plan.** `entry_plan` (`src/math/EntryPlan.cpp:37-56`) builds a `core::Cost` with one route `{"rows"}` and leaves `work_min` / `work_want` at 0, with `bound_storage = false` (EntryPlan.cpp:48-51). A tiny call (result and every operand under `budget::kSmallBytes`) gets the trivial `core::Plan()` and reads no figure (EntryPlan.cpp:42-44). The plan's only effects are: operand records (Resident or Streamed), the result's claim and placement, and the disk check of a file result. So the families' sizes are their own: there is nothing to read back.
- **The one size that does come from a plan is the access planner's band height, and it comes from a nested step, not from the entry plan.** `access::bands` (`include/pycauset/math/Access.hpp:237-262`) holds 64 MB in RAM; past that it asks `core::Plan::step("access.bands", floor, 64 MB, want)` (Access.hpp:248) and takes its rows from what was granted (Access.hpp:249-251); a file's floor is an overdraft. Callers: the zip square route (`ZipFamily.hpp:783`, `:1138`), the map's dense-result copy (`MapFamily.hpp:383`), `each_row`'s transposed bands (`ReduceFamily.hpp:928`), the gathers' bit bands (`Gather.cpp:793`). Gather keeps a private copy of the same rule (`Gather.cpp:210-224`, step name `gather.transposed_bands`, its own `kHeld = 64 MB`).
- **Every other family size is a constant**: map flat pieces `min(64 MB, total*elem/32)` (`MapFamily.hpp:55`); zip flat tasks `max(32 KB / sizeof(Out), 1024)` values (`ZipFamily.hpp:749`); zip diagonal chunks 4096 (`ZipFamily.hpp:688`); zip bit words blocks 8192 (`ZipFamily.hpp:731`); the general zip tiling ~128 KB tiles of at most 32 rows (`ZipFamily.hpp:429-460`); reduce flat chunks 4 MB (`ReduceFamily.hpp:292`), its pending-rows panel 64 MB (`ReduceFamily.hpp:352`), its line caps `64 MB / (n * sizeof(Acc))` (`ReduceFamily.hpp:769`, `:1065`), lanes `kLaneRows = 2^16` (`ReduceFamily.hpp:710`), `kMirroredRows = 6144` (`ReduceFamily.hpp:153`); the once-through loop's bands want `kBandBytes = 4 MB` and take what the plan grants (`StreamFamily.hpp`); gather pieces 16 MB (`Gather.cpp:253`), row tiles 4 MB (`Gather.cpp:609`), mask bands 32 MB (`Gather.cpp:1423`); kron tiles 2^16 values (`Kron.cpp:79`).
- **The trace name a plan carries differs by family**: `zip::run` passes the operation's name (`ZipEntry.hpp:172`), the running sums too (`prefixes`, `Scans.cpp`), but `map::run` always says `"map"` (`MapFamily.hpp:144`) and `reduce::run` always `"reduce"` (`ReduceFamily.hpp:491`), so a refusal of `exp(A)` or `astype` names "map", and of `sum` names "reduce".
- **Axis reductions make no plan.** Only `reduce::run` (the whole-matrix reduction) calls `entry_plan` (`ReduceFamily.hpp:491`). `reduce::each_row` (`ReduceFamily.hpp:895`) and `reduce::each_column` (`ReduceFamily.hpp:1031`) do not, and neither does `reduce_axis` (`src/math/ReductionsAxis.cpp:165-219`) nor `lines_of` (`src/math/ReduceAccumulators.hpp:1378`). `MEMORY_PLAN.md:126-129` ("every family's entry makes one ... `reduce::run`") reads as if it covered them.
- **Axis results bypass the object factory and the sink.** `vector_of` makes `std::make_unique<DenseVector<T>>` and fills it with one virtual `set` per line (`ReduceAccumulators.hpp:1383-1387`); `_norm_axis` copies its `std::vector<double>` into a new `DenseVector<double>` in the binding (`src/bindings/bind_core.cpp:120-124`). Small (one value a line), but placed by whatever plan governs the thread (none here).
- **A reader-side probe makes value bounds cost no pre-scan where it is used: `measured` / `MeasuredReads` / `ReadProbe`** (`include/pycauset/math/Reductions.hpp:105-174`, `src/math/Reductions.cpp:570-635`). Under the scope every `values::Reader` over the operand adds the values it hands out to the storage's probe (`src/math/Values.hpp:640`), and the packed matvec its stored rows' range (`src/compute/cpu/CpuMatvecPacked.cpp:498`); when the scope ends a storage read whole keeps its exact extremes. The op runs in NumPy's dtype first and again wider only when the rule asks. Users: `bounded_elementwise` (`Elementwise.cpp:366`), integer `abs` (`ElementwiseMath.cpp:279`), integer powers (`ElementwiseMath.cpp:365`), `bounded_scalar` (`ScalarOps.cpp:277`), the storage tier (`ScalarOps.cpp:434`), matvec (`MatVec.cpp:523`).
- **Where `measured` is not used, value bounds cost a full reduction pass first.** `int_range(m)` is `from_extremes(extremes(m))` (`src/math/ValueBounds.cpp:59-63`), and `extremes` runs `reduce_extremes` (a whole `reduce::run` with its own plan) when the derived cache has no entry (`Reductions.cpp:552-563`). Callers that pay it: `binary_function` (`BinaryFunctions.cpp:241-251`), `kron_dtype` (`Kron.cpp:49`), `common_dtype` of `where` / `clip` for uint64 operands (`Select.cpp:84`), `compare` with uint64 (`Compare.cpp:93`), the uint64 exact path (`Elementwise.cpp:451`), `int_dot` (`VectorProducts.cpp:129`), the grid dtype of uint64 leaves (`BlockOps.cpp:90`).
- **The zip family writes the derived cache.** A dense integer result's exact extremes are measured while written and kept (`zip::Bounds`, `ZipFamily.hpp:273-320`; `bounds.record(out)` at `:707`, `:760`, `:822`, `:868`, and the N-operand loop's `:1115`, `:1189`, `:1237`), unless the functor opts out with `kNoBounds` (`& | ^`, `ZipFamily.hpp:201-204`). `scalar_op` and `negate` derive the result's extremes from the operand's kept ones (`ScalarOps.cpp:362-376`, `:620-631`). So the next integer operation's value bounds read no storage. The map family keeps nothing.
- **The derived cache is used by `sum` and `trace` only through `derived_algebra::scalar`** (`Reductions.cpp:143`, `:366`, rule `Linear`). Extremes and magnitudes go to the storage cache directly (`mapper->cache_put`, `Reductions.cpp:528-567`, `:731-759`), not through `DerivedCache.hpp`'s `cached`. `prod`, `count`, `contains` (any / all), `nansum`, `nanextremes`, `sq_deviations`, `arg_extreme` and `frobenius_norm` are recomputed every call. `pc.linalg.norm` with `ord=None` is `frobenius_norm` (uncached, `bind_math.cpp:185-190`); any other `ord` is `matrix_norm` (cached, `Decompositions.cpp:1235`).
- **The O(1) two-valued rule (`map::two_valued`) has one user family, the scalar ops** (`ScalarOps.cpp:167`, `:183`, `:286`, `:597`). `unary_math` (`exp(C)`, `sqrt(C)`, ...) calls `map::unary` only (`ElementwiseMath.cpp:252-256`, `ElementwiseTranscendental.cpp:93`, `ElementwisePredicates.cpp:73`), so it maps a causal matrix's bits through the reader's `bit_run` and writes a full result, even where the result would be a `BitScaledMatrix`. The zip family has no counterpart; its bits are handled inside the loop (`pick4`, `whole_words`).
- **`pattern::zero_result` is a shared O(1) shortcut** (`src/math/Pattern.hpp:144-159`): `map::unary` (`MapFamily.hpp:578-582`), `A * B` of a zero block (`Elementwise.cpp:402-403`), `scalar_op` with a non-finite factor (`ScalarOps.cpp:344-345`).
- **The flat route reads through the stored-rows source.** `map::flat_walk` (`MapFamily.hpp:68-103`), used by the map's and zip's plain dense routes (`ZipFamily.hpp:752`), walks each operand with `io::StoredRows::together` on the explicit route when `io::explicit_route` finds one, and dedups an operand given twice. The whole reduction's flat route does the same (`ReduceFamily.hpp:285-300`). All other family routes read through `values::Reader`, which reads the mapping (it can serve `from_stored` bytes to a routine walking StoredRows: `Values.hpp:309-320`).
- **Read routes are asked beside the plan in the families**: `reduce::explicit_bits` calls `core::choose_read_route` (`ReduceFamily.hpp:674-679`); `make_rows` too (`Elementwise.cpp:711`); `each_row` picks the mirrored-lines route by `a.is_file_backed()` (`ReduceFamily.hpp:917`); the zip square route sends `io::ask_band` page requests (`ZipFamily.hpp:791-792`, `:1148`).
- **One raw write survives in the zip loop**: a mirrored bool result is computed upper half through the sink, then `mirror_upper_bits` writes the lower half straight into `d.data()` after `result_io.finish()` (`ZipFamily.hpp:862-866`). Gather's symmetric bit words do the same (`Gather.cpp:1016`).
- **The families tick progress through the pool, not by themselves.** `ParallelFor` / `ParallelForRange` report to `LongRun` from the calling thread (`src/core/ParallelUtils.cpp:260`, `:328`, `:390`); the once-through loop adds `long_run_check_interrupt` between its bands (`StreamFamily.hpp`). Serial loops outside the pool do not tick: the `*` NaN patch (`Elementwise.cpp:485-506`), `vector_of`, the bool `diagonal` packing (`VectorOps.cpp:174-180`).
- **Grids are lowered in the element-wise entries only.** `block::tilewise` is the first line of `elementwise_entry`, `compare`, `bitwise`, `bitwise_not`, `binary_function`, `where`, `clip` (both), `unary_math`, `scalar_power`, `scalar_op`, `negate`, `round_decimals`, `nan_to_num`, `angle`, `convert` (Keep::Structure only). It is absent from `accumulate` (`Scans.cpp:64-79`), the reductions, `kron` (`Kron.cpp:146`), the gathers and `diagonal_of`: those read a grid through the reader's grid path (`Values.hpp:854` `read_grid`). Structure checks use `block::mirrored_tiles` (`StructureChecks.cpp:209`). The grid's own result dtype is a third rule: `promote_dtypes` over leaves with a uint64 leaf scanned for its extremes (`src/math/BlockOps.cpp:82-93`, `src/matrix/BlockMatrix.cpp:48-53`).
- **The lazy element-wise check runs before the grid lowering**: `add`, `subtract`, `elementwise_multiply` call `lazy_zip` first (`Elementwise.cpp:804-817`), then `elementwise_entry`, whose first line is `tilewise`.
- **`ZipEntry.hpp`'s header lists `+ - * /, comparisons, & | ^`** (`ZipEntry.hpp:1-4`), but its steps (`broadcast_shape`, `runs_transposed`, `result_class`, `run`) are also used by `binary_function` (`BinaryFunctions.cpp:233-262`) and by `where` / `clip` (`Select.cpp:94-157`, the N-operand forms).
- **`zip::result_class` itself runs the operation on 1 x 1 operands** to learn f(0, k) for a zero pattern (`ZipEntry.hpp:112-119`): each entry passes a callback that calls itself (`Elementwise.cpp:461`, `Compare.cpp:83`, `Bitwise.cpp:56`, `BinaryFunctions.cpp:259`), under `Destination::Aside`.

### Per operation

- **`astype` is the scalar operation "multiply by the integer 1", not a direct `map::into`.** `convert` (`Conversions.cpp:142-172`) goes `identity_as` (an identity stays one, `:82-114`), `lazy_cast` (`:116-135`), then `convert_body` (`:51-73`), which calls `run_exact(a, dt, Mul, 1, keep)` (`ScalarOps.cpp:147-198`); that detects the conversion (`:154`) and calls `convert_into` -> `map::into` (dense: `ScalarOps.cpp:115-118`, `:175`) or `map::unary` with `map::Identity` (`:176`). The compute dtype is `promotion::compute_dtype_for(..., Compute::Convert)` (`ScalarOps.cpp:159-161`).
- **A cast to bool has its own path with no destination and no factory** (its plan since PR 773): `convert_body` makes `std::make_unique<DenseMatrix<bool>>` and fills it with `values::bit_words` (`Conversions.cpp:68-70`), or clones a structured bool class (`:62-66`). `_cast` refuses bool in the binding (`bind_core.cpp:228`), so Python's `astype("bool")` is `x != 0` (`_internal/api/reductions.py:69` `_as_dtype`; `methods.py` likewise).
- **`pack_as` to a bool class** (`pack_bits`) writes its rows through the sink (`io::write_each_row`) from a dense bit matrix read by pointer; a same-class plain copy is `core::copy_into`. The non-bool path is `detail::convert_into` -> `map::into` (planned).
- **`triu` / `tril` of a square matrix with k in {0, 1} / {0, -1} give a `TriangularMatrix`, decided in Python**: `shapes.py:302-305` and `:349-350` call `_native._pack_as(a, "triangular", k == 0)` (tril on `a.T`). Other k and rectangular inputs go to `_band` -> `gather_band` (`Gather.cpp:2226-2235`), a dense copy (`rows_matrix`) whose outer runs are then zeroed by raw `memset` / `fill_bit_run` (`Gather.cpp:2023-2054`). So the common case keeps a triangular class, and that class rule lives in Python, not in the structure algebra.
- **`reshape` makes its result with `std::make_unique<DenseMatrix<T>>`** (`Gather.cpp:2006`, `:2013`), not `ObjectFactory` and not `Destination::take`: placement comes from the governing plan (`gathered`, `Gather.cpp:2067-2073`). `ravel` and `flip` go through `gather_rows_flat` / `gather_rows` (`Gather.cpp:2237-2245`).
- **`square` is `elementwise_multiply(a, a)`** (`ElementwiseMath.cpp:466-470`): zip, not map, and lazy (a pending `A * A` through `lazy_zip`); bool squares are `convert(a, int8)`.
- **Several unary functions are copies through `convert`**: floor / ceil / trunc of integers and bool, `abs` of bool and unsigned (`ElementwiseMath.cpp:262-265`), `real` of a real matrix (`:486`), `round(a, decimals >= 0)` of integers and `round` of bool to float16 (`ElementwiseParams.cpp:169`, `:173`), `nan_to_num` of integers (`ElementwiseParams.cpp:235`).
- **`imag` of a real matrix is `ObjectFactory::create_matrix(..., DENSE)` of zeros** (`ElementwiseMath.cpp:487-490`): no plan, no `Destination::take` (an `out=` gets a copy), always dense even for a diagonal or triangle.
- **`conjugate` is decided in Python**: a view (`x.conj()`) for every dtype but bool, which is `astype("int8")` (`_internal/api/elementwise.py:272-275`).
- **`A * B` of bools is `bitwise(a, b, And)`** (`Elementwise.cpp:458-459`), and two bool diagonals or identities go through their 1 x n diagonal rows and `diagonal_from_vector` (`Elementwise.cpp:408-418`); the same for `scalar_op` of a bool diagonal (`ScalarOps.cpp:349-353`).
- **A half / single operand whose view rounds is written out first** before a widening `+ - * /` (`Elementwise.cpp:437-446`, `convert_operand` under `Destination::Aside`): a second pass and a temporary the plan does not see.
- **`logical_and / or / xor`, and `maximum` / `minimum` of two bools, are `compare(x, 0, Ne)` then `bitwise`** (`BinaryFunctions.cpp:192-207`, `:235-238`): one extra zip pass per non-bool operand.
- **`~a` is `a ^ ones`** with a 1 x 1 all-ones constant (`Bitwise.cpp:65-78`); `bitwise` rejects uint64 with signed itself (`Bitwise.cpp:47-48`).
- **`where` with a non-bool condition runs `compare(c, 0, Ne)` first** (`Select.cpp:99-101`): a full bool result written, then read again by the 3-operand zip.
- **`clip` has two entries**: scalar bounds on the map (`ElementwiseParams.cpp:191-230`, bool through `binary_function` max / min), matrix bounds on `zip::nary` (`Select.cpp:131-157`); one missing bound is `binary_function(maximum / minimum)` (`Select.cpp:133`).
- **`compare` of uint64 against a signed operand with negative values runs two zips and a bitwise** (`Compare.cpp:95-107`): the uint64 comparison, then a sign test, combined by `|` or `&`.
- **The scan entry has no grid lowering, and its dtype check is NumPy in Python**: `accumulate` (`Scans.cpp:64-79`); `_scan_dtype` asks `np.can_cast(src, dt, "safe")` (`_internal/api/reductions.py:1014`).
- **Running sums write through `Destination::take` and the sink** (`stream::run`), the plan made once the result's class is known (`prefixes`, `Scans.cpp`).
- **`mean` along an axis can write a float64 copy**: on `OverflowError` it reduces `_native._cast(m, "float64")` (`reductions.py:949`); a float16 mean asks `wide_sum` (no copy, `ReductionsAxis.cpp:166-171`) and casts only when the engine declines (`reductions.py:940-942`).
- **`sum(axis)` of a pending product, a relation or a pending float sum returns null from the engine** (`ReductionsAxis.cpp:190-192`) and Python takes `ones @ A` (`reductions.py:363-383`); a pending float sum of narrow dtype is summed term by term (`distributed_sums`, `ReductionsAxis.cpp:76-96`, `:176-189`). The whole `sum` of a pending element-wise result reads its operands' rows (`run_rows`, `ReduceFamily.hpp:492-494`); `each_row` / `each_column` have no such route.
- **The whole `sum` of causal bits is the order layer's count** (`Reductions.cpp:410-415`, `count_ones` `:75`), and `extremes` of a relation the order layer's (`relation_extremes`, `Reductions.cpp:443`); `extremes` of an identity is O(1) (`Reductions.cpp:478-511`).
- **Structure checks: no cache, and a per-element probe first** (an entry plan since PR 773). `has_exact_structure` reads up to 128 pairs by `get_element_as_double` before the scan (`StructureChecks.cpp:280-291`), `causal_input_check` reads a diagonal element by element (`:310`), and a pending cast is asked of its operand (`:273-275`). Compute dtype `compute_dtype_for(..., Convert)` (`:36-40`). The result is a whole-matrix boolean not kept in the derived cache.
- **Scatters (`M[...] = X` on dense storage) have no plan**: `scatter_t` calls `ensure_unique(runs)` (the write gate with the runs it writes) and then writes through `d->data()` (`Gather.cpp:1831-1840`). `index_positions` (`nonzero`, `argwhere`, `flatnonzero`) makes its result after counting by `ObjectFactory::create_matrix / create_vector` with no plan (`Gather.cpp:1596-1620`).
- **`kron` also skips the grid lowering and the destination**: `ObjectFactory::create_matrix` under `UninitializedStorage` (`Kron.cpp:158-161`), then raw `data()` writes (`Kron.cpp:164-171`, `:113`, `:126`). `outer_product` is `elementwise_multiply(row(a)^T, row(b))`, the zip family (in `Kron.cpp`).
- **`dot` creates its 1 x 1 result by `std::make_unique<DenseMatrix<...>>`** (`VectorProducts.cpp:216`, `:220`, `:263`, `:287`, `:311`), reads each vector whole into a `std::vector` (`:98-100`, `:175-177`), and hands non-float64 cases to `dispatch_matmul(row, col)` (`:279`, `:324`): its plan is matmul's there, none otherwise. `cross_product` uses `ObjectFactory` (`:346`, `:357`).
- **`diagonal` uses a raw `new W[n]` scratch past 2048 values** (`VectorOps.cpp:166-170`) where the rule is `core::PoolScratch`; a pending product's diagonal is computed from its operands first (`VectorOps.cpp:152`).
- **Vector entries are matrix entries on a 1 x n row**: `as_row_matrix` (`VectorOps.cpp:29-52`; a bool vector copied element by element, `:42`), then the matrix entry, then `as_vector` (`binary_op` `:90-103`, `negate` `:85-88`, scans `Scans.cpp:81-84`, `_unary_math` `bind_math.cpp:72-78`).
- **Indexing reads and writes of structured classes go through NumPy and per-element virtual calls**: `setitem_elementwise` broadcasts with `np.broadcast_to(...).ravel().tolist()` and writes by `element_set` (`src/bindings/matrix_indexing.cpp:905-962`); dense gathers call `gather_dense*` (`:382`, `:571-577`) and scatters `scatter_dense*` (`:615-616`); `viewed_element` / `fold_value_view_for_write` (`:688-787`) are in the [[internals/engine-map/Bindings|Bindings]] chapter.

## Adoption

Columns: dtype (promotion table or local rule), class (structure algebra or local), kernel, reads, plan (a `core::Plan` with a Cost at the entry), sizes (from the plan's working memory or own constants), writes (`io::Stored` sink, mapping or raw), scratch, progress (LongRun ticks through `ParallelFor`, or none), lazy / derived. "part" and "no" carry the reason.

| Routine (entry) | dtype | class | kernel | reads | plan | sizes | writes | scratch | progress | lazy / derived |
|---|---|---|---|---|---|---|---|---|---|---|
| `A + B`, `A - B` (`add` / `subtract`, Elementwise.cpp:804, :809) | part: `resolve` + bounds; bool+int `diagonal_row` path and `same_storage` local (Elementwise.cpp:408-418, :597) | part: `identity_pair`, `try_bit_closure`, `try_view_closure`, `bit_shift` before `result_class` (:15-175) | zip | Reader + `flat_walk` (StoredRows) | yes (`zip::run`) | own constants (ZipFamily.hpp:749, :429-460); `access::bands` step on the square route | sink | PoolScratch | ParallelFor | pending via `lazy_zip`; extremes kept by `Bounds` |
| `A * B` (`elementwise_multiply`, :814) | part: as above; bool is `bitwise And` (:458) | part: shortcuts as above, `zero_result` (:402) | zip | Reader | yes | own | part: sink, then the NaN patch by `set_element_as_double` (:485-506) | part: `std::vector` rows in the patch (:486, :498) | part: the patch is serial | pending via `lazy_zip` |
| `A / B` (`elementwise_divide`, :819) | yes; float only (`ArithFn::accepts`, ZipArithmetic.cpp:14) | yes | zip | Reader | yes | own | sink | PoolScratch | ParallelFor | no lazy (`lazy_zip` refuses Div, :528) |
| exact 64-bit `+ - *` (`checked_int64_structured`, :303) | part: own `bounded_elementwise` (:333-391) | no: dense then `pack_as` (`rule_structure`, :280-298) | own loop (:197-278) | no: whole `std::vector<int64_t>` per operand (:201) | no | own | no: `data()` of a dense result (:229) | `std::vector` | ParallelFor | no |
| comparisons (`compare`, Compare.cpp:119) | part: `resolve_compare` + `value_dtype` narrowing (ValueBounds); uint64 vs signed by two zips (:95-107) | part: `cast_cells`, `negated` shortcuts (:143-187) | zip (`kPredicate`) | Reader | yes | own | sink (bits) | PoolScratch | ParallelFor | no |
| `& \| ^` (`bitwise`, Bitwise.cpp:41) | yes (`resolve(Add)`); uint64 with signed refused locally (:47) | yes | zip (`kNoBounds`) | Reader | yes | own | sink | PoolScratch | ParallelFor | no; extremes not kept (`kNoBounds`) |
| `~` (`bitwise_not`, :65) | yes | yes | zip (`a ^ ones`) | Reader | yes | own | sink | PoolScratch | ParallelFor | no |
| `floor_divide remainder fmod left_shift right_shift power float_power maximum minimum fmax fmin gcd lcm hypot arctan2 copysign logaddexp logaddexp2 heaviside nextafter ldexp` (`binary_function`, BinaryFunctions.cpp:230) | part: own `result_dtype` table (:150-190); `int_range` pre-pass (:241) | yes (`algebra_of`, :143-148) | zip | Reader | yes | own | sink | PoolScratch | ParallelFor | extremes kept (integer results) |
| `logical_and / or / xor` (`as_bits`, :192) | local: bool | yes (bitwise's) | compare + bitwise (two zips) | Reader | yes (per zip) | own | sink | PoolScratch | ParallelFor | no |
| `where` (Select.cpp:93) | part: `common_dtype` via `values_dtype(Maximum)` (:76-91) | part: algebra assembled locally (:103-117) | `zip::nary`, after `compare(c != 0)` | Reader | yes | own | sink | PoolScratch | ParallelFor | no |
| `clip` matrix bounds (Select.cpp:131) | part: `common_dtype` | part: local algebra (:142-154) | `zip::nary` | Reader | yes | own | sink | PoolScratch | ParallelFor | no |
| `clip` scalar bounds (`clip`, ElementwiseParams.cpp:191) | yes + bounds (:201-221) | yes (`{.zero = keeps}`) | map | Reader | yes (`map::run`) | own (MapFamily.hpp:55) | sink | PoolScratch | ParallelFor | no |
| `exp log sin ... arctanh` (`unary_math` -> `map_transcendental`) | yes (`resolve_float`, `compute_dtype_for(Math)`) | yes (`algebra_of`) | map | Reader | yes | own | sink | PoolScratch | ParallelFor | no two-valued view (ElementwiseMath.cpp:252-256) |
| `sqrt cbrt floor ceil trunc rint reciprocal fabs deg2rad rad2deg sign` (`unary_math`, ElementwiseMath.cpp:454) | yes; int routes local (reciprocal of bool int8, :269-272) | yes | map; integer floor / ceil / trunc are `convert` copies (:262-265) | Reader | yes | own | sink | PoolScratch | ParallelFor | no |
| `abs` (`unary_math`) | part: integer `abs` widened by `measured` + bounds (:279-289); complex `real_of_complex` local (:240) | yes | map | Reader | yes | own | sink | PoolScratch | ParallelFor | pending via `lazy_abs` (float32 / float64, :429) |
| `square` (`unary_math` -> `elementwise_multiply(a, a)`, :466-470) | yes (zip's); bool -> int8 copy | as `*` | zip | Reader (`flat_walk` dedups the operand) | yes | own | sink | PoolScratch | ParallelFor | pending via `lazy_zip` |
| `isnan isinf isfinite signbit isposinf isneginf logical_not isreal iscomplex` (`map_predicate`) | yes (bool) | yes | map (packed bool) | Reader | yes | own | sink (bits) | PoolScratch | ParallelFor | no |
| `real`, `imag` (`unary_math`, :484-494) | part: `real_of_complex` local | part: `imag` of real is dense zeros by ObjectFactory (:487-490) | map; real of real a `convert` copy | Reader | part: none for `imag` of real | own | part: `imag` of real not through `Destination::take` | PoolScratch | ParallelFor | no |
| `round(a, d)` (`round_decimals`, ElementwiseParams.cpp:163) | yes + bounds (:177-181) | yes | map | Reader | yes | own | sink | PoolScratch | ParallelFor | no |
| `nan_to_num` (:232) | part: `real_part_dtype` local (:35) | yes | map | Reader | yes | own | sink | PoolScratch | ParallelFor | no |
| `angle` (:243) | part: `real_part_dtype`, bool -> float64 local (:247) | yes | map | Reader | yes | own | sink | PoolScratch | ParallelFor | no |
| `conjugate` (Python `elementwise.py:256`) | part: bool -> int8 decided in Python (:273) | yes (a view) | none (view) | n/a | n/a | n/a | n/a | n/a | n/a | O(1) view |
| `A ** s`, `s ** A` (`scalar_power`, ElementwiseMath.cpp:413) | yes (`resolve_power`) + bounds via `measured` (:365) | yes (local `Algebra` per exponent, :356-357, :383) | map | Reader | yes | own | sink | PoolScratch | ParallelFor | no |
| `A op s` (`scalar_op`, ScalarOps.cpp:340) | yes (`resolve_scalar`) + bounds (`bounded_scalar`, `measured`); storage tier local (:422-470) | part: local `algebra_of` (:126), bool diagonal row path (:349-353) | map; O(1) factor views and `map::two_valued` | Reader | yes (map's) | own | sink | PoolScratch | ParallelFor | factor views; extremes derived (:362-376) |
| `-A` (`negate`, :618) | part: local bounds, `int_range` pre-pass (:653-660) | part: float result is a view (:670) | map / view | Reader | yes | own | sink | PoolScratch | ParallelFor | view; extremes derived (:620-631) |
| `astype` (`convert`, Conversions.cpp:142) | given; compute `compute_dtype_for(Convert)` | yes (`unary_result`), identity kept (`identity_as`) | map via `run_exact(Mul, 1)` -> `convert_into` / `map::unary(Identity)` (ScalarOps.cpp:173-176) | Reader | yes | own | sink | PoolScratch | ParallelFor | pending via `lazy_cast` |
| `astype` to bool (`convert_body`, :53-71) | local | part: structured bool cloned, else dense | `values::bit_words` | Reader (bit words) | no | own | no: `std::make_unique<DenseMatrix<bool>>` (:69) | n/a | part | no |
| `pack_as` (Conversions.cpp:226) | given | given by the caller | `map::into` / `copy_into`; bits `pack_bits` | Reader / write_out | part: none for bits (:197-224) | own | part: bits by `writable_row` / `out_row` | n/a | ParallelFor | no |
| `sum` (`sum`, Reductions.cpp:142) | yes (`value_kind`, `with_reduce_compute`) | n/a | reduce (`SumOf`); causal bits by the order layer's count (:410-415) | Reader + StoredRows flat route | yes (`reduce::run`) | own (ReduceFamily.hpp:292, :352) | n/a | `std::vector<Acc>` parts | ParallelFor | cached (`derived_algebra::scalar`, Linear); pending element-wise rows read (`run_rows`); pending product by `product_sum` |
| `prod`, `nansum`, `count_nonzero`, `any`, `all` (`prod` :849, `nansum` :878, `count` :868, `contains` :827) | yes | n/a | reduce | Reader | yes | own | n/a | `std::vector<Acc>` | ParallelFor | not cached |
| `max`, `min`, `ptp` (`extremes`, :552) | yes | n/a | reduce (`ExtremesOf`); identity O(1); relation by the order layer | Reader | yes | own | n/a | `std::vector<Acc>` | ParallelFor | cached by `cache_put` directly (:528-567), per view, a transpose shares |
| `nanmax`, `nanmin` (`nanextremes`, :890) | yes | n/a | reduce | Reader | yes | own | n/a | vector | ParallelFor | not cached |
| `argmax`, `argmin` (`arg_extreme`, :914) | yes | n/a | reduce (`ArgOf`, logical order) | Reader | yes | own | n/a | vector | ParallelFor | not cached |
| `mean`, `var`, `std` (Python `reductions.py:894`, `:662`) | part: `_VAR_DTYPE` in Python; `wide_sum` for float16 | n/a | `sum` / `sq_deviations` (`SqDev`) | Reader | yes | own | n/a | vector | ParallelFor | sum cached; `sq_deviations` not; an axis mean may cast to float64 first (`reductions.py:949`) |
| `trace` (Reductions.cpp:365) | yes | n/a | the reduce family's sum over the diagonal (`trace_eager`) | `diagonal_values` | no (eager); own Plan for `sum_of_product_blocks` (:228-232) | part: scratch count from the claim, blocks constant | n/a | `std::vector` diagonal | none | cached (`Linear`); pending product by `sum(A * B^T)` |
| norm, `ord=None` (`frobenius_norm`, :428) | yes (double) | n/a | reduce (`SquareSum`) | Reader | yes | own | n/a | vector | ParallelFor | not cached |
| axis reductions `sum prod nansum count_nonzero any all max min nanmax nanmin ptp argmax argmin sqdev` (`reduce_axis`, ReductionsAxis.cpp:165) | yes (accumulator `lines`) | n/a | reduce (`each_row`, `each_column`) | Reader; `access::bands` for transposed dense; `choose_read_route` for bits | **no**: no `entry_plan` (ReduceFamily.hpp:895, :1031) | own (`64 MB / (n * sizeof(Acc))`, `kLaneRows`) | no: `vector_of` per-element `set` (ReduceAccumulators.hpp:1383) | `std::vector<Acc>`, PoolScratch | ParallelFor | pending product / relation / float sum declined to Python's `ones @ A` (:190-192); narrow pending sums by terms |
| axis norms (`vector_norms`, ReductionsAxis.cpp:143) | part: `_NORM_DTYPE` in Python | n/a | reduce | Reader | no | own | no: binding copy into `DenseVector` (bind_core.cpp:120-124) | vector | ParallelFor | no |
| `cumsum cumprod nancumsum nancumprod` (`accumulate`, Scans.cpp:64) | yes (`resolve_accumulate`); `dtype=` checked by `np.can_cast` in Python (reductions.py:1014) | yes (`stream::result_class`) | once-through | Reader | yes (`prefixes`) | own (`kBandBytes` 4 MB) | sink, `Destination::take` | PoolScratch, claimed (`Plan::loop`, `Plan::step`) | ParallelBlocks + `long_run_check_interrupt` | no; no grid lowering |
| `M[i, j]` element (`element_get`, matrix_indexing.cpp:665) | a's dtype | n/a | own | virtual element | no | n/a | n/a | n/a | none | no |
| slices, lists, `np.ix_` of dense (`gather_dense`, `gather_rows`, Gather.cpp:2076, :2140) | a's dtype | no: dense | own loops | own row reader, `access::Layout`, StoredRows (16 MB pieces) | yes (`gathered`) | part: transposed bands from a private `Plan::step` (Gather.cpp:219-224) | sink (`io::write_rows`, `io::Stored`) | PoolScratch | ParallelFor | no |
| boolean masks (`gather_dense_masked`, :2189) | a's dtype | no | own | own | yes (`gather_plan`, :1649) | own (32 MB) | sink | PoolScratch | ParallelFor | no |
| `nonzero argwhere flatnonzero` (`index_positions`, :2177) | local int64 | n/a | own | own | **no** | own | part: ObjectFactory after counting | PoolScratch | ParallelFor | no |
| `M[...] = X` dense (`scatter_dense`, :2196) | a's dtype; another dtype through NumPy | n/a | own | n/a | **no** | own | no: `ensure_unique(runs)` then `data()` (:1831-1840) | vector of runs | none | no |
| `M[...] = X` structured (`setitem_elementwise`, matrix_indexing.cpp:905) | NumPy's | n/a | per element | NumPy `broadcast_to().ravel().tolist()` | no | n/a | no: `element_set` per element | Python lists | none | no |
| `reshape` (`gather_reshaped`, Gather.cpp:2215) | a's dtype | no: dense | own | row reader | yes | own | part: result by `std::make_unique<DenseMatrix>` (:2006, :2013), rows by `io::write_rows` | PoolScratch | ParallelFor | no |
| `ravel`, `flip` (`gather_flat`, `gather_flipped`, :2237-2245) | a's dtype | no: dense | own | row reader | yes | own | sink | PoolScratch | ParallelFor | no |
| `triu`, `tril` (Python `shapes.py:261`, `:309`) | a's dtype | part: square with k in {0, 1} is a triangle by `_pack_as`, decided in Python (:302-305, :349-350); other k dense | `map::into` (pack_as) or `gather_band` | Reader / row reader | yes | own | part: band zeros by raw `memset` (Gather.cpp:2045-2050) | PoolScratch | ParallelFor | no |
| `diagonal` (`diagonal_of`, VectorOps.cpp:149) | a's dtype | n/a (vector) | own | `read_diagonal` | no | n/a | part: into a 1 x n ObjectFactory row | no: raw `new W[n]` past 2048 (:169) | none | pending product's diagonal from its operands (:152) |
| `has_structure`, `has_exact_structure` (StructureChecks.cpp:252, :265) | yes (`compute_dtype_for(Convert)`) | n/a | own mirror loop (`mirrored_pair`, :142) | Reader; probes by `get_element_as_double` (:280-291) | yes (`entry_plan`; the row blocks' scratch a `Plan::step` claim) | tiles own (`kTile`, 256); row blocks by the step's claim (1 to 64 rows) | n/a | PoolScratch | ParallelFor | not cached; a pending cast asked of its operand (:273-275) |
| `kron` (Kron.cpp:146) | part: own `kron_dtype` with `int_range` pre-pass (:45-68) | no: dense | own `kron_rows` | `read_rows` | yes (`entry_plan`) | own (2^16 tiles) | no: raw `data()` (:164-171) | PoolScratch | ParallelBlocks | no; no grid lowering, no `out=` |
| `outer` (`outer_product`) | as `*` | yes | zip family (broadcast) | value reader | yes | the family's | the family's | the family's | the family's | no |
| `dot` (VectorProducts.cpp:273) | part: `resolve(Matmul)` + local uint64-with-signed (:275) | n/a | own blocks (float64, bits, complex BLAS `zdotc`), else matmul | whole `read_rows` into `std::vector` (:98-100) | part: none, or matmul's | own | part: `std::make_unique<DenseMatrix>` 1 x 1 | `std::vector` | ParallelFor | no |
| `cross` (`cross_product`, :336) | part: local mixed rule (:339-345) | n/a | own | `read_rows` | no | n/a | ObjectFactory 1 x 3 | n/a | none | no |
| vector norm (`norm(VectorBase)`, :327) | yes | n/a | reduce (`frobenius_norm` on a 1 x n row) | Reader | yes | own | n/a | vector | ParallelFor | no |
| grid element-wise (`block::tilewise`, BlockOps.cpp:181) | part: `promote_dtypes` + uint64 leaf scan (:82-93) | grid | each leaf's entry | leaf's | leaf's | leaf's | leaf's | leaf's | leaf's | leaf's |

## Key call paths

- **`A + B`** (dense float64): `add` (`Elementwise.cpp`) -> `lazy_zip` (pending result or null) ->
  `elementwise_entry` -> `block::tilewise` -> O(1) rules -> `promotion::resolve(Add)` ->
  `zip::result_class` -> `zip::run` (`entry_plan`, `Destination::take` or `ObjectFactory`) ->
  `zip::binary` -> `map::flat_walk` (`StoredRows::together`) -> `io::Stored` -> `Bounds.record`.
- **`exp(A)`**: `unary_math` (`ElementwiseMath.cpp`) -> `pattern::unary_result` -> `map::unary` ->
  `map::run` (`entry_plan("map")`) -> the reader's rows -> sink.
- **`A.astype(dt)`**: `convert` (`Conversions.cpp`) -> `identity_as` -> `lazy_cast` -> `convert_body`
  -> `run_exact(a, dt, Mul, 1)` (`ScalarOps.cpp`) -> `convert_into` -> `map::into`.
- **`sum(A)`**: `sum` (`Reductions.cpp`) -> `derived_algebra::scalar("sum")` -> `reduce::run`
  (`entry_plan("reduce")`) -> flat route through `StoredRows`, or `run_rows` for a pending sum.
- **`A.sum(axis=0)`**: `reduce_axis` (`ReductionsAxis.cpp`) -> `reduce::each_column` (no plan) ->
  `vector_of`; a pending product returns null and Python computes `ones @ A`.
- **`A[idx]`, `reshape`, `triu`**: the indexing binding -> `gather_*` (`Gather.cpp`); `triu` with k in
  {0, 1} of a square matrix -> `_pack_as(a, "triangular")` (decided in `shapes.py`), else `_band`.

## Where to read more

- Operator layer: `documentation/dev/design/OPERATOR_LAYER.md` (§3.1 reader, §3.2 pattern and algebra, §3.3 entry steps, §3.4 families, §3.6 rulebook, §5 element-wise math, §6 migration).
- Access planner: `documentation/dev/design/ACCESS_PLANNER.md`; the header comment of `include/pycauset/math/Access.hpp:1-20` and `bands` (:205-235).
- Once-through loop: `documentation/dev/design/STREAM_FAMILY.md`. Lines family (sort, argsort; not built): `documentation/dev/design/LINES_FAMILY.md`.
- Value bounds: `documentation/dev/design/VALUE_BOUNDS.md`; the `measured` scope's own description is in `include/pycauset/math/Reductions.hpp:105-174`.
- Memory plan at the entries: `documentation/dev/design/MEMORY_PLAN.md` §3.2; `include/pycauset/math/EntryPlan.hpp`.
- Lazy element-wise: `documentation/dev/design/LAZY.md` L3.4, L5; derived cache: `documentation/dev/design/DERIVED_CACHE.md`, `include/pycauset/math/DerivedCache.hpp`.
- Grids: `documentation/dev/design/BLOCK_MATRICES.md` §6, `include/pycauset/math/BlockOps.hpp:1-14`.
- Vectors as rows: `documentation/dev/design/VECTORS_AS_MATRICES.md`.
- Dtypes: `documentation/internals/DType System.md`, `documentation/dev/design/TIERS.md`, `documentation/dev/Dtype Exceptions.md`.
- Procedure: `documentation/project/protocols/Adding Operations.md`.
