# Architecture: the engine map

The one entry point to the engine: every component as a box, what each one owns, which shared
layer each routine plugs into, and where to read more. Read it before changing code. This page is
the top of the map: the stack, the shared layers, one operation end to end, the adoption summary,
each subsystem's top chart, the file index, the generated wiring and the known gaps. The eight
chapters below go one level down, one area each, with every component, every routine's full
adoption row and the call paths, read from the code with file:line pointers. The other internals
pages and the design records go deeper on one box each.

How it stays true:

- **Every source file is named in the map** (this page or a chapter; the file index, section 7,
  names each by folder). A PR that adds, removes or renames a file in `include/pycauset/`, `src/`
  or `python/pycauset/` (the stub `__init__.pyi` and the builder page `_web/builder.html`
  included) changes the map, or CI fails (`tools/check_engine_map.py`).
- **The wiring is generated** (section 8): for each shared layer, the files that call it, read
  from the code, C++ and Python alike. A file that starts or stops using a shared layer changes
  that list, and CI fails until `python tools/check_engine_map.py --update` is run and committed.
  The PR that rewires a routine then updates its row in the adoption table (section 4 and its
  chapter) and its boxes.
- **Every chapter exists and is linked from this page** (the same check).
- **The explorer draws the same facts for people** (`tools/explorer/build.py`): the parts as a
  network, the adoption tables as a health chart and a grid, the known gaps, and what r2 merged
  since the map was drawn, with the layer checks' bypass counts day by day. It reads this page, its
  chapters and `tools/layers.json`, so a rebuild shows the engine as it is.
- **A new shared layer** is a new entry in the check's `LAYERS`, a box in section 2 and a column
  in section 4, in the same PR as the layer.

Contents: the chapters; 1 the stack; 2 the shared layers; 3 an operation end to end; 4 adoption
(which routines go through which layer); 5 the subsystems; 6 how it works in prose; 7 the file
index; 8 the wiring; 9 known gaps.

## Chapters

| Chapter | What it covers |
|---|---|
| [[internals/engine-map/Python package|Python package]] | the package: facade, every public name and the binding it reaches, the operand rule, methods installed on the native classes, persistence, settings, causal sets, plots, the builder page; where Python still composes values |
| [[internals/engine-map/Bindings|Bindings]] | the module `pycauset._pycauset`: the call adapter (GIL, pins, BLAS turn, watch), the operand front, scalars, NumPy import and export, indexing, destinations, persistence and order bindings; logic in the bindings that belongs in the engine |
| [[internals/engine-map/Element-wise, reductions and shapes|Element-wise, reductions and shapes]] | the operator layer from an entry to the bytes: zip, map, reduce and scan families, the value reader, the access planner, value bounds, grids; every element-wise, reduction, scan, gather, shape, structure-check, `kron` and vector-product routine |
| [[internals/engine-map/Memory and IO|Memory and I/O]] | governor, budget, `core::Plan`, the storage objects and their lifecycle, reads (stored rows, read route, hints), writes (sink, range writer, write-behind), destinations; every `core::Cost` and `budget::Claim`; every raw reader and writer |
| [[internals/engine-map/Linear algebra|Linear algebra]] | the matmul and matvec rule chains, solvers on slabs and LAPACK, eigen routes, matrix functions, norms, rank; which plans are read back |
| [[internals/engine-map/Order layer and causal sets|Order layer and causal sets]] | the waist (`Relation`), three representations, the families, the planner, pending relation matrices, derived values, every engine caller of `order::` |
| [[internals/engine-map/Objects, lazy and derived values|Objects, lazy and derived values]] | the class catalogue, views and copy on write, bit views, the five recipe kinds and their consumers, the derived-value cache, block matrices, destinations |
| [[internals/engine-map/Runtime and verification|Runtime and verification]] | the thread pool and its six helpers, other threads, BLAS, long calls, traces, instruction sets; the atlas, the read gate, the suites, gates, tools, workflows and the build |

Where each box is described in full (the description of record), how to change it (the
procedure) and why it is built that way (the design record, under `documentation/dev/design/`):

| Box of the map | Description of record | Procedure | Why (design record) |
|---|---|---|---|
| Python | [[internals/engine-map/Python package|Python package]], [[internals/Warnings & Exceptions|Warnings & Exceptions]] | the chapter's "Design rules of the package" | |
| Bindings | [[internals/Bindings & Dispatch|Bindings & Dispatch]], [[internals/engine-map/Bindings|Bindings]] | its "Adding a binding" | `VECTORS_AS_MATRICES.md` |
| Entry functions | section 3, [[project/protocols/Adding Operations|Adding Operations]] | [[project/protocols/Adding Operations|Adding Operations]] | |
| Dtype layer | [[internals/DType System|DType System]] (value bounds: its §5.1) | [[project/protocols/Adding Types|Adding Types]] | `TIERS.md`, `VALUE_BOUNDS.md` (its first design, superseded in part) |
| Operator layer | sections 2 and 5.1, [[internals/engine-map/Element-wise, reductions and shapes|Element-wise, reductions and shapes]] | [[project/protocols/Adding Operations|Adding Operations]] | `OPERATOR_LAYER.md`, `STREAM_FAMILY.md`, `LINES_FAMILY.md` (not built) |
| Access planner | the same chapter ("Access planner" component), `include/pycauset/math/Access.hpp` | | `ACCESS_PLANNER.md` |
| Memory: governor, budget, placement, pool | [[internals/Memory and Data|Memory and Data]], [[internals/engine-map/Memory and IO|Memory and I/O]] | | `MEMORY_SAFETY.md` |
| Memory plan | [[internals/Out of Core|Out of Core]], [[internals/Memory and Data|Memory and Data]] "The plan at the entry" | [[project/protocols/Adding Operations|Adding Operations]] §1b | `MEMORY_PLAN.md` |
| Reads and writes | [[internals/Out of Core|Out of Core]] "Explicit reads", "Explicit writes", "write-behind" | | `EXPLICIT_IO.md`, `EXPLICIT_READS.md` |
| Evaluation | section 6, [[internals/engine-map/Objects, lazy and derived values|Objects, lazy and derived values]], [[guides/Lazy Evaluation|Lazy Evaluation]] | | `LAZY.md`, `DERIVED_CACHE.md` (spec) |
| Threads and long calls | [[internals/Out of Core|Out of Core]] "Ctrl-C and progress", [[internals/Compute Architecture|Compute Architecture]] "Parallelism and SIMD", [[internals/engine-map/Runtime and verification|Runtime and verification]] | | |
| Kernels: cpu | [[internals/Compute Architecture|Compute Architecture]], [[internals/Algorithms|Algorithms]], [[internals/engine-map/Linear algebra|Linear algebra]] | | `BLOCK_EIGENSOLVER.md`, `EIGEN_PAST_RAM.md`, `SKEW_SPECTRA.md` |
| Kernels: ooc | [[internals/Out of Core|Out of Core]] | | `MEMORY_PLAN.md` §3.3-3.4 |
| Order layer | [[internals/Order Layer|Order Layer]], [[internals/engine-map/Order layer and causal sets|Order layer and causal sets]] | its "Extending it" | `ORDER_LAYER.md`, `FIELDS_ON_RELATIONS.md` |
| Objects | [[internals/Memory and Data|Memory and Data]] "Matrix & vector hierarchy", [[internals/engine-map/Objects, lazy and derived values|Objects, lazy and derived values]] | [[project/protocols/Adding Types|Adding Types]] | `VECTORS_AS_MATRICES.md` |
| Block matrices | [[internals/Block Matrices|Block Matrices]] | | `BLOCK_MATRICES.md` |
| Persistence | [[internals/PyCauset Container Format|Container Format]], [[internals/Storage Semantics|Storage Semantics]] | | |
| Libraries | [[internals/Compute Architecture|Compute Architecture]] "LAPACK" | | `ONE_OPENBLAS.md` |
| Verification | [[internals/Testing & Benchmarks|Testing & Benchmarks]], [[internals/engine-map/Runtime and verification|Runtime and verification]] | [[project/protocols/Testing and Bug Tracking|Testing and Bug Tracking]] | `ATLAS.md` |
| Build | [[internals/Build System|Build System]] | | |

## 1. The stack

```mermaid
flowchart TB
    subgraph PY["Python: python/pycauset"]
        facade["__init__.py facade, operation_names.install"] --> api["_internal/api/*: public functions"]
        api --> glue["ops.py (operand rule, IO traces), matrix_api.py, dtypes.py"]
        api --> pers["persistence.py, stored.py, container.py"]
        api --> inpl["inplace.py (out=), methods.py (installed methods)"]
        causet["causet.py, spacetime.py, synthetic.py, vis.py, _web/builder.html"] --> api
    end
    subgraph BIND["Bindings: src/bindings.cpp, src/bindings/*"]
        adapter["bindings_common.hpp: without_gil, watched, class hook"]
        operand["operand.hpp: what the other side of an operator is"]
        npimp["numpy_import.hpp, numpy_export_guard.hpp"]
        bindx["bind_core, bind_matrix (calls bind_block), bind_vector, bind_math, bind_order, bind_causet, bind_persistence, bind_diagnostics"]
    end
    subgraph ENTRY["Entry functions: src/math"]
        ew["element-wise, scalar ops, compare, bitwise, binary functions, select"]
        red["reductions, scans, conversions, gathers, structure checks"]
        lin["products, matvec, decompositions, determinant, matrix functions, kron"]
        cm["causal-matrix questions: CausalMatrix.cpp"]
    end
    subgraph SHARED["Shared layers"]
        dt["dtype layer"]
        op["operator layer: structure algebra, families, value reader, access planner"]
        plan["memory plan: governor, budget, core::Plan"]
        rd["reads: StoredRows, ReadRoute, read hints"]
        wr["writes: io::Stored, RangeWriter, WriteBehind, Destination"]
        ev["evaluation: pending storage and recipes, derived cache"]
        run["threads and long calls: ParallelUtils, LongRun, BufferPool, DebugTrace, BlasTurn"]
    end
    subgraph KERN["Kernels"]
        cpu["src/compute/cpu: BLAS and LAPACK calls, matvec, bit products"]
        ooc["src/compute/ooc: tiled GEMM, panel product, slab LU"]
        ord["src/order: relations, tiles, families"]
    end
    subgraph STORE["Objects and storage"]
        cls["structure classes: include/pycauset/matrix, vector"]
        po["PersistentObject and MemoryMapper: RAM or mapped file, pending storage"]
    end
    LIBS["scipy-openblas64 (BLAS, LAPACKE), Eigen, Spectra, pybind11"]
    PY --> BIND --> ENTRY
    ENTRY --> SHARED
    ENTRY --> KERN
    SHARED --> STORE
    KERN --> SHARED
    KERN --> LIBS
    cls --> po
```

| Layer | Folder | Owns | Chapter, deeper page |
|---|---|---|---|
| Python | `python/pycauset/` | the public names, argument checks, persistence, settings, causal sets on top of the engine | [[internals/engine-map/Python package|Python package]] |
| Bindings | `src/bindings.cpp`, `src/bindings/` | the module `pycauset._pycauset`: classes, operators, the call adapter, NumPy import and export, indexing | [[internals/engine-map/Bindings|Bindings]], [[internals/Bindings & Dispatch|Bindings & Dispatch]] |
| Entry functions | `src/math/`, `include/pycauset/math/` | one entry per operation: dtype, class, route, result, then the kernel | [[internals/engine-map/Element-wise, reductions and shapes|Element-wise, reductions and shapes]], [[internals/engine-map/Linear algebra|Linear algebra]], [[project/protocols/Adding Operations|Adding Operations]] |
| Shared layers | `include/pycauset/core/`, `src/core/`, parts of `src/math/` | the decisions every operation shares (section 2) | [[internals/engine-map/Memory and IO|Memory and I/O]], [[internals/engine-map/Objects, lazy and derived values|Objects, lazy and derived values]], [[internals/engine-map/Runtime and verification|Runtime and verification]] |
| Kernels | `src/compute/cpu/`, `src/compute/ooc/`, `src/order/` | the loops and library calls | [[internals/Compute Architecture|Compute Architecture]], [[internals/Out of Core|Out of Core]], [[internals/engine-map/Order layer and causal sets|Order layer and causal sets]] |
| Objects | `include/pycauset/matrix/`, `vector/`, `src/matrix/`, `src/vector/` | one class per structure, every dtype | [[internals/engine-map/Objects, lazy and derived values|Objects, lazy and derived values]], [[internals/Memory and Data|Memory and Data]] |
| Libraries | `include/pycauset/compute/cpu/Blas.hpp` | OpenBLAS + LAPACKE (ILP64, pinned), Eigen 3.4, Spectra 1.0.1 | [[internals/Compute Architecture|Compute Architecture]] "LAPACK", `ONE_OPENBLAS.md` |

## 2. The shared layers

Each shared layer decides one thing once, for every operation. An operation that decides the same
thing itself is a second decider; section 4 and the chapters' adoption tables list where that
still happens.

The layers are locked, one at a time, so that going around one does not build
(`documentation/dev/design/LAYER_ENFORCEMENT.md`; the procedure for a new layer is
[[project/protocols/Adding Shared Layers|Adding Shared Layers]]). A function that hands out what
only a layer may hold takes a key (`core/Keys.hpp`): a writable pointer into storage is
`data(PYCAUSET_RAW)`, which compiles in the storage classes, in core and in the files of a legacy
list that only shrinks (`core/LegacyRawGrants.inc`). `tools/layers.json` says for every layer of
this page how it is locked; `tools/check_layers.py` holds that table to the code, and the
scorecard that `tools/check_layers.py` prints shows which layers are locked by a key, which by a count that
only goes down, and which still have an open lock. Every function that hands out stored values or does a
layer's work carries a mark (`PYCAUSET_DOOR`, `core/Doors.hpp`), and `tools/check_doors.py` lets the compiler list
its uses outside the layer (`tools/doors.json`). What has no name to mark (a dtype written out, a thread, a cache of a
routine's own) is counted by `tools/check_bypasses.py`: every layer has a count, a key, or a reason why it needs none.

```mermaid
flowchart LR
    subgraph DT["Dtype layer"]
        prom["PromotionResolver: result and compute dtype"]
        rules["DtypeRules: per-type answers for kernels"]
        vb["ValueBounds and measured: widen integers by exact range"]
        disp["DTypeDispatch and ClassQuestions: tag to C++ type, no RTTI"]
        bits["RawRows and Popcount: bits as 64-bit words"]
    end
    subgraph OP["Operator layer"]
        sres["StructureResolver and Pattern: result class from the algebra"]
        fam["families: map, zip, reduce, scan"]
        zent["ZipEntry, EntryPlan: result creation"]
        rdr["value reader: Values.hpp, ViewRead, RawRows"]
        acc["access planner: Access.hpp (layout, order, bands)"]
        vv["ViewValue.hpp: factor and conjugation"]
    end
    subgraph MEM["Memory plan"]
        gov["MemoryGovernor: OS figures"]
        bud["MemoryBudget: the one room figure, claims"]
        plan["core::Plan: route, claim, placement, write route, residency, steps"]
    end
    subgraph IO["Reads and writes"]
        srows["io::StoredRows: the next stored rows"]
        rroute["ReadRoute: explicit or mapped read"]
        stored["io::Stored and RangeWriter: the sink"]
        wb["WriteBehind: dirty-page budget"]
        dest["Destination: out= and in place"]
    end
    subgraph EV["Evaluation"]
        lazy["LazyRecipe: five recipe kinds over pending storage"]
        dc["DerivedCache and DerivedAlgebra"]
    end
    subgraph RUN["Threads and long calls"]
        pu["ParallelUtils: one pool, six loop helpers"]
        lr["LongRun: Ctrl-C, progress, blocking steps"]
        pool["BufferPool and PoolScratch"]
        trace["DebugTrace: kernel log, last kernel, events"]
        turn["BlasTurn: one BLAS caller at a time"]
    end
    fam --> rdr --> acc
    rdr --> vv
    zent --> sres
    zent --> plan
    zent --> dest
    fam --> prom
    fam --> rules
    fam --> stored
    rdr --> srows
    srows --> rroute --> plan
    acc --> plan
    stored --> plan
    plan --> bud --> gov
    stored --> wb
    pu --> plan
    pu --> wb
    lr --> plan
    pool --> bud
    lazy --> plan
    fam --> dc
```

| Layer | What it decides, once | Files | Key entry points | Chapter, deeper doc |
|---|---|---|---|---|
| **Dtype: promotion** | every result dtype and the dtype a loop computes in | `core/PromotionResolver.hpp/.cpp` | `promotion::common` (any number of operands), `resolve`, `scalar_dtype`, `resolve_number`, `resolve_scalar`, `resolve_power`, `resolve_float`, `resolve_accumulate`, `resolve_compare`, `resolve_linalg`, `resolve_real`, `resolve_complex`, `resolve_int_loop`, `resolve_binary_fn`, `compute_dtype_for` (Python: `_native._resolve_dtype(rule, dtype)`) | [[internals/DType System|DType System]], `TIERS.md` |
| **Dtype: rulebook** | per-type answers inside kernels (kind, wide type, wrapping, complex order, isnan) | `math/DtypeRules.hpp` | `rules::Rules<T>`, `float_dtype`, `float_part_bits`, `compute_dtype` | [[internals/DType System|DType System]], `documentation/dev/Dtype Exceptions.md` |
| **Dtype: value bounds** | an integer result widened by its operands' exact range: kept extremes, or measured on the operation's own read (`measured`, `ReadProbe`); a full reduction pass first where neither is there | `math/ValueBounds.hpp/.cpp`, `math/Reductions.hpp` | `int_range`, `bounded_int_dtype`, `pending_int_bound`, `widen`, `measured` | [[internals/DType System|DType System]] §5.1 |
| **Dtype: dispatch** | a runtime (structure, dtype) to the concrete class; which of the 83 pairs exist | `core/DTypeDispatch.hpp`, `core/ClassQuestions.hpp`, `core/Types.hpp` | `visit_dtype`, `visit_matrix`, `open_matrix`, `cls::as`, `cls::expect` | [[project/protocols/Adding Types|Adding Types]], [[internals/engine-map/Objects, lazy and derived values|Objects, lazy and derived values]] |
| **Bits as words** | bool storage packed, unpacked, counted and combined 64 bits at a time (whether a result is bits at all is its dtype) | `core/BitWords.hpp` (the masks, the word count, one bit, bits to bytes or two values and back, up to three runs of bits into the results they pick), `math/RawRows.hpp`, `compute/cpu/Popcount.hpp/.cpp` | `low_bits`, `words_of`, `bit_at`, `set_bit`, `put_bit`, `last_word_mask`, `unpack_bits`, `pack_bytes`, `select_words`, `pick4`, `pick4_words`, `pick_bits`, `values::bit_words`, `lower_bits`, `row_window`, `popcount_and`, `popcount_words` | [[internals/engine-map/Element-wise, reductions and shapes|Element-wise, reductions and shapes]] |
| **Operator: structure algebra** | the class of f(a), f(a, b), f(a, b, c), a @ b from the operation's declared algebra; O(1) zero results | `core/StructureResolver.hpp/.cpp`, `src/math/Pattern.hpp` | `resolve_result_structure`, `resolve_product_structure`, `pattern::unary_result`, `zero_result`, `class_under` | section 5.1, [[internals/engine-map/Element-wise, reductions and shapes|Element-wise, reductions and shapes]], `OPERATOR_LAYER.md` (why) |
| **Operator: families** | one loop per kind of operation; the operator is a functor | `src/math/MapFamily.hpp`, `ZipFamily.hpp` + `ZipEntry.hpp`, `ReduceFamily.hpp` + `ReduceAccumulators.hpp`, `StreamFamily.hpp` | `map::unary`, `map::made`, `map::two_valued`, `zip::result_class`, `zip::run`, `zip::binary`, `zip::nary`, `reduce::run`, `each_row`, `each_column`, `stream::run`, `stream::elements` | [[project/protocols/Adding Operations|Adding Operations]], the same chapter, `STREAM_FAMILY.md` |
| **Operator: value reader** | an operand's logical values in the compute type, a row segment, a block or a bit run at a time | `src/math/Values.hpp`, `Values*.cpp`, `math/ViewRead.hpp`, `src/math/ViewReadKernels.hpp`, `math/RawRows.hpp` | `values::Reader<C>`, `read_rows`, `read_diagonal`, `raw_rows` | the same chapter |
| **Operator: view rule** | an element's value from its stored value: `conj?(raw * factor)`, structural zeros, the Hermitian diagonal; transposition and windows are the access planner's | `math/ViewValue.hpp` | `view_value`, `view_values`, `view_changes_zero`, `hermitian_diagonal`, `compose_factors` | [[internals/engine-map/Objects, lazy and derived values|Objects, lazy and derived values]] |
| **Operator: access planner** | where packed or transposed storage keeps a logical element, in which order a region is read, how tall a band is (a nested `Plan::step` past 64 MB) | `math/Access.hpp` (header only) | `access::layout_of`, `plan`, `piece_runs`, `read` (from held runs too), `bands`, `ask_band` | the same chapter, `ACCESS_PLANNER.md` |
| **Memory: budget** | one account (one OS reading and the engine's ledger) behind every room figure: available less reserve and what is owed (claims not drawn, holds not in memory), under the memory limit; refusal text | `core/MemoryBudget.hpp/.cpp`, `core/MemoryGovernor.hpp/.cpp` | `budget::room`, `fits`, `Claim`, `place_in_ram`, `refuse`, `set_limit`, `give_back` | [[internals/Memory and Data|Memory and Data]], [[internals/engine-map/Memory and IO|Memory and I/O]] |
| **Memory: the plan** | at the entry, by the fewest predicted device bytes over every route, work and what stays in memory (each storage's `Route::sweeps`; a composed plan hands each part its decision (`Plan::part`); `Plan::preview` dry-runs a cost, `Plan::Steps` every step of a call): the route, its working memory, RAM or file for each new storage, mapped or explicit writes, resident or streamed reads (declared operands at once, others on first ask), refusal before work; a claim granted short is decided again within the grant. The call's scratch comes out of one grant its plans widen (`Plan::loop`, `Plan::step`, `Stores::scratch`, `scratch_plan`), and a parallel loop runs as many parts at once as it holds | `core/MemoryPlan.hpp/.cpp`, `math/EntryPlan.hpp`, `src/math/EntryPlan.cpp` | `core::Plan(Cost)`, `route()`, `working()`, `claimed()`, `decision()`, `preview`, `Previewing`, `Plan::place`, `writes`, `of`, `step`, `part`, `keep`, `derived_fits`, `draw_work`, `entry_plan`, `last_account` (the account checked against the process's private memory) | [[internals/Out of Core|Out of Core]], [[internals/Memory and Data|Memory and Data]], `MEMORY_PLAN.md` |
| **Reads** | the next stored rows of an operand: read-ahead, what is let go, explicit (pread / ReadFile) or mapped; the read hints | `core/StoredRows.hpp`, `src/core/StoredRows.cpp`, `core/AccessPaths.inc` (the path table), `core/AccessPaths.hpp`, `core/ReadRoute.hpp`, `src/core/ReadRoute.cpp`, `core/IOAccelerator.hpp` | `io::path_of`, `io::Style`, `io::StoredRows`, `Cursor`, `io::HeldPiece` / `HeldTiles` (a tile's runs on the explicit route), `read_soon`, `read_done` | [[internals/Out of Core|Out of Core]] "Explicit reads" |
| **Writes** | a result written once: through the mapping when it fits, by the sink's writer threads past it; dirty pages bounded | `core/Stored.hpp`, `src/core/Stored.cpp`, `core/RangeWriter.hpp/.cpp`, `core/WriteBehind.hpp/.cpp`, `core/Destination.hpp/.cpp` | `io::Stored`, `io::write_rows`, `RangeWriter`, `copy_into`, `Destination` (asked by `Stores::result`) | [[internals/Out of Core|Out of Core]] "Explicit writes" |
| **Evaluation** | results deferred where that is smaller and never wrong (five recipe kinds: product, element-wise, selection, relation, write-out); whole-matrix results cached on the exact view | `core/LazyRecipe.hpp`, `math/LinearAlgebra.hpp` (recipes), `src/math/LinearAlgebraShared.hpp` (`pending_result`), `math/DerivedCache.hpp`, `math/DerivedAlgebra.hpp` | `pending_result`, `lazy_product`, `lazy_zip`, `lazy_selection`, `cached`, `derived_algebra::scalar` | [[internals/engine-map/Objects, lazy and derived values|Objects, lazy and derived values]], `LAZY.md`, `DERIVED_CACHE.md` |
| **Threads and long calls** | the thread pool (carrying the governing plan into workers), Ctrl-C and progress, blocking steps on a thread of their own, pooled scratch, kernel logs, one BLAS caller at a time | `core/ParallelUtils.hpp/.cpp`, `core/LongRun.hpp/.cpp`, `core/BufferPool.hpp/.cpp`, `core/DebugTrace.hpp/.cpp`, `compute/cpu/BlasGuard.cpp`, `compute/cpu/WorkEstimate.hpp` | `ParallelFor`, `ParallelBlocks`, `run_watched`, `check_interrupt`, `LoopProgress`, `cpu::blocking`, `PoolScratch<T>`, `set_last`, `BlasTurn` | [[internals/Out of Core|Out of Core]] "Ctrl-C and progress", [[internals/Compute Architecture|Compute Architecture]] "Parallelism and SIMD", [[internals/engine-map/Runtime and verification|Runtime and verification]] |
| **Order layer** | a causal set's order: one relation, three representations, one family kernel per question, exact sums | `include/pycauset/order/`, `src/order/` | `order::relation_of`, `product`, `chain_ranks`, `links`, `intervals`, `materialise` | [[internals/Order Layer|Order Layer]], [[internals/engine-map/Order layer and causal sets|Order layer and causal sets]] |

The gates that hold the layers: `tools/check_dispatch.py` (no new dtype switch, class question or
type branch outside the dtype and operator layers; per-file ratchet; it sees `get_structure()`
compared or switched on directly, not a switch on a local copy), `tools/check_doors.py` (the compiler's list of every
place that reads or writes stored values, loops, plans or asks the budget outside the layer that owns it),
`tools/check_memory.py` (no memory figure or raw I/O outside core), `tools/check_engine_map.py` (the map), the atlas and its
read gate (`tests/atlas`, `core/ReadGate.hpp`: how often each cell reads its operands; coverage in
section 6, "Verification"), and `tools/check_layers.py` with `tools/check_bypasses.py` (every layer
blocked: no new place that goes around one).

### The two halves of an operation

- **The mathematics** lives in the operation's own place (its functor, accumulator, entry or solver)
  and may be as clever as it likes: a formula, an algorithm, "the determinant of a triangle is the
  product of its diagonal".
- **The access half** (how data is read, written, typed, placed and planned) belongs to the shared
  layers. An operation reaches it only by stating what a step needs: "only the diagonal", "rows
  once, in order", "all of it in memory, for LAPACK". That statement is an access style.

**The path rule.** A path inside a shared layer may depend on how the data is stored or selected
(bits, a packed triangle, a file, a transposed view, a dense or sparse selection), never on which
operation asks. Every path is one cell of a table, access style x storage class. A shared layer's
entry takes no argument that names the operation, so no path can branch on it. A refusal, a trace
line and the I/O check read the call's own name (`core::operation_name`, set once at the call's
boundary) with a key only they can make (`core::NameKey`, `core/LongRun.hpp`). A cost
function writes its routine's label (`Cost::label`), printed and never compared; a routine run as a
part of a composed plan is handed its part (`Plan::part`). How to add a path:
[[project/protocols/Adding Shared Layers|Adding Shared Layers]] §4.

**The speed rule** is stated as what a user waits for. Under 10 ms the speed against NumPy does not
matter. Above it we match NumPy, and from about 500 ms a longer wait than NumPy's is a defect. Calls
people make in loops, or that the rest of the package leans on (one element read or written,
iteration, arithmetic on tiny matrices, attributes), are judged by their cost per call: at NumPy's
level or better, however small that cost is.

### The access styles: the target

**This is the accepted target of the cleanup's Part B, not how the code is today**; the last
column says what exists. Two rules go with it. Every *step* has exactly one style, and an
operation may be a short sequence of steps (an inverse is slabs, then slabs again). The matrix's
class picks the style, in one shared place, so a shortcut for a class reaches every operation.

| Style | What the step does | Today |
|---|---|---|
| No read | the answer comes from the class, a recipe or a kept value | in pieces (`zero_result`, the derived cache, the order layer's charts); not a declared style |
| Once through | each operand front to back, one time | one general loop (`StreamFamily.hpp`; zip's and map's walk in `StreamWalks.hpp`) runs scan, reduce, zip and map |
| Tiles | blocks of two operands make a block of the result | exists for dense products (`TiledGemm`, `PanelProduct`); bit products read whole operands |
| Slabs that rewrite | thick chunks that read back and change what was written | the algorithms exist (`SlabLu`) with writers of their own; the sink can read back (`read_back`) but not rewrite |
| Sweeps | the whole operand many times, small state in memory | exists (the Krylov solvers); the number of sweeps is not known before the call |
| Scattered pages | rows, columns or entries picked by position, read **and** write | exists as separate loops in `Gather.cpp` and the binding's indexing |
| In memory | the whole matrix in memory, guaranteed, or the call refuses | partly: LAPACK routines plan and refuse (`lapack_cost`); a pointer into a matrix carries no such promise |
| Runs and merge | sorted runs written, then read back merging: a sort or a relabelling larger than memory | missing |

## 3. An operation end to end

```mermaid
sequenceDiagram
    participant U as "user code"
    participant P as "python api"
    participant B as "binding"
    participant E as "entry (src/math)"
    participant D as "dtype and structure"
    participant M as "core::Plan"
    participant F as "family or kernel"
    participant R as "reader (StoredRows)"
    participant W as "sink (io::Stored)"
    U->>P: "A + B, pc.solve(A, b), A @ B"
    P->>B: "operation name, argument checks, operand rule"
    B->>E: "Operand, NumPy imported first; without_gil (run_watched from 2^18 elements)"
    E->>E: "grid? block::tilewise to leaves; lazy? pending result"
    E->>D: "promotion::resolve, value bounds, result_class"
    E->>M: "Cost (result, routes, operands) then Plan"
    M-->>E: "route, claim, or refusal before any work"
    E->>F: "result made by the plan (Plan::make: the destination, else new storage)"
    F->>R: "next stored rows (explicit or mapped)"
    F->>W: "result rows (mapped or explicit writes)"
    F-->>B: "result object of its class"
```

1. **Python** (`python/pycauset`): a public function runs inside its progress name
   (`operation_names.named`: `_operation_enter` / `_operation_exit`), checks its arguments, imports
   NumPy arrays and lists by the operand rule (`ops._import_operand`, or one of the local rules the
   [[internals/engine-map/Python package|Python package]] chapter lists), and for the linear
   algebra in `ops.py` records an IO trace (`ops._traced`). `out=` and `A += x` open a destination
   from Python (`inplace.into`).
2. **Binding** (`bind_matrix.cpp` and the other `bind_*.cpp`): one helper per spelling of an
   operation (`A @ B`, `pc.matmul`, NumPy operands); the other operand is an `Operand`
   (`operand.hpp`); NumPy arrays are imported first (`numpy_import.hpp`). The call adapter
   (`without_gil`, `watched` in `bindings_common.hpp`) takes a view of each operand, lets the GIL go
   (from 2^14 elements with `kEarly`, else 2^18), takes a `BlasTurn` for `kCubic`
   calls of 2^24 work or more, and from `watch_from_elements()` (2^18) runs the call under
   `run_watched`, on the calling thread. Below that the call is not watched (a `ParallelFor`
   still polls Ctrl-C); a few bindings bypass the adapter (the
   [[internals/engine-map/Bindings|Bindings]] chapter lists them).
3. **Entry function** (`src/math`): a block matrix is lowered to its leaves (`block::tilewise` in
   the element-wise entries, `block::matmul` for products); the lazy check comes first where
   there is one (`lazy_zip`, `plan_lazy_product`). The entry resolves the result dtype
   (`promotion::`, value bounds) and class (structure algebra), declares its cost and makes the
   plan (`entry_plan`: from the operands, what the walk holds and the storages it declares for the
   families; from the operands and the kernel's own cost, `matmul_cost`, `slab_lu_cost`,
   `lapack_cost`, ..., for the linear algebra. It declares every operand the cost does not name,
   and the plan places them by predicted device bytes), and
   creates the result (`ObjectFactory`, or the destination's storage under `out=` and `A += x`:
   `core/Destination.hpp`). A product or element-wise result the planner defers returns here with
   pending storage (section 6, "Evaluation").
4. **Kernel**: a family loop over the value reader, a `cpu::` kernel (BLAS, LAPACK, exact integer
   paths, popcount), an out-of-core kernel (`ooc::`), or an order-layer family. It reads its
   operands through the stored-rows source or the mapping, writes through the sink or the
   mapping, and records its tag in the kernel log (`DebugTrace`), which the atlas and
   `pc.last_io_trace` read.
5. **Result**: the engine object is cast to its structure's Python class by its tag
   (`structure_class_of`, `bindings_common.hpp`).

Where each kind of operation goes from there is section 5 and the chapters.

## 4. Adoption: which routines go through which layer

Read from the code on r2 (2026-12-24). One row per group of routines; each chapter holds the full
table, one row per routine with file:line for every "part" and "no". "yes": the layer decides it;
"part": the routine uses the layer but decides part of the same thing itself; "no": the routine
decides it itself; "n/a": the question does not arise. The generated wiring (section 8) is the
machine-checked half of this table: it says who calls a layer, not how much of the decision they
leave to it.

Columns: **Dtype** (result dtype from the promotion table), **Class** (result class from the
structure algebra), **Kernel** (a family, or an own loop), **Reads** (the stored-rows source or
the value reader, or the mapping by pointer), **Plan** (a `core::Plan` with a Cost at the entry),
**Sizes** (pass, panel or band sizes from the plan, or the routine's own constants), **Writes**
(the sink, a private writer reporting to the write-behind, or raw), **Progress** (Ctrl-C and
progress ticks), **Lazy** (deferred or cached).

| Routine group (chapter) | Dtype | Class | Kernel | Reads | Plan | Sizes | Writes | Progress | Lazy |
|---|---|---|---|---|---|---|---|---|---|
| `+ - * /` ([[internals/engine-map/Element-wise, reductions and shapes|EW]]) | part: local ladders | part: O(1) shortcuts first | zip | yes (band walk: StoredRows past the memory) | yes (`entry_plan`) | own (bands: `access::bands` step) | yes (NaN patch of `*` raw) | yes (pool) | yes: `lazy_zip`, extremes kept |
| comparisons, bitwise, binary functions, `where`, `clip` (EW) | part: the binary functions' rule table; `where`, `clip`: yes (`promotion::common`) | part | zip | yes (band walk) | yes | own | yes | yes | no |
| element-wise math, scalar ops, powers, `astype` (EW) | yes (+ bounds) | part: local `algebra_of`, `imag` of real dense | map | yes (band walk; tiles path still the mapping) | yes (`"map"`); none for bool casts, `pack_as` to bits | own | yes (bool casts, `pack_as` bits raw) | yes | `abs`, casts pending; factor views |
| whole reductions (EW) | yes | n/a | reduce | yes (flat route through StoredRows) | yes (`"reduce"`) | own | n/a | yes | `sum`, `trace` cached; others not |
| axis reductions (EW) | yes | n/a | reduce (`each_line`: the once-through loop's `line_totals`, each block of lines put straight into the result) | yes (band walk on the row parts) | yes (`entry_plan`) | own | yes (`Plan::make`) | yes | pending product: Python `ones @ A` |
| scans (EW) | part: `dtype=` by NumPy in Python | yes | scan | yes (band walk) | yes | own (4 MB bands) | yes (`Plan::make`) | yes | no |
| gathers, shapes, `triu` / `tril` (EW) | a's dtype | no: dense; `triu` / `tril` triangular by a Python rule | own loops | own row reader, Layout, StoredRows | yes, results made by it (`gathered`; a mask is counted first, `MaskSelection`); scatters by `open_write` | part: private `Plan::step` copy | part: band zeroing raw | yes | a selection is a slice, a list or a mask (`core/Targets.hpp`) |
| structure checks, `kron`, `outer`, `dot`, `cross`, `diagonal` (EW) | part: `kron_dtype`, local mixed rules | no: dense | own | `read_rows` | structure checks, `kron`, `outer` yes; `dot` **no** | own | raw (`kron`, `outer`), `make_unique` (`dot`) | part | no cache |
| dense `A @ B` (RAM, tiled, thin) ([[internals/engine-map/Linear algebra|LA]]) | yes | yes | `gemm_watched`, `tiled_gemm`, `panel_gemm` | mapping; StoredRows on the tiled route | yes (`matmul_cost`; result and digits by `Plan::make`) | part: `tiled_work` only on `ooc.tiled_gemm` | private writer; the digits' sums raw | yes | pending product |
| integer products (LA) | yes + bounds | yes | `int_product_panels` | yes | yes | **yes** (`working()`) | yes | yes | yes |
| structured products: bits, triangles, diagonals, `int_matmul_exact`, capped power (LA) | yes | yes | own | mapping by pointer | yes (`product_step`: `Plan::make`) | own | sink; popcount products and the capped power raw | part | `C @ C` pending |
| `A @ v`, `v @ A`, block products (LA) | yes | n/a | gemv, packed, half, order layer | StoredRows + ReadRoute | yes (`matvec_plan`; results by `Plan::make`) | own (16 / 64 MB) | the plan's vector, by parts through the sink (`ResultPieces`) | yes | reads recipes |
| `lu`, `cholesky`, `det`, `slogdet` (LA) | yes | yes | `slab_lu_factor`, `slab_cholesky` | reader; the factor by StoredRows (windowed chunks, explicit reads past the memory) | yes (`passes_at`) | yes (`working()`: groups of slabs) | private writer | yes | cached |
| `solve`, `inv` past one slab (LA) | part | yes | `solve_by_chunks` | StoredRows (windowed chunks, explicit reads past the memory) | yes (`passes_at`) | yes (`solve_group`: X's blocks a group per pass, from the plan's work; `inv` one plan of two parts, F kept before X by their sweeps) | private writer | yes | `inv` cached |
| triangular `solve` / `inv`, `compute_k` (LA) | yes | yes | `?trsm`, `?trtri` | mapping | yes (they declare X, K and the dense scratch) | own (512-wide blocks) | raw | yes (`cpu::blocking`) | `inv` cached |
| LAPACK in RAM: `qr`, `svd`, `eig`, `eigh`, `lstsq`, `pinv` (LA) | yes | yes | `CpuLinalg.cpp` | `convert` copies | yes (a cost a routine, over `lapack_cost`; the plan makes every result) | n/a | sink (`io::write_rows`); dense solves raw | yes (`cpu::blocking`) | cached (`pinv` with inv's algebra) |
| top-k eigen (LA) | yes | n/a | block Krylov-Schur, Spectra | block products | yes (`block_krylov_cost`, `krylov_cost`; the plan makes the values, the vectors, V and W) | own | basis raw | yes (`OwnProgress`) | cached (k, m, tol) |
| matrix functions `expm`, `sqrtm`, `logm` (LA) | yes | yes | `CpuMatrixFunctions.cpp` | `convert` | yes (`expm_cost`, `schur_cost`; the plan makes the result and U, V, X, F) | own (`panel_count`) | raw; the result sink | yes | not cached |
| order families: products, counts ([[internals/engine-map/Order layer and causal sets|OL]]) | part: `exact::to_integer` | yes | `lanes_product`, `count_product` | row pass through StoredRows; else the mapping | part: only the scatter row pass | part: waves from `working()` | caller's buffer | yes | relations pending |
| order families: ranks, reduction (links), intervals (OL) | local (int64, uint32) | yes | own family | cursor through the mapping | **no** (`derived_fits` only) | own | vectors, Edges | yes | links, intervals, ranks cached |
| order families: restriction, closure, materialise, `moved_matrix` (OL) | bits | yes | own family | cursor, pass | **no** | own (256 ranges) | yes (sink) | yes | n/a |
| sprinkle, synthetic orders (OL) | float64 | yes | sampler, `close_rows` | n/a | **no** | own | `std::vector`, sink | yes (named) | bits on need |
| views, windows, bit views ([[internals/engine-map/Objects, lazy and derived values|OB]]) | yes | yes | n/a (O(1)) | n/a | n/a; a bit view's materialization none | n/a | materialization raw | no | derived by the algebra |
| copy on write, `A.copy()`, unpickle (OB, [[internals/engine-map/Memory and IO|MI]]) | given | given | `ParallelCopy`, `copy_into` | the source's read route | the write's plan | own | `copy_into` sink, a write in part put in on the way (`CopyEdit`) | part | version bumped |
| block matrices (OB) | part: two grid-dtype rules | grid | each leaf's entry | leaf's | leaf's | leaf's | leaf's | leaf's | cache per object |
| NumPy import and export ([[internals/engine-map/Bindings|BI]]) | yes (one table) | dense | own copies | export: mapping | import yes (`new_matrix`, `new_vector`); export the guard | own | import raw | part: from 2^18 | export realizes |
| indexing in the binding: `gather`, view fold, scatters (BI) | part: values cast by NumPy | part: own stored-position table | own | element `get` | part: what it makes (`new_matrix`) | own (16, 2^16) | raw, class `set` | **no** (GIL held) | windows pending |
| `pc.save`, `pc.load` (BI, [[internals/engine-map/Python package|PY]]) | n/a | n/a | own hash and copy | StoredRows on `path_of` | yes (`file_plan`: the storage read, the file written) | own | sink; `save_npy` fallback raw | yes | pending saved; derived values saved |
| values composed in Python: `mean`, `var`, `std`, `ptp`, `matrix_power`, `multi_dot`, `diff`, `cond` (PY) | part: Python tables | yes | part: engine passes plus Python | yes | per engine call | yes | yes | yes | via engine calls |
| causal-set lines, layers, validation, plots (PY) | n/a | n/a | part: engine family then NumPy | part: exported lines | no | own | n/a | yes | `layers` recomputed |
| pooled loops, long calls ([[internals/engine-map/Runtime and verification|RV]]) | n/a | n/a | n/a | n/a | part: plan carried to workers, placement request and trace not | own constants | n/a | yes | n/a |

### What the table says, in short

- **The dtype and operator layers are adopted for the element-wise families**, with local
  shortcuts before the shared step in `+ - * /`, comparisons and scalar ops. Gathers, shapes and
  `kron` decide their class (dense) and partly their dtype themselves; `triu` / `tril` keep a
  triangle by a rule in Python (`shapes.py`), not the structure algebra.
- **Nearly every routine makes a plan, but few take their sizes from it.** No
  family reads a size back from `entry_plan`. Sizes
  come from a plan in five places: the slab group (`plan.claimed()`, `Decompositions.cpp:207`,
  `:236`), the integer panels (`panel_work`, `LinearAlgebra.cpp:1163`), the tiled GEMM's held strip
  (`tiled_work`, `LinearAlgebra.cpp:1282-1285`), the order layer's waves (`Products.cpp:249-266`)
  and the bands of `access::bands` and its copies (a nested `Plan::step`: `Access.hpp:248`,
  `Gather.cpp:223`, `Stored.cpp:113`). Everything else sizes its passes from constants (4, 16,
  64 MB, 256 MiB, 2^16). For panels whose sizes change float values this is by design (values
  depend on shape and dtype only); for slab solves, matvec claims and the Krylov basis it is not.
- **The sink is used by the families, the LAPACK outputs, the integer panels and the order
  layer's writers.** GEMM, the slab LU and solves report to the write-behind as private writers;
  about 30 kernels (`kron`, structured and bit products, split DGEMM, the dense solves, matrix
  functions, the Krylov basis, NumPy import, the binding's gathers) write raw.
- **No plan** for axis reductions, `dot`, the diagonal products,
  triangular solve, `compute_k`, the order families other than the products'
  scatter, the bindings' indexing and the save payload. `eig_topk` makes its result before its plan.

## 5. The subsystems

Each subsystem's top chart; its chapter has the rest (every component, the call paths, the full
adoption table).

### 5.1 Operator layer: from an entry to a family loop

Chapter: [[internals/engine-map/Element-wise, reductions and shapes|Element-wise, reductions and shapes]].

```mermaid
flowchart TB
    entry["entry: elementwise_entry, compare, bitwise, binary_function, unary_math, scalar_op, convert, accumulate, reductions"]
    entry --> lazyz["lazy_zip, lazy_abs, lazy_cast: pending_result (before the grid lowering)"]
    entry --> tile["block::tilewise (element-wise entries only)"]
    entry --> prom["promotion::resolve*, compute_dtype_for"]
    entry --> vb["value bounds: int_range, bounded_int_dtype, measured"]
    entry --> rc["zip::result_class, pattern::unary_result, zero_result"]
    rc --> sr["structure::resolve_result_structure (BinaryAlgebra)"]
    entry --> zrun["zip::run, map::made, stream::run, reduce::run"]
    zrun --> ep["entry_plan: core::Plan with no working memory"]
    ep --> dst["Plan::make: the destination or new storage"]
    zrun --> kern["zip::binary, nary; map loop; reduce accumulators; scan steps"]
    kern --> rd["values::Reader: segment, rows, block, piece, bit_run"]
    kern --> fw["stream::flat_walk: StoredRows::together"]
    rd --> ap["access::plan, layout_of, bands (Plan::step past 64 MB)"]
    rd --> raw["RawRows: stored values in bulk"]
    rd --> vv["ViewValue: factor, conjugation"]
    rd --> srows["io::StoredRows for files"]
    kern --> out["io::Stored: the result's rows"]
    kern --> bnd["zip Bounds: integer extremes kept"]
```

The family is chosen by the shape of the question (Adding Operations, "Pick the family"): map for
f(a), zip for f(a, b) and N operands, reduce for one value per matrix or line, scan for a running
value along a line. A lines family for sort and argsort is designed (`LINES_FAMILY.md`) and not
built. The per-dtype units `Values{Int,UInt,Real,Complex}.cpp` instantiate the reader
([[internals/Build System|Build System]]).

### 5.2 Memory and I/O: who decides where bytes live

Chapter: [[internals/engine-map/Memory and IO|Memory and I/O]].

```mermaid
flowchart TB
    os["OS: available RAM, commit, cgroup, pressure"] --> gov["MemoryGovernor"]
    gov --> bud["MemoryBudget: room, claims, limit, refusal text"]
    bud --> plan["core::Plan (entry): route, claim, bound"]
    plan --> place["Plan::place: RAM or file"]
    plan --> writes["Plan::writes: Mapped or Explicit (in the mapper's constructor)"]
    plan --> of["Plan::of: Resident or Streamed"]
    plan --> step["Plan::step: a band's claim"]
    place --> po["PersistentObject::new_storage"]
    po --> mm["MemoryMapper: pool block or mapped file, copy on write, pending, sections"]
    writes --> mm
    stored["io::Stored: the one writer per storage per call"] --> rw["RangeWriter: 4 writer threads, stripes"]
    of --> rr["ReadRoute: pread / ReadFile or mapping"]
    srows["io::StoredRows: next rows, read-ahead, let go"] --> rr
    srows --> ioa["read hints: read_soon, read_done"]
    srows --> clm["budget::Claim: the two read buffers"]
    rw --> clm2["budget::Claim: stripes and queue"]
    mm --> wb["WriteBehind: dirty-page budget, flush, throttle"]
    rw --> wb
    pool["BufferPool: RAM storage and PoolScratch"] --> bud
    mm --> pool
    pu["ParallelUtils: plan carried to workers (OnWorker)"] --> plan
    lr["LongRun: watched steps carry the plan"] --> plan
    gate["ReadGate (tests): Plan::of answers Streamed"] --> of
```

- Code outside `core/` never reads a memory figure; it asks the plan (`tools/check_memory.py`).
  Every `budget::Claim` is made in core; outside core claims go through `Plan::step`.
- Objects are placed once, at creation, and never moved (kernels hold raw pointers into storage).
- Layering note: `Stored.hpp` and `StoredRows.hpp` sit in `core/` but include `math/Access.hpp`
  and `math/DtypeRules.hpp`, and `Destination.cpp` includes `matrix/BlockMatrix.hpp`: core
  depends upward on math there.
- Details: [[internals/Memory and Data|Memory and Data]], [[internals/Out of Core|Out of Core]],
  [[internals/Storage Semantics|Storage Semantics]], `MEMORY_PLAN.md`, `EXPLICIT_IO.md`.

### 5.3 Products and solvers

Chapter: [[internals/engine-map/Linear algebra|Linear algebra]].

```mermaid
flowchart TB
    mm["dispatch_matmul (LinearAlgebra.cpp)"] --> rules["rules: identity (no plan); bits, triangles, diagonals: product_step"]
    mm --> lazy["lazy_product: pending, ProductRecipe"]
    mm --> now["product_now: Plan(matmul_cost)"]
    now --> cmm["cpu::matmul (CpuMatmul.cpp)"]
    cmm --> gw["gemm_watched: gemm_grid panels"]
    gw --> tg["ooc::tiled_gemm (TiledGemm)"]
    gw --> pg["ooc::panel_gemm (PanelProduct)"]
    cmm --> bit["bit_triangular_kernel: C @ C"]
    now --> split["cpu::int_product_digits"]
    now --> ipp["cpu::int_product_panels (CpuProductPanels)"]
    mv["matrix_vector_multiply (MatVec.cpp): matvec_plan"] --> dg["cpu::dense_gemv: panel_gemm"]
    mv --> pk["cpu::packed_gemv (CpuMatvecPacked)"]
    mv --> half["half_matvec_rows (CpuMatvecHalf)"]
    mv --> obit["order::product, closure_block_product"]
    sol["solve, inverse, lu, cholesky, det (Decompositions.cpp, Determinant.cpp)"] --> slab["ooc::slab_lu_factor, slab_cholesky, solve_by_chunks (SlabLu)"]
    slab --> luf["LuFactor.hpp: the recursive leaf, ?getrf, ?trsm, ?gemm"]
    sol --> tri["triangular solve and inverse, compute_k (no plan)"]
    sol --> lap["cpu:: LAPACK kernels (CpuLinalg.cpp): Plan(lapack_cost)"]
    eig["eig_topk (CpuIterative.cpp)"] --> bk["block_krylov_schur (CpuBlockKrylov.cpp)"]
    eig --> spec["Spectra GenEigsSolver"]
    bk --> mbm["matrix_block_multiply (MatVec.cpp)"]
    spec --> mbm
    mf["expm, sqrtm, logm (MatrixFunctions.cpp)"] --> cmf["CpuMatrixFunctions.cpp: Pade, Schur"]
    lap --> blas["Blas.hpp: OpenBLAS / LAPACKE, cpu::blocking, WorkEstimate"]
    luf --> blas
    tg --> blas
    pg --> blas
```

Details: [[internals/Compute Architecture|Compute Architecture]] (the kernels),
[[internals/Algorithms|Algorithms]] (the solvers), [[internals/Out of Core|Out of Core]] (tiled
GEMM, panels, slabs), `EIGEN_PAST_RAM.md`, `BLOCK_EIGENSOLVER.md`.

### 5.4 Order layer: causal sets

Chapter: [[internals/engine-map/Order layer and causal sets|Order layer and causal sets]].

```mermaid
flowchart LR
    spr["Sprinkler and spaces (causet/): MinkowskiDiamond, ConformalDiamond, DominanceCube"] --> pts["EmbeddedPoints (RAM)"]
    mat["a bool matrix, a synthetic order (closed into bits)"] --> sb["StoredBits"]
    fams2["reduction, intervals, _Edges"] --> ed["Edges (RAM)"]
    pts --> rel["Relation: layout, pass, cursor, resident, pair, chart, probe, sparse rows"]
    sb --> rel
    ed --> rel
    rel --> fams["families: Products, Counts, Ranks, Reduction, Intervals, Restriction, Closure, Materialise, Sweeps"]
    rm["RelationMatrix: TriangularMatrix bool over pending storage; relation_of picks the route"] --> rel
    fams --> res["bits (sink), Edges, counts, caller's buffer"]
    callers["engine callers: CpuSolverMatvec, CpuBlockKrylov, MatVec, Reductions, StreamFamily, ReductionsAxis, CausalMatrix, Decompositions, MatrixFunctions, TriangularBitMatrix, matrix_indexing, bind_persistence"] --> rm
```

The planner picks a representation by cost only because every route gives the same answer (exact
families). The order layer takes no dtype inside; the callers lift and lower at its edge.
Details: [[internals/Order Layer|Order Layer]].

### 5.5 Python and bindings

Chapters: [[internals/engine-map/Python package|Python package]],
[[internals/engine-map/Bindings|Bindings]].

```mermaid
flowchart LR
    init["__init__.py facade"] --> apim["api/: arithmetic, binary, elementwise, ufuncs, reductions, shapes, indexing, inplace, construct, linalg, eigen, io, settings, plots, build, methods"]
    apim --> ops["ops.py: _import_operand, _traced, linear algebra and eigen glue"]
    apim --> mat["matrix_api.py, coercion.py, dtypes.py"]
    apim --> per["persistence.py, stored.py, container.py, provenance.py"]
    apim --> inp["inplace.py: _Destination, _assign"]
    apim --> meth["methods.py: installed methods, pickling, export hook"]
    meth --> eg["export_guard.py"]
    ops --> nat["_pycauset (bindings)"]
    mat --> nat
    per --> nat
    inp --> nat
    eg --> nat
    cs["causet.py CausalSet"] --> nat
    sp["spacetime.py"] --> nat
    synth["synthetic.py"] --> nat
    web["build.py, _web/builder.html"] --> cs
    ctx["context.py: loads the module, io_observer"] --> nat
    names["operation_names.py"] --> lrun["_operation_enter / exit: LongRun progress names"]
    nat --> adapter["bindings_common.hpp: without_gil, watched"]
    adapter --> eng["engine entries"]
```

`methods.install()` patches the native classes at import (`__array__` through the export guard,
`__array_ufunc__`, pickling, `.dtype`, `save`, ndarray-style methods). Details:
[[internals/Bindings & Dispatch|Bindings & Dispatch]].

### 5.6 Persistence

Chapter: [[internals/engine-map/Python package|Python package]] ("Persistence").

```mermaid
flowchart LR
    save["pc.save: persistence.save"] --> sf["stored.stored_form"]
    sf --> stg["_create_staging: .part sibling"]
    stg --> wp["_write_payload: StoredRows read, io::Stored into a section"]
    stg --> sp["_save_pending: entry_plan(save), the recipe into the section"]
    wp --> cont["container.py: header slots, metadata block, derived values"]
    sp --> cont
    cont --> fs["_commit: fsync, fs.replace, directory fsync"]
    load["pc.load"] --> slot["container: active slot, typed metadata"]
    slot --> os["stored.open_stored: _open_storage, open_matrix"]
    os --> mmap["MemoryMapper: copy-on-write mapping"]
    os --> dci["_derived_cache_import: checked at first use"]
```

Details: [[internals/PyCauset Container Format|Container Format]],
[[internals/Storage Semantics|Storage Semantics]], [[internals/Block Matrices|Block Matrices]]
(a grid saves one section per leaf).

### 5.7 Objects and evaluation

Chapter: [[internals/engine-map/Objects, lazy and derived values|Objects, lazy and derived values]].

```mermaid
flowchart TB
    cls["structure classes: 83 (structure, dtype) pairs, DenseVector, BlockMatrix"] --> po["PersistentObject: view state, write gate, write policy"]
    po --> mm["MemoryMapper: storage, version, derived-cache slots"]
    po --> gate["gate: copy on write, bump_version"]
    views["views: factor, conjugation, transposition, dense windows"] --> vv["ViewValue.hpp"]
    bitv["bit views: BitClosureMatrix, BitScaledMatrix"] --> rdr["value reader: two-valued operands"]
    rec["recipes: product, element-wise, selection, relation, write-out"] --> pend["MemoryMapper::pending"]
    pend --> cons["consumers that read a recipe: matvec, sum, trace, diagonal, windows, elements"]
    pend --> real["ensure: realize once (runner, Plan::Outside)"]
    dc["DerivedCache: cached, view_key"] --> mm
    da["DerivedAlgebra: one view's value from another's"] --> dc
    gate --> dc
    grid["BlockMatrix: leaves, block::tilewise, block::matmul"] --> cls
    dest["Destination: out=, in place"] --> po
```

### 5.8 Runtime and verification

Chapter: [[internals/engine-map/Runtime and verification|Runtime and verification]].

```mermaid
flowchart TB
    bind["binding: without_gil"] --> lr["run_watched (calling thread, from 2^18 elements)"]
    lr --> poll["interrupt poll, progress line (hooks from bindings.cpp)"]
    kern["kernel"] --> pf["ParallelFor, ParallelForRange, ParallelForFew, ParallelBlocks, ParallelBlockMap, ParallelCopy"]
    pf --> sched["parallel_for_chunks: one scheduler, plan carried to workers"]
    sched --> wb["write_behind_throttled: wait before each claim"]
    sched --> tick["LoopProgress: fraction, Ctrl-C"]
    kern --> blk["cpu::blocking: a step of 0.5 s or more on its own thread"]
    kern --> blas["OpenBLAS pool: BlasCall busy flags, BlasTurn"]
    kern --> tr["DebugTrace: set_last, kernel log"]
    tr --> io["pc.last_io_trace, atlas classify"]
    atlas["tests/atlas: op x dtype x structure x view x storage vs NumPy"] --> tr
    atlas --> rg["read gate (ReadGate), past-memory column"]
    ci["CI workflows: lint gates, docs, tests, atlas shards"] --> atlas
```

## 6. How it works, in prose

### Object model

Every matrix and vector is a `PersistentObject`: it owns its bytes through a shared
`MemoryMapper` (RAM from the buffer pool, or a memory-mapped file) and carries **view metadata**:
a complex factor, transposition, conjugation and, for windows of dense storage, row / column
offsets into a larger storage. Transposing, conjugating and scaling change only metadata (O(1));
slicing does for dense non-bool storage only. A unit-step square window of packed float storage
and a stepped slice of dense float storage are pending selections; every other window is a copy.
Vectors have no windows and no orientation.

The class is the structure: `DenseMatrix`, `TriangularMatrix` (strictly upper or with a
diagonal; bit-packed for `bool`: the causal matrix), `SymmetricMatrix` (one template with a
runtime kind for the four packed kinds `SymmetricMatrix`, `AntiSymmetricMatrix`,
`HermitianMatrix`, `SkewHermitianMatrix`), `DiagonalMatrix`, `IdentityMatrix` (no storage),
`DenseVector`, `BlockMatrix` (a grid of leaves, not in the dispatch catalogue). The catalogue has
83 (structure, dtype) classes (`DTypeDispatch.hpp`): dense, triangular, diagonal, identity and
symmetric for all 14 dtypes, antisymmetric for the 9 signed ones, Hermitian and skew-Hermitian for
the two complex ones (`DataType` and `Structure` in `core/Types.hpp`). There is no flag or
assertion store: what an operation may exploit is what the class guarantees. The packed marker
bases form a chain (every packed object is all four symmetry bases by C++ type), so code asks which
class it holds through `core/ClassQuestions.hpp` (`cls::as`, `cls::expect`), by tag and whether it
is a view over a causal matrix's bits (`MatrixBase::as_bit_view`), never by `dynamic_cast`;
`visit_matrix` dispatches on the tag (section 9 lists the RTTI that remains).

**Views are values.** Storage is shared copy-on-write: the first write to an object whose
storage another object (or a loaded snapshot file) shares gives the writer its own copy
(`ensure_unique`, through the write gate `PersistentObject::gate`), placed by the trivial plan and
filled through the mapping. A write never shows through to another object, unlike NumPy's views.
The write policy is one of `Free`, `ReadOnly` (relation matrices, sprinkled sets) and `Order` (a
causal set made from a matrix: element writes are checked against the order).

**One definition of view semantics:** `include/pycauset/math/ViewValue.hpp` (the factor, the
conjugation, structural zeros, the Hermitian diagonal). Every reader uses it; the value reader
gives a kernel an operand's logical values in its compute type, the access planner says where
packed and transposed storage keeps each logical element, and `RawRows.hpp` copies stored values
out in bulk before the view rule is applied per element. Products are factor views: the GEMM
writes the product of stored values and sets the result's factor to the composed factors.
A family's row loop runs as a band walk (`values::walk_bands`): past the memory each band of an
operand's stored rows is read by the stored-rows source on the explicit route and held, and the
reader serves its rows from there, not from the mapping (design
`documentation/dev/design/ONE_READ_PATH.md`; measured by the I/O column, `IO_LEDGER.md`).

### Evaluation: eager results, lazy where it pays

Results are computed when the operation runs, except where a lazy form is smaller or cheaper
and never wrong (the user's view: [[guides/Lazy Evaluation|Lazy Evaluation]]; design:
`documentation/dev/design/LAZY.md`):

- **Views** (O(1)): a factor (`k * A`, `-A`; integer classes only while lazy is on), transposition,
  conjugation and dense windows share `A`'s storage and are read by the view rule.
- **Bit views of a causal matrix:** `C + C.T`, `C - C.T` and closures of two cast views are a
  `BitClosureMatrix` reading `C`'s bits (`BitClosure<T>` cells int8, int16, int32, float64 or
  complex128: `k * (C - C.T)` with a complex k is the Pauli-Jordan operator); `k * C` and the
  diagonal shifts `C + cI`, `I - C` are a `BitScaledMatrix<T>`. Both are `BitView`s. The map, zip
  and reduce families read them as two-valued operands over their bits (`Values.hpp`), as do
  matrix-vector products and eigensolvers; only a write materializes them (`materialize_in_place`).
- **Pending storage, five recipe kinds** (`core/LazyRecipe.hpp`): `ProductRecipe` (`A @ B` of dense
  float32 / float64 / complex64 / complex128 matrices and the path count `C @ C`, from 16 x 16 and
  65,536 elements), `ElementwiseRecipe` (`A + B`, `A - B`, `A * B` of two whole operands of one
  class, integer pairs included; `abs(A)` of float32 / float64; `A.astype(dt)` into a float or
  complex dtype), `SelectionRecipe` (stepped slices and packed square windows), the order layer's
  `RelationRecipe` (the causal matrix of points or edges) and `WriteOutRecipe` (a window being
  saved). Six makers share `pending_result` (`LinearAlgebraShared.hpp`); the relation matrix calls
  `MemoryMapper::pending` directly. An object of the eager result's class and dtype returns at
  once; the first read of its elements runs the eager computation once (`MemoryMapper::ensure`,
  under `Plan::Outside`). Matrix-vector products, `sum`, `trace`, `diagonal`, windows and elements
  read the recipe instead (`A (B x)`, `(1^T A)(B 1)`, `sum(A * B^T)`,
  `pending_product_diagonal`, `pending_product_window`, `pending_product_element`), floats from
  the blocks of the eager product's grid (`ooc::gemm_grid`), so the values are its own bit for
  bit; a pending product times a narrow operand is reordered when that costs fewer multiply-adds
  (`reordered_product`). Recipes nest to depth 8 (products, sums, abs, casts); deeper trees are
  computed. An open destination declines the element-wise kinds, not products or selections.
  Recipes are told apart by RTTI (`std::dynamic_pointer_cast`; section 9).
- **Derived values**: whole-matrix results (`sum`, `trace`, `det`, `slogdet`, `norm` with `ord`,
  `rank`, `svdvals`, `eigvals`, `eigvalsh`, `inv`, `cholesky`, `lu_factor`, `lu`, `qr`, `svd`,
  `eig`, `eigh`, a causal set's links and interval counts) are cached on the source's storage under
  the exact view (`DerivedCache.hpp`, `DerivedAlgebra.hpp` derives one view's value from
  another's); integer extremes are kept while a zip result is written. Only the write gate
  invalidates; matrices and tuples are kept only in RAM and up to 64 MiB.

The engine's switch is `lazy_enabled()` (`pc._native._set_lazy(False)`): it turns off lazy
products, sums, abs, casts, the bit closures and shifts, integer factor views and two-valued views
`k * C`; selections, write-outs and relation matrices stay pending. The test suites run both ways:
`tests/conftest.py` reads `PYCAUSET_LAZY` and sets the switch; the engine itself does not read it.

### Destinations

Under `A += x` or `out=` (`_internal/api/inplace.py`, matrices only) the call has a destination
(`core/Destination.hpp`, thread-local): a family's result is the destination's own storage when its
class, dtype and shape are the result's, and otherwise the destination takes the result's storage.
Values a pending operand still needs are copied aside first (`hold`), by a plan that states the copy.
A product's dense kernel result is one too (its operand copies never are: `Destination::Aside`),
and so is a pending result's payload section when `save` computes it into its file. That section
(and `save_npy`'s) is a fresh destination: `PersistentObject::new_storage`, where every new
storage is made, gives it to the first new storage of its class, dtype, shape and size made outside
an `Aside`, so the routine does not have to ask (`dev/design/ONE_PASS.md`). The NumPy export (its
storage is made in memory) and `save_npy` go through `core::compute_fresh`, which copies the values in
once where a routine still made them somewhere else. A lazy result
computed inside another call is never that call's, nor is an operand's preparation. A packed bool
result is written word for word into the destination only when every operand is bits in the
result's own layout. A pending product handed to a destination is realized when it is taken.

### Storage

A new object lives in RAM while it fits the memory budget (`core::Plan::place`, the one
placement call: the operation's plan, carried into the pool's workers, then
`budget::place_in_ram`): the `MemoryGovernor`'s free-memory figure less the reserve and the
working memory running calls have claimed, and at most the memory limit
(`pc.set_memory_limit`) less the process's private memory. RAM storage is a buffer-pool block.
Otherwise it goes to a temporary file in the backing directory; objects below 1 MiB always stay in
RAM. The same plan decides how a new file is written (`Plan::writes`, asked in the mapper's
constructor: through the mapping while it fits, by the sink's explicit writes past it) and whether
each storage the call reads stays resident or is streamed (`Plan::of`: at the entry for the
operands `entry_plan` declares, on the first ask for the others). Under `pc.set_memory_limit` the
limit counts the whole process; a refusal says so, and how much of the process is PyCauset's
storage and scratch (`budget::refuse`; the plan's storage bound has its own text).
`storage="disk"` and `max_in_ram_bytes` are a per-thread placement request
(`budget::set_thread_request`), which pool workers do not see. A temporary file goes with its
storage's last owner (unmapped on the closer thread past 64 MiB). `pc.save` writes a single-file
`.pycauset` container ([[internals/PyCauset Container Format|Container Format]]); `pc.load`
memory-maps the payload copy-on-write, so the file is never modified.

### Long calls

From `watch_from_elements()` (2^18 operand elements, or the equivalent work) the bindings run an
engine call under `run_watched` (`core/LongRun.hpp`), on the calling thread: it polls Ctrl-C,
sets the stop flag that loops (`core::check_interrupt`: every path of the pool, the stored rows' walks) and panelled BLAS calls
read, and draws the progress line after 5 s, named by the outermost `core::OperationName`
(`_internal/operation_names.py` names every public function; the bindings name the operators),
its time left from `core/TimeLeft` (the recent rate, a slowing one extrapolated; an iterative
solver reports units of work, `core::report_work`).
Below the threshold the call is not watched and only `ParallelFor`'s own ticks poll Ctrl-C. A
blocking step estimated at 0.5 s or more (a single LAPACK routine: `cpu::blocking`) runs on a
thread of its own while the calling thread watches it; `compute/cpu/WorkEstimate` estimates its
time from per-routine factors it learns from each call (the first estimate times one 1024^3
`dgemm`). Pool workers carry the governing plan, not the debug trace, the placement request or the
operation name; a watched step carries all four.

### Verification

NumPy is the oracle, never a backend. `tests/atlas` enumerates every operation x dtype x
structure x view x storage against NumPy (`documentation/dev/atlas/ATLAS.md`); its past-memory
column runs every cell again past an 8 MiB limit with the explicit routes forced on. Its read
gate (`tests/atlas/reads.py`, `core/ReadGate.hpp`) counts how many times each O(n^2) RAM cell
reads its operands' storage: element-wise, reductions, casts, shapes, gathers, `matvec`, `vecmat`,
export, `getitem`, `save_load` and the causal-matrix structures; not `matmul`, `kron`, `outer`,
`dot`, `multi_dot`, the linear algebra group, mixed dtype pairs, vectors, grids, file storage or
the order families. CI runs the read gate in its full tier only. `tests/engine` holds the subject
suites and the regression tests of fixed bugs; the code in README.md, the guides and the API pages
runs (`test_doc_snippets.py`). [[internals/Testing & Benchmarks|Testing & Benchmarks]],
[[internals/engine-map/Runtime and verification|Runtime and verification]].

## 7. The file index

Every source file, by folder. The check fails on a file named nowhere in the map (this page or a
chapter); the chapters name each file again where it plugs in.

### Repository

| Path | Contents |
|---|---|
| `python/pycauset/` | the Python package (section 5.5, [[internals/engine-map/Python package|Python package]]) |
| `include/pycauset/`, `src/` | the C++ engine, one folder per subsystem, headers in `include/` with the same layout |
| `tests/engine/`, `tests/atlas/`, `tests/blockmatrix/`, `tests/*.cpp` | the engine suite, the atlas (every op x dtype x structure x view; timing; read gate), block matrices, C++ unit tests |
| `benchmarks/` | speed scripts and the benchmark database (`benchmarks/db`; `BENCHMARKS.md`) |
| `demos/` | short runnable examples |
| `documentation/` | this site (mkdocs); `documentation/dev/` (not on the site): the plans, the bug catalog, design records, the atlas tables |
| `experimental/` | parked code (CUDA, physics): not built, tested or documented with the package |
| `tools/` | build and release scripts, the stub and API-page generators, the gates (`check_doors.py` with its lists `doors.json` and `doors_by_hand.tsv`, `check_dispatch.py`, `check_memory.py`, `check_engine_map.py`, `check_layers.py` with its table `layers.json`, `check_pr_rules.py`, `check_dead_code.py`, `check_docs_style.py`, `check_isa.py`), the Windows sampler |
| `cmake/enforcement/` | the layers' keys in the build: the definitions that anchor a key's grant, and the planted violations every configure compiles (each must fail; each control must compile) |

### include/pycauset/core and src/core: the shared layers

| File | What it is |
|---|---|
| `Types.hpp` | `DataType`, `Structure`, the enums every layer shares |
| `Keys.hpp`, `LegacyRawGrants.inc` | the layers' keys: `key::Raw` and `PYCAUSET_RAW` (writable storage only in the layer's files and the legacy list), the path forms a compiler gives a file in |
| `Doors.hpp` | `PYCAUSET_DOOR`, the mark on every function that leads around a shared layer: nothing in a normal build, a compiler message for `tools/check_doors.py` |
| `Operators.hpp` / `Operators.cpp`, `Operators.inc` | the table of public operations: one row per name the call boundary reports (`OperationName`), with the read classes its cost may contain beyond once, the shared routes that work its values (held by `tests/engine/test_operation_routes.py`) and its exemption from the meter; `ops::find`, exported as `_native._operators()` |
| `ReadBound.hpp` / `ReadBound.cpp` | the bound of each read class (`ops::bound(reads, sizes, room)`: device bytes read and written as a formula of the storages' sizes and the room; LAYER_ENFORCEMENT.md §4.2), the third link of measured <= predicted <= bound; exported as `_native._bound` |
| `WorkCount.hpp` / `WorkCount.cpp` | the work counter (LAYER_ENFORCEMENT.md §4.9), one count per shared route (`work::Route`): `library`, every BLAS / LAPACK call's multiply-adds (`blas::cost`, Blas.hpp's typed routines, the only door to the library; the progress line's estimate of a blocking call is the same formula); the engine's own loops under `map`, `zip`, `reduce`, `scan` (`pattern::count_loop`), `gather`, `product` (the bit and integer products, the packed and half matvecs) and `order` (the order layer's families), together `kernels`; exported as `_native._work_counted(route)` |
| `MatrixTraits.hpp` | compile-time traits of element types, and a class's element type (`element_t`) |
| `PromotionResolver.hpp` / `PromotionResolver.cpp` | the promotion table: result and compute dtypes |
| `StructureResolver.hpp` / `StructureResolver.cpp` | the class of an element-wise or product result from the algebra |
| `DTypeDispatch.hpp` | runtime (structure, dtype) to the concrete class; `visit_dtype`, `visit_matrix`, `open_matrix` |
| `ClassQuestions.hpp` | "which class is this operand?", tag-checked, no RTTI |
| `ScalarArg.hpp`, `ScalarUtils.hpp` | a scalar operand and its value as complex128 |
| `Float16.hpp`, `Int128.hpp` | float16 conversions; 128-bit integers (never `__int128`) |
| `Errors.hpp` | the engine's exceptions (dtype not taken, storage errors) |
| `PersistentObject.hpp` / `PersistentObject.cpp` | base of every object: storage, view metadata, copy on write, placement |
| `MemoryMapper.hpp` / `MemoryMapper.cpp` | one storage: a buffer-pool block or a mapped file, the write route (asked at construction), sections, pending storage and its realization, version and cache slots, `give_back`, the closer thread |
| `ObjectFactory.hpp` / `ObjectFactory.cpp` | builds the class for a (dtype, structure); storage sizes |
| `MemoryGovernor.hpp` / `MemoryGovernor.cpp` | the OS figures: available RAM, commit, cgroup, pressure, reserve |
| `MemoryBudget.hpp` / `MemoryBudget.cpp` | the one room figure, claims, give-back, refusal text |
| `MemoryPlan.hpp` / `MemoryPlan.cpp` | `core::Plan`: the decision by predicted device bytes (`Decision`, `preview`), route, claim, placement, write route, residency, parts, steps; the account's check (`last_account`: a sampler thread reads the process's private memory against the claims while a plan governs) |
| `RangeWriter.hpp` / `RangeWriter.cpp` | the sink's writer: mapped or explicit writes, writer threads, stripes |
| `Stored.hpp` / `Stored.cpp` | `io::Stored`: the one writer object per storage per call |
| `StoredRows.hpp` / `StoredRows.cpp` | `io::StoredRows`: the one source of the next stored rows |
| `ReadRoute.hpp` / `ReadRoute.cpp` | explicit or mapped reads per operand per call; the cursor |
| `ReadGate.hpp` / `ReadGate.cpp` | test-only: counts how often an operation reads its operands' pages |
| `IoLedger.hpp` / `IoLedger.cpp` | the I/O ledger: per-storage explicit reads, sink puts, explicit writes and files created, for measuring windows and the `PYCAUSET_IO_CHECK` plan check (design/IO_LEDGER.md) |
| `AccessCounter.hpp` | counts per-element virtual calls (the atlas's "generic" class) |
| `WriteBehind.hpp` / `WriteBehind.cpp` | dirty-page budget, flush and throttle of writers through a mapping |
| `IOAccelerator.hpp` / `IOAccelerator.cpp` | the read hints every reader uses (`read_soon`, `read_soon_runs`, `runs_ahead`, `read_soon_whole`, `read_done`, `resident_bytes`) and the `IOAccelerator` class (test hooks `_io_prefetch` / `_io_discard`, the Windows prefetch of a mapped new file) |
| `PageRange.hpp` | page-aligned ranges |
| `BufferPool.hpp` / `BufferPool.cpp` | the pool of freed RAM blocks; `PoolScratch<T>` |
| `Ram.hpp` | `core::Ram<T>`: a place in memory, the only thing the typed `blas::` routines take; `core::Lies`, the shrinking list of routines that still run on a storage as it lies, a file's mapping too (design/MEMORY_PLAN.md §3.9) |
| `InMemory.hpp` | `core::InMemory<T>`, `ResultInMemory<T>`: a whole matrix held in memory for a routine, never a mapping; `core::Line<T>`: one row, pivots, eigenvalues, limited by bytes |
| `Destination.hpp` / `Destination.cpp` | `out=` and in-place results |
| `LazyRecipe.hpp` | the recipe interface of pending storage |
| `LongRun.hpp` / `LongRun.cpp` | Ctrl-C, progress line, watched steps |
| `TimeLeft.hpp` | the progress line's time left (one estimator for every operation) |
| `ParallelUtils.hpp` / `ParallelUtils.cpp` | the thread pool, `ParallelFor`, the plan carried into workers |
| `DebugTrace.hpp` / `DebugTrace.cpp` | kernel and IO traces, debug events |
| `Targets.hpp` | the elements a block write selects |
| `StorageUtils.hpp` / `StorageUtils.cpp` | UTF-8 paths, backing directory, temporary names |
| `ProcessState.cpp` | process-wide state, one copy per binary: the lazy switch (`lazy_enabled`), the derived cache's counters and switches, the access counter |

### include/pycauset/math and src/math: entries, the operator layer, the dtype rules

| File | What it is |
|---|---|
| `DtypeRules.hpp` | the dtype rulebook for kernels |
| `ValueBounds.hpp` / `ValueBounds.cpp` | integer results widened by value range |
| `Pattern.hpp` | unary structure algebra (`unary_result`, `StructuralRule`) |
| `EntryPlan.hpp` / `EntryPlan.cpp` | the plan every family entry makes: operands and result declared, no working memory |
| `Values.hpp`, `ValuesInt.cpp`, `ValuesUInt.cpp`, `ValuesReal.cpp`, `ValuesComplex.cpp` | the value reader and its per-dtype units |
| `ViewValue.hpp` | the view rule |
| `ViewRead.hpp`, `ViewReadKernels.hpp` | typed readers of rows (a block of them, or a part of each) and the diagonal |
| `RawRows.hpp` | bulk reads of stored values, rows x columns of any class |
| `Access.hpp` | the access planner (header only) |
| `MapFamily.hpp` | the map family |
| `ZipFamily.hpp`, `ZipEntry.hpp` | the zip family's functors as steps of the loop, and the steps every two-operand entry shares |
| `ZipArithmetic.hpp` / `ZipArithmetic.cpp`, `ZipBitwise.cpp`, `ZipCompare.cpp`, `ZipDivision.cpp`, `ZipExtremum.cpp`, `ZipFloatFunctions.cpp`, `ZipShiftPower.cpp` | the zip family's operators by group |
| `Extremum.hpp`, `PowerValues.hpp` | per-element max / min and power, shared by families |
| `ReduceFamily.hpp`, `ReduceAccumulators.hpp` | the reduce family's accumulators and their entry |
| `ReduceKernels.hpp`, `ReduceWhole.hpp`, `ReduceLines.hpp`; `ReduceInt8.cpp`, `ReduceInt16.cpp`, `ReduceInt32.cpp`, `ReduceInt64.cpp`, `ReduceUInt8.cpp`, `ReduceUInt16.cpp`, `ReduceUInt32.cpp`, `ReduceUInt64.cpp`, `ReduceFloat32.cpp`, `ReduceFloat64.cpp`, `ReduceComplex64.cpp`, `ReduceComplex128.cpp` | the reduce family's kernels of one compute type, declared for the entries, defined (one value a matrix, one a line) and compiled a unit per type |
| `StreamFamily.hpp` | the once-through loop (running sums and products, the reduce family's walks, the zip and map families') |
| `StreamWalks.hpp`; `StreamWalksInt.cpp`, `StreamWalksUInt.cpp`, `StreamWalksReal.cpp`, `StreamWalksComplex.cpp` | the zip and map families' walk, compiled here alone, once per pair of types; every operation calls it with its functor's span loops |
| `Scans.hpp` / `Scans.cpp` | cumsum, cumprod and their nan forms |
| `ExactSum.hpp` | exact sums (the order layer's domains) |
| `DerivedCache.hpp`, `DerivedAlgebra.hpp` | the derived-value cache and deriving one view's value from another's |
| `LinearAlgebra.hpp` / `LinearAlgebra.cpp`, `LinearAlgebraShared.hpp` | matrix products, deferred products, selections and their recipes; `pending_result` (the one lazy result maker) and helpers shared by seven units (element-wise, math, conversions, kron, vector products, products, matvec) |
| `Elementwise.cpp` | `+ - * /` of two matrices: rules, lazy results, then the zip family |
| `ElementwiseMath.hpp` / `ElementwiseMath.cpp`, `ElementwiseTranscendental.cpp`, `ElementwisePredicates.cpp`, `ElementwiseParams.cpp` | element-wise math on the map family |
| `BinaryFunctions.hpp` / `BinaryFunctions.cpp` | functions of two operands beyond `+ - * /` |
| `Bitwise.hpp` / `Bitwise.cpp` | `& \| ^ ~` |
| `Compare.hpp` / `Compare.cpp` | the six comparisons |
| `Select.cpp` | `where`, `clip` with matrix bounds (zip `nary`) |
| `ScalarOps.hpp` / `ScalarOps.cpp`, `ScalarOpsDetail.hpp` | `A op s` and negation |
| `Conversions.cpp` | `convert`, `astype`, `write_out`, `pack_as`, `diagonal_from_vector` |
| `Reductions.hpp` / `Reductions.cpp`, `ReductionsAxis.cpp` | the entries of the whole and axis reductions; the `measured` read probe of value bounds |
| `Gather.hpp` / `Gather.cpp` | indexing gathers and scatters, reshape, ravel, triu, tril, flip |
| `MatVec.cpp` | matrix-vector, vector-matrix and block products; the closure block product |
| `VectorProducts.cpp` | dot, cross, norms |
| `VectorOps.hpp` / `VectorOps.cpp` | vector arithmetic through the matrix machinery; `diagonal` |
| `Kron.cpp` | `kron`; `outer_product`, the zip family's broadcast product of a column and a row |
| `Load.hpp` / `Load.cpp` | an operand read whole into memory for a routine, in rows or in columns, in the routine's dtype: `load`, `load_copy`, `transpose_into` (its column reads: `read_columns` in the value reader); the vectors beside a matrix read in pieces, asked for by parts: `ResultPieces`, `BitsInMemory` (the operand's: `OperandPieces` in the value reader) |
| `Decompositions.cpp` | solve, inverse, factorizations, eigen problems, norms, rank, pinv |
| `Determinant.hpp` / `Determinant.cpp` | det, slogdet |
| `MatrixFunctions.hpp` / `MatrixFunctions.cpp` | expm, sqrtm, logm |
| `CausalMatrix.hpp` / `CausalMatrix.cpp` | links (and the links route), interval counts, chain ranks, longest chain, natural labelling (clients of the order layer) |
| `StructureChecks.cpp` | `has_structure`, `has_exact_structure` |
| `BlockOps.hpp` / `BlockOps.cpp` | operations that keep a block matrix's grid |

### include/pycauset/compute, src/compute: kernels

| File | What it is |
|---|---|
| `Blas.hpp`, `BlasFunctions.def` | the engine's OpenBLAS / LAPACKE and their ILP64 signatures |
| `BlasGuard.cpp`, `BlasSpin.cpp` | fork and exit safety; worker spin time |
| `WorkEstimate.hpp` / `WorkEstimate.cpp` | time estimates of blocking BLAS / LAPACK calls (`cpu::blocking`) |
| `CpuSolver.hpp` / `CpuSolver.cpp` | the `cpu::` kernel declarations; dot, compute_k |
| `CpuKernelsCommon.hpp` | helpers shared by the kernel files |
| `CpuMatmul.cpp` | GEMM (`gemm_watched`), structured, integer-split and bit products |
| `CpuProductPanels.cpp` | integer k-panels and thin float panels |
| `CpuSolverMatvec.cpp`, `CpuMatvecPacked.cpp`, `CpuMatvecHalf.cpp` | matrix-vector products: dense, bits, packed, float16 |
| `CpuLinalg.cpp` | the in-RAM LAPACK kernels and their outputs |
| `LuFactor.hpp` | LU with partial pivoting for the dense solvers |
| `CpuIterative.cpp`, `CpuBlockKrylov.cpp` | top-k eigenpairs: routes, Spectra, block Krylov-Schur |
| `CpuMatrixFunctions.cpp` | Pade expm, Schur sqrtm / logm |
| `Popcount.hpp` / `Popcount.cpp` | set-bit counts, one copy per instruction set |
| `ooc/TiledGemm.hpp` / `TiledGemm.cpp` | the tiled GEMM past RAM, `gemm_grid` |
| `ooc/PanelProduct.cpp`, `ooc/Panels.hpp` | M X by stored-row panels |
| `ooc/SlabLu.hpp` / `SlabLu.cpp` | slab LU, Cholesky and their solves past RAM |

### include/pycauset/order, src/order, causet: the order layer

| File | What it is |
|---|---|
| `Relation.hpp` | the waist: tiles, passes, cursors, capabilities |
| `StoredBits.hpp` / `StoredBits.cpp` | representation 1: stored bits |
| `EmbeddedPoints.hpp` / `EmbeddedPoints.cpp` | representation 2: points in a space |
| `Edges.hpp` / `Edges.cpp` | representation 3: edge lists |
| `RelationMatrix.hpp` / `RelationMatrix.cpp` | the causal matrix over pending storage; the route planner |
| `Families.hpp` | the family kernels' declarations |
| `families/Products.cpp`, `Counts.cpp`, `Ranks.cpp`, `Reduction.cpp`, `Intervals.cpp`, `Restriction.cpp`, `Closure.cpp`, `Materialise.cpp`, `Paths.cpp`, `Sweeps.hpp` / `Sweeps.cpp` | one kernel per question (`Paths.cpp`: `C @ C`, called from CpuMatmul.cpp); dominance sweeps; each makes its plan first (`family_plan`) |
| `causet/Spacetime.hpp` / `Spacetime.cpp`, `causet/Sprinkler.hpp` / `Sprinkler.cpp` | spaces and the sprinkler |

### include/pycauset/matrix, vector, src/matrix, src/vector: the classes

| File | What it is |
|---|---|
| `MatrixBase.hpp` / `MatrixBase.cpp`, `VectorBase.hpp` / `VectorBase.cpp` | the bases: storage, view state, `as_bit_view` |
| `DenseMatrix.hpp`, `DenseBitMatrix.hpp` / `DenseBitMatrix.cpp` | dense storage; bit-packed bool |
| `TriangularMatrix.hpp` / `TriangularMatrix.cpp`, `TriangularBitMatrix.hpp` / `TriangularBitMatrix.cpp` | packed triangles; the causal matrix |
| `SymmetricMatrix.hpp` | the four packed symmetry kinds |
| `DiagonalMatrix.hpp`, `IdentityMatrix.hpp` | diagonal; identity (no storage) |
| `BitClosureMatrix.hpp` | `BitClosureMatrix` and `BitScaledMatrix`: lazy views over a causal matrix's bits |
| `BlockMatrix.hpp` / `BlockMatrix.cpp` | a grid of leaves |
| `DenseVector.hpp` / `DenseVector.cpp` | dense vectors (bool packed) |

### src/bindings: the module

| File | What it is |
|---|---|
| `bindings.cpp` | the module: process setup (BLAS spin, guard, thread budget), the bases, the exception translator, the hooks it installs in the core (interrupt poll, progress line, notices, GIL probe, debug events, the lazy runner), `_operation_enter / exit`, the order of the `bind_*` calls |
| `bind_core.cpp` | threads, pool, memory settings, reductions, casts, shape helpers |
| `bind_matrix.cpp` | the matrix classes and every operator on them, NumPy export, storage open |
| `bind_vector.cpp` | `DenseVector` and vector operators |
| `bind_block.cpp` | `BlockMatrix` (registered from `bind_matrix_classes`) |
| `bind_math.cpp` | element-wise functions, linear algebra, eigen, causal-matrix questions |
| `bind_order.cpp` | the order layer: edges, points, the sprinkler, relation matrices, restriction, closure, percolation, labelling, routes, the build notices, test hooks |
| `bind_causet.cpp` | the native spaces |
| `bind_persistence.cpp` | derived-cache export and import, payload writes, checksums |
| `bind_diagnostics.cpp` | test switches and traces |
| `bindings_common.hpp`, `operand.hpp`, `scalar_args.hpp`, `size_arg.hpp`, `element_conversion.hpp` | shared helpers: the call adapter (`without_gil`, `watched`) and the class hook, the operand front, scalars, sizes, element assignment |
| `numpy_import.hpp`, `numpy_export_guard.hpp`, `numpy_dtypes.hpp` | NumPy import, the export guard, the dtype table |
| `matrix_indexing.hpp` / `matrix_indexing.cpp`, `fast_subscript.hpp` | subscripts, gathers and scatters from Python, CPython slots |

`src/README.md` points here. Every binding by name: [[internals/engine-map/Bindings|Bindings]].

### python/pycauset

| File | What it is |
|---|---|
| `__init__.py` | the facade: OpenBLAS environment, re-exports, `__getattr__` for native names |
| `__init__.pyi` | the stub: the functions by hand, the classes' section by `tools/gen_stub.py` |
| `_web/builder.html` | the causal-set builder page `pc.build` serves (its own JavaScript analysis and container writer; checked by `tools/check_builder.js`) |
| `causet.py`, `spacetime.py`, `synthetic.py`, `vis.py` | `CausalSet`, the spaces, synthetic orders, plots |
| `_internal/api/`: `arithmetic.py`, `binary.py`, `elementwise.py`, `ufuncs.py`, `reductions.py`, `shapes.py`, `indexing.py`, `inplace.py`, `construct.py`, `build.py`, `linalg.py`, `eigen.py`, `io.py`, `settings.py`, `plots.py`, `methods.py`, `npfunctions.py` | the public functions by area; `methods.install()` patches the native classes (`npfunctions.py`: their `__array_function__`, which answers `np.array_equal` / `np.array_equiv` natively and hands every other NumPy function to its own implementation) |
| `ops.py` | glue: matmul, bitwise, solve, inv, lstsq, eig family, `_import_operand` |
| `matrix_api.py`, `coercion.py`, `dtypes.py` | construction, sizes, dtype tokens |
| `persistence.py`, `stored.py`, `container.py`, `storage.py`, `fs.py` | save and load (staging, commit, retry), the stored record, the `.pycauset` format, backing files and their cleanup, file replacement |
| `context.py` | loads the native module; `io_observer` |
| `export_guard.py`, `formatting.py`, `io_observability.py`, `debug.py`, `warnings.py`, `operation_names.py`, `provenance.py` | export limits, repr, IO traces, debug mode, warning categories, progress names, provenance |

### Where new code goes

- **User-facing function:** the entry in `_internal/api/` (re-exported by `__init__.py`, its
  signature in `__init__.pyi`), a page under `documentation/docs/`, tests in `tests/engine/` and an
  atlas entry ([[internals/engine-map/Python package|Python package]], "Design rules of the package").
- **Engine operation or kernel:** `src/math/` (entry, on a family where one fits) and
  `src/compute/` (kernel), per [[project/protocols/Adding Operations|Adding Operations]]; a row
  in its chapter's adoption table (and section 4 when it changes a group) and its files in section 7.
- **Structure or dtype:** [[project/protocols/Adding Types|Adding Types]].
- **Causal-set code:** [[internals/Order Layer|Order Layer]], "Extending it".
- **Binding:** the subsystem's `src/bindings/bind_*.cpp`.

## 8. The wiring (generated)

Which files call each shared layer, from the code (comments and strings left out): the C++
layers over `include/pycauset/` and `src/`, the Python layers (`py.*`) over the package, where
`py.numpy_values` lists the modules that still compute with NumPy (each a candidate for the
engine). Regenerate with `python tools/check_engine_map.py --update`; CI fails when it is out of
date.

<!-- engine-map:wiring:begin (generated by tools/check_engine_map.py --update; do not edit) -->

**`dtype.promotion`**: result and compute dtypes (core/PromotionResolver); 41 files outside its own.

- `include/pycauset/core/DTypeDispatch.hpp`
- `include/pycauset/math/DerivedAlgebra.hpp`
- `src/bindings/bind_core.cpp`
- `src/bindings/bind_math.cpp`
- `src/bindings/bind_matrix.cpp`
- `src/bindings/bind_vector.cpp`
- `src/bindings/numpy_import.hpp`
- `src/bindings/operand.hpp`
- `src/bindings/scalar_args.hpp`
- `src/compute/cpu/CpuIterative.cpp`
- `src/compute/cpu/CpuLinalg.cpp`
- `src/compute/cpu/CpuMatrixFunctions.cpp`
- `src/math/BinaryFunctions.cpp`
- `src/math/Bitwise.cpp`
- `src/math/BlockOps.cpp`
- `src/math/Compare.cpp`
- `src/math/Conversions.cpp`
- `src/math/Decompositions.cpp`
- `src/math/Determinant.cpp`
- `src/math/Elementwise.cpp`
- `src/math/ElementwiseMath.cpp`
- `src/math/ElementwiseParams.cpp`
- `src/math/ElementwisePredicates.cpp`
- `src/math/Gather.cpp`
- `src/math/Kron.cpp`
- `src/math/LinearAlgebra.cpp`
- `src/math/LinearAlgebraShared.hpp`
- `src/math/MatVec.cpp`
- `src/math/MatrixFunctions.cpp`
- `src/math/Pattern.hpp`
- `src/math/ReduceAccumulators.hpp`
- `src/math/Reductions.cpp`
- `src/math/ReductionsAxis.cpp`
- `src/math/ScalarOps.cpp`
- `src/math/Scans.cpp`
- `src/math/Select.cpp`
- `src/math/StreamFamily.hpp`
- `src/math/StructureChecks.cpp`
- `src/math/ValueBounds.cpp`
- `src/math/VectorProducts.cpp`
- `src/matrix/BlockMatrix.cpp`

**`dtype.dispatch`**: runtime dtype and class to a C++ type (core/DTypeDispatch, core/ClassQuestions); 50 files outside its own.

- `include/pycauset/math/DerivedAlgebra.hpp`
- `include/pycauset/math/EntryPlan.hpp`
- `include/pycauset/math/ScalarOps.hpp`
- `src/bindings/bind_matrix.cpp`
- `src/bindings/bind_order.cpp`
- `src/bindings/bind_vector.cpp`
- `src/bindings/bindings_common.hpp`
- `src/bindings/matrix_indexing.cpp`
- `src/bindings/numpy_import.hpp`
- `src/bindings/operand.hpp`
- `src/compute/cpu/CpuBlockKrylov.cpp`
- `src/compute/cpu/CpuIterative.cpp`
- `src/compute/cpu/CpuLinalg.cpp`
- `src/compute/cpu/CpuMatmul.cpp`
- `src/compute/cpu/CpuMatrixFunctions.cpp`
- `src/compute/cpu/CpuMatvecHalf.cpp`
- `src/compute/cpu/CpuMatvecPacked.cpp`
- `src/compute/cpu/CpuProductPanels.cpp`
- `src/compute/cpu/CpuSolver.cpp`
- `src/compute/cpu/CpuSolverMatvec.cpp`
- `src/compute/ooc/PanelProduct.cpp`
- `src/core/Destination.cpp`
- `src/core/ObjectFactory.cpp`
- `src/core/Stored.cpp`
- `src/math/BinaryFunctions.cpp`
- `src/math/Bitwise.cpp`
- `src/math/BlockOps.cpp`
- `src/math/CausalMatrix.cpp`
- `src/math/Conversions.cpp`
- `src/math/Decompositions.cpp`
- `src/math/Elementwise.cpp`
- `src/math/Gather.cpp`
- `src/math/Kron.cpp`
- `src/math/LinearAlgebra.cpp`
- `src/math/LinearAlgebraShared.hpp`
- `src/math/Load.cpp`
- `src/math/MapFamily.hpp`
- `src/math/MatVec.cpp`
- `src/math/ReduceAccumulators.hpp`
- `src/math/Reductions.cpp`
- `src/math/ReductionsAxis.cpp`
- `src/math/ScalarOps.cpp`
- `src/math/Scans.cpp`
- `src/math/StreamFamily.hpp`
- `src/math/StreamWalks.hpp`
- `src/math/StructureChecks.cpp`
- `src/math/Values.hpp`
- `src/math/VectorOps.cpp`
- `src/math/VectorProducts.cpp`
- `src/math/ViewReadKernels.hpp`

**`dtype.bounds`**: integer results widened by value range (math/ValueBounds); 13 files outside its own.

- `src/bindings/operand.hpp`
- `src/math/BinaryFunctions.cpp`
- `src/math/Compare.cpp`
- `src/math/Elementwise.cpp`
- `src/math/ElementwiseMath.cpp`
- `src/math/ElementwiseParams.cpp`
- `src/math/Kron.cpp`
- `src/math/LinearAlgebra.cpp`
- `src/math/LinearAlgebraShared.hpp`
- `src/math/MatVec.cpp`
- `src/math/ScalarOps.cpp`
- `src/math/StructureChecks.cpp`
- `src/math/VectorProducts.cpp`

**`bits.words`**: bits as 64-bit words: packed, unpacked, counted (math/RawRows, compute/cpu/Popcount); 14 files outside its own.

- `include/pycauset/core/BitWords.hpp`
- `src/bindings/bind_matrix.cpp`
- `src/compute/cpu/CpuMatmul.cpp`
- `src/core/MemoryMapper.cpp`
- `src/math/Conversions.cpp`
- `src/math/Gather.cpp`
- `src/math/StreamFamily.hpp`
- `src/math/StreamWalks.hpp`
- `src/math/Values.hpp`
- `src/math/VectorProducts.cpp`
- `src/order/families/Counts.cpp`
- `src/order/families/Intervals.cpp`
- `src/order/families/Products.cpp`
- `src/order/families/Restriction.cpp`

**`op.structure`**: the result's class from the operation's algebra (core/StructureResolver, math/Pattern); 13 files outside its own.

- `src/math/BinaryFunctions.cpp`
- `src/math/Bitwise.cpp`
- `src/math/Compare.cpp`
- `src/math/Conversions.cpp`
- `src/math/Decompositions.cpp`
- `src/math/Elementwise.cpp`
- `src/math/ElementwiseMath.cpp`
- `src/math/LinearAlgebra.cpp`
- `src/math/MapFamily.hpp`
- `src/math/Scans.cpp`
- `src/math/Select.cpp`
- `src/math/StreamFamily.hpp`
- `src/math/ZipEntry.hpp`

**`op.map`**: the map family (math/MapFamily); 5 files outside its own.

- `src/math/ElementwiseMath.cpp`
- `src/math/ElementwiseParams.cpp`
- `src/math/ElementwisePredicates.cpp`
- `src/math/ElementwiseTranscendental.cpp`
- `src/math/ScalarOps.cpp`

**`op.zip`**: the zip family (math/ZipFamily, math/ZipEntry); 12 files outside its own.

- `src/math/BinaryFunctions.cpp`
- `src/math/Bitwise.cpp`
- `src/math/Compare.cpp`
- `src/math/Elementwise.cpp`
- `src/math/Select.cpp`
- `src/math/ZipArithmetic.cpp`
- `src/math/ZipBitwise.cpp`
- `src/math/ZipCompare.cpp`
- `src/math/ZipDivision.cpp`
- `src/math/ZipExtremum.cpp`
- `src/math/ZipFloatFunctions.cpp`
- `src/math/ZipShiftPower.cpp`

**`op.reduce`**: the reduce family (math/ReduceFamily); 2 files outside its own.

- `src/math/ReduceLines.hpp`
- `src/math/ReduceWhole.hpp`

**`op.scan`**: the once-through loop (math/StreamFamily); 1 files outside its own.

- `src/math/Scans.cpp`

**`op.grid`**: block-matrix grids lowered onto leaves (math/BlockOps); 18 files outside its own.

- `src/bindings/bind_block.cpp`
- `src/bindings/bind_matrix.cpp`
- `src/bindings/matrix_indexing.cpp`
- `src/math/BinaryFunctions.cpp`
- `src/math/Bitwise.cpp`
- `src/math/Compare.cpp`
- `src/math/Conversions.cpp`
- `src/math/Decompositions.cpp`
- `src/math/Elementwise.cpp`
- `src/math/ElementwiseMath.cpp`
- `src/math/ElementwiseParams.cpp`
- `src/math/LinearAlgebra.cpp`
- `src/math/MatVec.cpp`
- `src/math/Reductions.cpp`
- `src/math/ScalarOps.cpp`
- `src/math/Select.cpp`
- `src/math/StructureChecks.cpp`
- `src/matrix/BlockMatrix.cpp`

**`read.values`**: the value reader and typed row readers (math/Values, math/ViewRead); 18 files outside its own.

- `src/compute/cpu/CpuIterative.cpp`
- `src/compute/cpu/CpuMatvecHalf.cpp`
- `src/compute/cpu/CpuProductPanels.cpp`
- `src/compute/cpu/CpuSolverMatvec.cpp`
- `src/compute/ooc/PanelProduct.cpp`
- `src/compute/ooc/Panels.hpp`
- `src/math/Decompositions.cpp`
- `src/math/Elementwise.cpp`
- `src/math/Gather.cpp`
- `src/math/Kron.cpp`
- `src/math/LinearAlgebra.cpp`
- `src/math/LinearAlgebraShared.hpp`
- `src/math/MatVec.cpp`
- `src/math/Reductions.cpp`
- `src/math/StreamFamily.hpp`
- `src/math/StreamWalks.hpp`
- `src/math/StructureChecks.cpp`
- `src/math/VectorOps.cpp`

**`read.access`**: the access planner: where a logical element is stored (math/Access); 30 files outside its own.

- `include/pycauset/core/AccessPaths.hpp`
- `include/pycauset/core/Stored.hpp`
- `include/pycauset/core/StoredRows.hpp`
- `include/pycauset/math/RawRows.hpp`
- `include/pycauset/matrix/BitClosureMatrix.hpp`
- `src/bindings/bind_matrix.cpp`
- `src/bindings/bind_order.cpp`
- `src/bindings/bind_persistence.cpp`
- `src/compute/cpu/CpuMatmul.cpp`
- `src/compute/cpu/CpuMatvecHalf.cpp`
- `src/compute/cpu/CpuMatvecPacked.cpp`
- `src/compute/cpu/CpuSolver.cpp`
- `src/compute/cpu/CpuSolverMatvec.cpp`
- `src/compute/ooc/PanelProduct.cpp`
- `src/compute/ooc/SlabLu.cpp`
- `src/compute/ooc/TiledGemm.cpp`
- `src/core/RangeWriter.cpp`
- `src/core/ReadRoute.cpp`
- `src/core/Stored.cpp`
- `src/core/StoredRows.cpp`
- `src/math/Decompositions.cpp`
- `src/math/Elementwise.cpp`
- `src/math/Gather.cpp`
- `src/math/MatVec.cpp`
- `src/math/Reductions.cpp`
- `src/math/StreamFamily.hpp`
- `src/math/StreamWalks.hpp`
- `src/math/Values.hpp`
- `src/math/ViewReadKernels.hpp`
- `src/order/StoredBits.cpp`

**`read.stored_rows`**: the one source of the next stored rows (core/StoredRows); 18 files outside its own.

- `include/pycauset/core/AccessPaths.hpp`
- `include/pycauset/core/RangeWriter.hpp`
- `include/pycauset/core/ReadRoute.hpp`
- `include/pycauset/core/Stored.hpp`
- `src/bindings/bind_diagnostics.cpp`
- `src/bindings/bind_persistence.cpp`
- `src/compute/cpu/CpuMatvecHalf.cpp`
- `src/compute/cpu/CpuMatvecPacked.cpp`
- `src/compute/cpu/CpuSolverMatvec.cpp`
- `src/compute/ooc/PanelProduct.cpp`
- `src/compute/ooc/SlabLu.cpp`
- `src/compute/ooc/TiledGemm.cpp`
- `src/core/RangeWriter.cpp`
- `src/core/ReadRoute.cpp`
- `src/math/Gather.cpp`
- `src/math/StreamFamily.hpp`
- `src/math/Values.hpp`
- `src/order/StoredBits.cpp`

**`read.route_direct`**: the read route asked directly, beside the source (core/ReadRoute); 0 files outside its own.


**`plan.entry`**: a core::Plan made at the entry (core/MemoryPlan, math/EntryPlan); 32 files outside its own.

- `include/pycauset/core/PersistentObject.hpp`
- `include/pycauset/math/ViewRead.hpp`
- `include/pycauset/order/Families.hpp`
- `src/bindings/bind_matrix.cpp`
- `src/bindings/bind_persistence.cpp`
- `src/causet/Sprinkler.cpp`
- `src/compute/cpu/CpuIterative.cpp`
- `src/compute/cpu/CpuMatmul.cpp`
- `src/compute/cpu/CpuMatvecPacked.cpp`
- `src/compute/cpu/CpuSolver.cpp`
- `src/compute/cpu/WorkEstimate.cpp`
- `src/core/Destination.cpp`
- `src/core/PersistentObject.cpp`
- `src/math/Conversions.cpp`
- `src/math/Decompositions.cpp`
- `src/math/Gather.cpp`
- `src/math/Kron.cpp`
- `src/math/LinearAlgebra.cpp`
- `src/math/MapFamily.hpp`
- `src/math/MatVec.cpp`
- `src/math/MatrixFunctions.cpp`
- `src/math/ReduceFamily.hpp`
- `src/math/Reductions.cpp`
- `src/math/ReductionsAxis.cpp`
- `src/math/StreamFamily.hpp`
- `src/math/StructureChecks.cpp`
- `src/math/Values.hpp`
- `src/math/VectorOps.cpp`
- `src/math/ViewReadKernels.hpp`
- `src/math/ZipEntry.hpp`
- `src/order/RelationMatrix.cpp`
- `src/order/families/Products.cpp`

**`plan.sizes`**: pass, panel or band sizes taken from the plan (working memory, a step's claim); 17 files outside its own.

- `include/pycauset/core/Stored.hpp`
- `include/pycauset/math/Access.hpp`
- `src/causet/Sprinkler.cpp`
- `src/compute/cpu/WorkEstimate.cpp`
- `src/compute/ooc/SlabLu.cpp`
- `src/core/Destination.cpp`
- `src/core/PersistentObject.cpp`
- `src/core/Stored.cpp`
- `src/math/Conversions.cpp`
- `src/math/Decompositions.cpp`
- `src/math/Gather.cpp`
- `src/math/LinearAlgebra.cpp`
- `src/math/Reductions.cpp`
- `src/math/StreamFamily.hpp`
- `src/math/StreamWalks.hpp`
- `src/math/StructureChecks.cpp`
- `src/order/families/Products.cpp`

**`plan.questions`**: the plan's static questions asked below the entry (Plan::of, keep, place, derived_fits); 11 files outside its own.

- `src/bindings/bind_diagnostics.cpp`
- `src/compute/cpu/CpuIterative.cpp`
- `src/core/IOAccelerator.cpp`
- `src/core/MemoryMapper.cpp`
- `src/core/PersistentObject.cpp`
- `src/core/RangeWriter.cpp`
- `src/core/ReadRoute.cpp`
- `src/core/StoredRows.cpp`
- `src/math/Gather.cpp`
- `src/math/Values.hpp`
- `src/order/RelationMatrix.cpp`

**`write.sink`**: results written through the one sink (core/Stored, core/RangeWriter); 33 files outside its own.

- `include/pycauset/core/InMemory.hpp`
- `include/pycauset/math/Load.hpp`
- `src/bindings/bind_diagnostics.cpp`
- `src/bindings/bind_matrix.cpp`
- `src/bindings/bind_order.cpp`
- `src/bindings/bind_persistence.cpp`
- `src/bindings/matrix_indexing.cpp`
- `src/bindings/numpy_import.hpp`
- `src/compute/cpu/CpuIterative.cpp`
- `src/compute/cpu/CpuLinalg.cpp`
- `src/compute/cpu/CpuMatmul.cpp`
- `src/compute/cpu/CpuMatrixFunctions.cpp`
- `src/compute/cpu/CpuProductPanels.cpp`
- `src/compute/ooc/SlabLu.cpp`
- `src/compute/ooc/TiledGemm.hpp`
- `src/core/Destination.cpp`
- `src/core/PersistentObject.cpp`
- `src/math/CausalMatrix.cpp`
- `src/math/Conversions.cpp`
- `src/math/Decompositions.cpp`
- `src/math/Gather.cpp`
- `src/math/Kron.cpp`
- `src/math/LinearAlgebra.cpp`
- `src/math/ReduceAccumulators.hpp`
- `src/math/StreamFamily.hpp`
- `src/math/StreamWalks.hpp`
- `src/math/VectorOps.cpp`
- `src/matrix/DenseBitMatrix.cpp`
- `src/matrix/TriangularBitMatrix.cpp`
- `src/order/families/Closure.cpp`
- `src/order/families/Materialise.cpp`
- `src/order/families/Paths.cpp`
- `src/order/families/Restriction.cpp`

**`write.private`**: a private writer reporting to the write-behind (to move onto the sink); 4 files outside its own.

- `src/compute/cpu/CpuMatmul.cpp`
- `src/compute/ooc/SlabLu.cpp`
- `src/compute/ooc/TiledGemm.cpp`
- `src/compute/ooc/TiledGemm.hpp`

**`write.destination`**: out= and in-place results (core/Destination); 8 files outside its own.

- `src/bindings/bind_matrix.cpp`
- `src/bindings/bind_persistence.cpp`
- `src/core/MemoryMapper.cpp`
- `src/math/BinaryFunctions.cpp`
- `src/math/Conversions.cpp`
- `src/math/LinearAlgebra.cpp`
- `src/math/Reductions.cpp`
- `src/math/ZipEntry.hpp`

**`eval.lazy`**: pending storage and recipes (core/LazyRecipe, lazy products and element-wise results); 10 files outside its own.

- `include/pycauset/core/MemoryMapper.hpp`
- `include/pycauset/math/LinearAlgebra.hpp`
- `include/pycauset/order/RelationMatrix.hpp`
- `src/core/MemoryMapper.cpp`
- `src/math/Conversions.cpp`
- `src/math/Elementwise.cpp`
- `src/math/ElementwiseMath.cpp`
- `src/math/LinearAlgebra.cpp`
- `src/math/LinearAlgebraShared.hpp`
- `src/math/StructureChecks.cpp`

**`eval.derived`**: the derived-value cache (math/DerivedCache, math/DerivedAlgebra); 5 files outside its own.

- `src/bindings/bind_persistence.cpp`
- `src/math/Decompositions.cpp`
- `src/math/Determinant.cpp`
- `src/math/Reductions.cpp`
- `src/math/StreamWalks.hpp`

**`run.scratch`**: per-tile scratch from the buffer pool (core/BufferPool); 50 files outside its own.

- `include/pycauset/core/InMemory.hpp`
- `include/pycauset/core/Ram.hpp`
- `include/pycauset/core/StoredRows.hpp`
- `include/pycauset/math/Load.hpp`
- `include/pycauset/math/RawRows.hpp`
- `include/pycauset/math/ViewRead.hpp`
- `src/bindings/bind_diagnostics.cpp`
- `src/bindings/bind_math.cpp`
- `src/bindings/matrix_indexing.cpp`
- `src/bindings/matrix_indexing.hpp`
- `src/causet/Sprinkler.cpp`
- `src/compute/cpu/CpuBlockKrylov.cpp`
- `src/compute/cpu/CpuIterative.cpp`
- `src/compute/cpu/CpuLinalg.cpp`
- `src/compute/cpu/CpuMatmul.cpp`
- `src/compute/cpu/CpuMatrixFunctions.cpp`
- `src/compute/cpu/CpuMatvecHalf.cpp`
- `src/compute/cpu/CpuMatvecPacked.cpp`
- `src/compute/cpu/CpuProductPanels.cpp`
- `src/compute/cpu/CpuSolverMatvec.cpp`
- `src/compute/cpu/WorkEstimate.cpp`
- `src/compute/ooc/PanelProduct.cpp`
- `src/compute/ooc/SlabLu.cpp`
- `src/compute/ooc/TiledGemm.cpp`
- `src/compute/ooc/TiledGemm.hpp`
- `src/core/MemoryMapper.cpp`
- `src/core/RangeWriter.cpp`
- `src/core/Stored.cpp`
- `src/math/Elementwise.cpp`
- `src/math/Gather.cpp`
- `src/math/Kron.cpp`
- `src/math/LinearAlgebra.cpp`
- `src/math/LinearAlgebraShared.hpp`
- `src/math/Load.cpp`
- `src/math/MatVec.cpp`
- `src/math/ReduceAccumulators.hpp`
- `src/math/ReductionsAxis.cpp`
- `src/math/StreamFamily.hpp`
- `src/math/StreamWalks.hpp`
- `src/math/StructureChecks.cpp`
- `src/math/Values.hpp`
- `src/math/ViewReadKernels.hpp`
- `src/order/Edges.cpp`
- `src/order/EmbeddedPoints.cpp`
- `src/order/families/Closure.cpp`
- `src/order/families/Counts.cpp`
- `src/order/families/Intervals.cpp`
- `src/order/families/Paths.cpp`
- `src/order/families/Products.cpp`
- `src/order/families/Sweeps.cpp`

**`run.long`**: Ctrl-C and progress inside a routine (core/LongRun); 27 files outside its own.

- `include/pycauset/compute/cpu/WorkEstimate.hpp`
- `include/pycauset/core/ParallelUtils.hpp`
- `include/pycauset/core/StoredRows.hpp`
- `src/bindings/bind_persistence.cpp`
- `src/bindings/bindings_common.hpp`
- `src/causet/Sprinkler.cpp`
- `src/compute/cpu/CpuBlockKrylov.cpp`
- `src/compute/cpu/CpuIterative.cpp`
- `src/compute/cpu/CpuLinalg.cpp`
- `src/compute/cpu/CpuMatmul.cpp`
- `src/compute/cpu/CpuMatrixFunctions.cpp`
- `src/compute/cpu/CpuMatvecHalf.cpp`
- `src/compute/cpu/CpuProductPanels.cpp`
- `src/compute/cpu/CpuSolver.cpp`
- `src/compute/cpu/LuFactor.hpp`
- `src/compute/ooc/SlabLu.cpp`
- `src/compute/ooc/TiledGemm.cpp`
- `src/compute/ooc/TiledGemm.hpp`
- `src/core/ParallelUtils.cpp`
- `src/core/ReadRoute.cpp`
- `src/core/WriteBehind.cpp`
- `src/math/StreamFamily.hpp`
- `src/order/families/Closure.cpp`
- `src/order/families/Counts.cpp`
- `src/order/families/Intervals.cpp`
- `src/order/families/Paths.cpp`
- `src/order/families/Sweeps.cpp`

**`run.threads`**: the thread pool and its loop helpers (core/ParallelUtils); 41 files outside its own.

- `include/pycauset/core/Stored.hpp`
- `include/pycauset/math/Load.hpp`
- `src/bindings/bind_matrix.cpp`
- `src/bindings/numpy_import.hpp`
- `src/compute/cpu/CpuBlockKrylov.cpp`
- `src/compute/cpu/CpuMatmul.cpp`
- `src/compute/cpu/CpuMatrixFunctions.cpp`
- `src/compute/cpu/CpuMatvecHalf.cpp`
- `src/compute/cpu/CpuMatvecPacked.cpp`
- `src/compute/cpu/CpuProductPanels.cpp`
- `src/compute/cpu/CpuSolver.cpp`
- `src/compute/cpu/CpuSolverMatvec.cpp`
- `src/compute/ooc/PanelProduct.cpp`
- `src/compute/ooc/SlabLu.cpp`
- `src/compute/ooc/TiledGemm.cpp`
- `src/compute/ooc/TiledGemm.hpp`
- `src/core/RangeWriter.cpp`
- `src/math/CausalMatrix.cpp`
- `src/math/Decompositions.cpp`
- `src/math/Elementwise.cpp`
- `src/math/Gather.cpp`
- `src/math/Kron.cpp`
- `src/math/LinearAlgebra.cpp`
- `src/math/MatVec.cpp`
- `src/math/Reductions.cpp`
- `src/math/StreamFamily.hpp`
- `src/math/StreamWalks.hpp`
- `src/math/StructureChecks.cpp`
- `src/math/VectorProducts.cpp`
- `src/math/ViewReadKernels.hpp`
- `src/order/EmbeddedPoints.cpp`
- `src/order/families/Closure.cpp`
- `src/order/families/Counts.cpp`
- `src/order/families/Intervals.cpp`
- `src/order/families/Materialise.cpp`
- `src/order/families/Paths.cpp`
- `src/order/families/Products.cpp`
- `src/order/families/Ranks.cpp`
- `src/order/families/Reduction.cpp`
- `src/order/families/Restriction.cpp`
- `src/order/families/Sweeps.cpp`

**`run.blas_turn`**: one BLAS caller at a time for cubic work (BlasTurn, core/ParallelUtils, cpu/BlasGuard); 1 files outside its own.

- `src/bindings/bindings_common.hpp`

**`run.trace`**: kernel and IO traces, debug events (core/DebugTrace); 40 files outside its own.

- `include/pycauset/math/Access.hpp`
- `src/bindings.cpp`
- `src/bindings/bind_diagnostics.cpp`
- `src/compute/cpu/CpuLinalg.cpp`
- `src/compute/cpu/CpuMatmul.cpp`
- `src/compute/cpu/CpuMatrixFunctions.cpp`
- `src/compute/cpu/CpuMatvecHalf.cpp`
- `src/compute/cpu/CpuMatvecPacked.cpp`
- `src/compute/cpu/CpuProductPanels.cpp`
- `src/compute/cpu/CpuSolver.cpp`
- `src/compute/cpu/CpuSolverMatvec.cpp`
- `src/compute/ooc/PanelProduct.cpp`
- `src/core/IOAccelerator.cpp`
- `src/core/LongRun.cpp`
- `src/core/MemoryPlan.cpp`
- `src/core/PersistentObject.cpp`
- `src/core/RangeWriter.cpp`
- `src/core/ReadRoute.cpp`
- `src/core/StoredRows.cpp`
- `src/math/Conversions.cpp`
- `src/math/Decompositions.cpp`
- `src/math/Elementwise.cpp`
- `src/math/ElementwiseMath.cpp`
- `src/math/Gather.cpp`
- `src/math/Kron.cpp`
- `src/math/LinearAlgebra.cpp`
- `src/math/MapFamily.hpp`
- `src/math/MatVec.cpp`
- `src/math/MatrixFunctions.cpp`
- `src/math/Reductions.cpp`
- `src/math/ReductionsAxis.cpp`
- `src/math/Scans.cpp`
- `src/math/StreamFamily.hpp`
- `src/math/StructureChecks.cpp`
- `src/math/VectorOps.cpp`
- `src/math/VectorProducts.cpp`
- `src/math/ZipFamily.hpp`
- `src/order/RelationMatrix.cpp`
- `src/order/families/Reduction.cpp`
- `src/order/families/Sweeps.cpp`

**`order.layer`**: the order layer's relations and families (order/); 14 files outside its own.

- `src/bindings/bind_order.cpp`
- `src/bindings/bind_persistence.cpp`
- `src/bindings/matrix_indexing.cpp`
- `src/compute/cpu/CpuBlockKrylov.cpp`
- `src/compute/cpu/CpuMatmul.cpp`
- `src/compute/cpu/CpuSolverMatvec.cpp`
- `src/math/CausalMatrix.cpp`
- `src/math/Decompositions.cpp`
- `src/math/MatVec.cpp`
- `src/math/MatrixFunctions.cpp`
- `src/math/Reductions.cpp`
- `src/math/ReductionsAxis.cpp`
- `src/math/StreamFamily.hpp`
- `src/matrix/TriangularBitMatrix.cpp`

**`py.import_operand`**: the operand rule for array-likes (ops._import_operand); 8 files outside its own.

- `python/_internal/api/arithmetic.py`
- `python/_internal/api/binary.py`
- `python/_internal/api/elementwise.py`
- `python/_internal/api/indexing.py`
- `python/_internal/api/npfunctions.py`
- `python/_internal/api/reductions.py`
- `python/_internal/api/ufuncs.py`
- `python/_internal/ops.py`

**`py.native`**: calls into the extension module (_native., _ctx.native., native.); 29 files outside its own.

- `python/__init__.py`
- `python/_internal/api/arithmetic.py`
- `python/_internal/api/binary.py`
- `python/_internal/api/build.py`
- `python/_internal/api/construct.py`
- `python/_internal/api/elementwise.py`
- `python/_internal/api/indexing.py`
- `python/_internal/api/inplace.py`
- `python/_internal/api/io.py`
- `python/_internal/api/linalg.py`
- `python/_internal/api/methods.py`
- `python/_internal/api/npfunctions.py`
- `python/_internal/api/reductions.py`
- `python/_internal/api/settings.py`
- `python/_internal/api/shapes.py`
- `python/_internal/api/ufuncs.py`
- `python/_internal/context.py`
- `python/_internal/debug.py`
- `python/_internal/io_observability.py`
- `python/_internal/matrix_api.py`
- `python/_internal/operation_names.py`
- `python/_internal/ops.py`
- `python/_internal/persistence.py`
- `python/_internal/provenance.py`
- `python/_internal/stored.py`
- `python/_ledger.py`
- `python/causet.py`
- `python/spacetime.py`
- `python/synthetic.py`

**`py.numpy_values`**: values or dtypes computed with NumPy outside printing and export (each a candidate for the engine); 10 files outside its own.

- `python/_internal/api/build.py`
- `python/_internal/api/elementwise.py`
- `python/_internal/api/io.py`
- `python/_internal/api/reductions.py`
- `python/_internal/api/shapes.py`
- `python/_internal/matrix_api.py`
- `python/_internal/ops.py`
- `python/causet.py`
- `python/synthetic.py`
- `python/vis.py`

<!-- engine-map:wiring:end -->

## 9. Known gaps

Where the code and a shared layer's promise differ, read from the code while drawing this map and
its chapters. Each is a candidate for moving onto the shared piece; a PR that closes one removes
its line (and the matching cell of its chapter's adoption table).

### Dtype layer

- **Local result-dtype rules.** No routine writes a dtype out (`dtype_named`): the picks are
  ValueBounds' (`exact_int_dtype`, `exact_in_int64`, `uint64_with_signed_dtype`, `value_dtype`) and
  promotion's. The order of the steps (resolve, `int_range`, the pick, which kernel) is still each
  entry's in five places. They are not `promotion::common`'s: a result that is one of the operands'
  values has their common dtype; these results lie outside the operands' values, so their range
  decides. What would let all five go is one shared bounds step (the operation's range function and
  its floor in; the dtype and "computed exactly in 64 bits" out) that the shared loop runs.
  - `bounded_elementwise` (`+ - *`): computes first in NumPy's dtype with the reads measured and
    again wider only where the range asks. Needs the bounds step inside the loop that measures.
  - `kron_dtype`: the range of the products, and uint64 beside a signed dtype may be uint64, which no
    common dtype is. Needs the bounds step and its rows on the shared loop (it reads its own).
  - `binary_function`: `maximum` / `minimum` / `fmax` / `fmin` are `common`'s, and so is its refusal of
    uint64 past int64. `floor_divide`, `left_shift`, `power`, `gcd`, `lcm` widen by their own ranges
    (`int_result_range`). Needs the bounds step to take that function.
  - ScalarOps (`storage_tier_scalar`, `bounded_scalar`): the scalar's one value is in the range
    (`C * 300` is int16), so the matrix's dtype and the number's kind do not decide. Needs the bounds
    step with a number as an operand.
  - `int_plan` (`outer`, `cross`): also says whether the fast kernel is exact or each element is
    computed in 128 bits. Needs the bounds step to answer that too.
- **Value bounds by a full pass.** Where `measured` is not used, `int_range` runs a whole
  `extremes` reduction first (`ValueBounds.cpp:59-63`, `Reductions.cpp:552-563`):
  `binary_function` (`maximum` and its kin scan too, without needing the range; without that scan
  the I/O column shows `gcd`'s own second read), `kron_dtype`, `where` / `clip` and `compare` with uint64, the uint64 exact
  path (`Elementwise.cpp:451`), `int_dot` (`VectorProducts.cpp:129`), the grid dtype
  (`BlockOps.cpp:90`).
- **Dtype rules in the bindings.** `bind_math.cpp:151-166`
  decides which operands set a `where` / `clip` scalar's dtype.
- **Dtype rules in Python.** Python ints are int32 for the constructors
  (`dtypes.python_int_dtype`, `dtypes.py:140`) and int64 for `_import_operand`, `pc.asarray` and
  `pc.full` (`shapes.py:512`); `arange` / `linspace` take `np.result_type` (`shapes.py:568, 636`);
  the scans' `dtype=` is `np.can_cast` (`reductions.py:1014`).
- **Import casts in NumPy.** `matrix_api.from_array` converts with `ndarray.astype` before the
  import (`matrix_api.py:92-99`): `pc.matrix(float_array, dtype="int8")` wraps by NumPy's rules.
- **Order-layer lowering.** `product_int` converts by `exact::to_integer` beside the promotion and
  stops at uint32 (`Products.cpp:601-618`); the cast view `k * C @ x` rounds the product to double
  and then multiplies by L, two roundings (`CpuSolverMatvec.cpp:252-255`).

### Structure algebra and classes

- **Shortcuts before the algebra.** `identity_pair`, `try_bit_closure`, `try_view_closure`,
  `rule_structure` and the NaN patch in `Elementwise.cpp`; `cast_cells`, `negated` in
  `Compare.cpp:143-187`; the local `algebra_of` in `ScalarOps.cpp:126`.
- **Classes decided in Python.** `triu` / `tril` keep a triangle by `_pack_as` in `shapes.py:302-305`
  and `:349-350`; `astype("bool")` re-packs a symmetric or triangular result
  (`methods.py:142-152`); `copy()` picks the class per structure (`methods.py:159-173`).
- **Always dense.** Gathers, `reshape`, `kron` / `outer` (`Kron.cpp:158-161`) and `imag` of a real
  matrix (`ElementwiseMath.cpp:487-490`, also for a diagonal or triangle).
- **Structure rules in the bindings.** `principal_window` decides which class a window keeps
  (`matrix_indexing.cpp:1193-1219`); `_debug_fill` has its own stored-position table
  (`bind_matrix.cpp:960-965`); `huge_int_compare` builds its bool result itself
  (`operand.hpp:136-149`). `check_dispatch.py`'s `structure_tests` (`:120`) does not see a switch
  on a local copy of `get_structure()`.
- **No two-valued rule for `unary_math`.** `exp(C)`, `sqrt(C)` map the bits to a full result
  (`ElementwiseMath.cpp:252-256`) where a `BitScaledMatrix` would do; only the scalar ops use
  `map::two_valued`.
- **RTTI left.** `values::bit_view` (Values.hpp) is a `dynamic_cast` beside `cls::bit_view`;
  recipes are told apart by `std::dynamic_pointer_cast` in five places
  (`LinearAlgebra.cpp:417`, `:663`, `Elementwise.cpp:656`, `RelationMatrix.cpp:95`, `:244`):
  `LazyRecipe` has no kind tag, and `check_dispatch.py` counts neither.
- **Hand-built clones that drop view state.** `TriangularMatrix<bool>::multiply_scalar` drops
  `view_origin` (`TriangularBitMatrix.cpp:222-229`); `SymmetricMatrix::clone`
  (`SymmetricMatrix.hpp:233-241`) and the bit views' clones (`BitClosureMatrix.hpp:266-277`,
  `:442-453`) copy no window offsets.

### Operator layer

- **Grid lowering only in the element-wise entries.** Scans (`Scans.cpp:64-79`), the
  reductions, `kron` (`Kron.cpp:146`), the gathers and `diagonal_of` read a grid through the
  reader's grid path instead of `block::tilewise`.
- **Extra passes.** `where` with a non-bool condition writes `compare(c, 0, Ne)` first
  (`Select.cpp:99-101`); `logical_and / or / xor` and bool `maximum` / `minimum` compare each
  operand first (`BinaryFunctions.cpp:192-207`); a rounding half or single view is written out
  before a widening `+ - * /` (`Elementwise.cpp:437-446`); `~a` is `a ^ ones`
  (`Bitwise.cpp:65-78`); `bitwise_nand / nor / xnor` and `divmod` are two engine passes from
  Python (`ops.py:148-163`, `binary.py:73`).
- **Refusals named by the family, not the operation.** `map::made` always names its plan "map"
  (`MapFamily.hpp`) and `reduce::run` "reduce" (`ReduceFamily.hpp`).
- **Structure checks.** No cache, and up to 128 element probes by
  `get_element_as_double` before the scan (`StructureChecks.cpp:280-291`).

### Memory plan

- **The families read no size back from their plan**: it claims what the walk holds of a file as far as
  the room goes, and the bands are separate `Plan::step` claims.
- **Every new storage is made by a plan** (`Plan::make`, `key::New`; MEMORY_PLAN.md §3.6), but one: the private copy of a
  shared storage before a write (`PersistentObject::copy_storage_now`).
- **One plan is handed no operand** by its entry: the order layer's row pass (its
  buffers only). Its operand is left to a `Plan::of` record on the first ask.
- **Nested plans starve the slab LU.** `slab_factor` reads `plan.claimed()`, 0 in a nested plan
  (`Decompositions.cpp:236`), so `lu`, `inv` past one slab and the RAM `solve` get one slab group
  (`SlabLu.cpp:76-83`); `tiled_work` reads `claimed()` or else `work_want`
  (`LinearAlgebra.cpp:1284`): two read-back rules for one question.
- **Plans not read back.** The matvec plan (`MatVec.cpp:987`, `:1376`) sizes nothing: 16 MB row
  pieces (`CpuSolverMatvec.cpp:303`, `:360`), 64 MB panels (`kPanelBytes`, `Panels.hpp`), tiles
  by `is_file_backed` (`CpuMatvecHalf.cpp:205-206`); `StoredRows` claims its buffers beside it
  (`StoredRows.cpp:81`). The Krylov route declares a fixed 1.0 passes.
- **Results made before their plan.** `eig_topk`'s outputs (`Decompositions.cpp`, `eig_topk_compute`),
  and the block Krylov route's `build_for_passes` (`CpuBlockKrylov.cpp:469-471`).
  (`dense_product_sum`'s result is made under its first term's plan since the shared-layer audit.)
- **Plan bookkeeping.** `file_room` and `resident_room` are
  drawn down independently from one reading (`MemoryPlan.cpp:199`, `:202`); a `Plan::step` claim
  is never given back to `resident_room` (`MemoryPlan.cpp:316-319`); any open `Destination` skips
  the result file's disk check (`MemoryPlan.cpp:188`).
- **`Plan::derived_fits` ignores the plan** (`bytes <= budget::room() / 2`, `MemoryPlan.cpp:326`),
  and four entries build a relation's bits unconditionally after their plan, outside its Cost
  (`Decompositions.cpp:94`, `:198`, `:228`, `MatrixFunctions.cpp:131`).
- **Routes chosen beside the plan.** `ooc::slabbed()`, the thin-product test and
  `is_file_backed()` (`PersistentObject.cpp:45-48`: true for a file whole in the page cache;
  `StreamFamily.hpp`, `CpuMatvecHalf.cpp:205-206`) choose routes the Cost does not name;
  Arnoldi or block Krylov is picked by `Plan::of` with no governing plan
  (`CpuIterative.cpp:384-391`).
- **No plan at all.** `dot`, the diagonal product rules
  (`LinearAlgebra.cpp:1395-1593`), triangular `solve` (`Decompositions.cpp:701-713`),
  `compute_k` (`CpuSolver.cpp:48-148`), Spectra's basis (`CpuIterative.cpp:488-555`), the symmetric
  matrix functions (`MatrixFunctions.cpp:99-124`),
  `index_positions` (`Gather.cpp:1596-1620`), the save payload (`bind_persistence.cpp:307-343`).
- **Undeclared memory in the order layer.** The products' row pass plans only when it scatters,
  with constant wants of 1 or 4 GiB; the lifted operand and outputs (n x L x 8 bytes each) are
  undeclared `std::vector`s (`Products.cpp:249-266`, `:539`, `:568`, `:584`); intervals'
  `Columns` copy is n^2 / 16 bytes (`Intervals.cpp:46-87`); the chart's `SweepPlan` (about 256 MB)
  is memoised outside the plan and the cache (`Sweeps.cpp:168-208`).
- **Undeclared scratch storage.** A bit product's transposed bits (`bit_transpose_rows`, a matrix
  outside the plan: catalog 868); split DGEMM's digit matrices make "no RAM check"
  (`CpuMatmul.cpp:494-495`); `bool_symmetric_counts`, `closure_int_matvec` and
  `complex_closure_matvec` place scratch like results (`MatVec.cpp:33`, `:298`, `:191`).
- **Memory decisions in Python and the bindings.** Placement from a Python byte estimate
  (`matrix_api.py:65-75`; bool counted as one byte, `export_guard.py:29-46`), unseen by
  `check_memory.py`; `.npy` import in 64 MiB panels (`io.py:330-374`); the binding's gather sizes
  (16, 2^16, `matrix_indexing.cpp:1151-1163`, the route rule `:1277`) and a literal `1 << 18`
  (`:324-330`) that `_set_watch_from_elements` does not move.
- **Unbounded derived values.** `cached_vector` has no keep rule (`DerivedCache.hpp:110-122`), and
  a cached links relation (about 600 MB of lists for a 4D set at n = 10^6) is held in RAM
  unaccounted by the budget.

### Reads

- **Walks that stay in the mapping past the memory.** The tiled GEMM's strips, a stepped window's
  rows, and the values assigned where the target's stored bytes do not take them in their order: a transposed
  target, positions in no order, bits that are not whole lines (`AssignedValues`, `Gather.cpp`; all
  `io::Style::Mapped` in `core/AccessPaths.inc`).
- **File-backed storage read by pointer.** The order layer's `cursor()` and `resident()` (raw
  pointers into the mapping, `StoredBits.cpp:102-109`) for reduction, intervals, restriction,
  closure, `count_product` and `natural_labelling`; the products' unpacks and BLAS on mapped
  operands (`CpuMatmul.cpp:288-332`, `:708-1000`); NumPy export (`bind_matrix.cpp:164-224`).
- **Whole operands copied into vectors.** `int_matmul_exact` (`LinearAlgebra.cpp:143-144`), `dot`
  (`VectorProducts.cpp:98-100`), the exact int64 path (`Elementwise.cpp:201`).
- **Reader threads outside the pool.** POSIX explicit reads start `std::async` lanes and
  read-ahead jobs with no bound on reads in flight (`ReadRoute.cpp:117-149`, `:353`; Windows is
  bounded to 24, `:47`).
- **Scalar order reads.** `EmbeddedPoints::pair` allocates two `std::vector`s per call
  (`EmbeddedPoints.cpp:36-46`); `_order_line` answers a column by n pair tests
  (`order::line`, `Restriction.cpp`).

### Writes

- **Private writers, not the sink.** GEMM (`CpuMatmul.cpp:138`), the tiled GEMM
  (`TiledGemm.cpp:96`, `TiledGemm.hpp:61-164`), the slab LU and solves
  (`SlabLu.cpp:233`, `:562`, `:690`, `:733`) report to the write-behind themselves.
- **Raw result writes are counted and frozen.** Every writable storage pointer is taken with
  `PYCAUSET_RAW`: 65 uses in the 19 files of `core/LegacyRawGrants.inc` (`raw_write` in
  `tools/doors.json`). No other file compiles with one, and a listed file's count only
  goes down. The entries below are that list's work.
- **Raw result writes in the kernels.** The popcount products (`CpuMatmul.cpp`: `bit_rows_product`,
  `bit_triangular_kernel`, `bit_x_bit`), the dense product into its result, the solves and inverses
  that LAPACK or BLAS rewrites in place (`CpuLinalg.cpp`), the back-transforms of `sqrtm` / `logm`
  (`CpuMatrixFunctions.cpp`), the Krylov basis (`CpuBlockKrylov.cpp`), `pinv`'s factors
  (`Decompositions.cpp`), `compute_k`'s fallback (`CpuSolver.cpp`). They rewrite, add into or read
  back what they wrote, which the sink does not offer yet.
  `tools/doors.json` names each of them (`raw_write`).
- **Raw writes in the operator layer.** Gather's bit results (`Gather.cpp:319`, `:435`, `:1016`, `:1126`,
  `:1342`), the band zeroing of `triu` / `tril` after the sink wrote (`Gather.cpp:2033-2052`), the
  bool cast (`Conversions.cpp:68-70`), `pack_as` to bits (`Conversions.cpp:197-224`), the `*` NaN
  patch (`Elementwise.cpp:485-506`).
- **Raw writes in the bindings.** NumPy import of a bool vector (`numpy_import.hpp`), the bits of
  the binding's `gather` (`write_bits`, `matrix_indexing.cpp`), `_norm_axis`
  (`bind_core.cpp:122-123`), `_points_matrix` by element `set` (`bind_order.cpp:319-329`).
- **Bit views materialize outside the layers.** `materialize_in_place` makes the packed class by
  `std::make_unique` and writes rows raw on `ParallelFor` with no plan or tick
  (`BitClosureMatrix.hpp:280-316`, `:456-487`); `materialized_copy` is a serial `set` loop
  (`:215-223`).
- **The sink's limits.** `io::Stored` cannot write bit vectors (`Stored.cpp:40`), and each
  explicit-route sink starts four `std::thread` writers per call (`RangeWriter.cpp:189`); the save
  payload copies each piece on `std::async` (`bind_persistence.cpp:333`), the slab loader too
  (`SlabLu.cpp:194`).
- **Writes that skip invalidation.** A non-const `data()` does not bump the version
  (`DenseMatrix.hpp:179`, `MemoryMapper.cpp:328-331`): a kernel writing an existing object's storage
  without the gate leaves stale derived values.

### Destinations

- **Python checks, vectors excluded.** `inplace.into` gives vectors no destination
  (`inplace.py:44-46`), checks class, dtype and shape in Python (`:51-60`) and falls back to a
  scatter (`:66`).
- **Results that no `out=` matrix takes.** The all-zero `imag` of a real matrix and casts to bool: values
  placed among zeros (`How::Placed`) go only into a destination that is zeros already.

### Evaluation

- **The lazy switch covers part of it.** `_set_lazy(False)` leaves selections, write-outs and
  relation matrices pending (`ProcessState.cpp:14`); `deferred_write_out` counts depth but never
  caps it (`Conversions.cpp:188`); relations and write-outs have no size floor.
- **A grid's cache is per object.** Every clone, view and `resolved()` of a `BlockMatrix` is a new
  0-byte storage with an empty cache (`BlockMatrix.cpp:103-128`), and `row_partitions`,
  `get_block` and the other accessors clone the grid each call (`bind_block.cpp:56-102`).
- **Derived values not shared or not kept.** Each `c.links()` is a new relation matrix
  (`CausalMatrix.cpp:49`, `:63`), so L's derived values are not shared between calls; `relation_extremes` is recomputed (`Reductions.cpp:444-470`);
  `interval_abundances` and `interval_layers` use different keys (`causet.py:677`, `:694`); `prod`,
  `count`, `nansum`, `sq_deviations`, `frobenius_norm` (`bind_math.cpp:185-190`) are not cached; extremes and magnitudes bypass `cached` (`Reductions.cpp:528-567`,
  `:731-759`).
- **Not saved with a file.** Interval counts, magnitudes and the algebra's records
  (`bind_persistence.cpp:132-153`); a pickle of a pending result computes it through
  `MemoryMapper::ensure` (`bind_matrix.cpp:803-812`), not the save route.

### Threads and long calls

- **The pool's size is not the thread budget.** It is fixed at `hardware_concurrency()` on first use
  (`ParallelUtils.hpp:55`, `ParallelUtils.cpp:163`), not the affinity mask; `set_num_threads`
  changes how many tasks a loop posts, never the workers.
- **What a worker does not carry.** Pool workers carry the governing plan only
  (`ParallelUtils.cpp:314`): not the placement request (`MemoryBudget.cpp:24`), the debug-trace
  state (`DebugTrace.cpp:61-64`) or the operation name. `check_interrupt` reads the loop's own
  flag there (`LoopOnWorker`), never Python.
- **Bindings that bypass the adapter.** Raw `py::gil_scoped_release` (no watch) over an
  `order::Relation`, which owns what it reads, in `_restrict_bits`, `_order_line` and
  `_order_family` (`bind_order.cpp`); O(n^2) or cubic work
  with the GIL held and unwatched in `__neg__` / `__pos__` (`bind_matrix.cpp:516-529`),
  `_compute_k_matrix` (`bind_math.cpp:469-475`), the `random` constructors
  (`bind_matrix.cpp:681-715`), the view folds; `bind_block.cpp` and `bind_causet.cpp` use no
  adapter. The GIL audit (`tests/engine/test_gil_audit.py`) passes raw releases.
- **The adapter's policies.** `_unary_math`, `_binary_function`, `_elementwise_params` and `_ternary`
  keep the GIL up to 2^18 elements (no `kEarly`); `eig_skew`,
  `_eig_topk`, `eigvals_arnoldi`, `lu_solve`, `cho_solve` and `_matrix_norm` are sized by elements,
  so they take no `BlasTurn` (`bind_math.cpp:232-233`, `:300`, `:311`, `:409`, `:421`, `:432`,
  `:441`), nor does a lazy product computed on read (`bindings.cpp:221-232`). `GilKept` is held by
  `fill` only (`bind_matrix.cpp:599`, `bind_vector.cpp:538`).
- **Loops without ticks or stop checks.** The `*` NaN patch, `vector_of`, `natural_labelling`
  (`CausalMatrix.cpp:140-227`), `edit_violation` (`RelationMatrix.cpp:144-192`), the sprinkler
  (`Sprinkler.cpp:35-48`, polling between blocks of 10,000); `compute_k`'s `LAPACKE_dtrtri`
  (`CpuSolver.cpp:85`, `:103`), `count_product` (`Counts.cpp:177-183`) and intervals
  (`Intervals.cpp:64-86`) have no stop check.
- **Blocking steps not estimated.** The Bunch-Kaufman inverse only calls `begin_blocking_step`
  (`CpuLinalg.cpp:834-839`); `skew_hermitian_solve` calls `LAPACKE_zheevd` raw
  (`CpuIterative.cpp:586`); the first estimate times a 1024^3 `dgemm` outside the plan and the budget
  (`WorkEstimate.cpp:111-121`).
- **Memory outside the pool.** Every working buffer of rows x columns comes out of the call's grant
  (MEMORY_PLAN.md §3.8; `tests/engine/test_heap_blocks.py`). On the C library's heap are what is kept after
  the call (a set's points, an `Edges` object's lists), Eigen's own matrices in the block Krylov solver
  (counted as its route's work), a block matrix's list of leaves, and lists of a row's or a column's length.
- **BLAS dimensions.** `require_blas_dims` refuses past `INT_MAX` (`CpuKernelsCommon.hpp:92-101`)
  while the library is ILP64 (`Blas.hpp:24-25`); `attempt_direct_path`, `trsm_right` and
  `solve_triangular_dense` narrow to `int` (`CpuMatmul.cpp:295-300`, `CpuLinalg.cpp:543-576`,
  `:704-718`).

### Traces and progress names

- **IO traces cover `ops.py` only.** `expm`, `sqrtm`, `logm` call the extension past it
  (`api/linalg.py:129`, `:189`, `:256`), as do every operator, reduction, element-wise function,
  `kron`, `save` and `load`.
- **Unnamed for progress.** `Spacetime.sprinkle`, `pc.synthetic.*` and `A.save` (installed by
  `methods.install` before `operation_names.install` runs: `methods.py:290`, `__init__.py:409`).

### Python and the NumPy rule

- **NumPy after an engine call.** `CausalSet.layers()` groups ranks with `np.argsort` /
  `np.bincount` / `np.split` and recomputes them each call (`causet.py:804-814`); `past`, `future`
  and `interval` take positions and the AND in NumPy (`causet.py:719-732`); coordinate edits and
  `build.py` re-sort points with `np.argsort` (`causet.py:970-975`); `synthetic._closed` builds CSR
  in NumPy (`synthetic.py:59-68`); `_poset_string` builds an n x n NumPy matrix (`causet.py:244`);
  `lu_factor`'s zero pivot is found by `np.flatnonzero` of an export (`ops.py:716-722`); the plots
  export the links dense (`vis.py`).
- **Values decided by NumPy.** The Poisson count of `sprinkle(density=...)` is NumPy's
  (`causet.py:451`), outside the sampler version; assignment values of another dtype are exported
  and cast by NumPy in the binding (`matrix_indexing.cpp:454-476`, `:926-943`,
  `element_conversion.hpp:112-114`).
- **Second definitions.** Each region's `_inside` in NumPy (`spacetime.py:163`, `:217`, `:329`)
  beside the native spaces; the builder page's JavaScript closure, labelling, sprinkler and
  container writer (`builder.html:501-541`, `:1560-1619`); storage sizes in `stored.py:51-62` and
  `container.py:30-48`; the backing directory in `storage.Runtime` (`storage.py:103-141`) and the
  engine.
- **Composed in Python.** `mean`, `nanmean`, `var`, `std`, `ptp` (`reductions.py:507-1003`), the
  axis sum of a pending product (`_sum_post`, `reductions.py:363-383`), `matrix_power`
  (`ops.py:579-637`), `multi_dot`, `tensordot`, `diff` (`arithmetic.py:948-1291`), `cond`
  (`ops.py:199-226`); `CausalSet(matrix)` validation reads the matrix 7 to 9 times, the
  transitivity check an O(n^3 / 64) product (`causet.py:35-151`).

### Order layer

- **A second chain-rank algorithm.** `ranks_dense` runs over a `write_out` dense copy
  (`CausalMatrix.cpp:71-103`) beside `order::chain_ranks`; `natural_labelling` sits in `src/math`.
- **Bypasses of the waist.** The path count `C @ C` reads `access::layout_of(*A).stored_row` and so
  builds the bits of a points set (`CpuMatmul.cpp:959-1006`); the Gram products write the triangle
  out dense first (`:1008-1030`).
- **Transitivity checks.** The intervals' rows-and-columns schedule and the links' probe route
  (`Reduction.cpp:33-34`) do not check it; matrix sets are validated in Python by `M @ M`.
- **Spaces.** No binding lets a Python class override `CausalSpacetime` (`bind_causet.cpp:16`).

### Verification and gates

- **Read gate coverage.** It counts O(n^2) RAM cells only (`tests/atlas/reads.py:248-262`): not
  products, `kron`, `outer`, `dot`, the linear algebra, mixed pairs, vectors, grids, file storage or
  the order families; CI runs it in the full tier only (`ci.yml`, "Read gate").
- **Not in the atlas.** `cond`, `solve_triangular`, full `svd`, `lu_factor`, `lu_solve`,
  `cho_factor`, `cho_solve`, `matrix_rank`, `eigvals_arnoldi`, `eigvals_skew`, `eig_skew`, every
  `CausalSet` method, sprinkling, the constructors and the `.npy` / `.npz` I/O.
- **`check_isa.py` checks 3 of 19 `target` copies** (`check_isa.py:36-40`).
- **Suites no workflow runs.** `tests/fuzz/test_expr.py` and `tests/fuzz/test_writes.py`, `tests/stress/`,
  `tests/scale/` but `tests/scale/test_no_quadratic_ram.py`, `pytest tests/linalg_proof`.
