# Architecture: the engine map

The one entry point to the engine: every component as a box, what each one owns, which shared
layer each routine plugs into, and where to read more. Read it before changing code. The other
internals pages and the design records go deeper on one box each; this page is where they meet.

How it stays true:

- **Every source file is named here** (the file index, section 7). A PR that adds, removes or
  renames a file in `include/pycauset/`, `src/` or `python/pycauset/` changes this page, or CI
  fails (`tools/check_engine_map.py`).
- **The wiring is generated** (section 8): for each shared layer, the files that call it, read
  from the code. A file that starts or stops using a shared layer changes that list, and CI
  fails until `python tools/check_engine_map.py --update` is run and committed. The PR that
  rewires a routine then updates its row in the adoption table (section 4) and its boxes.
- **A new shared layer** is a new entry in the check's `LAYERS`, a box in section 2 and a column
  in section 4, in the same PR as the layer.

Contents: 1 the stack, 2 the shared layers, 3 an operation end to end, 4 adoption (which
routines go through which layer), 5 the subsystems (operator layer, memory and I/O, products and
solvers, order layer, Python, persistence), 6 how it works in prose, 7 the file index, 8 the
wiring, 9 known gaps.

## 1. The stack

```mermaid
flowchart TB
    subgraph PY["Python: python/pycauset"]
        facade["__init__.py facade"] --> api["_internal/api/*: public functions"]
        api --> glue["_internal/ops.py, persistence.py, stored.py, container.py"]
        causet["causet.py, spacetime.py, synthetic.py, vis.py"] --> api
    end
    subgraph BIND["Bindings: src/bindings.cpp, src/bindings/*"]
        operand["operand.hpp: what the other side of an operator is"]
        npimp["numpy_import.hpp / numpy_export_guard.hpp"]
        bindx["bind_core, bind_matrix, bind_vector, bind_math, bind_block, bind_order, bind_causet, bind_persistence, bind_diagnostics"]
    end
    subgraph ENTRY["Entry functions: src/math"]
        ew["element-wise, scalar ops, compare, bitwise, binary functions, select"]
        red["reductions, scans, conversions, gather, structure checks"]
        lin["products, matvec, decompositions, determinant, matrix functions, kron"]
        cm["causal-matrix questions: CausalMatrix.cpp"]
    end
    subgraph SHARED["Shared layers"]
        dt["dtype layer"]
        op["operator layer: structure algebra + families + value reader + access planner"]
        plan["memory plan: budget + governor + core::Plan"]
        rd["reads: StoredRows + ReadRoute"]
        wr["writes: io::Stored + RangeWriter + WriteBehind + Destination"]
        ev["evaluation: lazy recipes + derived cache"]
        run["threads and long calls: ParallelUtils + LongRun + BufferPool + DebugTrace"]
    end
    subgraph KERN["Kernels"]
        cpu["src/compute/cpu: BLAS / LAPACK calls, matvec, bit products"]
        ooc["src/compute/ooc: tiled GEMM, panel product, slab LU"]
        ord["src/order: relations, tiles, families"]
    end
    subgraph STORE["Objects and storage"]
        cls["structure classes: include/pycauset/matrix, vector"]
        po["PersistentObject + MemoryMapper: RAM or mapped file"]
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

| Layer | Folder | Owns | Deeper page |
|---|---|---|---|
| Python | `python/pycauset/` | the public names, argument checks, persistence, causal sets on top of the engine | [[internals/Python Internals|Python Internals]] |
| Bindings | `src/bindings.cpp`, `src/bindings/` | the module `pycauset._pycauset`: classes, operators, NumPy import and export | [[internals/Bindings & Dispatch|Bindings & Dispatch]] |
| Entry functions | `src/math/`, `include/pycauset/math/` | one entry per operation: dtype, class, route, result, then the kernel | [[project/protocols/Adding Operations|Adding Operations]] |
| Shared layers | `include/pycauset/core/`, `src/core/`, parts of `src/math/` | the decisions every operation shares (section 2) | section 2 |
| Kernels | `src/compute/cpu/`, `src/compute/ooc/`, `src/order/` | the loops and library calls | [[internals/Compute Architecture|Compute Architecture]], [[internals/Out of Core|Out of Core]], [[internals/Order Layer|Order Layer]] |
| Objects | `include/pycauset/matrix/`, `vector/`, `src/matrix/`, `src/vector/` | one class per structure, every dtype | [[internals/Memory and Data|Memory and Data]], [[project/protocols/Adding Types|Adding Types]] |
| Libraries | `include/pycauset/compute/cpu/Blas.hpp` | OpenBLAS + LAPACKE (ILP64, pinned), Eigen 3.4, Spectra 1.0.1 | `documentation/dev/design/ONE_OPENBLAS.md` |

## 2. The shared layers

Each shared layer decides one thing once, for every operation. An operation that decides the same
thing itself is a second decider; section 4 lists where that still happens.

```mermaid
flowchart LR
    subgraph DT["Dtype layer"]
        prom["PromotionResolver: result and compute dtype"]
        rules["DtypeRules: per-type answers for kernels"]
        vb["ValueBounds: widen integers by range"]
        disp["DTypeDispatch + ClassQuestions: tag to C++ type, no RTTI"]
    end
    subgraph OP["Operator layer"]
        sres["StructureResolver + Pattern: result class from the algebra"]
        fam["families: map, zip, reduce, scan"]
        zent["ZipEntry / EntryPlan: result creation"]
        rdr["value reader Values.hpp, ViewRead, RawRows"]
        acc["access planner Access.hpp"]
        vv["ViewValue.hpp: the view rule"]
    end
    subgraph MEM["Memory plan"]
        gov["MemoryGovernor: OS figures"]
        bud["MemoryBudget: the one room figure, claims"]
        plan["core::Plan: route, claim, placement, write route, residency"]
    end
    subgraph IO["Reads and writes"]
        srows["io::StoredRows: the next stored rows"]
        rroute["ReadRoute: explicit or mapped read"]
        stored["io::Stored + RangeWriter: the sink"]
        wb["WriteBehind: dirty-page budget"]
        dest["Destination: out= and in place"]
    end
    subgraph EV["Evaluation"]
        lazy["LazyRecipe, pending storage"]
        dc["DerivedCache + DerivedAlgebra"]
    end
    subgraph RUN["Threads and long calls"]
        pu["ParallelUtils: pool, ParallelFor"]
        lr["LongRun: Ctrl-C, progress"]
        pool["BufferPool / PoolScratch"]
        trace["DebugTrace: kernel and IO logs"]
    end
    fam --> rdr --> acc --> vv
    zent --> sres
    zent --> plan
    zent --> dest
    fam --> prom
    fam --> rules
    rdr --> srows
    srows --> rroute --> plan
    stored --> plan
    plan --> bud --> gov
    stored --> wb
    pu --> plan
    lr --> plan
    pool --> bud
    lazy --> plan
```

| Layer | What it decides, once | Files | Key entry points | Deeper doc |
|---|---|---|---|---|
| **Dtype: promotion** | every result dtype and the dtype a loop computes in | `core/PromotionResolver.hpp/.cpp` | `promotion::resolve`, `resolve_scalar`, `resolve_power`, `resolve_float`, `resolve_accumulate`, `resolve_compare`, `compute_dtype_for` | [[internals/DType System|DType System]], `documentation/dev/design/TIERS.md` |
| **Dtype: rulebook** | per-type answers inside kernels (kind, wide type, wrapping, complex order, isnan) | `math/DtypeRules.hpp` | `rules::Rules<T>`, `float_dtype`, `int_dtype`, `compute_dtype` | `OPERATOR_LAYER.md` §3.6, `documentation/dev/Dtype Exceptions.md` |
| **Dtype: value bounds** | an integer result widened by its operands' exact range | `math/ValueBounds.hpp/.cpp` | `int_range`, `bounded_int_dtype`, `pending_int_bound`, `widen` | `VALUE_BOUNDS.md` |
| **Dtype: dispatch** | a runtime (structure, dtype) to the concrete class; which pairs exist | `core/DTypeDispatch.hpp`, `core/ClassQuestions.hpp`, `core/Types.hpp` | `visit_dtype`, `visit_matrix`, `make_matrix`, `open_matrix`, `cls::as`, `cls::expect` | [[project/protocols/Adding Types|Adding Types]] |
| **Operator: structure algebra** | the class of f(a), f(a, b), f(a, b, c), a @ b from the operation's declared algebra | `core/StructureResolver.hpp/.cpp`, `src/math/Pattern.hpp` | `resolve_result_structure`, `resolve_product_structure`, `pattern::unary_result`, `class_under` | `OPERATOR_LAYER.md` §3.2-3.3 |
| **Operator: families** | one loop per kind of operation; the operator is a functor | `src/math/MapFamily.hpp`, `ZipFamily.hpp` + `ZipEntry.hpp`, `ReduceFamily.hpp` + `ReduceAccumulators.hpp`, `ScanFamily.hpp` | `map::unary`, `map::run`, `zip::result_class`, `zip::run`, `zip::binary`, `zip::nary`, `reduce::run`, `each_row`, `each_column`, `scan::run` | `OPERATOR_LAYER.md` §3.4, `SCAN_FAMILY.md` |
| **Operator: value reader** | an operand's logical values in the compute type, a row segment or a region at a time | `src/math/Values.hpp`, `Values*.cpp`, `math/ViewRead.hpp`, `src/math/ViewReadKernels.hpp`, `math/RawRows.hpp`, `math/ViewValue.hpp` | `values::Reader<C>`, `read_rows`, `read_diagonal`, `raw_rows`, `view_value` | `OPERATOR_LAYER.md` §3.1 |
| **Operator: access planner** | where packed or transposed storage keeps a logical element, and in which order a region is read | `math/Access.hpp` | `access::layout_of`, `plan`, `read`, `bands` | `ACCESS_PLANNER.md` |
| **Memory: budget** | the one room figure: available less reserve less claims, under the memory limit | `core/MemoryBudget.hpp/.cpp`, `core/MemoryGovernor.hpp/.cpp` | `budget::room`, `fits`, `Claim`, `place_in_ram`, `refuse`, `set_limit` | `MEMORY_PLAN.md` §3.1, `MEMORY_SAFETY.md` |
| **Memory: the plan** | at the entry: the route, its working memory, RAM or file for each new storage, mapped or explicit writes, resident or streamed reads, refusal before work | `core/MemoryPlan.hpp/.cpp`, `math/EntryPlan.hpp`, `src/math/EntryPlan.cpp` | `core::Plan(Cost)`, `route()`, `working()`, `claimed()`, `Plan::place`, `writes`, `of`, `step`, `keep`, `derived_fits`, `entry_plan` | `MEMORY_PLAN.md` §3.2 |
| **Reads** | the next stored rows of an operand: read-ahead, what is let go, explicit (pread / ReadFile) or mapped | `core/StoredRows.hpp`, `src/core/StoredRows.cpp`, `core/ReadRoute.hpp`, `src/core/ReadRoute.cpp`, `core/IOAccelerator.hpp` | `io::StoredRows`, `Cursor`, `walk_of`, `choose_read_route` | `EXPLICIT_READS.md`, `EXPLICIT_IO.md` |
| **Writes** | a result written once: through the mapping when it fits, by the sink's writer threads past it; dirty pages bounded | `core/Stored.hpp`, `src/core/Stored.cpp`, `core/RangeWriter.hpp/.cpp`, `core/WriteBehind.hpp/.cpp`, `core/Destination.hpp/.cpp` | `io::Stored`, `io::write_rows`, `RangeWriter`, `copy_into`, `Destination::take` | `EXPLICIT_IO.md`, [[internals/Out of Core|Out of Core]] |
| **Evaluation** | results deferred where that is smaller and never wrong; whole-matrix results cached on the exact view | `core/LazyRecipe.hpp`, `math/LinearAlgebra.hpp` (recipes), `math/DerivedCache.hpp`, `math/DerivedAlgebra.hpp` | `pending_result`, `lazy_product`, `lazy_zip`, `cached`, `derived_algebra::scalar` | `LAZY.md`, `DERIVED_CACHE.md` |
| **Threads and long calls** | the thread pool (carrying the plan into workers), Ctrl-C and progress, pooled scratch, kernel logs | `core/ParallelUtils.hpp/.cpp`, `core/LongRun.hpp/.cpp`, `core/BufferPool.hpp/.cpp`, `core/DebugTrace.hpp/.cpp` | `ParallelFor`, `run_watched`, `long_run_tick`, `PoolScratch<T>`, `set_last` | `INTERRUPT_RESUME.md`, [[internals/Testing & Benchmarks|Testing & Benchmarks]] |
| **Order layer** | a causal set's order: one relation, three representations, one family kernel per question, exact sums | `include/pycauset/order/`, `src/order/` | `order::relation_of`, `product`, `chain_ranks`, `links`, `intervals`, `materialise` | [[internals/Order Layer|Order Layer]] |

The gates that hold the layers: `tools/check_dispatch.py` (no new dtype switch, class question or
type branch outside the dtype and operator layers; per-file ratchet), `tools/check_memory.py` (no
memory figure, private read or write loop or raw I/O outside core; per-file ratchet),
`tools/check_engine_map.py` (this page), the atlas and its read gate (`tests/atlas`,
`core/ReadGate.hpp`: how often each cell reads its operands).

## 3. An operation end to end

```mermaid
sequenceDiagram
    participant U as user code
    participant P as python api
    participant B as binding
    participant E as entry (src/math)
    participant D as dtype + structure
    participant M as core::Plan
    participant F as family / kernel
    participant R as reader (StoredRows)
    participant W as sink (io::Stored)
    U->>P: A + B, pc.solve(A, b), A @ B
    P->>B: argument checks, _import_operand
    B->>E: Operand, NumPy imported first, run_watched
    E->>E: grid? block::tilewise to leaves
    E->>D: promotion::resolve, ValueBounds, result_class
    E->>M: Cost (result, routes, operands) then Plan
    M-->>E: route, claim, or refusal before any work
    E->>F: result made (ObjectFactory, Destination::take)
    F->>R: next stored rows (explicit or mapped)
    F->>W: result rows (mapped or explicit writes)
    F-->>B: result object of its class
```

1. **Binding** (`bind_matrix.cpp` and the other `bind_*.cpp`): one helper per spelling of an
   operation (`A @ B`, `pc.matmul`, NumPy operands); the other operand is an `Operand`
   (`operand.hpp`); NumPy arrays are imported first (`numpy_import.hpp`). Every engine call runs
   under `run_watched` (`core/LongRun.hpp`).
2. **Entry function** (`src/math`): a block matrix is lowered to its leaves
   (`block::tilewise`, `block::matmul`). The entry resolves the result dtype (`promotion::`,
   value bounds) and class (structure algebra), declares its cost and makes the plan
   (`entry_plan` for the families, `matmul_cost`, `slab_lu_cost`, `lapack_cost`, ... for the
   linear algebra), and creates the result (`ObjectFactory`, or the destination's storage under
   `out=` and `A += x`: `core/Destination.hpp`). A product or element-wise result the planner
   defers returns here with pending storage (section 6, "Evaluation").
3. **Kernel**: a family loop over the value reader, a `cpu::` kernel (BLAS, LAPACK, exact
   integer paths, popcount), an out-of-core kernel (`ooc::`), or an order-layer family. It reads
   its operands through the stored-rows source or the mapping, writes through the sink or the
   mapping, and records its tag in the kernel log (`DebugTrace`), which the atlas reads.
4. **Result**: the Python object of its structure class.

Where each kind of operation goes from there is section 5.

## 4. Adoption: which routines go through which layer

Read from the code on r2 (2026-12-24). "yes": the layer decides it; "part": the routine uses the
layer but decides part of the same thing itself (the note says what); "no": the routine decides
it itself; "n/a": the question does not arise. The generated wiring (section 8) is the
machine-checked half of this table: it says who calls a layer, not how much of the decision they
leave to it.

Columns: **Dtype** (result dtype from the promotion table and dispatch through the dtype layer),
**Class** (result class from the structure algebra), **Kernel** (family or own loop), **Reads**
(the stored-rows source / value reader, or the mapping), **Plan** (a `core::Plan` with a Cost at
the entry), **Sizes** (pass, panel or band sizes from the plan's working memory, or the routine's
own constants), **Writes** (the sink, or the mapping).

### Element-wise, reductions, scans, shapes

| Routine (entry, file) | Dtype | Class | Kernel | Reads | Plan | Sizes | Writes |
|---|---|---|---|---|---|---|---|
| `+ - * /` (`elementwise_entry`, Elementwise.cpp) | part: bit-closure int8 / int32 ladder and `same_storage` ladder local | part: shortcuts before `result_class` (`identity_pair`, `try_bit_closure`, `try_view_closure`, `rule_structure`, NaN patch) | zip | reader | yes (`zip::run`) | own (64 MB bands via `access::bands`) | sink |
| lazy `+ - *` (`lazy_zip`) | yes + bounds | part: own eligibility | recipe | `make_rows` | via operands | n/a | pending |
| comparisons (Compare.cpp) | part: compute dtype narrowed locally (`value_dtype`) | part: `cast_cells`, `negated` shortcuts | zip | reader | yes | own | sink |
| bitwise `& \| ^ ~` (Bitwise.cpp) | yes | yes | zip | reader | yes | own | sink |
| binary functions `// % fmod << >> ** max min hypot ...` (BinaryFunctions.cpp) | part: own `result_dtype` table; `int_range` pre-pass | yes | zip | reader | yes | own | sink |
| `where`, `clip` with matrix bounds (Select.cpp) | part: `common_dtype` local | part: algebra assembled locally | zip (`nary`) | reader | yes | own | sink |
| element-wise math (`unary_math`, ElementwiseMath.cpp, ...Transcendental, ...Predicates, ...Params) | yes (local: `real_of_complex`, angle of bool) | yes (local: `imag` of real is dense) | map | reader | yes (`map::run`) | own (min(64 MB, total / 32)) | sink |
| powers (`scalar_power`) | yes + bounds | yes | map | reader | yes | own | sink |
| `A op s` (`scalar_op`, ScalarOps.cpp) | yes + bounds; storage tier still makes a widened copy | part: local `algebra_of`, bool diagonal row path | map | reader | yes | own | sink |
| negate (ScalarOps.cpp) | part: local bounds, `int_range` pre-pass | part: float result is a view | map / view | reader | yes | own | sink |
| `astype` (`convert`, Conversions.cpp) | given | yes (`map::into`) | map; `pack_as` own | reader; `pack_as` own | yes; `pack_as` no | own | sink (`copy_into`) |
| whole reductions `sum prod min max any all count` (Reductions.cpp) | yes (`reduce_compute`) | n/a | reduce | reader + StoredRows | yes | own (4 / 64 MB pieces) | n/a |
| trace and `sum` of a pending product (`sum_of_product_blocks`) | yes | n/a | own blocks | reader | own Plan | part: scratch count from the claim, blocks constant | n/a |
| axis reductions (ReductionsAxis.cpp, ReductionsAxisOrder.cpp) | yes (per accumulator) | n/a | reduce (`each_row`, `each_column`) | reader | yes | own | small result |
| `var`, `std` | composed in Python over `sq_deviations` | n/a | reduce | reader | yes | own | n/a |
| `argmax`, `argmin` | yes | n/a | reduce (`ArgOf`) | reader | yes | own | n/a |
| scans `cumsum cumprod` (Scans.cpp) | yes | yes | scan | reader | yes | own (4 MB bands) | sink |
| gathers, scatters, indexing (Gather.cpp) | a's dtype | no: always dense | own loops | own: row reader, `access::Layout`, StoredRows | gathers yes, scatters no | part: transposed bands from a private `Plan::step` copy of `access::bands` | sink |
| `ravel reshape triu tril flip` (Gather.cpp) | a's dtype | no: dense | own | row reader | yes | own | sink |
| `concatenate stack block` (Python `shapes.py`) | grid rule | grid | `BlockMatrix` | n/a | no | n/a | n/a |
| structure checks (StructureChecks.cpp) | yes | n/a | own mirror loop | reader | no | own | n/a |
| `kron`, `outer` (Kron.cpp) | part: own `kron_dtype`, `int_range` pre-pass | no: dense | own `kron_rows` | `read_rows` | **no** | own (2^16 tiles) | **mapping, unaccounted** |
| `dot`, `cross`, norms (VectorProducts.cpp) | yes + local fast paths | n/a | own / matmul | whole `read_rows` into a vector | no | n/a | n/a |
| `diagonal` (VectorOps.cpp) | local | no | own | `read_diagonal` | no | n/a | n/a |

### Products, solvers, decompositions, eigen

| Routine (entry, file) | Plan | Sizes | Reads | Writes | Notes |
|---|---|---|---|---|---|
| dense `A @ B`, RAM route (`product_now`, LinearAlgebra.cpp) | yes (`matmul_cost`) | own: `gemm_grid` from shape (bit-identical values by design); the plan predicts passes from the same grid | mapping | mapping, write-behind accounted (private writer) | |
| dense `A @ B`, tiled route (`ooc::tiled_gemm`) | yes, `passes_at` | **part**: held strip from the plan (`tiled_work`); streamed strip fixed at min(64 MB, work / 4) | StoredRows, mapped route only | mapping, private writer | |
| thin products (`panel_gemm`, `product_panels`) | yes (`ooc.panel_product`) | own: `kPanelBytes` (by design: values depend on shape only) | StoredRows explicit | mapping / sink | route chosen by shape beside the plan |
| integer products (`int_product_panels`) | yes | yes (`working()`) | reader | sink | the cleanest adopter |
| integer split DGEMM (CpuMatmul.cpp) | under the matmul plan | own | mapping | mapping | |
| causal `C @ C` (`bit_triangular_kernel`) | **no** (runs before the plan) | own (256 chunks) | access planner rows, mapping | mapping, unaccounted | |
| triangular products (`triangular_kernel`) | no | own | access planner | mapping | |
| sum of products (`dense_product_sum`) | per term, **after** the result is made | as matmul | mapping | mapping | breaks "plan before first allocation" |
| lazy products (`lazy_product`, `plan_lazy_product`) | at realization | n/a | recipe | pending | `ProductPlan` is not `core::Plan` |
| `A @ v`, `v @ A` (`matrix_vector_multiply`, MatVec.cpp) | yes (`matvec_cost`) | **own**: 16 / 64 MB pieces in the kernels; the plan's claim is not read back, and StoredRows claims its own buffer beside it | StoredRows + ReadRoute | RAM vector | |
| block products for eigensolvers (`matrix_block_multiply`) | under the Krylov plan | own: width 4, or 16 from 8 GB | panel product (dense); integer rows by a `read_rows` loop, mapped | caller's buffer | |
| `lu`, `lu_factor`, `cholesky`, `det`, `slogdet` (Decompositions.cpp, `ooc::slab_lu_factor`, `slab_cholesky`) | yes (`slab_lu_cost`, `slab_cholesky_cost`) | **part**: slab group from `plan.claimed()` (0 in a nested plan, so one group); slab width 256 MiB and reader blocks constant | A by the reader; F by the slab `Loader` (own read path) | mapping, private writer | the route label comes from `is_file_backed()`, not the plan's route |
| `solve`, `inv`, `lu_solve`, `cho_solve` past RAM (`solve_by_chunks`) | yes (`slab_solve_cost`, declares 1 + blocks passes) | **no**: column blocks `slab_columns(n, nrhs)` and row chunks from `kPanelBytes`; no work input, so `inv` cannot trade room for passes | Loader | mapping, private writer | slab or LAPACK chosen by `ooc::slabbed()` (shape) beside the plan |
| triangular `solve`, triangular `inv` (?trsm, ?trtri) | **no** | own 512-wide blocks | mapping | mapping | |
| `qr`, `svd`, `eig`, `eigh`, `eigvals`, `lstsq`, `pinv`, dense `solve` in RAM (CpuLinalg.cpp) | yes (`lapack_cost`, `ram.lapack`) | n/a (in RAM or refused) | `convert` + copy | sink (`io::write_rows`) | scratch is `std::vector` (whole-matrix copies inside the claim) |
| top-k eigen, block Krylov-Schur (`eig_topk`, `block_krylov_schur`) | yes (`krylov_cost`) | own: basis size and block width; the route's passes field is a fixed 1.0 | block products | basis through the mapping, unaccounted | Arnoldi or block chosen by `Plan::of` |
| top-k eigen, Spectra Arnoldi (CpuIterative.cpp) | **no** (basis in Eigen, unplanned) | Spectra's | block products, width 1 | Eigen | |
| dense skew eigensolvers (`skew_hermitian_solve`) | yes | n/a | `std::vector` copy | columns | raw `LAPACKE_zheevd`, no `cpu::blocking` (no estimate) |
| `expm`, `sqrtm`, `logm` (MatrixFunctions.cpp, CpuMatrixFunctions.cpp) | yes (`lapack_cost`) | own: `panel_count` duplicates `gemm_grid` with another constant | `convert` | direct copy, mapping, unaccounted | |

### Order layer, persistence, grids

| Routine | Plan | Sizes | Reads | Writes | Dtype |
|---|---|---|---|---|---|
| products family (`order::product`, Products.cpp) | yes (`order.rows_pass`) | part: waves from `working()`, want a constant 1 or 4 GiB | `pass()` (StoredRows for files), resident, chart, sparse | caller's buffer | output type from the caller |
| counts, ranks, reduction, sweeps | no | own | tiles | `std::vector` | local (int64, uint32) |
| intervals (Intervals.cpp) | **no**: an n^2 / 16-byte column copy undeclared to any plan | own | cursor | vectors, Edges | local |
| restriction, closure, percolation, materialise | no | own (256 parts by bytes) | cursor / pass | sink (`io::Stored`) | bits |
| route planner (`relation_of`, RelationMatrix.cpp) | `Plan::derived_fits` only | `kPaysFromPasses = 4` | n/a | `build_planned` | n/a |
| `save` payload (`_write_payload`, bind_persistence.cpp) | **no** | own | StoredRows cursor + `choose_read_route` | sink into a section | n/a |
| `save` of a pending result (`_save_pending`) | yes (`entry_plan("save")`) | n/a | recipe | section via Destination | n/a |
| NumPy export (`numpy_export_guard.hpp`) | `Plan::require_export` | n/a | typed reader | ndarray | NumPy table |
| `BlockMatrix` operations (BlockOps.cpp) | each leaf's entry | leaf's | `cut`, `tile_of` | leaf's | shared rules |

### What the table says, in short

- **The dtype and operator layers are adopted for the element-wise families**, with local
  shortcuts before the shared step in `+ - * /`, comparisons and scalar ops. Gathers, shapes and
  `kron` decide their class (always dense) and partly their dtype themselves.
- **Nearly every routine makes a plan, but few take their sizes from it.** The plan's working
  memory sizes the tiled GEMM's held strip, the slab group, the integer panels, the order
  layer's waves and the bands of `access::bands`. Everything else sizes its passes from
  constants (4, 16, 64 MB, 256 MiB). For panels whose sizes change float values this is by
  design (values depend on shape and dtype only); for slab solves, matvec claims and the Krylov
  basis it is not.
- **The sink is used by the families, the LAPACK outputs, the integer panels and the order
  layer's writers.** The GEMM, the slab LU and solves, `kron`, `C @ C`, matrix functions and the
  Krylov basis still write through the mapping (`write.private` in section 8 lists those that at
  least report to the write-behind).
- **No plan** for `kron`, `dot`, `C @ C`, triangular products, triangular solve and inverse,
  Spectra's basis, intervals' column copy and the save payload.

## 5. The subsystems

### 5.1 Operator layer: from an entry to a family loop

```mermaid
flowchart TB
    entry["entry: elementwise_entry, compare, bitwise_op, binary_function, unary_math, scalar_op, convert, accumulate, reduce entries"]
    entry --> tile["block::tilewise (grids, per leaf)"]
    entry --> prom["promotion::resolve* / compute_dtype_for"]
    entry --> vb["ValueBounds: int_range, bounded_int_dtype"]
    entry --> rc["zip::result_class / pattern::unary_result"]
    rc --> sr["structure::resolve_result_structure (BinaryAlgebra)"]
    entry --> lazyz["lazy_zip / lazy_abs / lazy_cast: pending_result"]
    entry --> zrun["zip::run / map::run / scan::run / reduce::run"]
    zrun --> ep["entry_plan (core::Plan)"]
    zrun --> dst["Destination::take or ObjectFactory"]
    zrun --> kern["zip::binary / nary, map loop, reduce accumulators, scan steps"]
    kern --> rd["values::Reader: segment, rows, block, piece, bit_run"]
    rd --> ap["access::plan / layout_of / bands"]
    rd --> raw["RawRows: stored values in bulk"]
    rd --> vv["ViewValue: scale, transpose, conjugate"]
    rd --> srows["io::StoredRows for files"]
    kern --> out["io::Stored: the result's rows"]
```

The family is chosen by the shape of the question (Adding Operations, "Pick the family"): map for
f(a), zip for f(a, b) and N operands, reduce for one value per matrix or line, scan for a running
value along a line. A lines family for sort and argsort is designed (`LINES_FAMILY.md`) and not
built. The per-dtype units `Values{Int,UInt,Real,Complex}.cpp` instantiate the reader
([[internals/Build System|Build System]]).

### 5.2 Memory and I/O: who decides where bytes live

```mermaid
flowchart TB
    os["OS: available RAM, commit, cgroup, pressure"] --> gov["MemoryGovernor"]
    gov --> bud["MemoryBudget: room, claims, limit, refusal text"]
    bud --> plan["core::Plan (entry): route, claim, bound"]
    plan --> place["Plan::place: RAM or file"]
    plan --> writes["Plan::writes: Mapped or Explicit"]
    plan --> of["Plan::of: Resident or Streamed"]
    plan --> step["Plan::step: a step's band claim"]
    place --> po["PersistentObject::initialize_storage"]
    po --> mm["MemoryMapper: heap or mapped file, copy on write, pending, sections"]
    writes --> mm
    mm --> rw["RangeWriter: 4 writer threads, stripes"]
    stored["io::Stored: the one writer per storage per call"] --> rw
    of --> rr["ReadRoute: pread / ReadFile or mapping"]
    srows["io::StoredRows: next rows, read-ahead, let go"] --> rr
    srows --> ioa["IOAccelerator: read hints"]
    mm --> wb["WriteBehind: dirty-page budget, flush, throttle"]
    rw --> wb
    pool["BufferPool / PoolScratch"] --> bud
    pu["ParallelUtils: plan carried to workers (OnWorker)"] --> plan
    lr["LongRun: watched steps carry the plan"] --> plan
    gate["ReadGate (tests): counts reads"] --> of
```

- Code outside `core/` never reads a memory figure; it asks the plan (`tools/check_memory.py`).
- Objects are placed once, at creation, and never moved (kernels hold raw pointers into storage).
- Layering note: `Stored.hpp` and `StoredRows.hpp` sit in `core/` but include `math/Access.hpp`
  and `math/DtypeRules.hpp`, and `Destination.cpp` includes `matrix/BlockMatrix.hpp`: core
  depends upward on math there.
- Details: [[internals/Memory and Data|Memory and Data]], [[internals/Out of Core|Out of Core]],
  [[internals/Storage Semantics|Storage Semantics]], `MEMORY_PLAN.md`, `EXPLICIT_IO.md`.

### 5.3 Products and solvers

```mermaid
flowchart TB
    mm["dispatch_matmul (LinearAlgebra.cpp)"] --> lazy["lazy_product: pending, ProductRecipe"]
    mm --> now["product_now: Plan(matmul_cost)"]
    now --> cmm["cpu::matmul (CpuMatmul.cpp)"]
    cmm --> gw["gemm_watched: gemm_grid panels"]
    gw --> tg["ooc::tiled_gemm (TiledGemm)"]
    gw --> pg["ooc::panel_gemm (PanelProduct)"]
    cmm --> bit["bit_triangular_kernel: C @ C"]
    now --> ipp["cpu::int_product_panels (CpuProductPanels)"]
    mv["matrix_vector_multiply (MatVec.cpp): Plan(matvec_cost)"] --> dg["cpu::dense_gemv: panel_gemm"]
    mv --> pk["cpu::packed_gemv (CpuMatvecPacked)"]
    mv --> half["half_matvec_rows (CpuMatvecHalf)"]
    mv --> obit["order::product, closure_product"]
    sol["solve, inverse, lu, cholesky, det (Decompositions.cpp, Determinant.cpp)"] --> slab["ooc::slab_lu_factor, slab_cholesky, solve_by_chunks (SlabLu)"]
    slab --> luf["LuFactor.hpp: ?getrf-style panels, ?trsm, ?gemm"]
    sol --> lap["cpu:: LAPACK kernels (CpuLinalg.cpp): Plan(lapack_cost)"]
    eig["eig_topk (CpuIterative.cpp)"] --> bk["block_krylov_schur (CpuBlockKrylov.cpp)"]
    eig --> spec["Spectra GenEigsSolver"]
    bk --> mbm["matrix_block_multiply (MatVec.cpp)"]
    spec --> mbm
    mf["expm, sqrtm, logm (MatrixFunctions.cpp)"] --> cmf["CpuMatrixFunctions.cpp: Pade, Schur"]
    lap --> blas["Blas.hpp: OpenBLAS / LAPACKE, cpu::blocking + WorkEstimate"]
    luf --> blas
    tg --> blas
    pg --> blas
```

Details: [[internals/Compute Architecture|Compute Architecture]] (the kernel files),
[[internals/Algorithms|Algorithms]] (the solvers), [[internals/Out of Core|Out of Core]] (tiled
GEMM, panels, slabs), `EIGEN_PAST_RAM.md`, `BLOCK_EIGENSOLVER.md`.

### 5.4 Order layer: causal sets

```mermaid
flowchart LR
    spr["Sprinkler + spaces (causet/): MinkowskiDiamond, ConformalDiamond, DominanceCube"] --> pts["EmbeddedPoints"]
    mat["a bool matrix"] --> sb["StoredBits"]
    syn["synthetic orders"] --> ed["Edges"]
    pts --> rel["Relation: tiles (BitRows), RowPass, RowCursor, capabilities"]
    sb --> rel
    ed --> rel
    rel --> fams["families: Products, Counts, Ranks, Reduction, Intervals, Restriction, Closure, Materialise, Sweeps"]
    rm["RelationMatrix: TriangularMatrix bool over pending storage; relation_of picks the route"] --> rel
    fams --> res["bits (sink), Edges, counts, caller's buffer"]
    callers["engine callers: CpuSolverMatvec bit_matvec, CpuBlockKrylov, MatVec, Reductions, CausalMatrix.cpp, Decompositions"] --> rm
```

The planner picks a representation by cost only because every route gives the same answer (exact
families). The order layer takes no dtype inside; the callers lift and lower at its edge.
Details: [[internals/Order Layer|Order Layer]].

### 5.5 Python and bindings

```mermaid
flowchart LR
    init["__init__.py facade"] --> apim["api/: arithmetic, binary, elementwise, ufuncs, reductions, shapes, indexing, inplace, construct, linalg, eigen, io, settings, plots, build, methods"]
    apim --> ops["ops.py: matmul, solve, eig glue, _import_operand"]
    apim --> mat["matrix_api.py, coercion.py, dtypes.py"]
    apim --> per["persistence.py, stored.py, container.py"]
    ops --> nat["_pycauset (bindings)"]
    mat --> nat
    per --> nat
    cs["causet.py CausalSet"] --> nat
    sp["spacetime.py"] --> nat
    synth["synthetic.py"] --> nat
    ctx["context.py: loads the module, io_observer"] --> nat
    names["operation_names.py"] --> lrun["_operation_enter / exit: LongRun progress names"]
```

`methods.install()` patches the native classes at import (`__array__` through the export guard,
`__array_ufunc__`, pickling, `.dtype`, `save`, ndarray-style methods). Details:
[[internals/Python Internals|Python Internals]], [[internals/Bindings & Dispatch|Bindings & Dispatch]].

### 5.6 Persistence

```mermaid
flowchart LR
    save["pc.save: persistence.save"] --> sf["stored.stored_form"]
    sf --> wp["_write_payload: StoredRows read, io::Stored into a section"]
    sf --> sp["_save_pending: entry_plan(save), the recipe into the section"]
    wp --> cont["container.py: header slots, metadata block"]
    sp --> cont
    cont --> fs["fsync + replace"]
    load["pc.load"] --> slot["container: active slot, typed metadata"]
    slot --> os["stored.open_stored: _open_storage, open_matrix"]
    os --> mmap["MemoryMapper: copy-on-write mapping"]
```

Details: [[internals/PyCauset Container Format|Container Format]],
[[internals/Storage Semantics|Storage Semantics]], [[internals/Block Matrices|Block Matrices]]
(a grid saves one section per leaf).

## 6. How it works, in prose

### Object model

Every matrix and vector is a `PersistentObject`: it owns its bytes through a shared
`MemoryMapper` (RAM or a memory-mapped file) and carries **view metadata**: a complex
scale, transposition, conjugation and, for windows, row / column offsets into a larger
storage. Transposing, conjugating, scaling and slicing change only metadata (O(1)).

The class is the structure: `DenseMatrix`, `TriangularMatrix` (strictly upper or with a
diagonal; bit-packed for `bool`: the causal matrix), `SymmetricMatrix` (one template for the four
packed kinds `SymmetricMatrix`, `AntiSymmetricMatrix`, `HermitianMatrix`, `SkewHermitianMatrix`),
`DiagonalMatrix`, `IdentityMatrix` (no storage), `DenseVector`, `BlockMatrix` (a grid of leaves).
One Python class per structure, each for all 14 dtypes (`DataType` and `Structure` in
`core/Types.hpp`). There is no flag or assertion store: what an operation may exploit is what the
class guarantees. A class is named by its tag (structure, dtype) and whether it is a view over a
causal matrix's bits (`MatrixBase::as_bit_view`): code asks which class it holds through
`core/ClassQuestions.hpp` (`cls::as`, `cls::expect`), and `visit_matrix` dispatches on the tag
(section 9 lists the RTTI that remains).

**Views are values.** Storage is shared copy-on-write: the first write to an object whose
storage another object (or a loaded snapshot file) shares gives the writer its own copy
(`ensure_unique`). A write never shows through to another object, unlike NumPy's views.

**One definition of view semantics:** `include/pycauset/math/ViewValue.hpp`. Every reader uses
it; the value reader gives a kernel an operand's logical values in its compute type, the access
planner says where packed and transposed storage keeps each logical element, and `RawRows.hpp`
copies stored values out in bulk before the view rule is applied per element.

### Evaluation: eager results, lazy where it pays

Results are computed when the operation runs, except where a lazy form is smaller or cheaper
and never wrong (the user's view: [[guides/Lazy Evaluation|Lazy Evaluation]]; design:
`documentation/dev/design/LAZY.md`):

- **Views** (O(1)): a factor (`k * A`, `-A`), transposition, conjugation and slices share
  `A`'s storage and are read by the view rule.
- **Bit views of a causal matrix:** `C + C.T` and `C - C.T` are a `BitClosureMatrix` reading
  `C`'s bits (`BitClosure<int8_t>`, int16 / int32 when an integer factor widens it,
  `BitClosure<double>` for a real scalar times or divided by one; symmetric / antisymmetric
  structure), and `k * C` is a `BitScaledMatrix<T>` (int8 / int16 / int32 by k's value bounds,
  or float64; triangular). Both are `BitView`s (materialization, the derived-cache key);
  matrix-vector products and eigensolvers use the bits directly, anything else writes the
  result out first.
- **Deferred products** (`plan_lazy_product`, `lazy_product` in `LinearAlgebra.cpp`): `A @ B`
  of dense float32 / float64 / complex64 / complex128 matrices, and the path count `C @ C` of
  a causal matrix, from 16 x 16 and 65,536 elements, return at once an object of the eager
  result's class and dtype whose storage is pending (`MemoryMapper::pending`: a producer and a
  `ProductRecipe` holding the operands). The first read of its elements runs the eager product
  once. Matrix-vector products, `sum` and `trace` read the recipe instead (`A (B x)`,
  `(1^T A)(B 1)`, `sum(A * B^T)`), and a pending product times a narrow operand is reordered
  when that costs fewer multiply-adds (`reordered_product`). `diagonal`, a step-1 window or an
  element are computed from the operands with the product left pending
  (`pending_product_diagonal`, `pending_product_window`, `pending_product_element`), floats
  from the blocks of the eager product's grid (`ooc::gemm_grid`), so the values are its own bit
  for bit. Recipes nest to depth 8; deeper trees are computed.
- **Deferred element-wise results** (`lazy_zip` in `Elementwise.cpp`, `lazy_abs` in
  `ElementwiseMath.cpp`, `lazy_cast` in `Conversions.cpp`): `A + B`, `A - B`, `A * B` of two
  whole operands of one class, `abs(A)` of float32 / float64, and `A.astype(dt)` into a float or
  complex dtype return the eager class over pending storage with an `ElementwiseRecipe`; not
  while a destination is open (`A += B`). Both deferred kinds share `pending_result`
  (`LinearAlgebraShared.hpp`). Where the operands share the result's storage
  (`elementwise_rows`), a routine reading by panels takes each panel's bytes from `make_rows`
  instead (`cpu::rows_gemv`, `packed_t`, `reduce::run_rows`), each operand read once and nothing
  written.

The engine's switch is `lazy_enabled()` (`pc._native._set_lazy(False)` turns the bit views,
the deferred products and integer factor views off). The test suites run both ways:
`tests/conftest.py` reads `PYCAUSET_LAZY` and sets the switch; the engine itself does not read it.

### Destinations

Under `A += x` or `out=` (`_internal/api/inplace.py`) the call has a destination
(`core/Destination.hpp`): a family's result is the destination's own storage when its class,
dtype and shape are the result's, and otherwise the destination takes the result's storage. A
product's dense kernel result is one too (its operand copies never are: `Destination::Aside`), and
so is a pending product's payload section when `save` computes it into its file. A lazy result
computed inside another call is never that call's, nor is an operand's preparation. A packed bool
result is written word for word into the destination only when every operand is bits in the
result's own layout.

### Storage

A new object lives in RAM while it fits the memory budget (`core::Plan::place`, the one
placement call: the operation's plan, carried into the pool's workers, then
`budget::place_in_ram`): the `MemoryGovernor`'s free-memory figure less the reserve and the
working memory running calls have claimed, and at most the memory limit
(`pc.set_memory_limit`) less the process's private memory. Otherwise it goes to a temporary file
in the backing directory; objects below 1 MiB always stay in RAM. The same plan decides how a
new file is written (`Plan::writes`: through the mapping while it fits, by the sink's explicit
writes past it) and whether each storage the call reads stays resident or is streamed
(`Plan::of`), once per call. Under `pc.set_memory_limit` the limit counts the whole process; a
refusal says so, and how much of the process is PyCauset's storage and scratch (`budget::refuse`).
`storage="disk"` and `max_in_ram_bytes` are a per-thread placement request
(`budget::set_thread_request`). A temporary file goes with its storage's last owner. `pc.save`
writes a single-file `.pycauset` container ([[internals/PyCauset Container Format|Container Format]]);
`pc.load` memory-maps the payload copy-on-write, so the file is never modified.

### Long calls

Every engine call is run by the bindings under `run_watched` (`core/LongRun.hpp`): it polls
Ctrl-C, sets the stop flag that loops (`ParallelFor` pieces) and panelled BLAS calls read, and
draws the progress line after 5 s, named by the outermost `core::OperationName`
(`_internal/operation_names.py` names every public function). A blocking step of 0.5 s or more
(a single LAPACK routine) runs on its own thread while the calling thread watches it;
`compute/cpu/WorkEstimate` estimates its time from per-routine factors it learns from each call.

### Verification

NumPy is the oracle, never a backend. `tests/atlas` enumerates every operation x dtype x
structure x view x storage against NumPy (`documentation/dev/atlas/ATLAS.md`), and its read gate
(`tests/atlas/reads.py`, `core/ReadGate.hpp`) counts how many times each O(n^2) cell reads its
operands' storage; `tests/engine` holds the subject suites and the regression tests of fixed
bugs; the code in README.md, the guides and the API pages runs (`test_doc_snippets.py`).
[[internals/Testing & Benchmarks|Testing & Benchmarks]].

## 7. The file index

Every source file, by folder. The check fails on a file missing here.

### Repository

| Path | Contents |
|---|---|
| `python/pycauset/` | the Python package (section 5.5) |
| `include/pycauset/`, `src/` | the C++ engine, one folder per subsystem, headers in `include/` with the same layout |
| `tests/engine/`, `tests/atlas/`, `tests/blockmatrix/`, `tests/*.cpp` | the engine suite, the atlas (every op x dtype x structure x view; timing; read gate), block matrices, C++ unit tests |
| `benchmarks/` | speed scripts and the benchmark database (`benchmarks/db`; `BENCHMARKS.md`) |
| `demos/` | short runnable examples |
| `documentation/` | this site (mkdocs); `documentation/dev/` (not on the site): the plans, the bug catalog, design records, the atlas tables |
| `experimental/` | parked code (CUDA, physics): not built, tested or documented with the package |
| `tools/` | build and release scripts, the stub and API-page generators, the gates (`check_dispatch.py`, `check_memory.py`, `check_engine_map.py`, `check_pr_rules.py`, `check_dead_code.py`, `check_docs_style.py`, `check_isa.py`), the Windows sampler |

### include/pycauset/core and src/core: the shared layers

| File | What it is |
|---|---|
| `Types.hpp` | `DataType`, `Structure`, the enums every layer shares |
| `MatrixTraits.hpp` | compile-time traits of element types |
| `PromotionResolver.hpp` / `PromotionResolver.cpp` | the promotion table: result and compute dtypes |
| `StructureResolver.hpp` / `StructureResolver.cpp` | the class of an element-wise or product result from the algebra |
| `DTypeDispatch.hpp` | runtime (structure, dtype) to the concrete class; `visit_dtype`, `visit_matrix`, `make_matrix`, `open_matrix` |
| `ClassQuestions.hpp` | "which class is this operand?", tag-checked, no RTTI |
| `ScalarArg.hpp`, `ScalarUtils.hpp` | a scalar operand and its value as complex128 |
| `Float16.hpp`, `Int128.hpp` | float16 conversions; 128-bit integers (never `__int128`) |
| `Errors.hpp` | the engine's exceptions (dtype not taken, storage errors) |
| `PersistentObject.hpp` / `PersistentObject.cpp` | base of every object: storage, view metadata, copy on write, placement |
| `MemoryMapper.hpp` / `MemoryMapper.cpp` | one storage: heap or mapped file, sections, pending storage, version and cache slots, the closer thread |
| `ObjectFactory.hpp` / `ObjectFactory.cpp` | builds the class for a (dtype, structure); storage sizes |
| `MemoryGovernor.hpp` / `MemoryGovernor.cpp` | the OS figures: available RAM, commit, cgroup, pressure, reserve |
| `MemoryBudget.hpp` / `MemoryBudget.cpp` | the one room figure, claims, give-back, refusal text |
| `MemoryPlan.hpp` / `MemoryPlan.cpp` | `core::Plan`: route, claim, placement, write route, residency, steps |
| `RangeWriter.hpp` / `RangeWriter.cpp` | the sink's writer: mapped or explicit writes, writer threads, stripes |
| `Stored.hpp` / `Stored.cpp` | `io::Stored`: the one writer object per storage per call |
| `StoredRows.hpp` / `StoredRows.cpp` | `io::StoredRows`: the one source of the next stored rows |
| `ReadRoute.hpp` / `ReadRoute.cpp` | explicit or mapped reads per operand per call; the cursor |
| `ReadGate.hpp` / `ReadGate.cpp` | test-only: counts how often an operation reads its operands' pages |
| `AccessCounter.hpp` | counts per-element virtual calls (the atlas's "generic" class) |
| `WriteBehind.hpp` / `WriteBehind.cpp` | dirty-page budget, flush and throttle of writers through a mapping |
| `IOAccelerator.hpp` / `IOAccelerator.cpp` | OS read hints (`MADV_WILLNEED`, `PrefetchVirtualMemory`) |
| `PageRange.hpp` | page-aligned ranges |
| `BufferPool.hpp` / `BufferPool.cpp` | the pool of freed RAM blocks; `PoolScratch<T>` |
| `Destination.hpp` / `Destination.cpp` | `out=` and in-place results |
| `LazyRecipe.hpp` | the recipe interface of pending storage |
| `LongRun.hpp` / `LongRun.cpp` | Ctrl-C, progress line, watched steps |
| `ParallelUtils.hpp` / `ParallelUtils.cpp` | the thread pool, `ParallelFor`, the plan carried into workers |
| `DebugTrace.hpp` / `DebugTrace.cpp` | kernel and IO traces, debug events |
| `Targets.hpp` | the elements a block write selects |
| `StorageUtils.hpp` / `StorageUtils.cpp` | UTF-8 paths, backing directory, temporary names |
| `ProcessState.cpp` | process-wide switches and counters (one copy per binary) |

### include/pycauset/math and src/math: entries, the operator layer, the dtype rules

| File | What it is |
|---|---|
| `DtypeRules.hpp` | the dtype rulebook for kernels |
| `ValueBounds.hpp` / `ValueBounds.cpp` | integer results widened by value range |
| `Pattern.hpp` | unary structure algebra (`unary_result`, `StructuralRule`) |
| `EntryPlan.hpp` / `EntryPlan.cpp` | the plan every family entry makes |
| `Values.hpp`, `ValuesInt.cpp`, `ValuesUInt.cpp`, `ValuesReal.cpp`, `ValuesComplex.cpp` | the value reader and its per-dtype units |
| `ViewValue.hpp` | the view rule |
| `ViewRead.hpp`, `ViewReadKernels.hpp` | typed readers of whole rows and the diagonal |
| `RawRows.hpp` | bulk reads of stored values from packed storage |
| `Access.hpp` | the access planner |
| `MapFamily.hpp` | the map family |
| `ZipFamily.hpp`, `ZipEntry.hpp` | the zip family and the steps every two-operand entry shares |
| `ZipArithmetic.hpp` / `ZipArithmetic.cpp`, `ZipBitwise.cpp`, `ZipCompare.cpp`, `ZipDivision.cpp`, `ZipExtremum.cpp`, `ZipFloatFunctions.cpp`, `ZipShiftPower.cpp` | the zip family's operators by group |
| `Extremum.hpp`, `PowerValues.hpp` | per-element max / min and power, shared by families |
| `ReduceFamily.hpp`, `ReduceAccumulators.hpp` | the reduce family and its accumulators |
| `ScanFamily.hpp` | the scan family |
| `Scans.hpp` / `Scans.cpp` | cumsum, cumprod and their nan forms |
| `ExactSum.hpp` | exact sums (the order layer's domains) |
| `DerivedCache.hpp`, `DerivedAlgebra.hpp` | the derived-value cache and deriving one view's value from another's |
| `LinearAlgebra.hpp` / `LinearAlgebra.cpp`, `LinearAlgebraShared.hpp` | matrix products, deferred products and their recipes; helpers shared by the product units |
| `Elementwise.cpp` | `+ - * /` of two matrices: rules, lazy results, then the zip family |
| `ElementwiseMath.hpp` / `ElementwiseMath.cpp`, `ElementwiseTranscendental.cpp`, `ElementwisePredicates.cpp`, `ElementwiseParams.cpp` | element-wise math on the map family |
| `BinaryFunctions.hpp` / `BinaryFunctions.cpp` | functions of two operands beyond `+ - * /` |
| `Bitwise.hpp` / `Bitwise.cpp` | `& \| ^ ~` |
| `Compare.hpp` / `Compare.cpp` | the six comparisons |
| `Select.cpp` | `where`, `clip` with matrix bounds (zip `nary`) |
| `ScalarOps.hpp` / `ScalarOps.cpp`, `ScalarOpsDetail.hpp` | `A op s` and negation |
| `Conversions.cpp` | `convert`, `astype`, `write_out`, `pack_as`, `diagonal_from_vector` |
| `Reductions.hpp` / `Reductions.cpp`, `ReductionsAxis.cpp`, `ReductionsAxisOrder.cpp` | whole and axis reductions |
| `Gather.hpp` / `Gather.cpp` | indexing gathers and scatters, reshape, ravel, triu, tril, flip |
| `MatVec.cpp` | matrix-vector, vector-matrix, outer and block products |
| `VectorProducts.cpp` | dot, cross, norms |
| `VectorOps.hpp` / `VectorOps.cpp` | vector arithmetic through the matrix machinery; `diagonal` |
| `Kron.cpp` | `kron`, `outer` |
| `Decompositions.cpp` | solve, inverse, factorizations, eigen problems, norms, rank, pinv |
| `Determinant.hpp` / `Determinant.cpp` | det, slogdet |
| `MatrixFunctions.hpp` / `MatrixFunctions.cpp` | expm, sqrtm, logm |
| `CausalMatrix.hpp` / `CausalMatrix.cpp` | links, interval counts, chain ranks, longest chain (on the order layer) |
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
| `families/Products.cpp`, `Counts.cpp`, `Ranks.cpp`, `Reduction.cpp`, `Intervals.cpp`, `Restriction.cpp`, `Closure.cpp`, `Materialise.cpp`, `Sweeps.hpp` / `Sweeps.cpp` | one kernel per question; dominance sweeps |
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
| `bindings.cpp` | the module: bases, hooks, `_operation_enter / exit`, the order of the `bind_*` calls |
| `bind_core.cpp` | threads, pool, memory settings, reductions, casts, shape helpers |
| `bind_matrix.cpp` | the matrix classes and every operator on them, NumPy export, storage open |
| `bind_vector.cpp` | `DenseVector` and vector operators |
| `bind_block.cpp` | `BlockMatrix` |
| `bind_math.cpp` | element-wise functions, linear algebra, eigen, causal-matrix questions |
| `bind_order.cpp` | the order layer: edges, points, relation matrices, routes, test hooks |
| `bind_causet.cpp` | the native spaces |
| `bind_persistence.cpp` | derived-cache export and import, payload writes, checksums |
| `bind_diagnostics.cpp` | test switches and traces |
| `bindings_common.hpp`, `operand.hpp`, `scalar_args.hpp`, `size_arg.hpp`, `element_conversion.hpp` | shared helpers: GIL release, the operand front, scalars, sizes, element assignment |
| `numpy_import.hpp`, `numpy_export_guard.hpp`, `numpy_dtypes.hpp` | NumPy import, the export guard, the dtype table |
| `matrix_indexing.hpp` / `matrix_indexing.cpp`, `fast_subscript.hpp` | subscripts, gathers and scatters from Python, CPython slots |

`src/README.md` points here.

### python/pycauset

| File | What it is |
|---|---|
| `__init__.py` | the facade: OpenBLAS environment, re-exports, `__getattr__` for native names |
| `causet.py`, `spacetime.py`, `synthetic.py`, `vis.py` | `CausalSet`, the spaces, synthetic orders, plots |
| `_internal/api/`: `arithmetic.py`, `binary.py`, `elementwise.py`, `ufuncs.py`, `reductions.py`, `shapes.py`, `indexing.py`, `inplace.py`, `construct.py`, `build.py`, `linalg.py`, `eigen.py`, `io.py`, `settings.py`, `plots.py`, `methods.py` | the public functions by area; `methods.install()` patches the native classes |
| `ops.py` | glue: matmul, bitwise, solve, inv, lstsq, eig family, `_import_operand` |
| `matrix_api.py`, `coercion.py`, `dtypes.py` | construction, sizes, dtype tokens |
| `persistence.py`, `stored.py`, `container.py`, `storage.py`, `fs.py` | save and load, the stored record, the `.pycauset` format, file helpers |
| `context.py` | loads the native module; `io_observer` |
| `export_guard.py`, `formatting.py`, `io_observability.py`, `debug.py`, `warnings.py`, `operation_names.py`, `provenance.py` | export limits, repr, IO traces, debug mode, warning categories, progress names, provenance |

### Where new code goes

- **User-facing function:** the entry in `_internal/api/` (re-exported by `__init__.py`), a page
  under `documentation/docs/`, tests in `tests/engine/` and an atlas entry.
- **Engine operation or kernel:** `src/math/` (entry, on a family where one fits) and
  `src/compute/` (kernel), per [[project/protocols/Adding Operations|Adding Operations]]; a row
  in section 4 and its files in section 7.
- **Structure or dtype:** [[project/protocols/Adding Types|Adding Types]].
- **Causal-set code:** [[internals/Order Layer|Order Layer]], "Extending it".
- **Binding:** the subsystem's `src/bindings/bind_*.cpp`.

## 8. The wiring (generated)

Which files call each shared layer, from the code (comments and strings left out). Regenerate
with `python tools/check_engine_map.py --update`; CI fails when it is out of date.

<!-- engine-map:wiring:begin (generated by tools/check_engine_map.py --update; do not edit) -->

**`dtype.promotion`**: result and compute dtypes (core/PromotionResolver); 25 files outside its own.

- `src/bindings/bind_core.cpp`
- `src/bindings/bind_matrix.cpp`
- `src/bindings/bind_vector.cpp`
- `src/bindings/numpy_import.hpp`
- `src/bindings/scalar_args.hpp`
- `src/math/BinaryFunctions.cpp`
- `src/math/Bitwise.cpp`
- `src/math/BlockOps.cpp`
- `src/math/Compare.cpp`
- `src/math/Elementwise.cpp`
- `src/math/ElementwiseMath.cpp`
- `src/math/ElementwiseParams.cpp`
- `src/math/Kron.cpp`
- `src/math/LinearAlgebra.cpp`
- `src/math/LinearAlgebraShared.hpp`
- `src/math/MatVec.cpp`
- `src/math/Pattern.hpp`
- `src/math/ReduceAccumulators.hpp`
- `src/math/Reductions.cpp`
- `src/math/ScalarOps.cpp`
- `src/math/Scans.cpp`
- `src/math/Select.cpp`
- `src/math/StructureChecks.cpp`
- `src/math/VectorProducts.cpp`
- `src/matrix/BlockMatrix.cpp`

**`dtype.dispatch`**: runtime dtype and class to a C++ type (core/DTypeDispatch, core/ClassQuestions); 43 files outside its own.

- `src/bindings/bind_matrix.cpp`
- `src/bindings/bind_vector.cpp`
- `src/bindings/bindings_common.hpp`
- `src/bindings/matrix_indexing.cpp`
- `src/bindings/numpy_import.hpp`
- `src/compute/cpu/CpuIterative.cpp`
- `src/compute/cpu/CpuKernelsCommon.hpp`
- `src/compute/cpu/CpuLinalg.cpp`
- `src/compute/cpu/CpuMatmul.cpp`
- `src/compute/cpu/CpuMatrixFunctions.cpp`
- `src/compute/cpu/CpuMatvecHalf.cpp`
- `src/compute/cpu/CpuMatvecPacked.cpp`
- `src/compute/cpu/CpuProductPanels.cpp`
- `src/compute/cpu/CpuSolverMatvec.cpp`
- `src/compute/ooc/PanelProduct.cpp`
- `src/core/ObjectFactory.cpp`
- `src/core/Stored.cpp`
- `src/math/BinaryFunctions.cpp`
- `src/math/Bitwise.cpp`
- `src/math/BlockOps.cpp`
- `src/math/Conversions.cpp`
- `src/math/Decompositions.cpp`
- `src/math/Determinant.cpp`
- `src/math/Elementwise.cpp`
- `src/math/Gather.cpp`
- `src/math/Kron.cpp`
- `src/math/LinearAlgebra.cpp`
- `src/math/LinearAlgebraShared.hpp`
- `src/math/MapFamily.hpp`
- `src/math/MatVec.cpp`
- `src/math/ReduceAccumulators.hpp`
- `src/math/ReduceFamily.hpp`
- `src/math/Reductions.cpp`
- `src/math/ReductionsAxis.cpp`
- `src/math/ReductionsAxisOrder.cpp`
- `src/math/ScalarOps.cpp`
- `src/math/ScanFamily.hpp`
- `src/math/StructureChecks.cpp`
- `src/math/Values.hpp`
- `src/math/VectorOps.cpp`
- `src/math/VectorProducts.cpp`
- `src/math/ViewReadKernels.hpp`
- `src/math/ZipFamily.hpp`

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
- `src/math/Select.cpp`
- `src/math/VectorProducts.cpp`

**`op.structure`**: the result's class from the operation's algebra (core/StructureResolver, math/Pattern); 11 files outside its own.

- `src/math/BinaryFunctions.cpp`
- `src/math/Bitwise.cpp`
- `src/math/Compare.cpp`
- `src/math/Conversions.cpp`
- `src/math/Decompositions.cpp`
- `src/math/Elementwise.cpp`
- `src/math/ElementwiseMath.cpp`
- `src/math/LinearAlgebra.cpp`
- `src/math/MapFamily.hpp`
- `src/math/Select.cpp`
- `src/math/ZipEntry.hpp`

**`op.map`**: the map family (math/MapFamily); 5 files outside its own.

- `src/math/ElementwiseMath.cpp`
- `src/math/ElementwiseParams.cpp`
- `src/math/ElementwisePredicates.cpp`
- `src/math/ElementwiseTranscendental.cpp`
- `src/math/ScalarOps.cpp`

**`op.zip`**: the zip family (math/ZipFamily, math/ZipEntry); 14 files outside its own.

- `src/math/BinaryFunctions.cpp`
- `src/math/Bitwise.cpp`
- `src/math/Compare.cpp`
- `src/math/Elementwise.cpp`
- `src/math/ReduceFamily.hpp`
- `src/math/ScanFamily.hpp`
- `src/math/Select.cpp`
- `src/math/ZipArithmetic.cpp`
- `src/math/ZipBitwise.cpp`
- `src/math/ZipCompare.cpp`
- `src/math/ZipDivision.cpp`
- `src/math/ZipExtremum.cpp`
- `src/math/ZipFloatFunctions.cpp`
- `src/math/ZipShiftPower.cpp`

**`op.reduce`**: the reduce family (math/ReduceFamily); 2 files outside its own.

- `src/math/Reductions.cpp`
- `src/math/ReductionsAxis.cpp`

**`op.scan`**: the scan family (math/ScanFamily); 1 files outside its own.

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

**`read.values`**: the value reader and typed row readers (math/Values, math/ViewRead); 29 files outside its own.

- `src/compute/cpu/CpuBlockKrylov.cpp`
- `src/compute/cpu/CpuIterative.cpp`
- `src/compute/cpu/CpuMatvecHalf.cpp`
- `src/compute/cpu/CpuMatvecPacked.cpp`
- `src/compute/cpu/CpuProductPanels.cpp`
- `src/compute/cpu/CpuSolverMatvec.cpp`
- `src/compute/ooc/PanelProduct.cpp`
- `src/compute/ooc/Panels.hpp`
- `src/core/StructureResolver.cpp`
- `src/math/Conversions.cpp`
- `src/math/Decompositions.cpp`
- `src/math/Determinant.cpp`
- `src/math/Elementwise.cpp`
- `src/math/Gather.cpp`
- `src/math/Kron.cpp`
- `src/math/LinearAlgebra.cpp`
- `src/math/LinearAlgebraShared.hpp`
- `src/math/MapFamily.hpp`
- `src/math/MatVec.cpp`
- `src/math/MatrixFunctions.cpp`
- `src/math/ReduceFamily.hpp`
- `src/math/Reductions.cpp`
- `src/math/ScalarOps.cpp`
- `src/math/ScanFamily.hpp`
- `src/math/StructureChecks.cpp`
- `src/math/ValueBounds.cpp`
- `src/math/VectorOps.cpp`
- `src/math/VectorProducts.cpp`
- `src/math/ZipFamily.hpp`

**`read.access`**: the access planner: where a logical element is stored (math/Access); 27 files outside its own.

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
- `src/compute/ooc/TiledGemm.cpp`
- `src/core/Stored.cpp`
- `src/core/StoredRows.cpp`
- `src/math/Conversions.cpp`
- `src/math/Decompositions.cpp`
- `src/math/Elementwise.cpp`
- `src/math/Gather.cpp`
- `src/math/MapFamily.hpp`
- `src/math/MatVec.cpp`
- `src/math/ReduceFamily.hpp`
- `src/math/Reductions.cpp`
- `src/math/Values.hpp`
- `src/math/ViewReadKernels.hpp`
- `src/math/ZipFamily.hpp`
- `src/order/StoredBits.cpp`

**`read.stored_rows`**: the one source of the next stored rows (core/StoredRows); 16 files outside its own.

- `include/pycauset/core/RangeWriter.hpp`
- `include/pycauset/core/ReadRoute.hpp`
- `include/pycauset/core/Stored.hpp`
- `src/bindings/bind_persistence.cpp`
- `src/compute/cpu/CpuMatvecHalf.cpp`
- `src/compute/cpu/CpuMatvecPacked.cpp`
- `src/compute/cpu/CpuSolverMatvec.cpp`
- `src/compute/ooc/PanelProduct.cpp`
- `src/compute/ooc/TiledGemm.cpp`
- `src/core/RangeWriter.cpp`
- `src/core/ReadRoute.cpp`
- `src/math/Gather.cpp`
- `src/math/MapFamily.hpp`
- `src/math/ReduceFamily.hpp`
- `src/math/Values.hpp`
- `src/order/StoredBits.cpp`

**`read.route_direct`**: the read route asked directly, beside the source (core/ReadRoute); 4 files outside its own.

- `src/bindings/bind_persistence.cpp`
- `src/math/Elementwise.cpp`
- `src/math/ReduceFamily.hpp`
- `src/order/StoredBits.cpp`

**`plan.entry`**: a core::Plan made at the entry (core/MemoryPlan, math/EntryPlan); 12 files outside its own.

- `src/bindings/bind_persistence.cpp`
- `src/compute/cpu/CpuBlockKrylov.cpp`
- `src/compute/cpu/CpuIterative.cpp`
- `src/math/Decompositions.cpp`
- `src/math/Gather.cpp`
- `src/math/LinearAlgebra.cpp`
- `src/math/MapFamily.hpp`
- `src/math/MatVec.cpp`
- `src/math/ReduceFamily.hpp`
- `src/math/Reductions.cpp`
- `src/math/ScanFamily.hpp`
- `src/math/ZipEntry.hpp`

**`plan.sizes`**: pass, panel or band sizes taken from the plan (working memory, a step's claim); 8 files outside its own.

- `include/pycauset/core/Stored.hpp`
- `include/pycauset/math/Access.hpp`
- `src/core/Stored.cpp`
- `src/math/Decompositions.cpp`
- `src/math/Gather.cpp`
- `src/math/LinearAlgebra.cpp`
- `src/math/Reductions.cpp`
- `src/order/families/Products.cpp`

**`plan.questions`**: the plan's static questions asked below the entry (Plan::of, keep, place, derived_fits); 10 files outside its own.

- `src/bindings/bind_persistence.cpp`
- `src/compute/cpu/CpuIterative.cpp`
- `src/compute/ooc/SlabLu.cpp`
- `src/core/MemoryMapper.cpp`
- `src/core/PersistentObject.cpp`
- `src/core/ReadRoute.cpp`
- `src/core/StoredRows.cpp`
- `src/math/Gather.cpp`
- `src/math/Values.hpp`
- `src/order/RelationMatrix.cpp`

**`write.sink`**: results written through the one sink (core/Stored, core/RangeWriter); 15 files outside its own.

- `src/bindings/bind_matrix.cpp`
- `src/bindings/bind_persistence.cpp`
- `src/compute/cpu/CpuLinalg.cpp`
- `src/compute/cpu/CpuProductPanels.cpp`
- `src/math/CausalMatrix.cpp`
- `src/math/Conversions.cpp`
- `src/math/Gather.cpp`
- `src/math/MapFamily.hpp`
- `src/math/ScanFamily.hpp`
- `src/math/ZipFamily.hpp`
- `src/matrix/DenseBitMatrix.cpp`
- `src/order/RelationMatrix.cpp`
- `src/order/families/Closure.cpp`
- `src/order/families/Materialise.cpp`
- `src/order/families/Restriction.cpp`

**`write.private`**: a private writer reporting to the write-behind (to move onto the sink); 4 files outside its own.

- `src/compute/cpu/CpuMatmul.cpp`
- `src/compute/ooc/SlabLu.cpp`
- `src/compute/ooc/TiledGemm.cpp`
- `src/compute/ooc/TiledGemm.hpp`

**`write.destination`**: out= and in-place results (core/Destination); 15 files outside its own.

- `src/bindings/bind_matrix.cpp`
- `src/bindings/bind_persistence.cpp`
- `src/core/MemoryMapper.cpp`
- `src/core/MemoryPlan.cpp`
- `src/math/BinaryFunctions.cpp`
- `src/math/BlockOps.cpp`
- `src/math/Conversions.cpp`
- `src/math/Elementwise.cpp`
- `src/math/ElementwiseMath.cpp`
- `src/math/LinearAlgebra.cpp`
- `src/math/MapFamily.hpp`
- `src/math/Reductions.cpp`
- `src/math/ScanFamily.hpp`
- `src/math/ValueBounds.cpp`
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
- `src/math/ZipFamily.hpp`

**`run.scratch`**: per-tile scratch from the buffer pool (core/BufferPool); 30 files outside its own.

- `include/pycauset/core/StoredRows.hpp`
- `include/pycauset/math/RawRows.hpp`
- `src/bindings/matrix_indexing.cpp`
- `src/compute/cpu/CpuMatvecHalf.cpp`
- `src/compute/cpu/CpuMatvecPacked.cpp`
- `src/compute/cpu/CpuProductPanels.cpp`
- `src/compute/cpu/CpuSolverMatvec.cpp`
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
- `src/math/MapFamily.hpp`
- `src/math/MatVec.cpp`
- `src/math/ReduceFamily.hpp`
- `src/math/ScanFamily.hpp`
- `src/math/StructureChecks.cpp`
- `src/math/Values.hpp`
- `src/math/ViewReadKernels.hpp`
- `src/math/ZipFamily.hpp`
- `src/order/Edges.cpp`
- `src/order/EmbeddedPoints.cpp`
- `src/order/families/Closure.cpp`
- `src/order/families/Intervals.cpp`
- `src/order/families/Products.cpp`

**`run.long`**: Ctrl-C and progress inside a routine (core/LongRun); 18 files outside its own.

- `include/pycauset/compute/cpu/WorkEstimate.hpp`
- `include/pycauset/core/ParallelUtils.hpp`
- `src/bindings/bind_persistence.cpp`
- `src/bindings/bindings_common.hpp`
- `src/causet/Sprinkler.cpp`
- `src/compute/cpu/CpuBlockKrylov.cpp`
- `src/compute/cpu/CpuIterative.cpp`
- `src/compute/cpu/CpuLinalg.cpp`
- `src/compute/cpu/CpuMatmul.cpp`
- `src/compute/cpu/CpuMatrixFunctions.cpp`
- `src/compute/cpu/CpuProductPanels.cpp`
- `src/compute/cpu/LuFactor.hpp`
- `src/compute/ooc/SlabLu.cpp`
- `src/compute/ooc/TiledGemm.cpp`
- `src/core/ParallelUtils.cpp`
- `src/core/WriteBehind.cpp`
- `src/math/ScanFamily.hpp`
- `src/order/families/Sweeps.cpp`

**`order.layer`**: the order layer's relations and families (order/); 13 files outside its own.

- `src/bindings/bind_order.cpp`
- `src/bindings/bind_persistence.cpp`
- `src/bindings/matrix_indexing.cpp`
- `src/compute/cpu/CpuBlockKrylov.cpp`
- `src/compute/cpu/CpuSolverMatvec.cpp`
- `src/math/CausalMatrix.cpp`
- `src/math/Decompositions.cpp`
- `src/math/MatVec.cpp`
- `src/math/MatrixFunctions.cpp`
- `src/math/ReduceFamily.hpp`
- `src/math/Reductions.cpp`
- `src/math/ReductionsAxis.cpp`
- `src/matrix/TriangularBitMatrix.cpp`

<!-- engine-map:wiring:end -->

## 9. Known gaps

Where the code and a shared layer's promise differ, found while drawing this map. Each is a
candidate for moving onto the shared piece; a PR that closes one removes its line.

- **Plan sizes.** Slab solves (`solve_by_chunks`) take no working memory, so `inv` and many
  right-hand sides make the same passes whatever the room; the slab group reads `claimed()`, which
  is 0 in a nested plan (`lu` inside `lu_factor`), so it gets one group; matvec's plan claim is
  never read back and StoredRows claims its own buffer beside it; the Krylov route declares one
  pass.
- **Routes chosen beside the plan.** `ooc::slabbed()`, the thin-product test and
  `is_file_backed()` (ratcheted by `check_memory.py`) choose routes the plan's Cost does not name;
  the plan's route name is read back only by `tiled_work`.
- **No plan.** `kron`, `dot`, `C @ C`, triangular products, triangular solve and inverse,
  Spectra's basis, intervals' column copy, the save payload. `dense_product_sum` makes its result
  before its plan.
- **Writes outside the sink.** GEMM, slab LU and solves, `kron`, `C @ C`, matrix functions, the
  Krylov basis (section 8, `write.private`, lists those reporting to the write-behind).
- **Reads beside the source.** `choose_read_route` asked directly in ReduceFamily.hpp,
  Elementwise.cpp, StoredBits.cpp and bind_persistence.cpp; the slab `Loader`; the integer block
  product's `read_rows` loop; tiled GEMM strips on the mapped route.
- **Local dtype and class rules.** BinaryFunctions' own `result_dtype` table, Compare's narrowed
  compute dtype, Kron's uint64 rule, the shortcuts before `zip::result_class` in Elementwise.cpp,
  Compare.cpp and ScalarOps.cpp; gathers, shapes and `kron` always dense.
- **RTTI left.** `values::bit_view` (Values.hpp) is a `dynamic_cast` beside `cls::bit_view`, and
  recipes are told apart by `std::dynamic_pointer_cast` (LinearAlgebra.cpp, Elementwise.cpp,
  RelationMatrix.cpp, matrix_indexing.cpp); `check_dispatch.py` does not count either.
- **NumPy after an engine call.** `CausalSet.layers()` sorts and splits ranks in NumPy;
  `past`, `future`, `interval` take positions with `np.flatnonzero`; coordinate edits and
  `build.py` re-sort points with `np.argsort`; `synthetic._closed` builds CSR in NumPy.
- **Raw result writes.** About 30 kernels write their result through `data()` or
  `writable_row()` and never reach the sink or the write-behind (bit and integer products in
  CpuMatmul.cpp, CpuLinalg's LU, solves and inverses, `kron`, `outer`, `compute_k`, the NumPy
  import): `check_memory.py`'s `write_loops` ratchet cannot see them, and `write.private` above
  lists only those that report to the write-behind.
- **Read gate coverage.** The atlas's read gate covers the O(n^2) element-wise and reduction
  cells only: products, `kron`, the solvers, the decompositions, the matrix functions, mixed-dtype
  pairs and the whole order layer are not counted.
- **Result dtypes.** About 45 result-dtype rules sit outside the promotion table in 15 files
  (`lapack_dtype` in Decompositions.cpp and its callers, real-of and complex-of helpers, the
  uint64-with-signed and bool-to-int8 rules).
- **Scratch.** The order layer's products wave buffer is a raw `new[]`; Krylov's per-apply
  vectors are `std::vector`.
