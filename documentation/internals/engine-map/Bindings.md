# Bindings

Chapter of the [[internals/Architecture|engine map]]. The bindings (`src/bindings.cpp`, `src/bindings/`) are the extension module
`pycauset._pycauset`: the classes and every operator on them, the operand front (what the other
side of an operator is), scalars, NumPy import and export, indexing, the destination of `out=`,
persistence helpers, the order-layer entry points and the diagnostics. Every engine call should go
through one adapter (`without_gil` / `watched` in `bindings_common.hpp`), which lets the GIL go,
pins the operands' storage, takes a BLAS turn for cubic work and runs the call under `run_watched`
from 2^18 elements; this chapter lists where that holds and where bindings bypass it or hold engine
logic themselves.

## Charts and components

### Bindings: the module `pycauset._pycauset`

```mermaid
flowchart TB
    subgraph PYL["Python layer"]
        api["_internal/api, ops.py, inplace.py, export_guard.py"]
        opn["operation_names.py"]
    end
    subgraph MOD["bindings.cpp: PYBIND11_MODULE"]
        hooks["core hooks: interrupt poll, progress line, notices, GIL probe, debug events"]
        runner["lazy runner: MemoryMapper::set_runner"]
        xlat["exception translator (module-local)"]
        opname["_operation_enter / _operation_exit (C functions)"]
        order["registration order: core, persistence, diagnostics, matrix (block, slots), vector (slots), math, causet, order"]
    end
    subgraph COMMON["bindings_common.hpp"]
        hook["class hook: Structure tag to Python class"]
        adapter["without_gil / watched: pin, size, release, BlasTurn, run_watched"]
        kept["GilKept, GilRelease, dtype_arg, dim_arg"]
    end
    subgraph FRONT["operand front"]
        operand["operand.hpp: operand_of, compare_scalar, bitwise_operand, huge_int_compare"]
        scal["scalar_args.hpp: NEP 50 ScalarArg, Arith kinds"]
        size["size_arg.hpp: SizeArg caster"]
        elem["element_conversion.hpp: py_to_element, element_to_py, NumpyWire"]
    end
    subgraph NP["NumPy edge"]
        npt["numpy_dtypes.hpp: the dtype table"]
        imp["numpy_import.hpp: normalize, copy_strided, pack_bools, dtype warnings, vecmat"]
        exg["numpy_export_guard.hpp: ceiling, Plan::require_export"]
        exp["export_numpy (bind_matrix.cpp)"]
    end
    subgraph IDX["indexing"]
        fast["fast_subscript.hpp: CPython slots"]
        parse["matrix_indexing.cpp: parse_matrix_subscript, slice_from_object"]
        get["getitem dispatch: masks, windows, gathers, principal_window"]
        set["setitem dispatch: fold_value_view_for_write, dense_assign, setitem_elementwise"]
    end
    subgraph FILES["bind_*.cpp"]
        bcore["bind_core: threads, pool, budget settings, reductions, scans, casts, shapes, governor"]
        bmat["bind_matrix: classes, operators, export, _Destination, pickling, materialize"]
        bblk["bind_block: BlockMatrix"]
        bvec["bind_vector: DenseVector, vector operators"]
        bmath["bind_math: element-wise functions, linear algebra, eigen, causal questions"]
        bord["bind_order: edges, points, relations, order families, notices"]
        bcau["bind_causet: spacetimes"]
        bper["bind_persistence: derived-cache codec, payload write and checksum, save sections"]
        bdia["bind_diagnostics: test switches, traces, read gate"]
    end
    api --> bmat & bvec & bmath & bcore & bper & bord
    opn --> opname
    bmat & bvec --> operand --> imp
    operand --> scal
    bmat & bvec --> fast --> get & set
    get & set --> parse
    set --> elem
    bmat --> exp --> exg --> npt
    imp --> npt
    bmat & bvec & bmath & bcore & bord & bper --> adapter
    adapter --> LR["core::run_watched, BlasTurn (long-run)"]
    hooks --> LR
    runner --> MM["MemoryMapper pending storage (lazy-recipes)"]
    bmat --> DEST["core::Destination (destination)"]
    get --> GATH["math/Gather.hpp kernels"]
    set --> GATH
    set --> VV["ViewValue.hpp (view-rule)"]
    bper --> SR["io::StoredRows + ReadRoute (stored-rows, read-route)"]
    bper --> SINK["io::Stored (sink)"]
    bper --> EP["entry_plan, Plan::place (entry-plan, core-plan)"]
    exg --> PLAN["Plan::require_export (core-plan)"]
    imp --> OF["ObjectFactory (object-factory)"]
    bmath & bmat & bcore --> ENTRY["src/math entry functions"]
    bord --> ORD["order layer: relation_of, families"]
    hook --> CQ["ClassQuestions (class-questions)"]
```

```mermaid
sequenceDiagram
    participant P as Python (A + x)
    participant S as bound method or CPython slot
    participant O as operand_of
    participant W as dtype warnings
    participant G as without_gil_over
    participant E as engine entry
    P->>S: MatrixBase.__add__(other)
    S->>O: matrix, vector, list via numpy.asarray, ndarray import, scalar (NEP 50)
    O-->>S: Operand (or None: NotImplemented)
    S->>W: maybe_warn_float_underpromotion (Python warning, GIL held)
    S->>G: operands pinned, sized by elements or work
    G->>G: below 2^14 or 2^18 keep GIL; else release, BlasTurn if cubic
    G->>E: from 2^18: core::run_watched (Ctrl-C, progress)
    E-->>G: result object
    G-->>S: GIL taken back, exceptions translated
    S-->>P: result cast to its structure class (class hook)
```

### Components

| Component | Files | What it owns or decides | Key entry points | Who calls it | What it calls | Deeper doc |
|---|---|---|---|---|---|---|
| Module setup | `src/bindings.cpp` | the core's Python hooks, the lazy runner, the exception translator, BLAS setup, the order of registration | `PYBIND11_MODULE(_pycauset)`, `python_progress`, `gil_probe`, `operation_enter` | import of `pycauset` (`context.py`) | `core::set_interrupt_poll`, `set_progress_report`, `set_notice_report`, `set_gil_probe`, `MemoryMapper::set_runner`, `init_thread_budget` | `documentation/internals/Bindings & Dispatch.md` |
| Class hook | `bindings_common.hpp:63-121` | every engine object's Python class from its Structure tag | `polymorphic_type_hook`, `structure_class_of` | every binding returning an object | `cls::expect` | Bindings & Dispatch.md |
| Call adapter | `bindings_common.hpp:162-320` | GIL release threshold, pins, BLAS turn, watched calls | `without_gil` (4 forms), `watched`, `GilKept`, `GilRelease` | every `bind_*.cpp`, `numpy_import.hpp`, `matrix_indexing.cpp` | `core::run_watched`, `BlasTurn`, `shared_mapper` | Bindings & Dispatch.md, `include/pycauset/core/LongRun.hpp` |
| Operand front | `operand.hpp` | what the other side of an operator is; comparison and bitwise scalar operands | `operand_of`, `compare_operand`, `bitwise_operand`, `huge_int_compare`, `check_vector_broadcast` | matrix and vector operators, `_binary_function`, `_ternary` | `numpy_import`, `to_scalar_arg`, `scalar_operand` | `documentation/dev/design/VECTORS_AS_MATRICES.md` |
| Scalar reader | `scalar_args.hpp` | NEP 50 weak and strong scalars | `to_scalar_arg`, `scalar_arg_from_pyint`, `scalar_kind` | operand front, `_elementwise_params` | `numpy_dtypes.hpp` | DType System docs |
| Size and dtype args | `size_arg.hpp`, `bindings_common.hpp:324-339` | a size argument; a dtype argument through Python's parser | `SizeArg`, `dim_arg`, `dtype_arg` | constructors, `_cast`, `_scan` | `pycauset._internal.dtypes.normalize_dtype` | |
| Element conversion | `element_conversion.hpp` | NumPy's assignment rules for one element; result values to Python | `py_to_element`, `element_to_py`, `reduction_to_py`, `NumpyWire` | indexing, `fill`, reductions | `rules::Rules`, NumPy for refused casts | |
| NumPy dtype table | `numpy_dtypes.hpp` | engine dtype <-> NumPy kind and itemsize | `dtype_from_numpy`, `numpy_dtype_of` | import, scalars, export, guard | | |
| NumPy import | `numpy_import.hpp` | one importer: normalise, copy strided, pack bools; the dtype warnings; vector @ matrix | `matrix_from_numpy`, `vector_from_numpy`, `maybe_warn_float_underpromotion`, `vecmat` | `operand_of`, `_asarray`, indexing | `ObjectFactory`, `ParallelCopy`, `ParallelFor`, `numpy.ascontiguousarray` | Bindings & Dispatch.md |
| NumPy export | `bind_matrix.cpp:153-224`, `numpy_export_guard.hpp` | export routes, the size guard | `export_numpy`, `_to_numpy_fast`, `_export_check`, `ensure_numpy_export_bytes_allowed` | `export_guard.py`, `methods.py` `__array__` | `convert`, `write_out`, `access::layout_of`, `Plan::require_export` | [[internals/engine-map/Python package|Python package]] |
| Element slots | `fast_subscript.hpp`, `bind_matrix.cpp:302-362`, `bind_vector.cpp:415-485` | the integer-key fast path | `install`, `matrix_subscript`, `vector_item` | CPython | `element_get`, `element_set_checked`, `vector_element_*` | Bindings & Dispatch.md |
| Subscript parser | `matrix_indexing.cpp:68-308` | NumPy keys: ints, slices, ellipsis, index arrays in place, lists, masks, `np.ix_` | `slice_from_object`, `parse_matrix_subscript`, `array_slice`, `int_list_slice` | get / set dispatch, vector keys | `index_positions` (bool vectors), `numpy.asarray` for other lists | Bindings & Dispatch.md |
| Get dispatch | `matrix_indexing.cpp:1262-1349`, `bind_vector.cpp:156-193` | which read route a key takes | `matrixbase_getitem_dispatch`, `dense_getitem`, `principal_window`, `gather`, `vector_getitem` | `__getitem__`, slots | `math/Gather.hpp`, `lazy_selection`, `pending_product_window`, `window_copy`, `pack_as` | `documentation/dev/design/` (Gather), Bindings & Dispatch.md |
| Set dispatch | `matrix_indexing.cpp:582-970`, `:1351-1389`, `bind_vector.cpp:195-283` | value conversion and broadcast, view fold, scatter or element writes, all or nothing | `matrixbase_setitem_dispatch`, `dense_assign`, `setitem_elementwise`, `fold_value_view_for_write`, `element_set_checked`, `vector_setitem` | `__setitem__`, slots, `fill`, `inplace.into` | `scatter_dense`, `set_many`, `order::edit_violation`, NumPy for casts | Bindings & Dispatch.md |
| Destination binding | `bind_matrix.cpp:533-555` | in-place / `out=` scope from Python | `_Destination`, `_assign` | `api/inplace.py` | `core::Destination`, `core::assign` | `documentation/dev/design/MEMORY_PLAN.md` §3.6 |
| bind_core | `src/bindings/bind_core.cpp` | settings, reductions, scans, casts, shape helpers, governor | `set_num_threads`, `sum`, `_reduce_axis`, `_scan`, `_cast`, `_ravel`, `MemoryGovernor` | `api/reductions.py`, `shapes.py`, `settings.py` | reductions, scans, Gather, budget setters | |
| bind_matrix | `src/bindings/bind_matrix.cpp` | the ten matrix classes, operators, export, storage open, pickling, materialize | class constructors, operators, `_open_storage`, `_storage_buffer`, `_storage_from`, `materialize`, `_pack_as` | everything in Python | entry functions, `ObjectFactory`, `open_matrix`, `copy_into` | |
| bind_block | `src/bindings/bind_block.cpp` | `BlockMatrix` and its grid questions | `BlockMatrix`, `get_block`, `set_block`, `refine_partitions` | `shapes.py`, users | `BlockMatrix`, `block::cut` | `documentation/internals/` (block matrices) |
| bind_vector | `src/bindings/bind_vector.cpp` | `DenseVector`, vector operators through the row | vector operators, `fill`, `materialize` | Python | operand front, `as_row_matrix`, entry functions | `VECTORS_AS_MATRICES.md` |
| bind_math | `src/bindings/bind_math.cpp` | element-wise functions by name, linear algebra, eigen, causal questions | `_unary_math`, `_binary_function`, `_ternary`, `qr`, `solve`, `eig`, `_eig_topk`, `_inv`, `_compute_k_matrix` | `api/elementwise.py`, `ufuncs.py`, `ops.py`, `linalg.py` | `src/math` entries | Adding Operations.md |
| bind_order | `src/bindings/bind_order.cpp` | order-layer objects and test hooks, build notices | `_Edges`, `_EmbeddedPoints`, `_relation_matrix`, `_sprinkle_points`, `_closure`, `_order_family`, `notice` | `causet.py`, `synthetic.py`, tests | `order::` | `documentation/internals/Order Layer.md` |
| bind_causet | `src/bindings/bind_causet.cpp` | the native spaces | `_MinkowskiDiamond`, `_ConformalDiamond`, `_DominanceCube` | `spacetime.py` | `causet/Spacetime.hpp` | Order Layer.md |
| bind_persistence | `src/bindings/bind_persistence.cpp` | derived-cache codec, payload write and checksum, save sections | `_write_payload`, `_payload_checksum`, `_save_pending`, `_write_dense_section`, `_derived_cache_export*` | `persistence.py`, `api/io.py` | `StoredRows`, `io::Stored`, `entry_plan`, `Destination`, `MemoryMapper` cache | `documentation/internals/PyCauset Container Format.md`, `DERIVED_CACHE.md` |
| bind_diagnostics | `src/bindings/bind_diagnostics.cpp` | switches and counters for tests | `_memory_pressure`, `_set_explicit_reads`, `_trace_open`, `_debug_read_gate_*` | tests, `io_observability.py`, `debug.py` | governor, write-behind, read gate, DebugTrace | Testing & Benchmarks |

### Every name `pycauset._pycauset` exposes

Columns: **file:line** of the binding; **engine call** (its file); **GIL**: `E` = `without_gil(..., Release::Early)` (released from 2^14, watched from 2^18), `W` = released and watched from 2^18 elements, `C` = `Work::Cubic` (sized by work, BLAS turn), `S` = sized only, no pin, `R` = raw `gil_scoped_release` (no watch, no pin), `K` = `GilKept`, `-` = GIL held, unwatched; **Op/NP**: `op` takes an `Operand`, `np` imports or calls NumPy.

#### Module functions and settings (`bindings.cpp`, `bind_core.cpp`)

| Name | file:line | Engine call | GIL | Op/NP |
|---|---|---|---|---|
| `_set_progress`, `_set_progress_log`, `_set_progress_after`, `_set_watch_from_elements` | `bindings.cpp:194`, `:211`, `:214`, `:216` | `core::set_progress_after`, `set_watch_from_elements` (LongRun.cpp) | - | |
| `_gil_audit`, `_gil_releases`, `_set_debug_events` | `bindings.cpp:197`, `:206`, `:208` | `core::set_gil_audit`, `debug_trace::set_event_sink` | - | |
| `_operation_enter`, `_operation_exit` | `bindings.cpp:223-229` (C functions) | `core::OperationName` | - | |
| `MatrixBase`, `VectorBase` (shells) | `bindings.cpp:280-281` | | | |
| `set_num_threads`, `get_num_threads`, `_blas_threads`, `_physical_cores` | `bind_core.cpp:73-77` | ParallelUtils, Blas.hpp | - | |
| `_set_memory_pool`, `_memory_pool` | `bind_core.cpp:80`, `:85` | `core::set_pool_limit` (BufferPool) | - | |
| `_set_memory_limit`, `_memory_limit`, `_set_thread_placement` | `bind_core.cpp:86-89` | `budget::set_limit`, `limit`, `set_thread_request` (MemoryBudget) | - | |
| `_set_storage_root`, `_live_temp_files` | `bind_core.cpp:93`, `:99` | StorageUtils, MemoryMapper | - | |
| `sum` (vector, matrix) | `bind_core.cpp:104`, `:108` | `sum` (Reductions.cpp) | E | |
| `_reduce_axis` | `bind_core.cpp:114` | `reduce_axis` (ReductionsAxis.cpp) | E | |
| `_norm_axis` | `bind_core.cpp:120` | `vector_norms` (VectorProducts.cpp); raw copy into a new vector | E | |
| `_accumulate_dtype` | `bind_core.cpp:136` | `promotion::resolve_accumulate` | - | |
| `_scan` (matrix, vector) | `bind_core.cpp:139`, `:147` | `accumulate` (Scans.cpp) | E | |
| `_prod`, `_nansum`, `_nanextremes`, `_sq_deviations` (matrix, vector each) | `bind_core.cpp:155-172` | Reductions.cpp | E | |
| `_count`, `_arg_extreme`, `_extremes`, `_contains` (matrix, vector) | `bind_core.cpp:173-199` | Reductions.cpp | E | |
| `_blas_info` | `bind_core.cpp:203` | Blas.hpp, BlasSpin | - | |
| `_cast` (matrix, vector) | `bind_core.cpp:226`, `:233` | `convert` (Conversions.cpp) | W | |
| `_row_matrix` | `bind_core.cpp:244` | `as_row_matrix` (VectorOps) | - | |
| `_ravel`, `_reshape`, `_band`, `_flip` (matrix, vector) | `bind_core.cpp:248-264` | `gather_flat`, `gather_reshaped`, `gather_band`, `gather_flipped` (Gather.cpp) | W (`watched`) | |
| `_linear_vector` | `bind_core.cpp:265` | `linear_vector` (VectorOps) | - | |
| `_sequence_iter` | `bind_core.cpp:272` | `PySeqIter_New` | - | |
| `_is_subview` | `bind_core.cpp:277` | `MatrixBase::is_subview` | - | |
| `_diagonal` | `bind_core.cpp:279` | `diagonal_of` (VectorOps) | W (`watched`) | |
| `_debug_resolve_promotion` | `bind_core.cpp:284` | `promotion::resolve` | - | |
| `_set_lazy`, `_get_lazy` | `bind_core.cpp:299-300` | `lazy_enabled` | - | |
| `MemoryGovernor` (`instance`, `get_total_system_ram`, `get_available_system_ram`, `get_safety_margin`) | `bind_core.cpp:303-307` | MemoryGovernor | - | |

#### Matrix classes (`bind_matrix.cpp`, `bind_block.cpp`)

| Name | file:line | Engine call | GIL | Op/NP |
|---|---|---|---|---|
| `MatrixBase.backing_file`, `is_temporary`, `close`, `seed`, `scalar`, `is_transposed`, `is_conjugated`, `shape`, `size`, `ndim`, `__len__`, `rows`, `cols`, `dtype` | `:373-456`, `:586` | MatrixBase accessors | - | |
| `_io_prefetch`, `_io_discard` | `:378`, `:381` | IOAccelerator | - | |
| `_restore_conjugated` | `:391` | `set_conjugated` | - | |
| `T`, `H`, `transpose`, `conj` | `:393`, `:399`, `:409`, `:441` | `transpose`, `view_clone` (O(1) views) | - | |
| `_to_numpy_fast` | `:457` | `export_numpy` (`:164`), guard | E for the copy (`export_copy`, S form) | np (export) |
| `trace` | `:463` | `trace` (Reductions.cpp) | W | |
| `_determinant`, `_slogdet` | `:466`, `:473` | `determinant`, `slogdet` (Determinant.cpp) | C | |
| `__matmul__`, `__rmatmul__` | `:480`, `:491` | `dispatch_matmul` (LinearAlgebra.cpp), `matrix_vector_multiply` (MatVec.cpp), `vector_matrix_multiply` | C (matmul, BLAS turn only for float operands), W (matvec, vecmat) | op, np |
| `__add__ __radd__ __sub__ __rsub__ __mul__ __rmul__ __truediv__ __rtruediv__` | `:501-514` | `add`, `subtract`, `elementwise_multiply`, `elementwise_divide` (Elementwise.cpp); `scalar_op` (ScalarOps.cpp) | E | op, np |
| `__pow__`, `__rpow__`, `_power` | `:508-513` | `scalar_power` (ScalarOps.cpp) | E | op |
| `__neg__` | `:516` | `negate` (ScalarOps.cpp) | **-** | |
| `__pos__` | `:523` | `multiply_scalar` | **-** | |
| `_Destination` (`__init__`, `__enter__`, `__exit__`, `taken`) | `:541-551` | `core::Destination` (Destination.cpp) | - | |
| `_assign` (matrix, vector) | `:552`, `:554` | `core::assign` | - | |
| `_set_numpy_export_max_bytes`, `_numpy_export_max_bytes`, `_export_check` | `:559`, `:570`, `:576` | `g_numpy_export_max_bytes`, `Plan::require_export` | - | |
| `__getitem__` | `:589` | `matrixbase_getitem_dispatch` (matrix_indexing.cpp) | mixed: gathers W / S by selection size, element reads - | np (keys) |
| `__setitem__` | `:592` | `matrixbase_setitem_dispatch` | **-** (scatter keeps the GIL, no `GilKept`) | np (values) |
| `fill` | `:595` | class `fill` | K | |
| `__bool__` | `:609` | `element_get` | - | |
| `__eq__ __ne__ __lt__ __le__ __gt__ __ge__` | `:616-621` | `compare` (Compare.cpp) | W | op, np |
| `__invert__` | `:622` | `bitwise_not` (Bitwise.cpp) | W (`watched`) | |
| `__and__ __rand__ __or__ __ror__ __xor__ __rxor__` | `:625-630` | `bitwise` (Bitwise.cpp) | W | op, np |
| `is_lazy`, `writeable`, `_pending`, `_order_checked` | `:631`, `:638`, `:659`, `:655` | class questions, MemoryMapper | - | |
| `_read_only_view`, `_order_view`, `_set_order_checked` | `:641`, `:647`, `:657` | `clone`, write policy | - | |
| `DenseMatrix(rows, cols, dtype)` | `:665-671` | `ObjectFactory::create_matrix` | - | |
| `DenseMatrix.set_identity` | `:672` | class `set_identity` | **-** | |
| `DenseMatrix.random` | `:681` | `DenseBitMatrix::random` | **-** | |
| `TriangularMatrix(n, dtype, has_diagonal)`, `has_diagonal` | `:691-707` | `make_matrix` | - | |
| `TriangularMatrix.random` | `:708` | `TriangularBitMatrix::random` | **-** | |
| `DiagonalMatrix(n, dtype)`, `IdentityMatrix(rows, cols, dtype)` | `:718`, `:725` | `ObjectFactory::create_matrix` | - | |
| `SymmetricMatrix`, `AntiSymmetricMatrix`, `HermitianMatrix`, `SkewHermitianMatrix` (`__init__`, `from_triangular`) | `:739-766` | `ObjectFactory`, `SymmetricMatrix<E>::from_triangular` | **-** | |
| `BlockMatrix(blocks, dtype)`, `row_partitions`, `col_partitions`, `block_rows`, `block_cols`, `get_block`, `set_block`, `refine_partitions` | `bind_block.cpp:58-103` | `BlockMatrix`, `block::cut` (BlockOps.cpp) | **-** | |
| `_open_storage` | `:788` | `open_matrix`, `DenseVector` file constructor | - | |
| `_storage_buffer` (matrix, vector) | `:813`, `:815` | `MemoryMapper::ensure` (runner) | runner: W | np (array over the mapping) |
| `_storage_from` | `:819` | `make_matrix`, `core::copy_into` | S | np (buffer) |
| `_bit_view_parts`, `_bit_view_from` | `:870`, `:882` | `cls::bit_view`, `BitClosure`, `BitScaledMatrix` | - | |
| `_materialize_for_save` | `:909` | `materialized_copy`, `deferred_write_out` | **-** | |
| `materialize` (matrix) | `:920` | `materialized_copy`, `convert`, `MemoryMapper::ensure` | W, runner | |
| `_debug_fill` | `:944` | class `set` per element | **-** | np |
| `_debug_is_closure`, `_class_tags_agree`, `_structure_of` | `:976`, `:979`, `:998` | class questions | - | |
| `_pack_as`, `_has_structure`, `_causal_input_check` | `:983`, `:988`, `:993` | `pack_as`, `has_structure`, `causal_input_check` (StructureChecks.cpp) | W (`watched`) | |
| `_diagonal_from_vector` | `:995` | `diagonal_from_vector` | **-** | |
| `_asarray` | `:1006` | `matrix_from_numpy`, `vector_from_numpy` | copy: S from 1 MiB | np |

#### Vector class (`bind_vector.cpp`)

| Name | file:line | Engine call | GIL | Op/NP |
|---|---|---|---|---|
| `VectorBase.backing_file`, `is_temporary`, `close`, `size`, `ndim`, `__len__`, `seed`, `scalar`, `is_conjugated`, `dtype`, `shape` | `:491-553` | accessors | - | |
| `__bool__` | `:497` | `vector_element_get` | - | |
| `__eq__ ... __ge__` | `:504-509` | `compare` on the row | W | op, np |
| `_restore_conjugated` | `:517` | | - | |
| `__getitem__`, `__setitem__` | `:522-523` | `vector_getitem` / `vector_setitem` (row through the matrix dispatch) | as matrices | np |
| `fill` | `:524` | the row's `fill`, else `vector_setitem` | K | |
| `_to_numpy_fast` | `:555` | `export_numpy` of the row | as matrices | np |
| `T`, `H`, `transpose`, `conjugate`, `conj` | `:565-569` | `clone` | - | |
| `dot`, `__matmul__`, `__rmatmul__` | `:572`, `:614`, `:616` | `dot` (VectorProducts.cpp), `vector_matrix_multiply`; reflected: `operator.matmul` | W | op, np |
| `__and__ __rand__ __or__ __ror__ __xor__ __rxor__`, `__invert__` | `:582-588` | `bitwise`, `bitwise_not` on the row | W | op |
| `__add__ ... __rtruediv__` | `:589-602` | `binary_op` (VectorOps), `scalar_op`, the row's matrix operator | E | op |
| `__pow__`, `__rpow__`, `_power` | `:596-601` | `scalar_power` on the row | E | op |
| `__neg__`, `__pos__` | `:603`, `:605` | `negate`, `scalar_op` | **-** | |
| `DenseVector(n, dtype)` | `:620-628` | `ObjectFactory::create_vector` | - | |
| `materialize` (vector) | `:642` | `convert` of the row | W (`watched`) | |

#### Math (`bind_math.cpp`)

| Name | file:line | Engine call | GIL | Op/NP |
|---|---|---|---|---|
| `_transitive_reduction` | `:23` | `transitive_reduction` (CausalMatrix.cpp) | W (`watched`) | |
| `_interval_counts`, `_chain_ranks`, `_longest_chain` | `:30`, `:44`, `:53` | CausalMatrix.cpp | S | np (result arrays) |
| `_unary_math` (matrix, vector) | `:64`, `:72` | `unary_math` (ElementwiseMath.cpp) | S, not Early | |
| `_binary_function` | `:85` | `binary_function` (BinaryFunctions.cpp), `scalar_operand` | S | op (scalars) |
| `_elementwise_params` | `:110` | `round_decimals`, `clip`, `nan_to_num`, `angle` | S | |
| `_ternary` | `:145` | `where`, `clip` (Select.cpp); scalar dtype from `values_dtype` | S | op (scalars) |
| `_vector_of_row` | `:178` | `as_vector(view_clone)` | - | |
| `norm` (matrix, vector) | `:185`, `:189` | `norm` (VectorProducts.cpp) | W (`watched`) | |
| `qr`, `pinv`, `matrix_rank`, `_nonnegative_int_power` | `:193`, `:200`, `:238`, `:241` | LinearAlgebra.cpp, Decompositions.cpp | C | |
| `_index_positions` (matrix, vector) | `:224`, `:228` | `index_positions` (Gather.cpp) | W | |
| `_matrix_norm`, `_vector_norm` | `:232`, `:235` | VectorProducts.cpp | W | |
| `_kron` | `:248` | `kron` (Kron.cpp) | W, sized by the n^4 result | |
| `outer`, `cross` | `:257`, `:261` | `outer_product`, `cross_product` (Kron.cpp, VectorProducts.cpp) | W (`watched`) | |
| `lu`, `svd`, `solve` (matrix, vector b), `lu_factor`, `lstsq` (both), `cholesky`, `eig`, `eigvals`, `eigh`, `eigvalsh`, `_inv`, `_expm`, `_logm`, `_sqrtm` | `:265-467` | Decompositions.cpp, CpuLinalg.cpp, MatrixFunctions.cpp | C | |
| `lu_solve`, `cho_solve` (matrix, vector b) | `:298-319` | Decompositions.cpp | W (not cubic) | |
| `_matrix_block_multiply` | `:382` | `matrix_block_multiply` (MatVec.cpp) | W | np |
| `_set_eigen_block_width`, `_set_eigen_check_offset`, `_set_eigen_general_route` | `:398`, `:401`, `:404` | eigensolver settings | - | |
| `eigvals_arnoldi`, `_eig_topk`, `eigvals_skew`, `eig_skew` | `:406`, `:418`, `:429`, `:438` | CpuIterative.cpp, Krylov-Schur, skew solvers | W (not cubic) | |
| `_compute_k_matrix` | `:469` | `compute_k_matrix` (CpuSolver.cpp: ?trtri) | **-** | |

#### Order and spaces (`bind_order.cpp`, `bind_causet.cpp`)

| Name | file:line | Engine call | GIL | Op/NP |
|---|---|---|---|---|
| `_CausalSpacetime`, `_MinkowskiDiamond` (`dimension`, `volume`, `log_volume`, `causality`), `_ConformalDiamond` (`volume`, `omega`), `_DominanceCube` (`dimension`, `volume`, `causality`) | `bind_causet.cpp:16-37` | `causet/Spacetime.hpp` | - | |
| `_Edges` (`__init__`, `__len__`, `edges`, `_matrix`) | `:146-157` | `order::Edges`, `relation_matrix` | - | np |
| `_restrict_bits` | `:158` | `order::restriction` | R | np |
| `_edges_lists` | `:176` | `order::pending_relation` | - | np |
| `_EmbeddedPoints` (`__init__`, `__len__`, `pair`, `coordinates`, `has_chart`) | `:190-210` | `order::EmbeddedPoints` | - | np |
| `_relation_matrix` | `:216` | `order::relation_matrix` | - | |
| `_sprinkle_points` | `:224` | `Sprinkler::sprinkle_points` | S | |
| `_order_line` | `:237` | `relation_of`, `pair`, `cursor()->words` | R | np |
| `_moved_matrix` | `:264` | `order::moved_matrix` | R | |
| `_natural_labelling` | `:276` | `natural_labelling` (CausalMatrix.cpp) | S | np |
| `_closure`, `_percolation`, `_build_bits` | `:290`, `:303`, `:331` | `order::closure`, `percolation`, `build_planned` | S | |
| `_is_order_matrix` | `:312` | `cls::causal` | - | |
| `_points_matrix` | `:319` | per-element `set` | **-** | |
| `_set_order_route`, `_set_build_notice_bytes`, `_take_build_notices` | `:342`, `:362`, `:366` | `order::set_route`, notices | - | |
| `_row_test`, `_any_precedes` | `:379`, `:393` | `CausalSpacetime::row_test`, `any_precedes` | **-** | np |
| `_order_family` | `:408` | `order::product`, `closure_product`, `product_int`, `count_product`, `relation_count`, `chain_ranks`, `intervals`, `links`, `materialise` | R | np |

#### Persistence and diagnostics

| Name | file:line | Engine call | GIL | Op/NP |
|---|---|---|---|---|
| `_derived_cache_stats`, `_set_derived_cache`, `_keep_value_ranges` | `bind_persistence.cpp:124-130` | `derived_cache::` | - | |
| `_derived_cache_export`, `_derived_cache_import`, `_derived_cache_export_objects`, `_derived_cache_import_objects` | `:133`, `:157`, `:199`, `:247` | `MemoryMapper::cache_snapshot`, `cache_put` | - | |
| `_storage_version`, `_storage_bytes` (matrix, vector) | `:289-297`, `:392-397` | MemoryMapper | - | |
| `_CacheCheck`, `_payload_check` (matrix, vector) | `:357`, `:378`, `:382` | `storage_hash` (run at first lookup) | - | |
| `_payload_checksum` (matrix, vector) | `:386`, `:388` | `storage_hash` (StoredRows cursor) | S | |
| `_write_payload` (matrix, vector) | `:398`, `:401` | StoredRows cursor, `io::Stored` | S (watched by its own ticks) | |
| `_save_pending` | `:409` | `entry_plan("save")`, `Destination`, `MemoryMapper::produce` | **-** then S for the checksum | |
| `_take_saved` | `:447` | `open_matrix`, `fulfil` | - | |
| `_write_dense_section` | `:464` | `entry_plan("save_npy")`, `convert` into a `Destination`, raw `memcpy` | R | |
| `_require_disk_room` | `:491` | `require_disk_room` | - | |
| `_get_ram_safety_margin`, `_set_ram_safety_margin`, `_set_pressure_override`, `_set_available_override`, `_set_file_pages_override`, `_set_held_resident`, `_memory_pressure`, `_memory_budget` | `bind_diagnostics.cpp:28-119` | MemoryGovernor, `budget::` | - | |
| `_pool_loops`, `_write_behind_passes`, `_write_behind_throttled`, `_reset_write_behind_stats`, `_set_write_budget`, `_write_behind_flush_now` | `:34-98` | WriteBehind, ParallelUtils | - (flush: raw `GilRelease`) | |
| `_set_gemm_panel_flops`, `_set_slab_bytes`, `_set_slab_group` | `:37-45` | `ooc::` settings | - | |
| `_set_io_hints`, `_resident_bytes`, `_io_resident_bytes`, `_set_explicit_reads`, `_explicit_reads`, `_set_explicit_writes`, `_explicit_write_bytes`, `_explicit_write_unfilled_stripes`, `_explicit_reads_issued`, `_files_created_bytes` | `:100-146` | IOAccelerator, ReadRoute, RangeWriter | - | |
| `_debug_last_kernel_trace`, `_debug_clear_kernel_trace`, `_debug_kernel_log_start`, `_debug_kernel_log_stop`, `_trace_open`, `_trace_close`, `_debug_last_io_trace`, `_debug_clear_io_trace` | `:148-196` | DebugTrace | - | |
| `_debug_access_count_start`, `_debug_access_count_stop` | `:186`, `:190` | AccessCounter | - | |
| `_debug_read_gate_supported`, `_debug_read_gate_start`, `_debug_read_gate_stop` | `:201-224` | ReadGate | - | |

### Logic in the bindings that belongs in the engine

| Kind | Where | What | Shared piece that would own it |
|---|---|---|---|
| structure rule + kernel | `matrix_indexing.cpp:710-788`; `bind_vector.cpp:89-115` | the view fold before a write: own stored-position table, r x c get / set loop, GIL held, unplanned, unwatched | `convert(..., Keep::Structure)` into a `Destination` of the matrix's storage (map family in place); `pattern` for stored positions |
| structure rule | `matrix_indexing.cpp:1183-1243` | which class a principal window keeps | structure algebra (`StructureResolver`) |
| view rule / view creation | `matrix_indexing.cpp:347-375` | a dense window built by hand from offsets and the transpose flag | a view constructor in the engine (Gather or the class) |
| route heuristics and sizes | `matrix_indexing.cpp:1151-1152` (16), `:1163` (2^16), `:1277` (64), `:324-330` (2^18) | gather route and chunk size | `access::bands` / `entry_plan` |
| raw writes | `numpy_import.hpp:204-220`; `matrix_indexing.cpp:512-521`, `:1118-1138`; `bind_core.cpp:122-123`; `bind_persistence.cpp:233-237`, `:486` | stores into `data()` of objects that may be file-backed | `io::Stored` (sink), `core::copy_into` |
| NumPy behind a PyCauset call | `matrix_indexing.cpp:454-476`, `:926-943`; `bind_vector.cpp:249-254` | a PyCauset value of another dtype exported and cast by NumPy | `convert` |
| dtype rule | `operand.hpp:156-171` | a weak int's dtype for the bitwise and, or, xor | `promotion::scalar_dtype` |
| dtype rule | `bind_math.cpp:151-166` | which operands set a `where` / `clip` scalar's dtype | Select.cpp entry |
| result decided outside the entry | `operand.hpp:136-149` | `M == 2**70` builds its bool result itself | `compare` entry |
| order kernel | `bind_order.cpp:245-256` | a row or column of the order by pair tests and bit unpacking | a line capability on `order::Relation` |
| layout arithmetic | `bind_order.cpp:496` | triangle word count from `access::layout_of` | `access::Layout` total size |
| checksum kernel, cache codec | `bind_persistence.cpp:34-73`, `:133-288` | the payload hash and the derived-cache value table | `core/` (persistence) and `DerivedCache.hpp` |
| threads outside the pool | `bind_persistence.cpp:333` | `std::async` per payload piece | `ParallelUtils` |
| GIL / watch | listed in "How it works" | raw releases, unwatched O(n^2) and cubic work | `without_gil` / `watched` |
| policy | `matrix_indexing.cpp:810-819` | the causal-set source's order check on element writes | the write gate (`PersistentObject`) |

## How it works

### The call adapter (`bindings_common.hpp`)

- **Not every engine call runs under `run_watched`.** `without_gil_over`
  (`bindings_common.hpp:211-239`) has three tiers: below `core::watch_from_elements()` (2^18, settable
  by `_set_watch_from_elements`) operand elements the call runs with the GIL held and unwatched
  (`:225-226`); with `Release::Early` it lets the GIL go from `kGilFreeElements` = 2^14 (`:207`) but
  still runs unwatched below 2^18 (`:230`); only from 2^18 does it go through `run_watched`
  (`:233`, `:236`). Below the watch threshold only `ParallelFor`'s own ticks poll Ctrl-C.
- **Four forms, not one.** `without_gil({ops}, f, Release)` (pinned, sized by elements, `:247`),
  `without_gil(Work::Cubic, {ops}, f, blas)` (sized by rows x cols x min(rows, cols), takes a
  `BlasTurn` once the GIL is gone, `:229`, `:253`), `without_gil(double, f)` (sized only, **pins
  nothing**, `:259`), `without_gil(double, {pinned}, f)` (pinned, sized by the given work, `:264`),
  plus `watched(lambda)` (`:287-320`), which pins and sizes every engine-object argument and refuses
  at compile time a body that takes a Python object (`:308`).
- **`GilRelease` parks a thread instead of retaking the GIL during finalization**
  (`bindings_common.hpp:170-183`, `must_not_retake_gil` `:153-160`); every release is counted in
  `g_gil_releases` (`bindings.cpp:36`), read by `_gil_releases`.
- **`GilKept` is used in two places only**: `fill` of a matrix (`bind_matrix.cpp:599`) and of a
  vector (`bind_vector.cpp:538`). The other writes that keep the GIL by rule (every `__setitem__`
  scatter, `dense_assign` -> `scatter_dense`, `matrix_indexing.cpp:615-616`; the view folds
  `matrix_indexing.cpp:710-788`, `bind_vector.cpp:89-115`; `setitem_elementwise`) carry no
  `GilKept`, so the GIL audit records them as violations whenever they reach a fan-out point.
- **Bypasses of the one adapter**:
  - raw `py::gil_scoped_release` (no pin, no watch, released at any size): `_restrict_bits`
    (`bind_order.cpp:170`), `_order_line` (`:249`), `_moved_matrix` (`:269`), every branch of
    `_order_family` (`:425`, `:436`, `:448`, `:455`, `:463`, `:474`, `:492`), `_write_dense_section`
    (`bind_persistence.cpp:477`); raw `GilRelease` in `_write_behind_flush_now`
    (`bind_diagnostics.cpp:47`).
  - **no release at all, engine work of O(n^2) or more with the GIL held and unwatched**:
    matrix `__neg__` (`bind_matrix.cpp:516-521`, `negate` is a map-family pass), matrix `__pos__`
    (`:523-529`, `multiply_scalar`), vector `__neg__` / `__pos__` (`bind_vector.cpp:603-613`,
    `scalar_op`), **`_compute_k_matrix` (`bind_math.cpp:469-475`: a dense ?trtri of n x n,
    cubic, under the GIL)**, `DenseMatrix.random` / `TriangularMatrix.random`
    (`bind_matrix.cpp:681-688`, `:708-715`), `set_identity` (`:672-680`), `from_triangular`
    (`:100-116`), `_diagonal_from_vector` (`:995-997`), `_linear_vector` (`bind_core.cpp:265-268`),
    `_bit_view_from` (`bind_matrix.cpp:882-908`), `BlockMatrix.set_block` / `refine_partitions`
    (`bind_block.cpp:84-103`, leaf copies and cuts), `_points_matrix` (`bind_order.cpp:319-329`,
    element-wise `set`), the view folds above.
  - **sized-only form, no pins** (the storage can be freed by another thread's `close()` while
    the call runs without the GIL): `_unary_math` (`bind_math.cpp:68`, `:76`), `_binary_function`
    (`:104`), `_elementwise_params` (`:139`), `_ternary` (`:175`), `_interval_counts` (`:35`),
    `_chain_ranks` (`:46`), `_longest_chain` (`:55`), `_natural_labelling` (`bind_order.cpp:280`),
    `_closure` (`:297`), `_build_bits` (`:335`), `_sprinkle_points` (`:228`, no operands),
    `copy_strided` / `pack_bools` (`numpy_import.hpp:166`, `:197`), `export_copy`
    (`bind_matrix.cpp:161`), the lazy runner (`bindings.cpp:238`).
  - **element-wise functions do not use `Release::Early`**: `_unary_math`, `_binary_function`, `_elementwise_params` and
    `_ternary` use the default `Release::Watched` (GIL kept up to 2^18 elements). `+ - * /`,
    `**`, the reductions and scans do pass it (`bind_matrix.cpp:258`, `:283`, `:298`,
    `bind_core.cpp:105-199`). Comparisons and bitwise operators do not (`bind_matrix.cpp:78`,
    `:88`).
  - **cubic calls sized by elements** (no `BlasTurn`, GIL kept below 512 x 512): `eig_skew`,
    `eigvals_skew` (`bind_math.cpp:432`, `:441`: dense `?heevd` for small k), `_eig_topk`
    (`:421`), `eigvals_arnoldi` (`:409`), `lu_solve` (`:300`, `:308`), `cho_solve` (`:311`,
    `:318`), `trace` (`bind_matrix.cpp:464`).
- **A second copy of the watch threshold**: `release_gil_if_large` (`matrix_indexing.cpp:324-330`)
  tests a literal `1 << 18` before calling `without_gil`, so `_set_watch_from_elements` does not
  move it; `copy_strided` (`numpy_import.hpp:165`) tests 1 MiB of bytes, then hands elements to
  `without_gil`, which keeps the GIL below 2^18 elements anyway (a float64 import of 1-2 MiB never
  releases it).

### The module (`bindings.cpp`)

- **What `bindings.cpp` installs into the core**: the interrupt poll
  (`set_interrupt_poll`, `:191`, `python_interrupt_pending` `:27-32`), the progress printer
  (`set_progress_report`, `:192`, `python_progress` `:114-153`: a bar redrawn at most every 0.4 s,
  or a plain line a minute in log style), the notice printer (`set_notice_report`, `:193`), the
  GIL probe (`set_gil_probe`, `:196`, `gil_probe` `:43-64`: records the innermost three Python
  frames of engine work done while the GIL is held), the debug-event sink (`_set_debug_events`,
  `:208-210`), and **the lazy runner** `MemoryMapper::set_runner` (`:233-243`): a pending product
  computed on its first read inside a call that holds the GIL runs through `without_gil(1e18, ...)`
  (always released, always watched) under `OperationName` / `OperationPhase` "computing a lazy
  result". Every stderr line goes through `write_stderr` (`:85-106`), which re-raises a
  KeyboardInterrupt the write swallowed (`PyErr_SetInterrupt`).
- **`_operation_enter` / `_operation_exit` are plain C functions** added with
  `PyModule_AddFunctions` (`:223-229`), not pybind11 bindings; they push and pop a thread-local
  stack of `core::OperationName` (`:172-186`).
- **The exception translator is module-local** (`:249-271`): `interrupted` -> KeyboardInterrupt,
  `dtype_error` -> TypeError, `storage_error` -> MemoryError, `io_error` -> OSError(errno, text),
  `py::cast_error` -> TypeError, `linalg_error` -> `numpy.linalg.LinAlgError`. The CPython slots
  reuse it (`fast_subscript.hpp:104-114`).
- **Process setup before any class**: `limit_blas_spin`, `install_blas_guard`, `init_thread_budget`
  (`:273-275`), then the two base-class shells `MatrixBase`, `VectorBase` (`:280-281`) so every
  later signature names them.
- **Registration order** (`:283-290`): `bind_core`, `bind_persistence`, `bind_diagnostics`,
  `bind_matrix_classes` (which calls **`bind_block_matrix` at `bind_matrix.cpp:768`**, then
  installs the element slots on all ten matrix classes, `:772-785`), `bind_vector_classes` (slots
  at `bind_vector.cpp:632-638`), `bind_math_ops`, `bind_causet_classes`, `bind_order`. The order
  matters: `is_matrix_object` / `is_vector_object` (`bind_core.cpp:38-47`) look up the base types
  once; the slots are installed after every matrix class exists; `_EmbeddedPoints(space, ...)`
  needs `_CausalSpacetime` first; **`bind_order` installs two core hooks**,
  `order::set_build_notice` and `core::set_operation_end_hook(&flush_notices)`
  (`bind_order.cpp:214-215`), and defines `pycauset_bindings::notice` (`:122-141`), which
  `bind_persistence.cpp:373` uses. `materialize` is one name bound in two files (matrix overload
  `bind_matrix.cpp:920`, vector overload `bind_vector.cpp:642`): pybind11 tries them in that order.

### The polymorphic class hook

- `bindings_common.hpp:63-121`: every `MatrixBase` / `VectorBase` returned by any binding is cast to
  its structure's Python class by its `Structure` tag (`structure_class_of`, `cls::expect`), so
  there are ten matrix classes and one vector class for every dtype.

### The operand front (`operand.hpp`)

- `operand_of` (`operand.hpp:61-112`) is the one reading of "the other side" for `+ - * /`, `**`,
  comparisons, `& | ^` and `@` of both matrices and vectors, and for the scalar operands of
  `_binary_function` and `_ternary` (`bind_math.cpp:93`, `:161`). Order: a PyCauset matrix, a
  PyCauset vector, then a list / tuple / `range` through **`numpy.asarray`** (`:74-75`), an ndarray
  imported (0-d: its scalar; 1-d: a vector; 2-d: a matrix; more: ValueError, `:76-91`), a Python
  int past float64's range (kept as a sign, `beyond_float`, `:93-106`), then `to_scalar_arg`.
  Anything else is `Kind::None` and the operator returns NotImplemented.
- The operators then decide the scalar themselves: arithmetic computes with it
  (`scalar_op`, `bind_matrix.cpp:258`); comparisons make a 1 x 1 operand (`compare_scalar`,
  `operand.hpp:119-125`: a weak int against an integer or bool matrix becomes a strong int64 or
  uint64); **`bitwise_operand` (`operand.hpp:156-171`) decides the dtype of a weak int itself**
  (int64 for bool, the matrix's own otherwise, range-checked with `dtype_range`): a promotion
  rule in the binding (`promotion::scalar_dtype` would answer it). **`huge_int_compare`
  (`:136-149`) builds the result itself** (`std::make_unique<DenseMatrix<bool>>` and `fill`,
  `:146-147`): a result class and value decided outside the compare entry, under the GIL.
- Vector operators compute on the 1 x n row (`as_row_matrix`) and turn a 1-row result back into a
  vector (`vector_result`, `bind_vector.cpp:323-326`); a vector against a matrix calls the row's
  Python operator (`bind_vector.cpp:357-363`, a second dispatch through Python); reflected
  `vector @ x` calls `operator.matmul` from C++ (`bind_vector.cpp:312-315`).

### Scalars (`scalar_args.hpp`), sizes, dtypes, elements

- `to_scalar_arg` (`scalar_args.hpp:46-79`) is NEP 50: a Python bool is a strong BIT, a Python
  int is weak (`scalar_arg_from_pyint`, exact in [INT64_MIN, UINT64_MAX], beyond it a float marked
  `beyond_64_bits`, `:26-43`), NumPy scalars are strong in their own dtype and are tested before
  Python float / complex (np.float64 subclasses float, `:60-75`), Python float and complex are
  weak. The header is in an anonymous namespace and also defines the `Arith` kinds and their
  promotion op and name (`:82-114`).
- The dtype warnings are emitted by the bindings before the call:
  `maybe_warn_float_underpromotion` and `maybe_warn_narrow_division`
  (`numpy_import.hpp:76-97`, through `promotion::resolve` and `rules::float_part_bits`), and the
  assignment cast warnings (`maybe_warn_assignment_cast`, `matrix_indexing.cpp:387-414`).
- `SizeArg` (`size_arg.hpp:20-65`): an integer or a whole float as a size; refuses bool by type
  name (`:30`, a string compare against `"numpy.bool"`); `TriangularMatrix.__init__` repeats the
  same type-name test for `has_diagonal` (`bind_matrix.cpp:695-697`).
- `dtype_arg` (`bindings_common.hpp:333-339`) parses every user dtype through Python's
  `normalize_dtype`; **`BlockMatrix.__init__` does not** (`bind_block.cpp:65-66`,
  `parse_dtype_name(str(dtype))`), so `BlockMatrix(..., dtype=np.float32)` takes another parser.
- `numpy_dtypes.hpp:18-33` is the one engine <-> NumPy dtype table, used by import, scalars, export
  and the guard.
- `py_to_element` (`element_conversion.hpp:110-153`) is NumPy's element assignment: Python numbers
  by the rules (`:155-212`), NumPy scalars refused by them cast as NumPy's unsafe astype through a
  **NumPy call** (`numpy_cast`, `:112-114`), with NumPy's own exceptions kept. It runs in the CPython
  slot with no `loader_life_support` (`fast_subscript.hpp` header comment).

### NumPy import and export

- **Import writes raw into the new object's storage** (`numpy_import.hpp:204-220`, `copy_strided`
  `:118-169`, `pack_bools` `:172-201`): `ParallelCopy` / `memcpy` / tiled transposes straight into
  `o.data()` of an object made by `ObjectFactory::create_matrix` under `UninitializedStorage`
  (`:254-268`). The factory may place it in a file (the comment at `:256` says so), so a large
  import is a mapped write the write-behind never hears of: a write outside the sink.
- Import normalises byte order, alignment and odd strides through **`numpy.ascontiguousarray`**
  (`normalize_numpy`, `:58-71`).
- **Export (`export_numpy`, `bind_matrix.cpp:164-224`)** has four routes: a plain causal matrix
  unpacked straight from `access::layout_of(...).stored_row(i)` (`:178-192`, its own bit
  unpacking); a non-plain matrix written out first (`write_out` for bits, `convert` otherwise,
  `:193-194`); a written-out plain dense result handed to NumPy as the array's own buffer through a
  capsule (no copy, `:213-219`); else one `ParallelCopy` from the mapping (`:220-223`). The source is
  read through the mapping, never through `StoredRows`. The export guard is checked by the caller
  (`_to_numpy_fast`, `:457-462`, `bind_vector.cpp:555-562`), and Python's `__array__` path checks it
  through `_export_check` (`bind_matrix.cpp:576`); the guard's refusal is `Plan::require_export`
  (`numpy_export_guard.hpp:71`) unless a ceiling is set (`g_numpy_export_max_bytes`, `:23`).
- A vector exports through its row (`bind_vector.cpp:559-560`) and NumPy's `reshape`.

### Indexing (`matrix_indexing.cpp`, `fast_subscript.hpp`)

- **The CPython slots** (`fast_subscript.hpp:119-135`, installed at `bind_matrix.cpp:772-785`,
  `bind_vector.cpp:632-638`): `M[i, j]` and `v[i]` with exact ints or NumPy integer scalars in range
  call `element_get` / `element_set_checked` / `vector_element_get` / `vector_element_set`
  directly; every other key goes to the bound method. The matrix read slot also asks
  `pending_product_value` first (`bind_matrix.cpp:322`), so a lazy product answers one element from
  its operands' rows.
- **Get path** (`matrixbase_getitem_dispatch`, `matrix_indexing.cpp:1262-1349`), in order:
  a 2-D mask (`mask_key`, `:986-1015`) -> `gather_dense_masked` (dense) or positions then
  `gather_dense_points` or `gather_rows_points` (chosen by the binding's own heuristic
  `pos.count * 64 >= touched * cols`, `:1277`), or the element gather; one element
  (`pending_product_value`, then `element_get`); a block matrix (step-1 window: `grid->window`,
  else `gather_rows` / `gather_rows_flat`); a dense class (`dense_getitem`, `:558-580`: a window is
  a **view built in the binding** by `slice_dense_matrix`, `:347-385`, a strided slice a
  `lazy_selection`, an integer axis `gather_dense_line`, the rest `gather_dense` /
  `gather_dense_points`); a structured class: `principal_window` (`:1183-1243`), `lazy_selection`,
  `pending_product_window` / `window_copy` for consecutive columns, else the binding's own
  `gather` (`:1148-1174`).
- **`gather` (`matrix_indexing.cpp:1148-1174`) is a private reader and writer**: by-rows when the
  selection takes a sixteenth of each row (`:1151-1152`, a constant 16), else 2^16-element chunks
  (`kChunk`, `:1163`) read element by element through `typed.get` / `viewed_element` /
  `get_element_as_complex` into `std::vector` scratch (`ValueChunk`, `:1063-1066`), then written
  into a factory-made result: values through `io::Stored`, bits raw (`write_bits`: a chunk ends inside a word).
- **Set path** (`matrixbase_setitem_dispatch`, `:1351-1389`): `refuse_time_values`; a block matrix
  takes one element only (`:1353-1359`); a mask: positions first (so `A[A] = False` needs no copy),
  then `fold_value_view_for_write`, then `dense_assign` (dense) or `setitem_elementwise`; one
  element: `element_set_checked` (`:810-819`: the causal-set source's order check,
  `order::edit_violation`, under `PersistentObject::CheckedWrite`); otherwise fold, then
  `dense_setitem` (`:622-648`: unit-step columns as a run, long strided columns as positions in a
  `PoolScratch`) -> `dense_assign` -> **`scatter_dense` / `scatter_dense_run` with the GIL held**
  (`:615-616`), or `setitem_elementwise` (`:905-970`) for structured classes: `set_many` (checks
  all, then writes) or a typed loop with rollback (`:835-889`), else per-element `element_set` with
  the old values kept in a `std::vector<py::object>` for rollback (`:960-969`).
- **Writes do not go through the sink.** Every write path ends in a class's `set` / `set_many` /
  `fill`, or Gather's scatter pointer writes after `ensure_unique`; none uses `io::Stored`.
- **The view rule is applied through `ViewValue.hpp`** (`view_value`, `hermitian_diagonal`,
  `scalar::wrap_scale`), but **`fold_value_view_for_write` (`:710-788`) is a structure rule and a
  kernel in the binding**: its own `stored(i, j)` predicate per structure (`:728-739`), a full
  r x c loop of typed `get` / `set` (n^2 visits for a diagonal that stores n), with the GIL held,
  unwatched, unplanned. `vector_fold_value_view` (`bind_vector.cpp:89-115`) is its second copy.
- **The value of an assignment is converted through NumPy** when it is not a same-dtype PyCauset
  matrix: `normalize_assignment_value` exports a PyCauset matrix or vector of another dtype through
  `numpy.asarray` (`matrix_indexing.cpp:454-476`), and casts arrays with NumPy's `forcecast`
  (`:497`); `setitem_elementwise` calls `numpy.asarray`, `astype`, `broadcast_to`, `ravel`,
  `tolist` (`:926-943`); `vector_setitem` likewise (`bind_vector.cpp:249-254`). A PyCauset value of
  another dtype is thus exported, which the export guard can refuse.
- A list value is made into a `DenseMatrix<T>` by `std::make_shared` and per-element `set`
  (`:463-464`), and an array value is `memcpy`d raw into one (`:512-521`).
- **Structure decisions in the binding**: `principal_window` decides which structures keep their
  class under a principal window or `np.ix_(idx, idx)` (mirrored kinds in any order, triangles and
  diagonals only increasing, identity a new identity, lower triangle dense: `:1193-1219`).
- `vector_getitem` (`bind_vector.cpp:156-193`) sends dense slices and arrays to the matrix gather of
  the row, but keeps a per-element loop for other keys (`:174-192`); `vector_setitem_as_row`
  (`:200-221`) writes through the row and `adopt_storage`s a copied one.

### `_Destination` (in place and `out=`)

- `_Destination` (`bind_matrix.cpp:536-551`) is a context manager whose `__enter__` constructs a
  thread-local `core::Destination` over the matrix and whose `__exit__` records `taken`;
  `_assign` (`:552-555`) is `core::assign`. Python's `inplace.into`
  (`python/pycauset/_internal/api/inplace.py:28-63`) wraps the compute in it for matrices only
  (vectors never get a destination, `:44-46`), checks class, dtype and shape in Python, then
  `_assign`, else `out[...] = r` (the setitem path). The scope spans arbitrary Python code between
  enter and exit.

### Persistence bindings (`bind_persistence.cpp`)

- `PayloadHash` (`:34-73`), the checksum's kernel, lives in the binding, as does the
  derived-cache value codec (`_derived_cache_export` / `_import` `:133-194`, `_objects` `:199-288`:
  the `std::any` type table and the signatures M, V, VM, MM, VMM, MVM, E).
- `_write_payload` (`:307-343`) reads through `StoredRows::Cursor` on `choose_read_route` and writes
  through `io::Stored`, but **starts a thread per piece with `std::async`** (`:333`) outside the
  thread pool.
- `_save_pending` (`:409-444`) and `_write_dense_section` (`:464-489`) make an `entry_plan` and
  then only ask the static `Plan::place(bytes)` (`:428`, `:476`). `_save_pending` runs
  `mp->produce()` (the whole lazy product) with the GIL held and no adapter (`:431-433`), then
  reads the payload back for its checksum (`:440`). **`_write_dense_section` writes raw into the
  section's mapping** (`std::memcpy`, `:486`) under a raw `gil_scoped_release`.

### Order bindings (`bind_order.cpp`)

- `_order_line` (`:237-260`) is a kernel in the binding: a column is n scalar `r->pair(k, i)` tests,
  a row a bit unpack of `cursor()->words(i)`.
- `_order_family` "links" / "materialise" computes the triangle's word count from
  `access::layout_of(*L).offset(n - 1)` and copies the mapping raw (`:496-498`).
- The notice machinery (`:62-141`): warnings raised on pool threads wait in `g_notices` until the
  operation ends (`flush_notices`) or `_take_build_notices`; a second C++ warning emitter next to
  `warn_with_category` (`numpy_import.hpp:44-47`).

### Smaller facts

- `_norm_axis` copies a `std::vector<double>` raw into a `DenseVector` made with `make_shared`
  (`bind_core.cpp:122-123`).
- `_derived_cache_export_objects` builds the edge vectors with raw `std::copy` into `data()`
  (`bind_persistence.cpp:233-237`).
- `_debug_fill` (`bind_matrix.cpp:944-975`) is a third copy of the "stored positions per
  structure" table (`:960-965`).
- `bind_diagnostics.cpp:3-4` includes private headers of `src/compute/ooc/` for the test knobs
  `_set_gemm_panel_flops`, `_set_slab_bytes`, `_set_slab_group` (`:37-45`).
- `tools/check_dispatch.py`'s `structure_tests` regex (`:120`) only sees `get_structure()` compared
  or switched on directly: the switches on a local copy (`const auto st = mat.get_structure();
  switch (st)`, `matrix_indexing.cpp:711-739`, `:1188-1219`; `bind_matrix.cpp:947-965`) are not
  counted, so the bindings' structure rules are under the ratchet's radar.
- `bind_block_matrix` is not a peer of the other `bind_*` calls: it is called from
  `bind_matrix_classes` (`bind_matrix.cpp:768`).

## Adoption

Routines owned by the bindings. Cells: dtype, class, kernel, reads, plan, sizes, writes, scratch,
progress, lazy.

| Routine | Dtype | Class | Kernel | Reads | Plan | Sizes | Writes | Scratch | Progress | Lazy / derived |
|---|---|---|---|---|---|---|---|---|---|---|
| NumPy import (`matrix_from_numpy`, `numpy_import.hpp:254`) | yes (`numpy_dtypes.hpp` table) | n/a (dense) | own (`copy_strided`, `pack_bools`) | n/a (ndarray) | no | own (1 MiB, 32 x 32 tiles, 16384 pieces) | **raw** into `data()`, mapped if file-backed | stack tile | part: watched only from 2^18 elements and 1 MiB | n/a |
| NumPy export (`export_numpy`, `bind_matrix.cpp:164`) | yes (table) | n/a | own copy / `convert` / `write_out` | a causal matrix and values: the **mapping** (`stored_row().ptr`, `get_data()`); dense bits: `io::dense_rows` | part: guard only (`Plan::require_export`) | own (`kGilFreeElements`) | ndarray | n/a | part: S form, watched from 2^18 | reads pending: through the runner |
| element read (`element_get`, `matrix_indexing.cpp:665`) | yes (view rule) | n/a | own | value reader by element (`get`) | n/a | n/a | n/a | n/a | n/a | yes: `pending_product_value` first |
| element write (`element_set_checked`, `:810`) | part: `py_to_element` own NumPy rules | yes (class `set`) | own | n/a | n/a | n/a | class `set` (mapping) | n/a | no (O(1); but folds a view first: O(n^2)) | n/a |
| view fold (`fold_value_view_for_write`, `:710`) | yes (`view_value`) | **no**: own stored-position table `:728-739` | own loop | `get` per element | **no** | n/a | class `set` per element | none | **no** (GIL held) | n/a |
| dense gathers (`dense_getitem`, `:558`) | a's dtype | no: dense | Gather.hpp | Gather (row reader, Layout) | yes in Gather (`entry_plan`) | Gather's | Gather (sink) | Gather's | part: `release_gil_if_large` own 2^18 | `lazy_selection` for steps |
| structured gather (`gather`, `:1148`) | a's dtype | no: dense | own | `gather_rows` or `get` per element | **no** | own (16, 2^16) | `io::Stored`; bits **raw** (`write_bits`) | `std::vector` (`ValueChunk`) | part: W by selection size | no |
| principal window (`:1183`) | a's dtype | **local** (`:1193-1219`) | `window_copy`, `pack_as`, `packed_principal_window` | engine | via engine | engine | engine | engine | W | yes: `pending_product_window` |
| mask get (`:1265-1283`) | a's dtype | no: dense vector | `gather_dense_masked`, `index_positions`, `gather_rows_points` | engine | engine | part: own route rule `:1277` | engine | engine | W | no |
| dense scatter (`dense_assign`, `:590`) | part: value cast by NumPy (`:497`) or `convert` | n/a | `scatter_dense` (Gather.hpp) | n/a | no | n/a | pointer writes after `ensure_unique` (not the sink) | `PoolScratch` for long strided columns | **no**: GIL held, no `GilKept` | n/a |
| structured scatter (`setitem_elementwise`, `:905`) | part: NumPy `astype` and `tolist` | yes (`set_many`, class rules) | own | `get` for rollback | no | n/a | class `set` / `set_many` | `std::vector<py::object>`, `unique_ptr<E[]>` | **no** | n/a |
| vector slice read (`vector_getitem`, `bind_vector.cpp:174-192`) | yes (view rule) | n/a | own | `get` per element | no | n/a | class `set` per element | none | no | n/a |
| vector write (`vector_setitem`, `bind_vector.cpp:224`) | part: NumPy `asarray` / `tolist` | n/a | through the row, else own | n/a | no | n/a | class `set` | `std::vector<py::object>` | no | n/a |
| `fill` (`bind_matrix.cpp:595`) | part: `element_from_py` | yes | class `fill` | n/a | no | n/a | class `fill` | n/a | K (GIL kept by rule) | n/a |
| `_norm_axis` (`bind_core.cpp:120`) | yes (float64) | n/a | engine `vector_norms` | engine | engine | engine | **raw** memcpy | `std::vector` | E | n/a |
| `_write_payload` (`bind_persistence.cpp:307`) | n/a | n/a | own hash + copy | StoredRows cursor, `choose_read_route` | **no** | `kStreamPieceBytes` | sink (`io::Stored`) | none | yes (`long_run_tick`) | n/a |
| `_payload_checksum` / `_CacheCheck` (`:85`, `:345`) | n/a | n/a | own hash | StoredRows cursor | no | `kStreamPieceBytes` | n/a | none | yes (ticks) | derived: checks saved values |
| `_save_pending` (`:409`) | n/a | n/a | the recipe's producer | recipe | yes (`entry_plan("save")`), then only `Plan::place` | producer's | section via `Destination` | producer's | **no** for produce (GIL held); S for the checksum | yes: computes a pending result |
| `_write_dense_section` (`:464`) | given | dense | `convert` | engine | yes (`entry_plan("save_npy")`) | engine | `Destination`; fallback **raw** memcpy `:486` | engine | **no** (raw release) | yes |
| `_storage_from` (unpickle, `bind_matrix.cpp:819`) | given | given | `core::copy_into` | buffer | no | n/a | `copy_into` (core) | none | S | n/a |
| `_storage_buffer` (pickle, `:803`) | n/a | n/a | none | mapping (array over it) | no | n/a | n/a | none | runner for pending | yes: realizes a pending product |
| derived-cache export / import (`bind_persistence.cpp:133-288`) | n/a | n/a | own codec | cache snapshot | n/a | n/a | **raw** `std::copy` for edges | `std::vector` | - | yes (the cache's on-disk form) |
| `_order_line` (`bind_order.cpp:237`) | n/a (bits) | n/a | **own** pair loop / bit unpack | relation `pair`, `cursor()->words` | no | n/a | ndarray | none | no (raw release) | builds nothing |
| `_order_family` (`bind_order.cpp:408`) | given | n/a | order families | relation | inside the family | family's | ndarray; raw memcpy of the mapping | family's | no (raw release) | n/a |
| `_points_matrix` (`bind_order.cpp:319`) | float64 | dense | own | coords | no | n/a | class `set` per element | none | no | n/a |
| `_debug_fill` (test, `bind_matrix.cpp:944`) | given | **local** table `:960-965` | own | ndarray | no | n/a | class `set` per element | none | no | n/a |
| `huge_int_compare` (`operand.hpp:136`) | local (bool result) | **local** (dense bool) | own `fill` | none | no | n/a | class `fill` | none | no | n/a |

## Key call paths

- **`A @ B`**: `matmul_mm` (`bind_matrix.cpp`) opens `OperationName("matrix product")` ->
  `operand_of(B)` -> `without_gil(Work::Cubic, {A, B}, ..., blas)` (pins, `BlasTurn` from 2^24 work,
  `run_watched` from 2^18) -> `dispatch_matmul` -> the result cast to its structure's class
  (`structure_class_of`).
- **`A + 2`**: `matrix_arith` -> `operand_of` (a weak Python int, `to_scalar_arg`) -> `scalar_op`
  under `without_gil(..., Release::Early)`.
- **`M[i, j]`**: the CPython slot (`fast_subscript.hpp`) -> `pending_product_value`, else
  `element_get`; `M[i, j] = v`: `element_set_checked` (the order check for an `Order` set).
- **`M[rows, cols]`**: `matrixbase_getitem_dispatch` (`matrix_indexing.cpp`) -> a view, a
  `lazy_selection`, a Gather entry, or the binding's own `gather`.
- **`pc.matrix(ndarray)`**: `_asarray` -> `normalize_numpy` -> `matrix_from_numpy`
  (`numpy_import.hpp`) -> `ObjectFactory::create_matrix` under `UninitializedStorage` -> raw copy.
- **`np.asarray(M)`**: `__array__` -> `_to_numpy_fast` -> the export guard (`Plan::require_export`)
  -> `export_numpy` (`bind_matrix.cpp`).
- **A lazy result read under the GIL**: the runner installed by `MemoryMapper::set_runner`
  (`bindings.cpp`) computes it through `without_gil(1e18, ...)` ("computing a lazy result").

## Where to read more

- `documentation/internals/Bindings & Dispatch.md`: the layers, the rules, the GIL adapter, fast
  subscripts, fancy indexing.
- `documentation/dev/design/VECTORS_AS_MATRICES.md`, "The operand front": the reason for
  `operand.hpp`.
- `documentation/dev/design/MEMORY_PLAN.md` §3.6: `Destination`; `documentation/dev/design/LAZY.md`
  (the runner, pending storage); `documentation/dev/design/DERIVED_CACHE.md` D.3 (the cache's saved
  values); `documentation/internals/PyCauset Container Format.md` (payload, checksum).
- `include/pycauset/core/LongRun.hpp` (watched calls, ticks, hooks the bindings install);
  `include/pycauset/core/Destination.hpp`; `include/pycauset/math/ViewValue.hpp`;
  `include/pycauset/math/Gather.hpp`.
- `tests/engine/test_gil_audit.py`, `tests/engine/test_element_access.py`,
  `tests/engine/test_api_surface.py`.
