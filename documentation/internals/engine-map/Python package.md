# Python package

Chapter of the [[internals/Architecture|engine map]]. The package `python/pycauset` is the public face of the engine: 241 public names, the
ndarray-style methods installed on the native classes, the operand rule for NumPy arrays and
lists, persistence (the `.pycauset` container), settings, causal sets, plots and the builder page.
Every public function runs inside a progress name (`operation_names`), checks its arguments, then
reaches the extension module `pycauset._pycauset`. NumPy is the oracle, never a backend: where a
Python routine still composes values (means, variances, causal-set lines and layers) this chapter
names it, because each is a place the engine could own.

## Charts and components

### The package and how it reaches the engine

```mermaid
flowchart TB
    subgraph FACADE["__init__.py: the facade"]
        env["OPENBLAS_THREAD_TIMEOUT=18"]
        reexp["re-exports of api/*, dtype tokens, warning classes, native classes"]
        getattr_["__getattr__: native names (get_num_threads, MatrixBase, ...), vis on first use"]
        modcls["PycausetModule: debug_mode property"]
        names["operation_names.install: every public function, CausalSet method, listed matrix methods"]
    end
    subgraph API["_internal/api: public functions by area"]
        construct["construct.py: matrix, vector, array, asarray, zeros, causal_matrix, symmetric, diag, causet, pauli_jordan"]
        arith["arithmetic.py: matmul, dot, add ... divide, kron, inner, tensordot, multi_dot, diff, materialize"]
        binary["binary.py: 24 two-operand functions, divmod, // % shift operators"]
        ufuncs["ufuncs.py: 41 unary functions, array_ufunc"]
        elem["elementwise.py: round, clip, where, nan_to_num, angle, real, imag, conj"]
        red["reductions.py: sum ... nanmean, var, std, norm, scans, the reduction methods"]
        shapes["shapes.py: reshape, ravel, triu, tril, eye, full, arange, linspace, flip, concatenate, block"]
        idx["indexing.py: nonzero, argwhere, flatnonzero, where"]
        linalg["linalg.py and eigen.py: thin forwards to ops.py"]
        io["io.py: save, load, info, to_numpy, npy, npz, convert_file"]
        settings["settings.py: memory, threads, backing dir, progress, order route, IO traces, bool print"]
        plots["plots.py and build.py"]
        inplace["inplace.py: out= and A op= x"]
        methods["methods.py: install() patches the native classes"]
    end
    subgraph GLUE["_internal: shared Python pieces"]
        ops["ops.py: _import_operand, _traced, the linear algebra and eigen glue"]
        mapi["matrix_api.py, dtypes.py, coercion.py: import, dtype tokens, placement"]
        pers["persistence.py, stored.py, container.py, fs.py, provenance.py"]
        guard["export_guard.py, formatting.py"]
        obs["io_observability.py, debug.py, warnings.py, storage.py, context.py"]
    end
    subgraph SETS["causal sets"]
        causet["causet.py: CausalSet, Coordinates"]
        space["spacetime.py: MinkowskiDiamond, DeSitter, FLRW, KOrder"]
        synth["synthetic.py: chain, antichain, percolation, product_order, poset"]
        vis["vis.py: plotly figures"]
        web["_web/builder.html: the builder page (JavaScript)"]
    end
    NATIVE["_pycauset: src/bindings.cpp and src/bindings/*"]
    FACADE --> API
    API --> ops
    API --> mapi
    io --> pers
    methods --> guard
    methods --> pers
    inplace --> NATIVE
    ops --> NATIVE
    mapi --> NATIVE
    pers --> NATIVE
    guard --> NATIVE
    obs --> NATIVE
    construct --> causet
    causet --> NATIVE
    space --> NATIVE
    synth --> NATIVE
    plots --> vis
    plots --> web
    vis --> causet
    names --> NATIVE
```

### A public call, end to end

```mermaid
sequenceDiagram
    participant U as "user code"
    participant N as "operation_names.named"
    participant A as "api function"
    participant O as "ops (traced) / _import_operand"
    participant B as "binding (bind_*.cpp)"
    participant E as "engine entry (src/math, src/order)"
    U->>N: "pc.solve(A, b)"
    N->>B: "_operation_enter(b'linear solve')"
    N->>A: "linalg.solve: debug line if debug_mode"
    A->>O: "ops.solve: io_observer.trace if set_io_trace"
    O->>B: "_trace_open (debug_trace log on)"
    O->>O: "operands: NumPy or lists imported (_import_operand or a local rule)"
    O->>B: "_native.solve(a, b)"
    B->>E: "without_gil: pycauset::solve (Decompositions.cpp)"
    E-->>B: "result object (plan, reads, writes inside)"
    B-->>O: "Python object of its class"
    O->>B: "_trace_close: kernel and plan lines"
    N->>B: "_operation_exit()"
    N-->>U: "result"
```

For `out=`: `inplace.into` opens `_native._Destination(out)` around the call, checks class,
dtype and shape, and hands the result to `_native._assign` (or `out[...] = r`).

### Persistence

```mermaid
flowchart LR
    save["pc.save(obj, path)"] --> grid{"BlockMatrix?"}
    grid -- yes --> sg["_save_grid: one section per leaf"]
    grid -- no --> cs{"CausalSet?"}
    cs -- yes --> req["_require_order (Python validation if written)"]
    req --> pts["points: _points_matrix; keep_matrix: _build_bits"]
    cs -- no --> sf
    pts --> sf["stored.stored_form: _bit_view_parts or _materialize_for_save"]
    sf --> der["_derived_cache_export(_objects), _engine_stamp"]
    der --> stg["_create_staging: .part sibling, sweep of dead parts"]
    stg --> pend{"pending result?"}
    pend -- yes --> sp["_save_pending: entry_plan save, Destination into the section"]
    pend -- no --> wp["_write_payload: choose_read_route, StoredRows, io::Stored, checksum"]
    sp --> sec["_write_section: points, labels, derived objects"]
    wp --> sec
    sec --> com["_commit: metadata block, header slot, fsync, fs.replace, dir fsync"]
    sg --> com
    com --> take["_take_saved: a pending result now maps the file"]
    load["pc.load(path)"] --> ident["retry while the file identity changes (50)"]
    ident --> hdr["container: active slot, typed metadata"]
    hdr --> parse["stored.parse, min_bytes check"]
    parse --> open["_open_storage: copy-on-write mapping; _storage_bytes check"]
    open --> view["_view_over: _restore_conjugated, _bit_view_from"]
    view --> ver{"verify?"}
    ver -- yes --> chk["_payload_checksum"]
    ver -- no --> lz["_payload_check: lazy check kept with the derived values"]
    view --> lc["_load_causet: spacetime _rebuild, points to NumPy, _EmbeddedPoints, sampler check, labels"]
    lz --> imp["_derived_cache_import(_objects) when engine stamp and shape match"]
    pickle["pickle: __reduce_ex__"] --> sb["stored_form, _storage_buffer (ensure a pending result)"]
    sb --> unp["_unpickle: stored.parse, _storage_from"]
```

### Settings and engine state

```mermaid
flowchart LR
    envv["environment at import: PYCAUSET_BACKING_DIR, _MEMORY_LIMIT, _PROGRESS, _IO_TRACE"] --> init["settings.init, context.py"]
    init --> root
    sml["set_memory_limit"] --> bud["core::budget::set_limit"]
    smr["set_memory_reserve"] --> gov["MemoryGovernor safety margin"]
    smp["set_memory_pool"] --> pool["BufferPool limit"]
    snt["set_num_threads"] --> thr["ThreadPool and BLAS threads (BlasGuard.cpp)"]
    sbd["set_backing_dir"] --> root["set_storage_root (engine) and storage.Runtime (Python)"]
    spr["set_progress"] --> lr["binding progress flag, LongRun lines"]
    sor["set_order_route"] --> route["order::route"]
    sio["set_io_trace, last_io_trace"] --> trace["context.io_observer, debug_trace log"]
    dbg["pc.debug_mode"] --> sink["debug_trace event sink"]
    seb["set_export_max_bytes"] --> exp["NumPy export guard limit"]
    plc["storage=, max_in_ram_bytes="] --> tp["_set_thread_placement: budget thread request"]
    sbp["set_bool_print"] --> fmt["formatting.py only"]
```

### Causal sets: from Python to the order layer

```mermaid
flowchart TB
    sp["Spacetime.sprinkle(n, seed, density)"] --> spr["CausalSet._sprinkled: seed stream (sha256), Poisson n in NumPy"]
    spr --> pts["_sprinkle_points: Sprinkler::sprinkle_points"]
    pts --> ep["_EmbeddedPoints: points in RAM"]
    ep --> rm["_relation_matrix: order::relation_matrix (bits on first need)"]
    mat["CausalSet(matrix or poset string), pc.causet"] --> chk["_order_bits, _order_matrix: _causal_input_check, trace, causal_matrix"]
    chk --> val["validate_causal_matrix: trace, M and M.T, M @ M, sum (Python)"]
    syn["synthetic: chain, poset, product_order"] --> edges["_closed: CSR in NumPy, _Edges, _closure"]
    syn2["transitive_percolation"] --> perc["_percolation: order::percolation"]
    rm --> cset["CausalSet: C, points, labels, seed"]
    val --> cset
    edges --> cset
    perc --> cset
    cset --> links["links: _transitive_reduction (links, cached)"]
    cset --> iv["interval_abundances, interval_layers: _interval_counts (intervals, cached)"]
    cset --> rk["layers, longest_chain: _chain_ranks, _longest_chain (ranks cached)"]
    cset --> rs["restrict: _restrict_bits or new points"]
    cset --> ln["past, future, interval: _order_line, NumPy positions"]
    cset --> rf["relation_fraction: sum"]
    cset --> pj["pauli_jordan: C - C.T or links"]
    cset --> ch["is_chain, is_antichain: the relations of restrict(elements), counted"]
    cset --> mv["Coordinates writes: _inside (NumPy), _moved_matrix"]
    cset --> pl["vis: C[list][:, list] export, argwhere of links"]
```

### Components

| Component | Files | What it owns or decides | Key entry points | Who calls it | What it calls | Deeper doc |
|---|---|---|---|---|---|---|
| Facade | `__init__.py`, `__init__.pyi` | the public names (`__all__`, 241 names), dtype tokens, `OPENBLAS_THREAD_TIMEOUT`, the module class, `__getattr__` for native names | import, `__getattr__`, `__dir__` | users | every api module, `methods.install`, `settings.init`, `operation_names.install` | this chapter, `Public API Contract.md` |
| Context | `_internal/context.py` | loading `_pycauset` once (Windows DLL paths), `MATRIX_CLASSES`, the IO observer | `native`, `io_observer` | every module | the extension | this chapter |
| Operation names | `_internal/operation_names.py` | the progress name of each public function, `pc.synthetic` function, CausalSet and space method and listed method; `LABELS` | `install`, `named`, `label` | `__init__.py` last | `_operation_enter / _exit` (`src/bindings.cpp`) | `core/LongRun.hpp` |
| I/O ledger | `_ledger.py` | measures one call's reads (gate and explicit), writes, raw writes and temporaries per storage; `squeeze` sets the past-memory conditions | `measure`, `squeeze`, `breaches` | `tests/atlas/io_column.py`, `tools/io_ledger_sweep.py` | `_io_ledger_*`, `_debug_read_gate_*` (`bind_diagnostics.cpp`) | `core/IoLedger.hpp`, `core/ReadGate.hpp` |
| Construction and import | `api/construct.py`, `_internal/matrix_api.py`, `_internal/dtypes.py`, `_internal/coercion.py` | the dtype of Python data (`python_int_dtype`, `infer_sequence_dtype`), dtype tokens (`normalize_dtype`, `DType`), sizes, RAM or file placement per call | `matrix`, `vector`, `array`, `asarray`, `allocate`, `from_array`, `files_above` | api, causet | `_asarray`, class constructors, `_set_thread_placement` | `DType System.md` §3, `Storage Semantics.md` |
| Operand rule | `_internal/ops.py` (`_import_operand`, `_is_scalar`, `_scalar`, `elementwise`) | what a non-PyCauset argument becomes | `_import_operand` | 27 call sites | `_asarray`, `matrix_api.Matrix` | this page |
| Linear algebra glue | `_internal/ops.py`, `api/linalg.py`, `api/eigen.py` | argument checks, NumPy's error messages, iterative eigensolver tolerances (`default_tol`), `matrix_power`, `cond` | `solve`, `inv`, `eigh`, `_top_k`, `norm`, `matrix_rank` | api | `bind_math.cpp` | `Linear Algebra Operations` guide |
| IO traces | `_internal/io_observability.py`, `ops._traced` | the record of the last traced call (operands, kernels, plan) | `set_io_trace`, `last_io_trace` | `ops.py` functions | `_trace_open / _trace_close` | `documentation/docs/functions/pycauset.last_io_trace.md` |
| Element-wise front | `api/arithmetic.py`, `api/binary.py`, `api/ufuncs.py`, `api/elementwise.py` | which binding a function name reaches; vectors as rows; `array_ufunc` dispatch of NumPy ufuncs | `apply`, `array_ufunc`, `_make` | users, NumPy | `_binary_function`, `_unary_math`, `_elementwise_params`, `_ternary`, operators | `Adding Operations.md` |
| Reductions front | `api/reductions.py` | axis handling, keepdims, NumPy kwargs refused, the composed means and variances, nan warnings | `_along`, `_sum_post`, `_variance`, `_scan` | users, methods | `sum`, `_reduce_axis`, `_extremes`, `_scan`, ... | this page |
| Shapes front | `api/shapes.py`, `api/indexing.py` | shape arithmetic, grids for joins, zero blocks | `reshape`, `concatenate`, `block`, `zero_blocks` | users | `_reshape`, `_ravel`, `_band`, `_flip`, `BlockMatrix`, `_index_positions` | `Block Matrices.md` |
| Destination front | `api/inplace.py` | `out=` and augmented assignment: class, dtype, shape checks | `into`, `maybe_into`, `METHODS` | element-wise, scans | `_Destination`, `_assign` | `core/Destination.hpp` |
| Method installer | `api/methods.py` | the ndarray-style surface on native classes, pickling, export hook, `astype`, `copy` | `install` | `__init__.py` | export guard, stored, reductions, shapes | this chapter |
| Export guard | `_internal/export_guard.py` | the byte estimate of an export, the limit check | `export_to_numpy`, `estimate_materialized_bytes` | `__array__`, `to_numpy`, vis, persistence | `_to_numpy_fast`, `_export_check` | `numpy_export_guard.hpp` |
| Printing | `_internal/formatting.py` | NumPy-like `repr` / `str`, bool cell style | `MatrixMixin`, `_shown_values` | every class | element reads, guarded export | none |
| Persistence | `_internal/persistence.py`, `stored.py`, `container.py`, `fs.py`, `provenance.py` | the file protocol (staging, commit, retry), the stored record, the container encoding, provenance, the CausalSet record | `save`, `load`, `info`, `staged`, `stored_form`, `open_stored` | `api/io.py`, methods (pickle) | `bind_persistence.cpp`, `_open_storage` | `PyCauset Container Format.md`, `Storage Semantics.md` |
| NumPy files | `api/io.py` | `.npy` / `.npz` headers, mapped or panel import, export | `load_npy`, `save_npy`, `convert_file` | users | `_open_storage`, `_write_payload`, `_write_dense_section` | `documentation/docs` io pages |
| Settings | `api/settings.py`, `_internal/storage.py`, `_internal/debug.py` | environment at import, the backing directory's Python copy and its cleanup, defaults of pool and reserve | `init`, `set_*`, `get_*` | users | `bind_core.cpp`, `bind_diagnostics.cpp`, `src/bindings.cpp` | `Storage Semantics.md` |
| Warnings | `_internal/warnings.py` | categories and the user's line | `warn` | everything | `warnings.warn` | `Warnings & Exceptions.md` |
| CausalSet | `causet.py` | the set object: order, points, labels, seed, density; validation; Coordinates; the poset string | `CausalSet`, `validate_causal_matrix`, `_order_bits`, `_sprinkled` | users, construct, persistence, synthetic, vis | `bind_order.cpp`, `bind_math.cpp` (causal questions) | `Order Layer.md` |
| Spacetimes | `spacetime.py` | the region objects, their file arguments, sampler version, a NumPy `_inside` | `sprinkle`, `is_causal`, `_rebuild` | causet, persistence | `bind_causet.cpp` | `Order Layer.md` |
| Synthetic orders | `synthetic.py` | stream keys for percolation, CSR for chains, posets, product orders | `chain`, `poset`, `transitive_percolation` | users | `_Edges`, `_closure`, `_percolation` | `Order Layer.md` |
| Plots | `vis.py`, `api/plots.py` | subsets for plotting, plotly figures | `plot_hasse`, `plot_embedding`, `plot_causal_matrix` | users, CausalSet | gathers, export, `links`, `layers` | `documentation/docs` plots |
| Builder | `api/build.py`, `_web/builder.html` | a browser page that draws a set; its own JS analysis and container writer | `build` | users | local HTTP server, `pc.causet`, `_EmbeddedPoints` | `tools/check_builder.js` |

### Every public name

The 241 names of `pycauset.__all__`, by area. "Decided in Python" names what the Python function
decides itself beyond argument checks; "nothing" means a thin forward.

#### Construction and import

| Public names | Python function | Native binding(s) | Engine entry | Decided in Python |
|---|---|---|---|---|
| `matrix`, `array` | construct.matrix / construct.array (`api/construct.py:144`, `:224`) -> `matrix_api.Matrix` / `from_array` | `_asarray`; `BlockMatrix(rows)` for a grid of matrices | `matrix_from_numpy` / `vector_from_numpy` (`src/bindings/numpy_import.hpp:254,270`); grid: `BlockMatrix.cpp` | dtype for lists: `dtypes.infer_sequence_dtype` / `python_int_dtype` (Python ints int32); NumPy data cast by `ndarray.astype` before import (`matrix_api.py:97`); placement `_set_thread_placement` (`matrix_api.py:54-75`) |
| `vector` | construct.vector (`api/construct.py:52`) | `_asarray` | `vector_from_numpy` (`numpy_import.hpp:270`) | same dtype rule as matrix |
| `asarray` | construct.asarray (`api/construct.py:930`) | `_asarray` | `numpy_import.hpp` | NumPy's dtype for lists (Python ints int64): a second rule beside `python_int_dtype` |
| `zeros`, `ones`, `empty` | construct._allocate_like (`api/construct.py:394`) -> `matrix_api.allocate` | `DenseMatrix(r, c, dtype)`, `DenseVector(n, dtype)`, `.fill(1)` for ones | `ObjectFactory` via the class constructors (`bind_matrix.cpp`); `fill` through the class | placement by a Python byte estimate (`export_guard.estimate_materialized_bytes`): bool counted 1 byte an element |
| `full` | shapes.full (`api/shapes.py:465`) | `_allocate_like` then `.fill(v)` | as zeros | dtype from `np.asarray(fill_value).dtype` (`shapes.py:512`): Python int int64 |
| `identity`, `I`, `eye` | construct.identity (`:993`), shapes.eye (`shapes.py:416`) | `IdentityMatrix(n, m, dtype)`; eye k != 0: `_band(ones, k, k)` | `IdentityMatrix` class; `gather_band` (`src/math/Gather.cpp:2226`) | `I` is the class itself |
| `tri` | shapes.tri (`shapes.py:369`) | `tril(ones((n, m)))` | `gather_band` / `pack_as` | materialises an n x m ones matrix first |
| `arange`, `linspace` | shapes.arange / linspace (`shapes.py:520`, `:585`) | `_linear_vector` | `linear_vector` (`src/math/VectorOps.cpp:134`) | dtype from `np.result_type` (`shapes.py:568, 636`); linspace's step computed in Python floats |
| `diag`, `diagonal` | construct.diag / diagonal (`:1249`, `:1317`) | `_diagonal_from_vector`, `_diagonal` | `diagonal_from_vector` (`Conversions.cpp:293`), `diagonal_of` (`VectorOps.cpp:149`) | array-likes through `_input_array` (own flatten and dtype inference, `:1047`) |
| `symmetric`, `antisymmetric`, `hermitian` | construct._validated (`:1083`), hermitian (`:1196`) | `_has_structure`, `_pack_as`, `_cast` | `has_structure` (`StructureChecks.cpp:252`), `pack_as` (`Conversions.cpp:226`), `convert` (`Conversions.cpp:142`) | rtol 1e-5 / atol 1e-8 defaults in Python |
| `causal_matrix` | construct.causal_matrix (`:574`) | `TriangularMatrix.random`, `TriangularMatrix(n, dtype)`, `_causal_input_check`, `_pack_as(.., 'triangular')`, `!= 0` | `DenseBitMatrix::random` (`bind_matrix.cpp:709`), `causal_input_check` (`StructureChecks.cpp:297`), `pack_as` | `causal_matrix.random` is `TriangularMatrix.random` |
| `natural_labelling` | construct.natural_labelling (`:867`) | `_order_bits` checks, `_natural_labelling` | `natural_labelling` (`src/math/CausalMatrix.cpp:140`) | labels returned as a read-only NumPy int64 array |
| `pauli_jordan` | construct.pauli_jordan / `_pauli_jordan_of` (`:661`, `:734`) | `C - C.T`, `* 0.5j`; d = 4: `CausalSet.links()` then `L - L.T` | `subtract` / `scalar_op` (Elementwise.cpp, ScalarOps.cpp); `transitive_reduction` (`CausalMatrix.cpp:34`) | prefactor sqrt(rho) / (2 pi sqrt 6) in NumPy scalars |
| `causet`, `CausalSet` | construct.causet (`:757`) -> `CausalSet.__init__` (`causet.py:343`) | `_causal_input_check` (3 to 4 times), `trace`, `_pack_as`, `_order_view`, then `validate_causal_matrix` (`@`, `&`, `sum`) | see the CausalSet table | nothing |
| `build` | build.build (`api/build.py`) | `to_numpy(c.C)`, `_EmbeddedPoints`, `pc.causet` | order layer through `CausalSet` | a local HTTP server serving `_web/builder.html`; at most 500 elements |

#### Element-wise arithmetic and logic

| Public names | Python function | Native binding(s) | Engine entry | Decided in Python |
|---|---|---|---|---|
| `add`, `subtract`, `multiply`, `divide` | arithmetic.* -> `inplace.maybe_into` -> `ops.elementwise` (`ops.py:110`) | the operators `+ - * /` (`matrix_arith`, `bind_matrix.cpp:249`; `vector_arith`, `bind_vector.cpp`) | `add`, `subtract`, `elementwise_multiply`, `elementwise_divide` (`src/math/Elementwise.cpp:804-819`); scalars `scalar_op` (`ScalarOps.cpp:340`) | `out=`: `_Destination` + `_assign` |
| `bitwise_and`, `bitwise_or`, `bitwise_xor` | ops.bitwise_* (`ops.py:130-146`) | `& | ^` (`matrix_bitwise`, `bind_matrix.cpp:84`) | `bitwise` (`src/math/Bitwise.cpp:41`) | traced |
| `bitwise_not`, `invert` | ops.bitwise_not (`ops.py:122`) | `~` (`__invert__`, `bind_matrix.cpp:622`) | `bitwise_not` (`Bitwise.cpp:65`) | nothing |
| `bitwise_nand`, `bitwise_nor`, `bitwise_xnor` | ops.bitwise_n* (`ops.py:148-163`) | `~(a & b)` etc. | `bitwise` then `bitwise_not` | two engine passes and one intermediate (engine could own: a `BitwiseOp` each) |
| `floor_divide`, `remainder`, `mod`, `fmod`, `left_shift`, `right_shift`, `power`, `float_power`, `maximum`, `minimum`, `fmax`, `fmin`, `gcd`, `lcm`, `logical_and`, `logical_or`, `logical_xor`, `hypot`, `arctan2`, `copysign`, `logaddexp`, `logaddexp2`, `heaviside`, `nextafter`, `ldexp` | binary._make -> `binary.apply` (`api/binary.py:53`) | `_binary_function(name, x, y)` (`bind_math.cpp:85`) | `binary_function` (`src/math/BinaryFunctions.cpp:230`) | vectors go as rows (`_row_matrix`, `_vector_of_row`); `mod` is `remainder` |
| `divmod` | binary.divmod_ (`binary.py:73`) | `_binary_function` twice | `binary_function` x 2 | two passes over the operands (engine could own one pass with two outputs) |
| `absolute`, `abs`, `sign`, `sqrt`, `cbrt`, `square`, `exp`, `exp2`, `expm1`, `log`, `log2`, `log10`, `log1p`, `sin`, `cos`, `tan`, `arcsin`, `arccos`, `arctan`, `sinh`, `cosh`, `tanh`, `arcsinh`, `arccosh`, `arctanh`, `floor`, `ceil`, `trunc`, `rint`, `reciprocal`, `fabs`, `deg2rad`, `rad2deg`, `radians`, `degrees`, `isnan`, `isinf`, `isfinite`, `signbit`, `isposinf`, `isneginf`, `logical_not`, `isreal`, `iscomplex` | ufuncs._make -> `ufuncs.apply` (`api/ufuncs.py:106`) | `_unary_math(x, name)` (`bind_math.cpp:64`) | `unary_math` (`src/math/ElementwiseMath.cpp:454`) | `abs` / `radians` / `degrees` are aliases; `np.sin(M)` and the other NumPy ufuncs reach the same through `array_ufunc` |
| `round`, `around`, `clip`, `nan_to_num`, `angle` | elementwise.* (`api/elementwise.py:33-194`) | `_elementwise_params` (`bind_math.cpp:110`); clip with array bounds: `_ternary('clip')` | `round_decimals`, `clip`, `nan_to_num`, `angle` (`src/math/ElementwiseParams.cpp`); `clip` (`Select.cpp`) | `out=` refused |
| `where` | indexing.where (`api/indexing.py:110`) -> `elementwise.where3` | `_ternary('where')`; one argument: `_index_positions` | `where` (`src/math/Select.cpp:93`) | scalar pair reshaped in NumPy to a 1-element operand |
| `real`, `imag`, `conjugate`, `conj` | elementwise.real / imag / conjugate (`:216-278`) | `_unary_math('real' / 'imag')`, `.conj()`, bool: `astype('int8')` | `unary_math`; conj is a view flag | nothing |
| `materialize` | arithmetic.materialize | `materialize` (`bind_matrix.cpp:920`; vectors `bind_vector.cpp:642`) | `materialized_copy` / `convert` (Conversions.cpp) | computes a lazy result |

#### Products

| Public names | Python function | Native binding(s) | Engine entry | Decided in Python |
|---|---|---|---|---|
| `matmul` | arithmetic.matmul -> `ops.matmul` (`ops.py:35`) | `@` (`matmul_mm`, `bind_matrix.cpp:228`; `matvec`, `vecmat`) | `dispatch_matmul` (`src/math/LinearAlgebra.cpp:817`), `matrix_vector_multiply` (`src/math/MatVec.cpp:979`) | debug line; traced |
| `dot` | arithmetic.dot | vector `.dot` (`bind_vector.cpp:572`) or `ops.matmul` | `VectorProducts.cpp` dot / `dispatch_matmul` | scalar operand: Python `a * b` |
| `vecdot` | ops.vecdot (`ops.py:671`) | `.conj().dot()` | VectorProducts.cpp | operands through `_engine_vector` (`ops.py:646`) |
| `outer` | ops.outer (`ops.py:659`) | `outer` (`bind_math.cpp:257`) | `outer_product` (`src/math/Kron.cpp:185`) | nothing |
| `cross` | ops.cross (`ops.py:665`) | `cross` (`bind_math.cpp:261`) | `cross_product` (`src/math/VectorProducts.cpp:336`) | nothing |
| `kron` | arithmetic.kron (`arithmetic.py:898`) | `_kron`, `_row_matrix`, `_ravel` | `kron` (`src/math/Kron.cpp:149`) | nothing |
| `inner` | arithmetic.inner (`:948`) | `.dot` or `ops.matmul(x, y.T)` | VectorProducts.cpp / `dispatch_matmul` | composed in Python |
| `tensordot` | arithmetic.tensordot (`:1029`) | `outer`, `.dot`, `matmul`, or `sum(x * y)` | as named | axis bookkeeping in Python (at most 2-D) |
| `multi_dot` | arithmetic.multi_dot (`:1115`) | `ops.matmul` per pair | `dispatch_matmul` | the chain order (dynamic programming over shapes) is decided in Python |
| `matrix_power` | ops.matrix_power (`ops.py:579`) | `matmul` by squaring (`_power_by_squaring`, `:628`), `_inv`, `_nonnegative_int_power` after an OverflowError | `dispatch_matmul`, `inverse`, `nonnegative_int_power` (`LinearAlgebra.cpp:259`) | the squaring loop and the overflow retry live in Python |
| `compute_k` | ops.compute_k (`ops.py:80`) | `_compute_k_matrix` (`bind_math.cpp:470`) | `compute_k_matrix` (`src/math/Decompositions.cpp:1502`) | nothing |
| `diff` | arithmetic.diff (`:1207`) | slices `x[1:] - x[:-1]` n times (`!=` for bool), `concatenate` for prepend / append | Gather.cpp (slices), Elementwise.cpp | n engine passes, each a materialised copy of two windows (engine could own a strided-difference map) |

#### Reductions and scans

| Public names | Python function | Native binding(s) | Engine entry | Decided in Python |
|---|---|---|---|---|
| `sum` | reductions.sum (`api/reductions.py:304`) -> `_along` | `sum`, `_reduce_axis(m, 'sum', axis)` | `sum` (`src/math/Reductions.cpp:142`), `reduce_axis` (`src/math/ReductionsAxis.cpp:165`) | axis sum of a pending product: `_reduce_axis` returns None and Python multiplies by a ones vector built in NumPy (`_sum_post`, `:363-383`), then may cast uint64 to int64 by reading `max()` |
| `prod`, `nansum`, `count_nonzero`, `argmax`, `argmin` | reductions.* -> `_along` | `_prod`, `_nansum`, `_count`, `_arg_extreme`, `_reduce_axis` | `prod` / `nansum` / `count` / `arg_extreme` (`Reductions.cpp:849, 878, 868, 914`) | nothing |
| `max`, `min` | reductions._extreme (`:76`) | `_extremes`, `_reduce_axis('max'/'min')` | `extremes` (`Reductions.cpp:552`) | `out`, `initial`, `where` refused |
| `nanmax`, `nanmin` | reductions._nan_extreme (`:797`) | `_nanextremes`, `_reduce_axis`, `_count(r, True)` | `nanextremes` (`Reductions.cpp:890`) | the all-nan warning decided in Python |
| `ptp` | reductions.ptp (`:507`) | `_extremes`, then `hi - lo` in Python | `extremes` | float result rounded back through `vector([r])` |
| `mean`, `nanmean` | reductions.mean / nanmean (`:894`, `:955`) | `sum` / `_nansum` / `_count` / `_reduce_axis('wide_sum' / 'count_notnan')`, `_cast` | Reductions.cpp, ReductionsAxis.cpp, Conversions.cpp | the divide, float16 widening and an int OverflowError retry in float64 (`:946`) in Python |
| `var`, `std` | reductions._variance (`:662`) | `_sq_deviations`, `_reduce_axis('sqdev')`, `sqrt` | `sq_deviations` (`Reductions.cpp:904`) | divisor, ddof, result dtype table `_VAR_DTYPE` (`:659`) in Python |
| `norm` | reductions.norm (`:196`) -> `ops.norm` (`ops.py:533`) | `norm`, `_matrix_norm`, `_vector_norm`, `_norm_axis` | `norm` (`VectorProducts.cpp:327`), `matrix_norm` / `vector_norm` (`Decompositions.cpp:1234, 1250`), `vector_norms` (`ReductionsAxis.cpp:143`) | result dtype table `_NORM_DTYPE` (`:289`) |
| `trace` | reductions.trace -> `ops.trace` (`ops.py:496`) | `.trace()` (`bind_matrix.cpp:463`) | `trace` (`Reductions.cpp:365`) | nothing |
| `cumsum`, `cumprod`, `nancumsum`, `nancumprod` | reductions._scan (`:1020`) | `_scan(x, op, axis, dtype)` (`bind_core.cpp:139`) | `accumulate` (`src/math/Scans.cpp:64, 81`) | `dtype=` checked with `np.can_cast(..., 'safe')` (`:1014`) |

#### Shapes and indexing

| Public names | Python function | Native binding(s) | Engine entry | Decided in Python |
|---|---|---|---|---|
| `reshape`, `ravel` | shapes.reshape / ravel (`api/shapes.py:89`, `:149`) | `_reshape`, `_ravel` | `gather_reshaped`, `gather_flat` (`Gather.cpp:2215, 2242`) | always a copy |
| `triu`, `tril` | shapes.triu / tril (`:261`, `:309`) | `_pack_as(.., 'triangular')`, `_band` | `pack_as`, `gather_band` | nothing |
| `flip`, `flipud`, `fliplr` | shapes.flip (`:660`) | `_flip` | `gather_flipped` (`Gather.cpp:2237`) | nothing |
| `concatenate`, `hstack`, `vstack`, `block` | shapes.concatenate / block (`:830`, `:994`) | `BlockMatrix(rows, dtype)`, `_ravel`, `_row_matrix` | `BlockMatrix.cpp` (grid), leaf dtype fold | joinability checks and zero blocks (`identity * 0`) in Python (`:773-829`) |
| `nonzero`, `argwhere`, `flatnonzero` | indexing.* (`api/indexing.py:13-83`) | `_index_positions(x, what)` (`bind_math.cpp:224`) | `index_positions` (`Gather.cpp:2177`) | nothing |

#### Linear algebra

| Public names | Python function | Native binding(s) | Engine entry | Decided in Python |
|---|---|---|---|---|
| `inv` | linalg.inv -> `ops.inv` (`ops.py:166`) | `_inv` (`bind_math.cpp:452`) | `inverse` (`src/math/Decompositions.cpp:773`) | debug line; traced |
| `solve` | linalg.solve -> `ops.solve` (`ops.py:772`) | `solve` | `solve` (`Decompositions.cpp:644`) | operands through `_as_pycauset_array` (not `_import_operand`) |
| `solve_triangular` | ops.solve_triangular (`:473`) | `_structure_of`, then `solve` | `solve` | the class check is Python's |
| `lstsq` | ops.lstsq (`:173`) | `lstsq` | `lstsq` (`Decompositions.cpp:716`) | row check in Python; `_as_pycauset_array` |
| `lu`, `lu_factor` | ops.lu / lu_factor (`:707`, `:713`) | `lu`, `lu_factor`; zero pivot: `diagonal() == 0`, `sum`, `np.flatnonzero(np.asarray(..))` | `lu` / `lu_factor` (`Decompositions.cpp:263, 241`) | the zero-pivot position is found in NumPy (`ops.py:719`) |
| `lu_solve` | ops.lu_solve (`:741`) | `lu_solve` | `lu_solve` (`Decompositions.cpp:591`) | nothing |
| `cholesky`, `cho_factor` | ops.cholesky / cho_factor (`:677`, `:754`) | `cholesky`; upper: `.conj().T` | `cholesky` (`Decompositions.cpp:189`) | nothing |
| `cho_solve` | ops.cho_solve (`:762`) | `cho_solve` | `cho_solve` (`Decompositions.cpp:616`) | nothing |
| `qr` | ops.qr (`:684`) | `qr` | `qr` (`Decompositions.cpp:310`) | nothing |
| `svd`, `svdvals` | ops.svd / svdvals (`:696`, `:553`) | `svd` | `svd` (`Decompositions.cpp:355`) | nothing |
| `pinv` | ops.pinv (`:488`) | `pinv` | `pinv` (`Decompositions.cpp:1459`) | nothing |
| `determinant`, `det` | ops.determinant (`:511`) | `._determinant()` (`bind_matrix.cpp:466`) | `determinant` (`src/math/Determinant.cpp:110`) | `det` is the same function |
| `slogdet` | ops.slogdet (`:192`) | `._slogdet()` | `slogdet` (`Determinant.cpp:136`) | nothing |
| `cond` | ops.cond (`:199`) | `_matrix_norm('2' / '-2')`, or `norm` and `inv`; nan rule: `sum(a != a)` | `matrix_norm`, `inverse` | the ratio and NumPy's nan rule in Python (one extra pass when the result is nan) |
| `matrix_rank`, `rank` | ops.matrix_rank (`:559`) | `matrix_rank`; negative tol: `sum(svdvals > tol)` | `matrix_rank` (`Decompositions.cpp:1268`) | 1-D rank rule `(a != 0).any()` in Python |
| `expm`, `sqrtm`, `logm` | linalg.expm / sqrtm / logm (`api/linalg.py:75-256`) | `_expm`, `_sqrtm`, `_logm` (`bind_math.cpp:457-461`) | `expm` / `sqrtm` / `logm` (`src/math/MatrixFunctions.cpp:193-197`) | called past `ops.py`: no IO trace |

#### Eigen

| Public names | Python function | Native binding(s) | Engine entry | Decided in Python |
|---|---|---|---|---|
| `eigh`, `eigvalsh`, `eig`, `eigvals` | eigen.* -> `ops.eigh` ... (`ops.py:349-386`); with `k`: `ops._top_k` (`:275`) | `eigh`, `eigvalsh`, `eig`, `eigvals`; `_eig_topk` | `eigh` / `eigvalsh` / `eig` / `eigvals` (`Decompositions.cpp:1362, 1427, 1279, 1357`), `eig_topk` (`:1074`) | default tol and the two warnings in Python (`default_tol`, `:302-341`); `dtype=` a lazy `astype` |
| `eigvals_arnoldi` | ops.eigvals_arnoldi (`:388`) | `eigvals_arnoldi` | `eigvals_arnoldi` (`Decompositions.cpp:962`) | nothing |
| `eigvals_skew`, `eig_skew` | ops.eigvals_skew / eig_skew (`:436`, `:448`) | `eigvals_skew`, `eig_skew` | `eigvals_skew` / `eig_skew` (`Decompositions.cpp:1156, 1160`) | single precision read as double (`_skew_operand`) |

#### Files and NumPy

| Public names | Python function | Native binding(s) | Engine entry | Decided in Python |
|---|---|---|---|---|
| `save` | io.save -> `persistence.save` (`_internal/persistence.py:249`) | see the persistence flow | `_write_payload` / `_save_pending` (`src/bindings/bind_persistence.cpp`) | nothing |
| `load` | io.load -> `persistence.load` (`:574`) | `_open_storage`, `_payload_checksum`, `_derived_cache_import*` | `open_storage` (`bind_matrix.cpp:126`) | nothing |
| `info` | io.info -> `persistence.info` (`:531`) | none (reads the header in Python) | none | nothing |
| `to_numpy` | io.to_numpy -> `export_guard.export_to_numpy` | `_to_numpy_fast` (`bind_matrix.cpp:457`) | `export_numpy` (`numpy_export_guard.hpp`), `Plan::require_export` | `dtype=` converted by NumPy after export |
| `set_export_max_bytes` | io.set_export_max_bytes | `_set_numpy_export_max_bytes` (`bind_matrix.cpp:559`) | the export guard's limit | nothing |
| `load_npy`, `load_npz` | io._npy_array (`api/io.py:337`) | `_open_storage` (mapped, aligned native dtypes) or `zeros` + `store[i:i+k] = panel` in 64 MiB panels | `open_storage`; `matrix_indexing.cpp` scatter | `_PANEL_BYTES = 64 << 20` (`io.py:330`): an own constant |
| `save_npy`, `save_npz` | io._write_npy (`:375`) in `persistence.staged` | `_write_payload` (dense, same dtype), `_write_dense_section`, else `to_numpy` panels | bind_persistence.cpp | `_require_disk_room` first |
| `convert_file` | io.convert_file (`:643`) | load then save | as load / save | nothing |

#### Settings and diagnostics

| Public names | Python function | Native binding(s) | Engine entry | Decided in Python |
|---|---|---|---|---|
| `set_memory_limit`, `get_memory_limit` | settings (`api/settings.py:574`, `:167`) | `_set_memory_limit`, `_memory_limit` (`bind_core.cpp:86-87`) | `core::budget::set_limit` / `limit` (MemoryBudget) | env `PYCAUSET_MEMORY_LIMIT` (`:68`) |
| `set_memory_reserve`, `get_memory_reserve` | settings (`:500`, `:550`) | `_set_ram_safety_margin`, `_get_ram_safety_margin` (`bind_diagnostics.cpp:28-29`) | `core::MemoryGovernor` | nothing |
| `set_memory_pool`, `get_memory_pool` | settings (`:276`, `:326`) | `_set_memory_pool`, `_memory_pool` (`bind_core.cpp:78-85`) | `core::set_pool_limit` (BufferPool) | default 256 MiB in Python (`:273`) |
| `set_num_threads` | settings.set_num_threads (`:192`) | `set_num_threads` (`bind_core.cpp:71`) | `set_num_threads` (`src/compute/cpu/BlasGuard.cpp:188`): pool and BLAS | warns above `os.cpu_count()` |
| `get_num_threads` | none: the native function through `__getattr__` | `get_num_threads` (`bind_core.cpp:72`) | `ThreadPool::get_num_threads` | nothing |
| `set_backing_dir` | settings.set_backing_dir (`:98`) | `_set_storage_root`, `_live_temp_files` | `set_storage_root` (MemoryMapper) | Python keeps its own copy of the root (`storage.Runtime`) and sweeps it |
| `set_progress` | settings.set_progress (`:351`) | `_set_progress` (`src/bindings.cpp:194`) | the binding's progress flag read by `core::LongRun` | env `PYCAUSET_PROGRESS` also sets `_set_progress_log` |
| `set_order_route` | settings.set_order_route (`:723`) | `_set_order_route` (`bind_order.cpp:342`) | `order::route` (RelationMatrix.cpp) | nothing |
| `set_io_trace`, `last_io_trace`, `clear_io_traces` | settings (`:626`, `:666`, `:777`) | `_trace_open` / `_trace_close` (`bind_diagnostics.cpp:157, 180`) | `debug_trace::start_log` / `stop_log` (DebugTrace) | only functions wrapped by `ops._traced` record |
| `set_bool_print`, `get_bool_print` | settings (`:398`, `:478`) | none | none (formatting.py) | nothing |
| `debug_mode` | `debug.PycausetModule.debug_mode` (`_internal/debug.py`) | `_set_debug_events` (`src/bindings.cpp:208`) | `debug_trace::set_event_sink` | a module property; Python lines for matmul, inv, solve, save, load, settings only |

#### Plots

| Public names | Python function | Native binding(s) | Engine entry | Decided in Python |
|---|---|---|---|---|
| `plot`, `plot_hasse` | plots.plot -> `vis.plot_hasse` (`vis.py:297`) | `C[list][:, list]`, `np.asarray`, `causal_matrix`, `links()`, `layers()`, `np.argwhere(L)` | gathers (`matrix_indexing.cpp`), `transitive_reduction`, `chain_ranks` | exports the links dense; a subset by a generic gather (builds a points-backed set's bits) |
| `plot_embedding` | vis.plot_embedding (`vis.py:138`) | `coordinates`, relations by `_engine_subset` | order layer via gather | at most 5,000 points for relations |
| `plot_causal_matrix` | vis.plot_causal_matrix (`vis.py:409`) | `_engine_subset` (dense export) | export guard | nothing |
| `show` | plots.show | `plot(...)`.show() | as plot | nothing |

#### Classes and modules

| Public names | Python function | Native binding(s) | Engine entry | Decided in Python |
|---|---|---|---|---|
| `DenseMatrix`, `TriangularMatrix`, `DiagonalMatrix`, `IdentityMatrix`, `SymmetricMatrix`, `AntiSymmetricMatrix`, `HermitianMatrix`, `SkewHermitianMatrix`, `BlockMatrix`, `DenseVector`, `MatrixBase`, `VectorBase` | the native classes (re-exported; MatrixBase / VectorBase through `__getattr__`), patched by `methods.install` | `bind_matrix.cpp`, `bind_vector.cpp`, `bind_block.cpp` | `include/pycauset/matrix`, `vector`; `ObjectFactory` | nothing |
| `spacetime` | `spacetime.py` | `_MinkowskiDiamond`, `_ConformalDiamond`, `_DominanceCube` (`bind_causet.cpp`) | `src/causet/` spaces | `sprinkle` named for progress |
| `synthetic` | `synthetic.py` | `_Edges`, `_closure`, `_percolation` | `order::closure`, `order::percolation` (`src/order/families/Closure.cpp`) | named for progress (`install(modules=)`) |

Not in `__all__` but public: the dtype tokens (`int8` ... `complex128`, `bool_`, `bit`, `int_`)
and the six warning classes (`__init__.py:268-286`, `:300-317`).

### Methods installed on the native classes (`methods.install`)

| Method or slot | Python function | Reaches |
|---|---|---|
| `__array__` | `methods._guarded_array_export` -> `export_guard.export_to_numpy` | `_to_numpy_fast` (export guard, `Plan::require_export`) |
| `__array_ufunc__` | `ufuncs.array_ufunc` | `_unary_math`, `_binary_function`, operators, `_power` |
| `__abs__` | `ufuncs.abs_method` | `_unary_math('absolute')` |
| `__reduce_ex__` | `methods._reduce_ex` | `stored_form`, `_storage_buffer`; `_unpickle` -> `_storage_from` |
| `__floordiv__ __mod__ __lshift__ __rshift__ __divmod__` and reflected | `binary.OPERATORS` | `_binary_function` |
| `__pow__ __rpow__` | `methods._array_power` | `_binary_function('power')` for an array exponent, else the native `__pow__` (`scalar_power`, ElementwiseMath.cpp:413) |
| `__iadd__ ... __irshift__` (12) | `inplace._augmented` | `_Destination`, the operator, `_assign` |
| `round clip __round__` | `elementwise.METHODS` | `_elementwise_params`, `_ternary` |
| `real imag` (properties) | `elementwise.real / imag` | `_unary_math` |
| `value_bounds` (property) | `methods._value_bounds` | `_extremes` |
| `max min sum prod mean std var argmax argmin ptp any all cumsum cumprod` | `reductions._method_*` | as the functions |
| `__contains__ __iter__` | `methods._method_contains`, `_method_iter` | `==` and `any`; `_sequence_iter` (CPython's sequence iterator over `sq_item`) |
| `astype` | `methods._method_astype` | `_cast` (`convert`); bool: `!= 0` then `_pack_as` by structure |
| `copy` | `methods._method_copy` | `materialize`, `_pack_as`, `_cast`, `* 1` |
| `dot` (matrices) | `arithmetic.dot` | `ops.matmul` |
| `tolist` | `to_numpy(self).tolist()` | export guard |
| `reshape ravel flatten item __float__ __int__ __complex__` | `shapes._method_*` | `_reshape`, `_ravel`, element read |
| `nonzero` | `indexing._method_nonzero` | `_index_positions` |
| `save` | `api.io.save` (unnamed for progress) | persistence |
| `dtype` | `methods._wrap_dtype` | `dtypes.DType` over the native property |
| `conjugate`, `diagonal` (matrices) | `conj`, `construct.diagonal` | view flag, `_diagonal` |

### CausalSet (`causet.py`)

| Member | Python | Native | Engine | Cached |
|---|---|---|---|---|
| `CausalSet(order, matrix=, spacetime=, validate=, labels=)` | `__init__` (`:343`), `_poset_string` (`:180`), `_order_matrix`, `_labels_array` | `_causal_input_check`, `trace`, `_pack_as`, `_order_view`, `_closure`, `_natural_labelling` | StructureChecks.cpp, Conversions.cpp, Closure.cpp, CausalMatrix.cpp | n/a |
| `Spacetime.sprinkle(n, seed, density=)` | `_sprinkled` (`:427`), `_stream_seed` (`:326`) | `_sprinkle_points`, `_EmbeddedPoints`, `_relation_matrix` | `Sprinkler::sprinkle_points`, `order::relation_matrix` | bits built once on need |
| `C`, `causal_matrix` | property | the relation matrix | order layer | n/a |
| `L`, `links()` | `:629` | `_transitive_reduction` (`bind_math.cpp:23`) | `transitive_reduction` (`CausalMatrix.cpp:34`) -> `order::links*` | yes (derived cache) |
| `interval_abundances(kmax)`, `interval_layers(count)` | `:654`, `:680` | `_interval_counts` (`bind_math.cpp:30`) | `interval_counts` (`CausalMatrix.cpp:55`) -> intervals family | yes |
| `layers()` | `:804` (NumPy grouping) | `_chain_ranks` (`bind_math.cpp:44`) | `chain_ranks` (`CausalMatrix.cpp:109`) -> `order::chain_ranks` | **no** |
| `longest_chain()` | `:791` | `_longest_chain` (`bind_math.cpp:53`) | `longest_chain` (`CausalMatrix.cpp:117`), ranks again | **no** |
| `past(x)`, `future(x)`, `interval(x, y)` | `:719-732` (`np.flatnonzero`, NumPy AND) | `_order_line` | `order::relation_of`, `pair`, cursor | no |
| `restrict(elements)` | `:734` | points: `_EmbeddedPoints` of the rows; else `_restrict_bits` | `order::restriction` (`Restriction.cpp`) | n/a |
| `is_chain`, `is_antichain` | the relation count of `restrict(elements)` | `_restrict_bits` or the chosen points, then `_native.sum` | the restriction and counts families | n/a |
| `relation_fraction()` | `:816` | `sum` | `sum` -> `relation_count` | sum: yes |
| `myrheim_meyer_dimension()` | `:830`, bisection in Python | `sum` | as above | via sum |
| `pauli_jordan(d, density)` | `:616` -> `construct._pauli_jordan_of` | `C - C.T`, `* 0.5j`, or links | Elementwise.cpp, ScalarOps.cpp | links yes |
| `density`, `rho`, `n`, `N`, `seed`, `spacetime`, `labels`, `drawn` | properties | `volume`, `log_volume` | the space | n/a |
| `coordinates(indices)`, `Coordinates` | `:915-1146` (NumPy data by contract) | `_EmbeddedPoints.coordinates` (read-only view), `_moved_matrix`, `_relation_matrix` | `order::moved_matrix` | n/a |
| `validate()`, `_require_order()` | `validate_causal_matrix` | `trace`, `&`, `@`, `>`, `~`, `sum`, slices | Reductions.cpp, Bitwise.cpp, `dispatch_matmul` (bit kernel) | n/a |
| `save`, `load` | `pc.save`, `pc.load` | persistence | bind_persistence.cpp | derived values saved |
| `plot_*`, `build` | `vis`, `api/build.py` | as plots | | |
| `__getstate__`, `__setstate__` | `:568-603` | `_EmbeddedPoints`, `_relation_matrix`, `_read_only_view` | | |

### Progress names, warnings

- `operation_names.install(globals(), ...)` wraps every function in the package namespace whose
  name does not start with `set_` / `get_` and is not `last_io_trace`, `clear_io_traces`,
  `debug_mode`, `show`; every public CausalSet method; and the listed methods `sum prod cumsum
  cumprod mean std var argmax argmin ptp max min any all astype copy dot tolist nonzero` of
  `MatrixBase` / `VectorBase`. The name shown is `LABELS[name]` or the name with spaces.
- The engine names its own phases inside (`core::OperationPhase("writing")` in the save payload)
  and the operators in the bindings.
- Categories: `PyCausetWarning` > `PyCausetDTypeWarning`, `PyCausetOverflowRiskWarning`,
  `PyCausetPerformanceWarning`, `PyCausetLinAlgWarning`, `PyCausetStorageWarning`. The engine's
  notices come back as these categories by name.

## How it works

### Design rules of the package

- `python/pycauset/__init__.py` is the **public facade** (410 lines): it re-exports the functions
  of `_internal/api/` and the native classes. Nothing in `_internal/` is public API.
- New helper logic goes into `_internal/`; only the intended entry point is re-exported at
  `pycauset.*`. A change of the public surface (names, semantics, import paths) is a decision of
  its own, with tests and docs updated in the same PR.
- A new top-level function: the thin public function in the `_internal/api/` module of its area,
  re-exported in `__init__.py` (the import and its name in `__all__`), its signature written by
  hand in `__init__.pyi` (`tools/gen_stub.py` writes only the classes' section), a test through
  `pycauset.*` (usually `tests/engine/test_api_surface.py`) and its page under
  `documentation/docs/`. Its progress line is named after it automatically (`LABELS` in
  `operation_names.py` where the name does not read well). A new native binding follows
  [[internals/Bindings & Dispatch|Bindings & Dispatch]], "Adding a binding".

### How the map stays true for Python

- The engine-map check (`tools/check_engine_map.py`) names every file of the package, the stub
  `python/pycauset/__init__.pyi` (half hand-written, half `tools/gen_stub.py`) and the builder page
  `python/pycauset/_web/builder.html` included. Its generated wiring has three Python layers:
  `py.import_operand` (the files that call the operand rule `_import_operand`), `py.native` (the files
  that call into the extension module directly) and `py.numpy_values` (the files outside printing and
  export that compute with NumPy: `argsort`, `flatnonzero`, `unique`, `bincount`, `result_type`,
  `can_cast`, `astype`). A Python routine that starts composing values in NumPy changes that list,
  and the diff shows it.
- **`_web/builder.html` is a second implementation of several engine and Python pieces in
  JavaScript**: the order's closure and natural labelling (`analyse`, `builder.html:501-541`, Kahn's
  algorithm and an n x n closure), a poset-string parser (`parsePoset`, `:1382`) beside
  `causet._poset_string` (`causet.py:180`), `naturalOrder` (`:1430`), a Minkowski-diamond sprinkler
  (`sprinkleDiamond`, `:1532`), the Myrheim-Meyer dimension (`mmDimension`, `lgamma`), and a writer
  of the `.pycauset` container (`checksum`, `section`, `container`, `:1560-1619`) beside
  `container.py` / `persistence.py`. `tools/check_builder.js` and `tests/engine/test_build.py`
  compare its files and analysis with the engine's: that test is the box's guard.
- `check_memory.py` ratchets Python only for `_memory_fits` / `_memory_budget`
  (`tools/check_memory.py:116-119`, ratchet empty). The Python placement decision
  (`matrix_api._placement`, `matrix_api.py:65-75`: `storage="disk"` and `max_in_ram_bytes` turned
  into `_set_thread_placement(limit)`) is a memory decision outside `core/` that no ratchet sees.

### The call path of a public function

- Every public function runs inside **three Python wrappers before the binding**:
  `operation_names.named` (`_internal/operation_names.py:81-105`: `_operation_enter(name)` /
  `_operation_exit()`, C functions in `src/bindings.cpp:170-181, 219`, a `core::OperationName` on a
  thread-local stack, the outermost name kept), then the `api/` function (argument checks, the
  `debug_mode` line for `matmul`, `inv`, `solve`, `save`, `load` only), then for the `ops.py`
  functions `ops._traced` (`ops.py:19-32`: `io_observer.trace` -> `_trace_open` / `_trace_close`,
  `bind_diagnostics.cpp:157, 180`, which start and stop `debug_trace`'s kernel log).
- **IO traces cover `ops.py` only.** `_traced` wraps matmul, compute_k, the bitwise functions,
  inv, lstsq, slogdet, cond, the eigen functions, pinv, trace, determinant, norm, svdvals,
  matrix_rank, matrix_power, outer, cross, vecdot, cholesky, qr, svd, lu, lu_factor, lu_solve,
  cho_factor, cho_solve, solve. Not traced: every element-wise function, every reduction but
  `norm` / `trace`, shapes, indexing, construction, files, and `expm` / `sqrtm` / `logm`, which
  `api/linalg.py:129, 189, 256` call as `_ops._ctx.native._expm` past `ops.py`. So
  `pc.last_io_trace("expm")` is `None` after `pc.expm(A)`.
- `last_io_trace()["plan"]` is the engine's `core::Plan` read back from the kernel log: lines
  `plan: op; route R; claim N; result N; passes P` parsed by `io_observability._plan`
  (`io_observability.py:51-60`). It is the plan's one Python reader.
- **`out=` goes through the destination layer from Python**: `inplace.into`
  (`api/inplace.py:29-67`) opens `_native._Destination(out)` around the computation (matrices only;
  a vector output is computed first and copied), checks class, dtype and shape in Python, then
  `_native._assign(out, r, taken)` (`bind_matrix.cpp:552`, `core::assign`), and falls back to
  `out[...] = r` (a scatter) for a window or another class. `A += x` is `into(A, A + x)` installed
  as `__iadd__` ... `__irshift__` (`inplace.py:100-116`).
- **Operators are named in the bindings, functions in Python**: `matrix_arith`,
  `matrix_compare`, `matrix_bitwise`, `matrix_pow`, `matmul_mm` each open a
  `core::OperationName` ("element-wise arithmetic", "comparison", "bitwise operation", "power",
  "matrix product", plus "matrix-vector product" and "export to NumPy"; `bind_matrix.cpp:73, 85, 165, 229, 239, 250, 292`). So `A @ B` and `pc.matmul(A, B)` show
  different progress names ("matrix product" in both, by `LABELS`), and `pc.add` shows "add"
  outside the binding's "element-wise arithmetic" (the outermost wins).

### Operand rules (array-likes)

- **`ops._import_operand` (`ops.py:63-77`) is the rule for 27 call sites** (ops.py 7,
  elementwise.py 7, reductions.py 5, arithmetic.py 3, indexing.py 3, binary.py 1, ufuncs.py 1). It returns PyCauset objects as they are, raises for a `CausalSet`
  (through `_engine_matrix`), imports 1-D through `_native._asarray` and 2-D through
  `matrix_api.Matrix` (both reach `numpy_import.hpp`).
- **Private array-like rules beside it** (each a candidate for `_import_operand` or one
  `_import_matrix(name, ndim_error)` wrapper):
  `ops._engine_matrix` (`ops.py:229-236`: `_Matrix(np.asarray(a))`, 2-D only);
  `_as_pycauset_array(np.asarray(..))` in `lstsq` (`:181-182`), `_solve_operand` for `lu_solve` /
  `cho_solve` (`:725-727`) and `solve` (`:779-780`), which skip the CausalSet check;
  `ops._engine_vector` (`:646-655`: `pycauset.vector(np.ravel(np.asarray(x)))`, a flattening rule);
  the "1-D raises LinAlgError" test written four times (`_linalg_matrix` `:263-270`, `trace`
  `:502-507`, `matrix_power` `:582-588`, `matrix_rank` `:565-568`);
  `shapes._operand` (`api/shapes.py:38-40`, through `construct.asarray`: NumPy's dtype for lists,
  no CausalSet check) used by every shape function;
  `binary._operator` and `binary.array_exponent` (`api/binary.py:171-199`: `isinstance(other,
  (np.ndarray, list, tuple, MatrixBase, VectorBase))` to decide NotImplemented);
  `construct._input_array` / `_square_source` (`api/construct.py:1047-1081`, its own flatten and
  dtype inference) for `diag`, `diagonal`, `symmetric`, `antisymmetric`, `hermitian`,
  `causal_matrix`; `causet.validate_causal_matrix` (`causet.py:52`,
  `_pc.matrix(_np.asarray(matrix, dtype=bool))`) and `causet._order_bits` (`:96-129`, `_pc.matrix`).
  The bindings have their own: `operand_of` (`src/bindings/operand.hpp:82`) for the operators.
- **Two dtype rules for Python numbers, by entry**: the constructors (`pc.matrix`, `pc.vector`,
  `pc.array`) use `dtypes.python_int_dtype` (`_internal/dtypes.py:140`, Python ints int32), while
  `_import_operand`, `pc.asarray`, `pc.materialize` and `pc.full` (`shapes.py:512`,
  `np.asarray(fill_value).dtype`) take NumPy's (int64). Both are documented in the docstrings; the
  map should name `dtypes.py` as the Python dtype rule and say it has two branches.
- **NumPy decides some dtypes in Python**: `arange` / `linspace` (`np.result_type`,
  `shapes.py:568, 636`), the scans' `dtype=` check (`np.can_cast(src, dt, "safe")`,
  `reductions.py:1014`), and `dtypes.normalize_dtype` (`np.dtype(...)`). These are dtype rules
  outside the promotion table (the engine has `promotion::resolve_accumulate` for the scans,
  reached as `_accumulate_dtype`).
- **Import casts in NumPy.** `matrix_api.from_array` (`matrix_api.py:92-99`) converts the data with
  `ndarray.astype(target)` before `_native._asarray`: a `pc.matrix(float_array, dtype="int8")`
  truncates and wraps by NumPy's rules, not the engine's `convert`. Element values are decided by
  NumPy on this one path.

### Values composed in Python (the rule is "NumPy is the oracle, never a backend")

Python orchestration over engine calls (no NumPy value) is allowed; these routines are marked
"composed in Python" because each one is a place the engine could own:

- **Reductions**: `mean` (`reductions.py:894-952`: `sum / n` in Python for the whole; per axis
  `_reduce_axis('sum')` then `s / n`, a float16 input widened through `wide_sum` or a float32 cast,
  and an int `OverflowError` retried in float64 at `:946`); `nanmean` (`:955-1003`); `var` / `std`
  (`:662-688`: divisor, ddof and the result dtype `_VAR_DTYPE` in Python, `sqrt` as a second pass);
  `ptp` (`:507-564`: `hi - lo` in Python); `norm` along an axis (`_NORM_DTYPE`, `:289`); the
  all-nan and empty-slice warnings.
- **Axis sums of a pending product**: `_reduce_axis` returns `None` (`bind_core.cpp:114-118`) and
  `_sum_post` (`reductions.py:363-383`) computes `A @ ones` with a ones vector built as
  `vector(np.ones(cols), dtype=dt)`, then casts a uint64 result to int64 after reading `out.max()`.
  The route (a product instead of a reduction) and a dtype are decided in Python.
- **Products composed in Python**: `matrix_power` (squaring loop `ops.py:628-637`, the
  `OverflowError` retry through `_nonnegative_int_power`, `:611-625`), `multi_dot` (the chain order,
  `arithmetic.py:1115-1204`), `tensordot` and `inner` (axis bookkeeping, `:948-1112`), `diff` (n
  passes of `x[1:] - x[:-1]`, `:1207-1291`), `bitwise_nand / nor / xnor` and `divmod` (two engine
  passes each, `ops.py:148-163`, `binary.py:73`).
- **Linear algebra checks**: `cond` (`ops.py:199-226`: the ratio and NumPy's nan rule, which costs
  a `sum(a != a)` pass); `matrix_rank` with a negative tol (`:575-577`); `lu_factor`'s zero-pivot
  warning finds the position with `np.flatnonzero(np.asarray(zeros))` (`:716-722`), an export.
- **Causal sets**: `CausalSet.interval(x, y)` takes the AND of
  two exported lines in NumPy (`causet.py:727-732`); `layers()` groups the engine's ranks with
  `np.argsort` / `np.bincount` / `np.split` (`:804-814`) and recomputes the ranks on every call
  (`vis._layered` calls it again, `vis.py:286`); `past` / `future` are `np.flatnonzero` of
  `_order_line` (`:719-725`), and for a matrix that is not an order matrix `to_numpy(C[:, i])`
  (`:709-717`); `myrheim_meyer_dimension` bisects in Python (`:830-870`); the density is Python
  arithmetic over `spacetime.volume()` (`:496-511`).
- **The Poisson count of `sprinkle(density=...)` is drawn by NumPy**:
  `int(_np.random.default_rng(seed).poisson(mean))` (`causet.py:451`). The points come from the
  engine's sampler (`_sprinkle_points`, `Sprinkler::sprinkle_points`, `src/causet/Sprinkler.cpp:64`)
  under a sampler version (`spacetime._SAMPLER_VERSION`, `spacetime.py:36`), but n depends on
  NumPy's generator, which that version does not cover.
- **A second definition of each region**: `MinkowskiDiamond._inside`, `_ConformalDiamond._inside`
  and `KOrder._inside` (`spacetime.py:163, 217, 329`) test membership in NumPy for `Coordinates`
  writes (`causet._move`, `:948-986`) and `pc.build` (`api/build.py:68`), beside the native
  spaces' own region (`bind_causet.cpp`). Two definitions of one region can disagree at the
  boundary (`<` here).
- `causet._move` relabels moved points in NumPy (`argsort`, `:970-975`) and rebuilds the
  relation with `_relation_matrix` or `_moved_matrix` (`bind_order.cpp:264`, `order::moved_matrix`).

### CausalSet: the details

- **Building a set from a dense matrix reads it 7 to 9 times**: `_order_bits`
  (`_causal_input_check`, `trace`), `_order_matrix` (`_causal_input_check` again,
  `causet.py:132-151`), `causal_matrix(B)` (`_square_source`, `_causal_input_check` a third time,
  `_pack_as`), then `validate_causal_matrix` (`trace`, `sum(M & M.T)`, `M @ M > 0`, `& ~M`, `sum`,
  then a bisection of `sum` over row slices and `np.flatnonzero` of one exported row,
  `causet.py:35-93`). The transitivity check is the O(n^3 / 64) causal product (`dispatch_matmul`
  -> the bit triangular kernel).
- **The order-checked flag lives in the engine, the check in Python.** `PersistentObject` holds
  `order_checked_` (`include/pycauset/core/PersistentObject.hpp:65-80`; a write through the gate
  clears it); `CausalSet._require_order` (`causet.py:605-614`) reruns the Python
  `validate_causal_matrix` when it is clear, before `links`, `interval_*`, `layers`,
  `longest_chain`, `restrict`, `relation_fraction`, `pauli_jordan` and `save`
  (`persistence.py:265`). The flag is read through `_order_checked` / `_set_order_checked` /
  `_order_view` / `_read_only_view` (`bind_matrix.cpp:641-657`).
- **Three representations reach Python**: stored bits (a `TriangularMatrix` bool), points
  (`_EmbeddedPoints`, `bind_order.cpp:190`, coordinates held in RAM, read-only NumPy view
  `coordinates`), and edges (`_Edges`, `bind_order.cpp:146`, built by `synthetic._closed` from CSR
  arrays made in NumPy, `synthetic.py:59-68`). `CausalSet._from_points` wraps points in
  `_relation_matrix` (bits built on first need, `order::relation_matrix`).
- **Two serialisations of a set**: the file (`persistence.save`,
  `:249-401`; `_load_causet`, `:680-730`: the sampler-version check that drops a seed, labels as a
  section or names) and the pickle (`CausalSet.__getstate__` / `__setstate__`, `causet.py:568-603`:
  `__dict__` with the points as a NumPy copy, no sampler check). `stored.py` covers matrices and
  vectors only.
- On load, the points are exported to NumPy (`export_guard.export_to_numpy(points,
  allow_huge=True)`, `persistence.py:703`) and copied into a new `_EmbeddedPoints`: the mapped
  payload is not used as the points; on save they are copied into an n x d `DenseMatrix` by an
  element `set` loop in the binding (`_points_matrix`, `bind_order.cpp:319-329`).

### Persistence: the details

- `save` stamps provenance (`provenance.writer()` with `lru_cache`, `settings()` reads the memory
  limit, lazy mode and the thread count from the engine, `provenance.py:34-71`), exports the
  derived-value cache (`_derived_cache_export`, `_derived_cache_export_objects`,
  `bind_persistence.cpp:133, 199`) and drops it again if the payload's storage version changed
  during the save (`persistence.py:286, 372-375`), and keys it with `_engine_stamp` (version, size and
  mtime of the extension file, `:45-59`).
- The staging protocol is Python's: `_create_staging` (a `.name.HOST-PID.RANDOM.part` sibling,
  `O_EXCL`, the sweep of dead writers' parts, mode and group copied, `persistence.py:88-173`),
  `_commit` (metadata block, header slots, `fsync`, `fs.replace`, directory `fsync`, `:403-426`),
  `staged()` for `.npy` / `.npz` (`:429-451`). Load retries up to 50 times while the file's identity
  changes under it (`:574-596`, the loop at `:586`).
- **Storage sizes are defined twice.** `stored.Stored.min_bytes` (`_internal/stored.py:51-62`) and
  `container._ELEMENT_BITS` / `_PAYLOAD_LAYOUT` (`container.py:30-48`) restate the engine's layout
  (bool rows padded to 512 bits) to reject short payloads before `_open_storage`; the engine's
  `_storage_bytes` is then compared too (`stored.py:250`).
- A pickle of a pending result computes it through `MemoryMapper::ensure` (`storage_buffer`,
  `bind_matrix.cpp:803-812`), not through the plan's save route that `pc.save` takes
  (`_save_pending`, `entry_plan("save")`).
- `.npy` import of a non-mappable file (byte-swapped, misaligned, a stream inside an `.npz`) writes
  64 MiB panels through `store[i:i+k] = panel` (`api/io.py:330-374`): an own constant and a
  scatter, not the plan or the sink.

### Settings

- `settings.init()` (`api/settings.py:24-32`) runs at import: environment variables
  `PYCAUSET_BACKING_DIR`, `PYCAUSET_MEMORY_LIMIT` (with K / M / G / T units), `PYCAUSET_PROGRESS`
  (`off`, `bar`, `log`; `log` is the default when stderr is not a terminal and not in Jupyter),
  then `_set_storage_root`, the sweep of dead temporary files and an `atexit` cleanup of every root
  seen. `PYCAUSET_IO_TRACE` is read by `context.py:73`. `OPENBLAS_THREAD_TIMEOUT` is set to 18 in
  `__init__.py:24` and read by `BlasSpin.cpp`.
- **The backing directory is held twice**: `storage.Runtime` in Python (`_internal/storage.py:103-141`)
  and `set_storage_root` in the engine; `set_backing_dir` keeps them in step and warns when live
  temporary files sit in the old root.
- `pc.debug_mode` is a property of the module's own class (`debug.PycausetModule`,
  `_internal/debug.py:59-74`, installed at `__init__.py:329`), so setting it switches the engine's
  event sink (`_set_debug_events`).
- `set_memory_pool`'s default (256 MiB, `settings.py:273`) and `set_memory_reserve`'s default (read
  from the engine at import, `:21`) live in Python.

### Operation names, warnings, methods

- **Unnamed for progress**: `Spacetime.sprinkle` (every space),
  `pc.synthetic.*` (module attributes are not globals), the matrix methods outside the literal list
  in `operation_names.install` (`operation_names.py:119-123`: `reshape`, `ravel`, `flatten`,
  `round`, `clip`, `diagonal`, `conjugate`, `item`), and **`A.save(path)`**: `methods.install`
  sets `cls.save = save` from `api/io.py` (`methods.py:290`) before `operation_names.install` runs
  (`__init__.py:409`), so the method form is unnamed while `pc.save` is named. `LABELS`
  (`:17-73`) is a hand list of display names.
- **Warning categories** (`_internal/warnings.py`): `PyCausetWarning` (UserWarning) with
  `PyCausetDTypeWarning`, `PyCausetOverflowRiskWarning`, `PyCausetPerformanceWarning`,
  `PyCausetLinAlgWarning`, `PyCausetStorageWarning`; `warn()` walks frames to the first one outside
  the package. The engine's notices reach Python through `python_notice` (`src/bindings.cpp`,
  `core::set_notice_report`) and `pycauset_bindings::notice(..., "PyCausetStorageWarning")`
  (`bind_persistence.cpp`). One raw `warnings.warn(..., stacklevel=3)` remains
  (`methods.py:140`). `RuntimeWarning` is used directly for NumPy's nan messages
  (`reductions.py:423`).
- **`methods.install`** (`api/methods.py:236-293`) patches `MatrixBase`, `VectorBase` and every
  class: `__array__` (guarded export), `__array_ufunc__`, `__abs__`, `__array_priority__`,
  `__reduce_ex__` (pickle through `stored_form` and `_storage_buffer`; a `BlockMatrix` through its
  constructor), the binary operators `// % << >> divmod`, `__pow__` / `__rpow__` for array
  exponents, the augmented operators, `round` / `clip` / `__round__`, the properties `real`,
  `imag`, `value_bounds` (`_extremes`), and the methods `max min sum prod cumsum cumprod mean std var
  argmax argmin ptp any all __contains__ __iter__ astype copy dot tolist reshape ravel flatten item
  __float__ __int__ __complex__ nonzero save`, `dtype` wrapped in `dtypes.DType` (equal to NumPy's
  dtypes), `conjugate` and `diagonal` on matrices, and read-only property names
  (`_name_read_only_properties`).
- `astype("bool")` re-packs a symmetric or triangular result in Python (`methods.py:142-152`:
  `_pack_as(out, 'symmetric')` / `'triangular'`), a class decision beside `convert`'s `map::into`.
  `copy()` picks the class per structure in Python (`:159-173`).
- `formatting._shown_values` (`_internal/formatting.py:41-66`) reads the shown elements one by one
  (`x[i, j]`) and, for a pending float product, multiplies by a selector built in NumPy
  (`A @ (B @ S)`): printing never computes the n x n product.

### Bindings that hold engine logic

- `_write_payload`, `_save_pending`, `_take_saved`, `_write_dense_section`, `_payload_checksum`,
  `_payload_check`, `_derived_cache_export / import(_objects)` are written in
  `src/bindings/bind_persistence.cpp`, not in an engine file: the save payload's read route
  (`choose_read_route`), its `io::Stored` sink and its `LongRun` ticks live in the binding.
- `_order_line` (`order::line`, `Restriction.cpp`) reads a past by `r->pair(k, i)` per element and a future from the cursor's words.

## Adoption

Python's columns mean: **dtype** (the result dtype left to the engine's promotion: yes; a Python
table or NumPy deciding: part / no), **class** (left to the structure algebra), **family** (one
engine family call, or composed in Python), **reads** (the engine reads the operands: yes; Python
exports or reads elements: no), **plan** (an engine `core::Plan` for the work: yes when every
engine call makes one), **sizes** (from the engine: yes; a Python constant: no), **writes**
(engine sink: yes; Python scatter: no), **scratch** (engine: n/a; a NumPy temporary: no),
**progress** (named by `operation_names`: yes), **lazy** (reads a pending operand without
computing it, or is cached). A public name not listed here is a thin forward: its row is its
engine entry's row in its chapter.

| Routine | dtype | class | family | reads | plan | sizes | writes | scratch | progress | lazy |
|---|---|---|---|---|---|---|---|---|---|---|
| `pc.matrix`, `pc.vector`, `pc.array` (`construct.py`, `matrix_api.py`) | part: `python_int_dtype`; NumPy `astype` cast (`matrix_api.py:97`) | yes (dense, or a grid) | n/a | n/a (import) | no: placement by a Python estimate (`matrix_api.py:65-85`) | no: bool estimated at 1 byte an element (`export_guard.py:29-46`) | yes (`numpy_import.hpp`) | no: a NumPy copy of lists | yes | n/a |
| `pc.asarray`, `_import_operand` operands | part: NumPy's dtype for lists | yes | n/a | n/a | as above | as above | yes | no: `np.asarray` copy | yes | n/a |
| `pc.full`, `pc.arange`, `pc.linspace` (`shapes.py:465-657`) | no: `np.asarray(..).dtype`, `np.result_type` | yes | yes (`fill`, `linear_vector`) | n/a | yes | yes | yes | n/a | yes | n/a |
| `pc.tri`, `pc.eye` with k (`shapes.py:369, 416`) | yes | part: built dense then banded | part: `ones` then `_band` | yes | yes | yes | yes | no: an n x m ones temporary | yes | n/a |
| `pc.add ... divide`, bitwise (`ops.elementwise`) | yes | yes | yes (zip) | yes | yes | yes | yes | n/a | yes | yes (lazy zip) |
| `bitwise_nand / nor / xnor`, `divmod` | yes | yes | part: two engine passes (`ops.py:148-163`, `binary.py:73`) | yes | yes | yes | yes | no: one intermediate | yes | no |
| binary functions, ufuncs (`binary.apply`, `ufuncs.apply`) | yes | yes | yes | yes | yes | yes | yes | n/a | yes | n/a |
| `out=` and `A op= x` (`inplace.into`) | part: Python checks dtype equality | part: Python checks class (`inplace.py:51-60`) | yes | yes | yes | yes | part: `_assign`, else `out[...] = r` scatter (`:66`) | n/a | yes for functions, operators by the binding | n/a |
| `sum` along an axis of a pending product (`_sum_post`, `reductions.py:363`) | part: uint64 to int64 by `max()` in Python | n/a | part: a product with a NumPy-built ones vector | yes | yes | yes | n/a | no: `np.ones(cols)` | yes | yes (product route) |
| `mean`, `nanmean` (`reductions.py:894-1003`) | part: float16 widening, the OverflowError retry in float64 (`:946`) | n/a | part: sum or nansum then a Python or engine divide | yes | yes | yes | n/a | n/a | yes | via sum |
| `var`, `std` (`reductions.py:662`) | part: `_VAR_DTYPE` (`:659`) | n/a | part: `sq_deviations` then divide and `sqrt` passes | yes | yes | yes | n/a | n/a | yes | no |
| `ptp`, `nanmax`, `nanmin` | part: `hi - lo` in Python; nan warnings in Python | n/a | part | yes | yes | yes | n/a | n/a | yes | extremes slot |
| `norm` along an axis | part: `_NORM_DTYPE` (`:289`) | n/a | yes (`vector_norms`) | yes | yes | yes | n/a | n/a | yes | n/a |
| scans `cumsum ...` | part: `dtype=` checked by `np.can_cast` (`:1014`) | yes | yes (scan) | yes | yes | yes | yes | n/a | yes | n/a |
| `matrix_power` (`ops.py:579`) | yes | yes | part: squaring loop in Python, overflow retry (`:612-625`) | yes | per product | yes | yes | n/a | yes | products lazy |
| `multi_dot`, `tensordot`, `inner` (`arithmetic.py:948-1204`) | yes | yes | part: order and axes in Python | yes | per product | yes | yes | n/a | yes | products lazy |
| `diff` (`arithmetic.py:1207`) | yes | no: windows materialised | part: n passes of slices and subtract | yes | per pass | yes | yes | no: two windows a pass | yes | no |
| `cond` (`ops.py:199`) | yes | n/a | part: two norms or norm and inverse, the ratio in Python, `sum(a != a)` for nan | yes | yes | yes | n/a | n/a | yes | norms cached |
| `lu_factor` zero-pivot warning (`ops.py:713-722`) | yes | n/a | yes | no: `np.asarray(zeros)` export for the position | yes | yes | n/a | no | yes | lu cached |
| `matrix_rank` negative tol, 1-D (`ops.py:559-577`) | yes | n/a | part | yes | yes | yes | n/a | n/a | yes | svd cached |
| `solve`, `lstsq`, `lu_solve`, `cho_solve` operands | yes | yes | yes | yes | yes | yes | yes | no: `np.asarray` before `_asarray` | yes | n/a |
| `expm`, `sqrtm`, `logm` (`api/linalg.py`) | yes | yes | yes | yes | yes | engine's | engine's | n/a | yes | no IO trace |
| eigen with `k` (`ops._top_k`, `:275`) | part: `dtype=` a lazy `astype`; tol default in Python (`default_tol`, `:302`) | n/a | yes | yes | yes | engine's | n/a | n/a | yes | no (top-k not cached) |
| `concatenate`, `stack`, `block` (`shapes.py:773-1052`) | yes (grid fold in the engine) | yes (grid) | yes (`BlockMatrix`) | n/a | n/a | n/a | n/a | n/a | yes | leaves as given |
| `astype`, `copy` (`methods.py:130-173`) | yes | part: bool re-pack by structure in Python | yes (`convert`) | yes | yes | yes | yes | n/a | yes | `copy` materialises |
| printing (`formatting._shown_values`) | yes | n/a | n/a | part: element reads; pending float products by a NumPy selector product | n/a | n/a | n/a | no: NumPy arrays | no | yes (never the whole product) |
| `pc.save` matrix (`persistence.save`) | n/a | n/a | n/a | yes (StoredRows, `choose_read_route` in the binding) | part: `_save_pending` yes; `_write_payload` no | no: own pieces | yes (`io::Stored`) | n/a | yes (`pc.save`); `A.save` no | yes (pending saved by Destination; derived values exported) |
| `pc.save` CausalSet | n/a | n/a | n/a | yes | as above | as above | part: points by an element `set` loop (`_points_matrix`) | n/a | yes | yes |
| `pc.load` | n/a | n/a | n/a | mapping (copy-on-write) | n/a | n/a | n/a | n/a | yes | derived values imported with lazy checks |
| `pc.load` CausalSet points | n/a | n/a | n/a | no: points exported to NumPy (`persistence.py:703`) | n/a | n/a | n/a | no: a NumPy copy | yes | n/a |
| pickle (`methods._reduce_ex`) | n/a | n/a | n/a | yes (`_storage_buffer` over the mapping) | no: `ensure()` for a pending result | n/a | yes (`_storage_from`) | n/a | no | no |
| `load_npy`, `load_npz` (`api/io.py:337`) | NumPy header dtype | dense | n/a | mapped, or panels | no | no: `_PANEL_BYTES` 64 MiB (`io.py:330`) | no: `store[i:i+k] = panel` scatter | no: NumPy panel | yes | n/a |
| `save_npy`, `save_npz` | `dtype=` by NumPy on export | n/a | n/a | yes | `_write_payload`: no | no: 64 MiB panels | part: payload sink, else Python file writes | no | yes | no |
| `to_numpy`, `__array__`, `tolist` | NumPy table, `dtype=` by `astype` after export | n/a | n/a | yes (typed reader) | yes (`require_export`) | n/a | NumPy array | n/a | yes (`to_numpy`, `tolist`); `__array__` by the binding | computes a pending result |
| `CausalSet(matrix)` validation (`causet.py:35-151`) | yes | n/a | no: composed (`trace`, `M & M.T`, `M @ M > 0`, `& ~M`, `sum`, bisection) | yes; plus one exported row | per call | yes | n/a | no: an n x n int triangle (`M @ M`) | yes | no |
| `CausalSet.is_chain`, `is_antichain` | n/a | n/a | yes: restriction, counts | yes | no | n/a | n/a | n/a | yes | no |
| `CausalSet.layers` (`:804`) | n/a | n/a | part: ranks family, then NumPy groups | yes | no | own | n/a | no: NumPy arrays | yes | **no** |
| `CausalSet.longest_chain` (`:791`) | n/a | n/a | part: ranks then a walk (`CausalMatrix.cpp:117`) | yes | no | own | n/a | `std::vector` | yes | **no** |
| `CausalSet.past`, `future`, `interval` (`:709-732`) | n/a | n/a | part: `_order_line`; AND and positions in NumPy | part: past by n pair tests (`bind_order.cpp:251`) | no | n/a | n/a | no: n-bool NumPy lines | yes | no |
| `CausalSet.restrict` (`:734`) | n/a | yes | yes (restriction) or new points | yes | no | own | yes (sink) | no: NumPy index arrays | yes | n/a |
| `CausalSet.links`, `interval_*` | n/a | yes | yes | yes | no (intervals: undeclared column copy) | own | yes | engine | yes | yes |
| `Spacetime.sprinkle` (`causet.py:427`) | float64 | n/a | yes (sampler) | n/a | no | n/a | n/a | points `std::vector` | **no** | bits on need |
| `sprinkle(density=)` count | n/a | n/a | no: `np.random.default_rng(seed).poisson` (`:451`) | n/a | n/a | n/a | n/a | n/a | no | n/a |
| `Coordinates` writes (`causet._move`, `:948`) | float64 | n/a | part: `_inside` in NumPy, `_moved_matrix` | n/a | no | n/a | n/a | NumPy copies | no | n/a |
| `synthetic.chain`, `poset`, `product_order` (`synthetic.py:59-160`) | bits | yes | part: CSR in NumPy, then `_closure` | n/a | no | own | yes | no: NumPy arrays | **no** | n/a |
| `synthetic.transitive_percolation` | bits | yes | yes (`order::percolation`) | n/a | no | own | yes | engine | **no** | n/a |
| `vis.plot_hasse`, `plot_embedding`, `plot_causal_matrix` (`vis.py`) | bool | n/a | no: `C[list][:, list]` gather, `np.argwhere(L)` | no: dense exports (builds a points-backed set's bits; links exported n^2) | export guard only | n/a | n/a | no: dense NumPy | yes | links cached, layers not |
| `pc.build` (`api/build.py`) | n/a | n/a | no: JS analysis in the page | no: `to_numpy(c.C)` | no | 500 elements | n/a | Python lists | yes | n/a |
| settings `set_*` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | skipped by design | n/a |

## Key call paths

- **`pc.solve(A, b)`**: `operation_names.named` (`_operation_enter`) -> `api/linalg.solve` (debug
  line) -> `ops.solve` (`_traced`: `_trace_open`) -> operands through `_as_pycauset_array` ->
  `_native.solve` -> `without_gil` -> `pycauset::solve` (`src/math/Decompositions.cpp`) ->
  `_trace_close` -> `_operation_exit`.
- **`A + B`** with a NumPy `B`: the native operator (`matrix_arith`, `bind_matrix.cpp`) reads `B`
  through `operand_of` (`operand.hpp`); `pc.add(A, B)` goes `arithmetic.add` -> `inplace.maybe_into`
  -> `ops.elementwise` -> the same operator.
- **`out=` and `A += x`**: `inplace.into` opens `_native._Destination(out)`, computes, checks class,
  dtype and shape in Python, then `_native._assign` (or `out[...] = r`).
- **`pc.save(obj, path)`**: `persistence.save` -> `stored.stored_form` -> `_create_staging` ->
  `_write_payload` or `_save_pending` (`bind_persistence.cpp`) -> `_commit` (fsync, replace);
  `pc.load` -> container slot -> `stored.parse` -> `_open_storage` (copy-on-write mapping).
- **`st.sprinkle(n)`**: `CausalSet._sprinkled` (seed stream, Poisson count in NumPy) ->
  `_sprinkle_points` (`Sprinkler::sprinkle_points`) -> `_EmbeddedPoints` -> `_relation_matrix`.
- **`np.sin(M)`**: `__array_ufunc__` (`ufuncs.array_ufunc`) -> `_unary_math` (`bind_math.cpp`) ->
  `unary_math` (`ElementwiseMath.cpp`).

## Where to read more

| Component | Docs and headers |
|---|---|
| Facade, `_internal/` layout | this chapter, `documentation/project/Public API Contract.md`, `python/pycauset/__init__.pyi` |
| Bindings reached | `documentation/internals/Bindings & Dispatch.md`, `src/bindings/operand.hpp`, `numpy_import.hpp`, `numpy_export_guard.hpp` |
| Dtype rules of Python data | `documentation/internals/DType System.md` §3 (Python ints int32), `_internal/dtypes.py` |
| Persistence | `documentation/internals/PyCauset Container Format.md`, `documentation/internals/Storage Semantics.md`, `documentation/dev/design/DERIVED_CACHE.md` |
| Progress and long calls | `include/pycauset/core/LongRun.hpp`, `src/bindings.cpp:170-222` |
| Warnings | `documentation/internals/Warnings & Exceptions.md` |
| IO traces, debug mode | `documentation/docs/parameters/pycauset.debug_mode.md`, `documentation/docs/functions/pycauset.last_io_trace.md`, `include/pycauset/core/DebugTrace.hpp` |
| Causal sets | `documentation/internals/Order Layer.md`, `src/bindings/bind_order.cpp`, `src/math/CausalMatrix.cpp` |
| Builder | `tools/check_builder.js`, `tests/engine/test_build.py` |
