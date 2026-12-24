# Bindings & Dispatch

How Python calls reach the C++ engine. The engine-side path (entry function, device,
kernel) is [[internals/Compute Architecture]].

## Layers

- **`pycauset.*`** (`python/pycauset/__init__.py`, the facade; the functions in
  `_internal/api/`): the public names. Thin: argument checks, then the engine.
- **`pycauset._pycauset`**: the pybind11 module. `src/bindings.cpp` is the
  `PYBIND11_MODULE` entry (it also installs the exception translator, the Ctrl-C poll and the
  progress printer, and binds `_operation_enter` / `_operation_exit` and `_set_progress`); the bindings live in
  `src/bindings/`, one file per subsystem:

| File | Binds |
|---|---|
| `bind_core.cpp` | threads, the memory pool and the memory budget, `sum` and the extremes, casts, the promotion resolver, the lazy switch, the `MemoryGovernor` class |
| `bind_persistence.cpp` | save and load's helpers: the derived-value cache's export and import, storage versions, `_payload_checksum`, `_write_payload` |
| `bind_diagnostics.cpp` | test and measurement switches: the RAM margin and memory pressure, write-behind, explicit reads, IO hints, kernel / IO / access traces |
| `bind_matrix.cpp` | the matrix classes, operators, NumPy export; `trace`, the determinant |
| `matrix_indexing.hpp` / `.cpp` | matrix indexing (the header declares the entry points bind_matrix.cpp and bind_vector.cpp share; the bodies are one unit): subscript parsing (index arrays read in place), slicing, element get / set through views, `__getitem__` / `__setitem__`; index-array and mask selections and their assignments go to the engine's `math/Gather.hpp` kernels (below) |
| `fast_subscript.hpp` | `M[i, j]`, `M[i, j] = x`, `v[i]`, `v[i] = x` and `for x in v` through CPython slots (below) |
| `bind_vector.cpp` | the vector classes |
| `bind_math.cpp` | the element-wise math (`_unary_math`, `_binary_function`: every map and two-operand function of the catalogues), the linear algebra: `norm`, `qr`, `lu`, `svd`, `pinv`, `matrix_rank`, `solve`, `lstsq`, `cholesky`, the inverse, the `eig` family and the top-k / skew solvers, `compute_k`; `outer`, `cross`, the causal-order operations (transitive reduction, chain ranks, a longest chain) |
| `bind_causet.cpp` | the spacetimes (`_CausalSpacetime` and its subclasses: Minkowski and conformal diamonds, the dominance cube, ...) |
| `bind_order.cpp` | the order layer: the sprinkler (`_sprinkle_points`), edges and embedded points, and the test hooks that run a family on a chosen representation |
| `numpy_import.hpp` | NumPy arrays as operands (one importer for every binding), the dtype warnings and the vector @ matrix helper shared by the matrix and vector classes |
| `numpy_export_guard.hpp` | the size guard on export to NumPy |
| `numpy_dtypes.hpp` | the one table between engine dtypes and NumPy's |
| `scalar_args.hpp`, `element_conversion.hpp` | Python scalars as operands (NumPy's weak / strong scalar rules) and as elements (NumPy's assignment rules) |
| `bindings_common.hpp` | the GIL release and watched calls for every engine call (below) |

## Rules

- **One binding helper per operation.** Every spelling of an operation (`A @ B`,
  `pc.matmul`, `ndarray @ A`, vector operands) goes through the same helper and the same
  engine entry function.
- **NumPy operands are imported, never computed with.** `numpy_import.hpp` turns an array
  into an engine matrix or vector; the engine computes.
- **Public or internal by name.** Every native name without a leading underscore is
  public and needs a page under `documentation/docs/` (one exception: `MemoryGovernor`, engine
  machinery left out of the explicit `pycauset.__all__`)
  (`tests/engine/test_api_surface.py` checks). Helpers the Python layer calls
  (`_sprinkle_points`, `_matrix_norm`, ...) start with an underscore.
- **No fallbacks.** If Python needs a native symbol, the build provides it; a missing
  symbol is an import error, not a silent alternative.
- **Element access skips pybind11's call.** A pybind11 call costs 0.3-0.45 us (NumPy reads an
  element in 0.03-0.07 us), so each matrix and vector class also has CPython mapping slots, and
  each vector class the sequence slot iteration uses (`fast_subscript.hpp`, installed at the end
  of `bind_matrix_classes` / `bind_vector_classes`): a key of two integers in range (one for a
  vector; an exact `int` or one of NumPy's own integer scalars, nothing that runs
  Python code) goes straight to the element reader or writer the bound `__getitem__` /
  `__setitem__` call for it (`element_get` / `element_set`, `vector_element_get` /
  `vector_element_set`). Every other call (other keys, out of range, `del`, rows of a matrix)
  reaches the bound methods unchanged, which stay the one definition of indexing and raise the
  errors; `type(x).__getitem__(x, key)` calls them directly (`tests/engine/test_element_access.py`
  compares the two). A class whose `__getitem__` / `__setitem__` are not its base's keeps
  CPython's slots, and so does a Python subclass. The slots catch every C++ exception and
  translate it as pybind11's dispatcher does. Assigning `__getitem__` / `__setitem__` on a class
  later makes CPython reset its slots: still correct, back at pybind11's speed (the timed test
  in that file catches it).
- **Fancy indexing is one pass over the storage.** `B[idx]`, `B[:, idx]`, `B[i, idx]`, paired
  arrays, `B[mask]` and their assignments of a dense matrix go to the kernels of
  `math/Gather.hpp` (`gather_dense`, `gather_dense_points`, `index_positions`, `scatter_dense`).
  `B[mask]` of a dense, non-bool, not transposed matrix is `gather_dense_masked`: each mask row's
  set bits read the values straight into the row's slice of the result (`index_positions`'
  two passes with a value sink, no position lists; B[B > 0] at n = 2000 10.2 ms -> 2.9, NumPy
  5.8). Bits, a transposed source and other classes take the positions, then a points gather;
  other classes read whole rows through the typed row reader (`gather_rows`) when the selection
  takes a sixteenth of each row or more, else the selected elements, and write element by element
  (all or nothing, their structural rules). They went through `get()` / `set()` per element (a
  copy-on-write check and a storage-version bump each): `B[idx]` of a 200 x 200 float64 took
  145 us (NumPy 3), `B[B > 0]` 0.8 ms (NumPy 0.18). The key is parsed once
  (`matrixbase_*_dispatch` hands the `ParsedIndex` on). An index array is read in place in its
  own dtype and strides (a non-native byte order swapped within its kind: a big-endian uint64 of
  2^63 or more is an `IndexError`, not a wrapped negative index); a list of exact ints is read
  through its items, other lists through `numpy.asarray` (NumPy's reading and errors). A mask is a
  plain bit matrix's own words (`is_plain`, the one definition), any other bit matrix written out
  once (also one sharing the target's storage on assignment, `A[A] = False`), or a NumPy bool
  array's bytes; it is no longer exported through Python. The integer-tuple key never reaches
  this (the slots above, and the mask check returns at once for tuples, ints and slices).
- **Engine calls release the GIL and are watched.** Every engine call goes through
  the one adapter, `without_gil` (`bindings_common.hpp`), given its engine operands or, for
  work with none, its size; element-wise operations, scalar operations and reductions pass
  `Release::Early` (the GIL released from 2^14 elements instead of 2^18), and factorizations
  and products `Work::Cubic` (sized by their work, rows x cols x min(rows, cols) per operand:
  `det` from n = 64, where by elements `eig` of 500 x 500 kept the GIL for 0.2 s). The
  operands' storage is pinned and the GIL released, and a `Work::Cubic` call takes its turn on
  the BLAS budget (`BlasTurn`, [[internals/Compute Architecture|Compute Architecture]]); from 2^18
  operand elements the call runs through `core::run_watched`, on a thread of its own while the
  Python thread polls Ctrl-C and draws the progress line
  ([[internals/Out of Core|Out of Core]], "Ctrl-C and progress"). Nothing in the call may touch
  Python: warnings are emitted before it, exceptions propagate after the GIL is back.
  A binding whose body is engine work on its arguments says so once: `watched([](const
  MatrixBase& a, ...) { ... })` pins and sizes its engine-object arguments and runs the body as
  `without_gil`'s (a Python parameter does not compile). The GIL audit
  (`core::set_gil_audit`, `tests/engine/test_gil_audit.py`) records each parallel loop, copy past
  4 MB and blocking step that runs while its thread holds the GIL; a binding that keeps it by
  rule (a write, below) holds a `GilKept`. Each binding deciding for itself left a dozen holding
  it (bug catalog 632).
- **The GIL around engine loops.** A kernel takes everything from the engine objects with the
  GIL held: the result, `ensure_unique` (the write gate, which can replace the storage), the
  storage pins (`shared_mapper()` copies) and the data pointers. A gather then runs its loop over
  those raw pointers through `release_gil_if_large` (from 2^18 elements, a watched call); a
  write keeps the GIL, since another thread could otherwise take a view of the storage being
  written and see the rest of the write (`Gather.hpp`, `scatter_dense`). The structured row
  reader works on the objects and keeps the GIL too.

## Adding a binding

1. The engine function, per [[project/protocols/Adding Operations|Adding Operations]].
2. The binding in the subsystem's `bind_*.cpp`.
3. The public entry in `_internal/api/`, re-exported by `__init__.py` (or none, for an internal
   `_name`).
4. Tests in `tests/engine/`, an atlas entry for an operation, and the doc page.
