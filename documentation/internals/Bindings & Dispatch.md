# Bindings & Dispatch

Box in the engine map: [[internals/engine-map/Bindings|Bindings]] ([[internals/Architecture|Architecture]], section 5.5).

How Python calls reach the C++ engine. The engine-side path (entry function, device,
kernel) is [[internals/Compute Architecture]].

## Layers

- **`pycauset.*`** (`python/pycauset/__init__.py`, the facade; the functions in
  `_internal/api/`): the public names. Thin: argument checks, then the engine.
- **`pycauset._pycauset`**: the pybind11 module. `src/bindings.cpp` is the
  `PYBIND11_MODULE` entry (it also installs the exception translator, the Ctrl-C poll and the
  progress printer, and binds `_operation_enter` / `_operation_exit` and `_set_progress`); the bindings live in
  `src/bindings/`, one file per subsystem. Every binding file, what it binds and every name the
  module exposes: the [[internals/engine-map/Bindings|Bindings]] chapter of the engine map (the
  files: its file index, [[internals/Architecture|Architecture]] section 7).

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
  takes a sixteenth of each row or more, else the selected elements, and write by their own rules, all or nothing
  (`set_many` checks every value, then writes). An assignment by a mask walks the mask's bits as it writes
  (`MaskSelection`: a band of its rows at a time, no positions). The key is parsed once
  (`matrixbase_*_dispatch` hands the `ParsedIndex` on). An index array is read in place in its
  own dtype and strides (a non-native byte order swapped within its kind: a big-endian uint64 of
  2^63 or more is an `IndexError`, not a wrapped negative index); a list of exact ints is read
  through its items, other lists through `numpy.asarray` (NumPy's reading and errors). A mask is a
  plain bit matrix's own words (`is_plain`, the one definition), any other bit matrix written out
  once (also one sharing the target's storage on assignment, `A[A] = False`), or a NumPy bool
  array's bytes; it is no longer exported through Python. The integer-tuple key never reaches
  this (the slots above, and the mask check returns at once for tuples, ints and slices).
- **Engine calls release the GIL and are watched.** Engine calls go through one adapter,
  `without_gil(policy, body, arguments...)` (`bindings_common.hpp`). **A call works on its operands as
  they were when it started**: the body gets each engine object among its arguments as a view of it
  taken before the GIL goes (`clone()`, O(1)), so another thread's write or `close()` never reaches
  the storage it reads (catalog 865, 866). The body captures nothing and gets no smart pointer to an
  engine object: neither compiles. A new object the binding made and the body writes is passed as
  `own(x)`; an in-place or `out=` call's destination is a view too (`core::Destination`). The policy:
  `sized(x)` for work the operands' elements do not measure; `+ - * /`, `**`, scalar operations,
  reductions and scans pass `kEarly` (the GIL released from 2^14 elements instead of 2^18), and most
  factorizations and products `kCubic` (sized by their work, rows x cols x min(rows, cols)
  per operand: `det` from n = 64). A `kCubic` call takes its turn on the BLAS budget (`BlasTurn`,
  [[internals/Compute Architecture|Compute Architecture]]); from 2^18 operand elements the call
  runs through `core::run_watched`, on the calling thread, which polls Ctrl-C and draws the
  progress line ([[internals/Out of Core|Out of Core]], "Ctrl-C and progress"). The bindings that
  bypass the adapter or keep the GIL for O(n^2) work are listed in the
  [[internals/engine-map/Bindings|Bindings]] chapter. Nothing in the call may touch
  Python: warnings are emitted before it, exceptions propagate after the GIL is back.
  A binding whose body is engine work on its arguments says so once: `watched([](const
  MatrixBase& a, ...) { ... })` runs the body as `without_gil`'s (a Python parameter does not compile). The GIL audit
  (`core::set_gil_audit`, `tests/engine/test_gil_audit.py`) records each parallel loop, copy past
  4 MB and blocking step that runs while its thread holds the GIL; a binding that keeps it by
  rule (a write, below) should hold a `GilKept` (`fill` does).
- **The GIL around engine loops.** A kernel takes everything from the engine objects with the
  GIL held: the result, `ensure_unique` (the write gate, which can replace the storage), the
  storage pins (`shared_mapper()` copies) and the data pointers. A gather then runs its loop over
  those raw pointers through `release_gil_if_large` (from 2^18 elements, a watched call); a
  write keeps the GIL, since another thread could otherwise take a view of the storage being
  written and see the rest of the write (`Gather.hpp`, `scatter_dense`). The structured row
  reader works on the objects and keeps the GIL too.

## Adding a binding

1. The engine function, per [[project/protocols/Adding Operations|Adding Operations]].
2. The binding in the subsystem's `bind_*.cpp`, through the adapter (`without_gil` or `watched`).
3. The public entry: the thin function in the `_internal/api/` module of its area (helper logic in
   `_internal/`), re-exported in `python/pycauset/__init__.py` (the import and its name in
   `__all__`), its signature written by hand in `__init__.pyi` (`tools/gen_stub.py` writes only
   the classes' section). Its progress line is named after it automatically; add an entry to
   `LABELS` in `operation_names.py` where the function's own name does not read well. None of this
   for an internal `_name`.
4. Tests in `tests/engine/` that use it through `pycauset.*` (usually `test_api_surface.py`), an
   atlas entry for an operation, and its doc page under `documentation/docs/`
   (`test_api_surface.py` fails for a public name without one).
5. The map: its row in the chapter's adoption table and its file in the file index
   ([[internals/Architecture|Architecture]]; `tools/check_engine_map.py`).
