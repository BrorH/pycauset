# Bindings & Dispatch

How Python calls reach the C++ engine. The engine-side path (entry function, device,
kernel) is [[internals/Compute Architecture]].

## Layers

- **`pycauset.*`** (`python/pycauset/__init__.py`, the facade; the functions in
  `_internal/api/`): the public names. Thin: argument checks, then the engine.
- **`pycauset._pycauset`**: the pybind11 module. `src/bindings.cpp` is the
  `PYBIND11_MODULE` entry; the bindings live in `src/bindings/`, one file per subsystem:

| File | Binds |
|---|---|
| `bind_core.cpp` | threads, memory threshold, `sum` and the extremes, the lazy switch, kernel / IO / access traces |
| `bind_matrix.cpp` | the matrix classes, operators, NumPy export; `trace`, the determinant, the inverse, `cholesky`, the `eig` family, `compute_k` |
| `matrix_indexing.hpp` | matrix indexing: subscript parsing, slicing, element get / set through views, `__getitem__` / `__setitem__` |
| `fast_subscript.hpp` | `M[i, j]`, `M[i, j] = x`, `v[i]`, `v[i] = x` and `for x in v` through CPython slots (below) |
| `bind_vector.cpp` | the vector classes |
| `bind_math.cpp` | `norm`, `qr`, `lu`, `svd`, `pinv`, `matrix_rank`, `solve`, `lstsq`, `outer`, `cross`, the causal-order operations (transitive reduction, chain ranks, a longest chain) |
| `bind_causet.cpp` | the Minkowski diamond and the sprinkler |
| `numpy_import.hpp` | NumPy arrays as operands (one importer for every binding), the dtype warnings and the vector @ matrix helper shared by the matrix and vector classes |
| `numpy_export_guard.hpp` | the size guard on export to NumPy |

## Rules

- **One binding helper per operation.** Every spelling of an operation (`A @ B`,
  `pc.matmul`, `ndarray @ A`, vector operands) goes through the same helper and the same
  engine entry function.
- **NumPy operands are imported, never computed with.** `numpy_import.hpp` turns an array
  into an engine matrix or vector; the engine computes.
- **Public or internal by name.** Every native name without a leading underscore is
  public (two pieces of engine machinery excepted, `_INTERNAL_NATIVE_EXPORTS` in
  `__init__.py`: `MemoryGovernor`, `set_storage_root`): `pycauset.__all__` lists it and it needs a page under `documentation/docs/`
  (`tests/engine/test_api_surface.py` checks). Helpers the Python layer calls
  (`_sprinkle`, `_matrix_norm`, ...) start with an underscore.
- **No fallbacks.** If Python needs a native symbol, the build provides it; a missing
  symbol is an import error, not a silent alternative.
- **Element access skips pybind11's call.** A pybind11 call costs 0.3-0.45 us (NumPy reads an
  element in 0.03-0.07 us), so each matrix and vector class also has CPython mapping slots, and
  each vector class the sequence slot iteration uses (`fast_subscript.hpp`, installed at the end
  of `bind_matrix_classes` / `bind_vector_classes`): a key of two integers in range (one for an
  untransposed vector; an exact `int` or one of NumPy's own integer scalars, nothing that runs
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

## Adding a binding

1. The engine function, per [[project/protocols/Adding Operations|Adding Operations]].
2. The binding in the subsystem's `bind_*.cpp`.
3. The public entry in `_internal/api/`, re-exported by `__init__.py` (or none, for an internal
   `_name`).
4. Tests in `tests/engine/`, an atlas entry for an operation, and the doc page.
