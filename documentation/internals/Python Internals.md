# Python Internals (How the public API stays clean)

PyCauset’s public Python surface is intentionally small and NumPy-like: users import and call `pycauset.*`.

To keep that surface stable while still allowing rapid refactors, most implementation code lives under:

- `python/pycauset/_internal/`

Nothing in `_internal/` should be treated as a public API.

## Design rules

- `python/pycauset/__init__.py` is the **public facade**.
- `_internal/` contains **implementation modules** that the facade delegates to.
- When adding functionality, default to putting helper logic into `_internal/` and re-exporting only the intended entrypoint at `pycauset.*`.
- If you change the public surface (names, semantics, import paths), treat it as a major decision: get explicit approval and update tests + docs.

## `_internal/` modules

| Module | Owns |
|---|---|
| `api/` | the public functions, by area (`settings`, `construct`, `arithmetic`, `reductions` (with the reduction methods), `linalg`, `eigen`, `io`, `plots`; `methods` installs the ndarray-style methods, pickling and the export hook on the engine classes) |
| `context.py` | loading the extension once (Windows DLL paths) and the shared objects (the IO observer, `io_observer`); the thread budget is the engine's (`ParallelUtils`, `init_thread_budget`) |
| `debug.py` | `pc.debug_mode` lines (read at each call) |
| `fs.py` | replacing a file that is memory-mapped (Windows: a rename with POSIX semantics) |
| `storage.py` | backing files: the engine's temporary-file names, the sweep of a root, the process's storage roots and their cleanup at exit (`Runtime`) |
| `ops.py` | the glue of the linear algebra entry points (`solve`, `lstsq`, `pinv`, `norm`, ...), each traced for `last_io_trace` (`solve_triangular` as the `solve` it calls) |
| `matrix_api.py`, `coercion.py`, `dtypes.py` | constructing matrices and vectors from data and placing them (RAM or file, per thread), argument coercion (sizes, byte counts), dtype tokens |
| `formatting.py` | `repr` / `str` added to the native classes |
| `export_guard.py` | export to NumPy and its size guard |
| `persistence.py` | save and load: the payload, derived values, points and labels |
| `container.py` | the `.pycauset` format: header slots, the metadata block and its encoding |
| `block_persistence.py` | a `BlockMatrix` on disk: one container per block, the manifest |
| `io_observability.py` | IO traces (`last_io_trace`) |
| `blockmatrix.py`, `submatrix_view.py`, `thunks.py` | block matrices: blocks, windows into them, lazy block products |
| `warnings.py` | the warning categories and `warn`, which attributes a warning to the user's line (the first frame outside the package) |
| `operation_names.py` | the name of each public function, causal-set method and heavy matrix method on the progress line of a long call (`install`, called at the end of `__init__.py`, wraps them between `_native._operation_enter(name)` and `_operation_exit()`; `LABELS` holds the readable names) |

If you’re unsure where a new helper belongs, prefer `_internal/` first.

## How to add a new top-level function safely

1. Implement the logic in an `_internal/` module.
2. Add the thin public function in the `_internal/api/` module of its area and re-export it in
   `python/pycauset/__init__.py` (the import and `_extra_exports`). Its progress line is named
   after it automatically; add an entry to `LABELS` in `operation_names.py` where the function's
   own name does not read well.
3. Add or update a test under `tests/engine/` (usually `test_api_surface.py`) that uses the symbol through `pycauset.*`.
4. Add its doc page under `documentation/docs/` (`test_api_surface.py` fails for a public name without one).
5. If the feature needs a new native binding, follow [[internals/Bindings & Dispatch]].

## Status

`__init__.py` is a facade of about 370 lines: the functions live in `_internal/api/`.
