# Warnings & Exceptions

Box in the engine map: [[internals/engine-map/Python package|Python package]] ("Operation names, warnings, methods").

PyCauset is designed for **scale-first** workloads. As a result, we must be explicit when the runtime does something that is:

- surprising (a result dtype that differs from NumPy's, e.g. float32/float64 underpromotion),
- potentially expensive (slow fallback paths), or
- potentially unsafe (overflow risk).

This page defines the project-wide conventions for **user-facing warnings** and **exceptions**.

## When to warn vs. raise

### Use warnings when

Warnings are for cases where execution can continue correctly, but the user should be informed.

- **Policy surprises**: a result dtype that differs from NumPy's in a way that loses
  precision (a float or complex result narrower than an operand). (Bit `+` and `-` count in
  `int8` without a warning: a documented difference.) Internal details that don't change the
  result (e.g. which accumulator a reduction uses) are not warned about.
- **Lossy assignments** (e.g., narrowing or float→int casts)

Guesses may inform, never decide: a warning may be based on sampling or a heuristic,
but no result (values, dtype, success/failure) may depend on one.
- **Performance hazards** (e.g., a fallback that will be much slower than expected)

Warnings should be:

- **actionable** (tell the user what happened and what they can do),
- **deduplicated by Python's warnings filter** (the default filter shows a warning once
  per call site; `warnings.simplefilter("always")` shows every one),
- **filterable** (PyCauset-specific warning categories).

### Raise exceptions when

Exceptions are for correctness and contract failures.

- **Invalid arguments / shape mismatches**
- **Unsupported dtype/structure combinations** (unless there is an explicit, documented fallback)
- **Integer overflow past 64 bits** (`OverflowError`): integer arithmetic does not wrap; element-wise results and products (`matmul`, `dot`) widen to hold their values (value bounds, DType System §5.1) and raise only when an element fits neither int64 nor uint64 (the elements decide: int64 2^62 + 2^62 is uint64 2^63).

Exceptions must be **deterministic** and should include stable, specific messages.

## Warning categories (Python)

PyCauset warnings must use a package-specific category so users can filter them without suppressing unrelated warnings.

**NumPy's own warnings keep NumPy's category and message.** Where NumPy warns for the same
input (a `RuntimeWarning` for "Mean of empty slice", "All-NaN slice encountered",
"Degrees of freedom <= 0 for slice"), PyCauset issues the same category with
NumPy's message: NumPy is the oracle, and a user's filter for NumPy's warning must work on
PyCauset's. The PyCauset categories are for what NumPy does not say: a difference from NumPy,
storage, performance, an inaccurate linear-algebra result. (Maintainer decision, 2026-12-21.)
NumPy's floating-point warnings ("divide by zero encountered", "invalid value encountered") are not
issued yet, and `np.errstate` has no effect: the user page says so (Differences from NumPy, "No
floating-point warnings"); they are R2 group B work.

Defined in `python/pycauset/_internal/warnings.py` and re-exported from `pycauset`. A new
category is added in all four places: `warnings.py`, the import in `__init__.py`, its class line
in `__init__.pyi` and this list, and in the hierarchy of
[[docs/classes/core/pycauset.PyCausetWarning.md|pycauset.PyCausetWarning]]
(`test_every_warning_category_is_documented` checks them):

- `pycauset.PyCausetWarning` (base)
- `pycauset.PyCausetDTypeWarning` (result dtypes that differ from NumPy's)
- `pycauset.PyCausetOverflowRiskWarning` (narrowing or float→int casts on assignment)
- `pycauset.PyCausetPerformanceWarning` (slow-path / performance notifications)
- `pycauset.PyCausetLinAlgWarning` (a linear-algebra result that may be inaccurate, as SciPy's
  `LinAlgWarning`: `sqrtm` of a singular matrix)
- `pycauset.PyCausetStorageWarning` (storage/mmap/cache notifications)

### Filtering examples

Users can suppress specific warning families:

- `warnings.filterwarnings("ignore", category=pycauset.PyCausetOverflowRiskWarning)`

## Warning message standard

Warnings should follow this format:

- Start with `pycauset <op> ...`
- Include **operation name** (e.g., `matmul`, `dot`)
- Include **relevant dtypes / structures** (the names users pass: `int32`, `float32`, `triangular`)
- State what was changed (output dtype/storage behavior)
- State the reason (e.g., “reduction-aware integer width”, “float32 with float64 stays float32”)
- Provide a mitigation hint when reasonable (e.g., scale inputs, use float output)

Noise control requirements:

- Emit through `pycauset_bindings::warn_with_category` (C++) or `_internal/warnings.warn(message,
  category)` (Python); never keep a private "already warned" set: it would override the user's
  warnings filter.
- Never pass a fixed `stacklevel`: `_internal/warnings.warn` attributes the warning to the first
  frame outside the package (a fixed level breaks when a call goes through one more pycauset
  frame, such as the operation-name wrapper), so Python dedupes per user call site.

Slicing/indexing assignment warnings

- When `M[slice] = X` triggers dtype conversion or promotion, emit `PyCausetDTypeWarning` (and `PyCausetOverflowRiskWarning` if the conversion increases overflow risk) while applying the NumPy broadcast/shape rules for the indexed region. Shape-changing assignments must raise.

## Where warnings should be emitted

Goal: warnings must fire for the *real user entrypoints*, not only for convenience wrappers.

- Prefer emitting warnings at the **binding funnel** for Python operator calls.
  - Example: the one matmul helper in `bind_matrix.cpp` that `A @ B` and `pc.matmul` share.
- Emit warnings in Python wrappers only when the Python wrapper is the canonical entrypoint.
- Avoid emitting warnings deep inside hot kernels.

Rationale:

- The binding funnel has enough context to format user-facing messages.
- The kernel should remain tight; warnings there have no useful stack level and may hurt performance.

**The engine never prints.** No `std::cout` / `std::cerr` in `src/`: information is a
warning, an exception, the IO trace (`pc.last_io_trace`), `pc.debug_mode` output or the
progress line of a long call (`pc.set_progress`), which the binding writes to Python's stderr.

## Exception conventions

### C++ → Python mapping

pybind11's standard translation, plus one translator local to `_pycauset` (`src/bindings.cpp`)
for the engine's own types (`include/pycauset/core/Errors.hpp`):

- `pycauset::dtype_error` → `TypeError` (an operand of a dtype the operation does not take, as
  NumPy: `float_matrix & 1`)
- `pycauset::linalg_error` → `numpy.linalg.LinAlgError` (singular, not positive definite, NaN
  into LAPACK; an infinite or NaN element in an SVD-based function: `svd`, `svdvals`,
  `matrix_rank`, `pinv`, `norm(A, 2)`, `norm(A, "nuc")`, `cond(A)` raise "SVD did not converge"
  on every platform, as NumPy 2.5 on Windows; LAPACK's result for an infinity is undefined and
  NumPy's varies with the platform)
- `pycauset::storage_error` → `MemoryError` (storage that cannot be reserved)
- `pycauset::io_error` → `OSError` (a file read or write that fails)
- `pycauset::interrupted` → the pending `KeyboardInterrupt` (Ctrl-C during a long kernel)
- `py::cast_error` → `TypeError` (a value of the wrong type reached a cast)
- `std::invalid_argument`, `std::domain_error`, `std::length_error` → `ValueError` (pybind11)
- `std::out_of_range` → `IndexError` (pybind11)
- `std::overflow_error` → `OverflowError` (pybind11)
- Other `std::runtime_error` → `RuntimeError`

An export to NumPy that the size guard refuses (too large for free RAM, or above
`set_export_max_bytes`) is a `MemoryError`, NumPy's class for an array it cannot allocate; it is
raised directly (`refuse_export`, `src/bindings/numpy_export_guard.hpp`, and the Python guard).

Element assignment and indexing follow NumPy's classes: a value that does not convert is a
`TypeError` / `ValueError` (Python's own, from `float()` / `int()` / `complex()`), one that does
not fit an integer dtype is an `OverflowError`, a bad index is an `IndexError`, a negative
dimension a `ValueError`, and an operation on a closed object a `ValueError`.

Policy notes:

- **Integer reduction overflow must raise** (e.g. `matmul` final cast). Prefer `std::overflow_error`. (Elementwise integer arithmetic widens instead of wrapping, and raises past 64 bits: DType System §5.1.)
- Prefer `std::invalid_argument` for shape/contract violations so Python sees `ValueError`.

### Error messages

- Keep messages stable and specific.
- Prefer: `"Integer matmul overflow: ..."` over generic `"overflow"`.

## Current implemented warnings

- a float or complex result narrower than one of its float / complex operands (`float32` with
  `float64`, `complex64` with `complex128` or `float64`; half precision with a wider float
  widens, so nothing to warn):
  `PyCausetDTypeWarning`, from the matrix operators and `matmul`. Integer division's float32
  for 8 / 16-bit operands (NumPy: float64) is warned the same way (`maybe_warn_narrow_division`).
- narrowing / float→int cast on assignment (`PyCausetOverflowRiskWarning`)
- NumPy's reduction warnings, with NumPy's category and message (`RuntimeWarning`: "Mean of empty
  slice", "All-NaN slice encountered", "Degrees of freedom <= 0 for slice")
- a plot that draws a sample of a large set, and an order-layer route that has to build a large
  intermediate (`PyCausetPerformanceWarning`: `vis.py`, `bind_order.cpp`)
- a backing directory changed while files live in the old one, a saved result or seed dropped at
  load (`PyCausetStorageWarning`: `settings.py`, `persistence.py`)
- `sqrtm` of a singular matrix (`PyCausetLinAlgWarning`, SciPy's message)

