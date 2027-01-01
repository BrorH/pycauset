from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import dtypes as _dtypes
from .coercion import safe_rows_cols


def get_max_bytes() -> int | None:
    """The set_export_max_bytes ceiling the engine holds (None: none)."""
    from .. import _pycauset  # loaded with the package

    return _pycauset._numpy_export_max_bytes()


def _safe_shape(obj: Any) -> tuple[int, int] | None:
    shape = safe_rows_cols(obj)
    if shape is not None:
        return shape
    shape = getattr(obj, "shape", None)
    if isinstance(shape, tuple) and len(shape) == 1:
        return int(shape[0]), 1
    return None


def estimate_materialized_bytes(obj: Any) -> int | None:
    shape = _safe_shape(obj)
    if shape is None:
        return None


    try:
        dtype = _dtypes.normalize_dtype(getattr(obj, "dtype", None), np_module=np)  # (the one parser)
    except Exception:
        return None
    size_per = _dtypes.itemsize(dtype)
    if size_per is None:
        return None

    rows, cols = shape
    total_elems = rows * cols
    total_bytes = total_elems * size_per
    return int(math.ceil(total_bytes))


def ensure_export_allowed(obj: Any, *, allow_huge: bool) -> None:
    # By size only, as every export: RAM or file backing does not matter.
    est = estimate_materialized_bytes(obj)
    if est is None:
        return
    _check_size(est, allow_huge)


def _check_size(est: int, allow_huge: bool) -> None:
    from .. import _pycauset  # loaded with the package

    # The engine's one export check and text (numpy_export_guard.hpp): the ceiling, then the
    # free memory; MemoryError, NumPy's class for an array it cannot allocate.
    _pycauset._export_check(min(est, 2**64 - 1), allow_huge)  # (past 64 bits: refused as the largest)


# Number of exports since import. The operation atlas (tests/atlas) reads it around an
# operation: an operation that exports its input to NumPy is a "numpy-fallback" path.
export_count = 0


def _numpy_dtype(dtype: Any) -> Any:
    """The NumPy dtype an export converts to, by the constructors' parser, then the export map
    (to_numpy(dtype="int") was int64 while zeros(dtype="int") is int32). None: none asked."""
    if dtype is None:
        return None
    name = _dtypes.normalize_dtype(dtype, np_module=np)
    try:
        # A NumPy dtype PyCauset does not store (object, longdouble, strings, datetimes,
        # structured): NumPy's astype of the export decides (not an "unsupported dtype" error).
        return np.dtype(dtype if name is None else name)
    except TypeError:
        raise TypeError(f"unsupported dtype: {dtype!r}") from None


def _counted(arr: Any, target: Any) -> Any:
    global export_count
    export_count += 1
    return arr if target is None else arr.astype(target, copy=False)


def export_to_numpy(obj: Any, *, allow_huge: bool, dtype: Any = None, copy: bool = True) -> Any:
    """One copy into a new NumPy array, natively (every class, dtype and view: the engine's
    exporter, bind_matrix.cpp export_numpy). `dtype` converts afterwards. No fallback: an
    engine error is the answer."""
    if copy is False:
        # As np.asarray(..., copy=False): every export is a new array (it
        # returned a writable copy silently, or NumPy's error with dtype=).
        raise ValueError("a PyCauset object cannot be exported without a copy; use copy=True")
    target = _numpy_dtype(dtype)
    if target is not None:
        # The converted array exists next to the exported one: both count (only the export did).
        shape = _safe_shape(obj)
        if shape is not None:
            converted = shape[0] * shape[1] * target.itemsize
            _check_size((estimate_materialized_bytes(obj) or 0) + converted, allow_huge)

    fast_export = getattr(obj, "_to_numpy_fast", None)
    if callable(fast_export):  # the engine applies the guard (numpy_export_guard.hpp)
        return _counted(fast_export(allow_huge=allow_huge), target)
    ensure_export_allowed(obj, allow_huge=allow_huge)
    return _counted(np.asarray(obj), target)


def own_values(obj: Any, dtype: Any = None) -> Any:
    """A matrix's or vector's values for PyCauset's own work, by the same exporter: a panel on its way
    to a file, one line, the points of a causal set being loaded. Not an array the user asked for, so
    neither the ceiling nor the free memory is checked: a .npy of a matrix larger than the memory is
    written a panel at a time however little is free."""
    return _counted(obj._own_values(), _numpy_dtype(dtype))
