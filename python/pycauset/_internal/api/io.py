"""Files and NumPy: save / load, the .npy / .npz helpers, convert_file, to_numpy and its size guard."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace as _SimpleNamespace
from typing import Any

import numpy as _np

from ...causet import CausalSet
from .. import export_guard as _export_guard
from .. import persistence as _persistence
from ..context import native as _native
from ..debug import debug as _debug
from ..debug import debug_time as _debug_time
from ..debug import enabled as _debug_enabled
from ..debug import matrix_desc as _matrix_desc
from .construct import matrix, vector
from .settings import byte_count as _byte_count


def set_export_max_bytes(limit: int | None) -> None:
    """Set the materialization ceiling (bytes) for NumPy exports.

    Exports larger than it raise unless `allow_huge=True`. None removes the ceiling: then an
    export raises only when it would not fit in free RAM.
    """

    if limit is not None:
        limit = _byte_count(limit, "set_export_max_bytes")
    _native._set_numpy_export_max_bytes(limit)  # the engine first: both or neither change
    _export_guard.set_max_bytes(limit)


def to_numpy(obj: Any, *, allow_huge: bool = False, dtype: Any = None, copy: bool = True) -> Any:
    """Convert a PyCauset object to a new NumPy array under the export size guard.

    An export larger than free RAM or the `set_export_max_bytes` ceiling raises unless
    `allow_huge=True` (RAM- and file-backed objects alike). `dtype` converts the result;
    `copy=False` raises (every export is a copy).
    """

    return _export_guard.export_to_numpy(obj, allow_huge=allow_huge, dtype=dtype, copy=copy)

_PERSISTENCE_DEPS = _SimpleNamespace(CausalSet=CausalSet, native=_native)


def save(obj: Any, path: str | Path) -> None:
    if _debug_enabled():
        _debug(f"save {_matrix_desc(obj)} -> {path}")
    with _debug_time(f"save -> {path}"):
        return _persistence.save(obj, path, deps=_PERSISTENCE_DEPS)


def load(path: str | Path) -> Any:
    _debug(f"load {path}")
    with _debug_time(f"load <- {path}"):
        return _persistence.load(path, deps=_PERSISTENCE_DEPS)


def _array_to_pycauset(arr: Any) -> Any:
    if not isinstance(arr, _np.ndarray):
        arr = _np.array(arr)

    if arr.ndim == 1:
        return vector(arr)
    if arr.ndim == 2:
        return matrix(arr)
    raise ValueError("Only 1D or 2D arrays can be imported")


def load_npy(path: str | Path) -> Any:
    # Memory-mapped: the import reads from the page cache and goes to a file when the array
    # does not fit (it read the whole file into RAM first, then copied it, review 3.9 C-12).
    arr = _np.load(path, mmap_mode="r")
    return _array_to_pycauset(arr)


def load_npz(path: str | Path, *, key: str | None = None) -> Any:
    data = _np.load(path)
    keys = list(data.keys())
    if not keys:
        raise ValueError(".npz archive is empty")

    use_key = key if key is not None else sorted(keys)[0]
    if use_key not in data:
        raise KeyError(f"Key '{use_key}' not found in npz archive")
    arr = data[use_key]
    return _array_to_pycauset(arr)


def save_npy(obj: Any, path: str | Path, *, allow_huge: bool = False, dtype: Any = None) -> Path:
    """Write `obj` as a .npy file at exactly `path` (through a file handle: np.save appended
    ".npy" to a path without it, and the returned path did not exist, review 3.8 C-15)."""
    arr = to_numpy(obj, allow_huge=allow_huge, dtype=dtype)
    with open(path, "wb") as f:
        _np.save(f, arr)
    return Path(path)


def save_npz(
    obj: Any,
    path: str | Path,
    *,
    allow_huge: bool = False,
    dtype: Any = None,
    key: str = "array",
) -> Path:
    arr = to_numpy(obj, allow_huge=allow_huge, dtype=dtype)
    with open(path, "wb") as f:  # at exactly `path` (np.savez appended ".npz")
        _np.savez(f, **{key: arr})
    return Path(path)


def convert_file(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    dst_format: str | None = None,
    allow_huge: bool = False,
    dtype: Any = None,
    npz_key: str | None = None,
) -> Path:
    """Convert between .pycauset and NumPy formats (.npy/.npz).

    - dst_format defaults from dst_path suffix when not provided.
    - npz imports default to the alphabetically first key unless npz_key is provided.
    - dtype converts .npy / .npz exports; with a .pycauset destination it raises.
    - Exports respect the NumPy materialization guard via allow_huge.
    """

    src = Path(src_path)
    dst = Path(dst_path)

    def _infer_format(p: Path, explicit: str | None, which: str) -> str:
        if explicit:
            return explicit.lower()
        suf = p.suffix.lower().lstrip(".")
        if suf in {"pycauset", "npy", "npz"}:
            return suf
        hint = "; provide dst_format" if which == "destination" else " (.pycauset, .npy or .npz)"
        raise ValueError(f"Could not infer the {which} format from {p}{hint}")

    src_fmt = _infer_format(src, None, "source")
    dst_fmt = _infer_format(dst, dst_format, "destination")
    if dst_fmt == "pycauset" and dtype is not None:
        # It was ignored silently (review 3.8 C-15): a .pycauset file keeps the source's dtype.
        raise TypeError("convert_file: dtype applies to .npy / .npz destinations only; cast first, "
                        "e.g. pc.save(pc.asarray(pc.load(src), dtype=...), dst)")

    obj = None
    try:
        if src_fmt == "pycauset":
            obj = load(src)
        elif src_fmt == "npy":
            obj = load_npy(src)
        elif src_fmt == "npz":
            obj = load_npz(src, key=npz_key)
        else:
            raise ValueError(f"Unsupported source format: {src_fmt}")

        if dst_fmt == "pycauset":
            save(obj, dst)
        elif dst_fmt == "npy":
            save_npy(obj, dst, allow_huge=allow_huge, dtype=dtype)
        elif dst_fmt == "npz":
            save_npz(obj, dst, allow_huge=allow_huge, dtype=dtype, key=npz_key or "array")
        else:
            raise ValueError(f"Unsupported destination format: {dst_fmt}")
    finally:
        close = getattr(obj, "close", None)
        if callable(close):
            close()  # drops the storage; cannot fail

    return dst

