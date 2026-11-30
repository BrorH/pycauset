"""Settings: the backing directory, the RAM / file threshold and the IO traces."""
from __future__ import annotations

import operator
import warnings
from pathlib import Path
from typing import Any

from ..._storage import cleanup_storage
from .. import runtime as _runtime_mod
from ..context import IO_OBS, native
from ..debug import debug
from ..warnings import PyCausetStorageWarning

_runtime = _runtime_mod.Runtime(cleanup_storage=cleanup_storage)

_DEFAULT_MEMORY_THRESHOLD = native.get_memory_threshold()


def init() -> None:
    """At import: one default backing directory for Python and the engine (the engine took the
    working directory at its first file-backed object, so after os.chdir the two disagreed).
    Not created until a file-backed object needs it. Leftovers of crashed runs are swept if it
    exists; this process's files are swept at exit."""
    native._set_storage_root(str(_runtime.storage_root()))
    _runtime.initial_cleanup()
    _runtime.register_cleanup()


def storage_root() -> Path:
    return _runtime.storage_root()


def set_backing_dir(path: str | Path) -> Path:
    """Set the directory used for auto-created backing files.

    This is the recommended way to choose where PyCauset places temporary
    disk-backed payloads (the files behind large matrices).

    Guidance:
    - Call once, right after importing PyCauset, before creating large matrices.
    - Repeatedly switching this directory mid-session is allowed, but not
      guaranteed to be stable for already-created objects.
    """
    new_root = Path(path).expanduser().resolve()

    try:
        old_root = _runtime.storage_root().resolve()
    except OSError:  # the old root cannot be created or resolved: nothing lives there
        old_root = None

    # Native code allocates backing files; configure it directly.
    native._set_storage_root(str(new_root))

    if old_root is not None and new_root != old_root and _runtime.has_own_temp_files(old_root):
        warnings.warn(
            "Changing the backing directory after matrices have been created can leave "
            "some objects backed by the old directory and may complicate cleanup. "
            "Prefer calling pycauset.set_backing_dir(...) immediately after import.",
            PyCausetStorageWarning,
            stacklevel=2,
        )

    debug(f"set_backing_dir -> {new_root}")
    return _runtime.set_storage_root(new_root)


def get_memory_threshold() -> int:
    """Objects up to this many bytes live in RAM; larger ones are file-backed."""
    return int(native.get_memory_threshold())


def byte_count(limit: Any, what: str) -> int:
    """A non-negative integer number of bytes; anything else raises before a setting changes
    (0.5 became 0 and "10" a pybind11 RuntimeError after the Python side had changed, review
    3.8 C-16)."""
    try:
        n = operator.index(limit)
    except TypeError:
        raise TypeError(f"{what}: expected an integer number of bytes or None, got {limit!r}") from None
    if n < 0:
        raise ValueError(f"{what}: must be >= 0, got {n}")
    if n >= 2**64:
        raise ValueError(f"{what}: must be below 2**64, got {n}")
    return n


def set_memory_threshold(limit: int | None) -> int:
    """Objects up to `limit` bytes live in RAM, larger ones are file-backed; `None` restores
    the threshold in effect at import (the engine's default). Returns the threshold now in effect."""
    target = _DEFAULT_MEMORY_THRESHOLD if limit is None else byte_count(limit, "set_memory_threshold")
    native.set_memory_threshold(target)
    debug(f"set_memory_threshold -> {target} bytes")
    return int(native.get_memory_threshold())


def last_io_trace(op: str | None = None) -> dict[str, Any] | None:
    """Return the most recent IO trace (optionally filtered by op name)."""
    return IO_OBS.last(op)


def clear_io_traces() -> None:
    """Clear recorded IO traces (observability/debug only)."""
    IO_OBS.clear()
