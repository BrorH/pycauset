"""``pycauset.debug_mode``: when True, one line to stderr per matmul, inverse, solve, save and
load (the operands: class, shape, dtype, RAM or file; and the wall-clock time), and per change
of the memory threshold or backing directory (debug_mode.md). Every line is prefixed with
``[pycauset]``. The flag is the package attribute, read at each call."""
from __future__ import annotations

import contextlib
import sys
import time
import types
from typing import Any


def enabled() -> bool:
    return bool(getattr(sys.modules.get("pycauset"), "debug_mode", False))


def debug(message: str) -> None:
    """Emit one diagnostic line when ``pycauset.debug_mode`` is True."""
    if enabled():
        print(f"[pycauset] {message}", file=sys.stderr, flush=True)


def debug_time(label: str) -> Any:
    """Context manager that logs the wall-clock time of the wrapped block (a no-op unless
    ``debug_mode``: the per-call cost of the wrappers is part of every operation, N.6)."""
    if not enabled():
        return contextlib.nullcontext()

    class _Timer:
        def __enter__(self) -> _Timer:
            self._t0 = time.perf_counter()
            return self

        def __exit__(self, *_exc_info: Any) -> bool:
            debug(f"{label}: {time.perf_counter() - self._t0:.3f}s")
            return False

    return _Timer()


def matrix_desc(matrix: Any) -> str:
    """A compact ``name shape dtype storage`` summary of a matrix/vector."""
    name = type(matrix).__name__
    # (It called a get_data_type that does not exist, so no line had a dtype, and vectors
    # had no shape.)
    shape = "x".join(str(d) for d in getattr(matrix, "shape", ()) or ())
    dtype = str(getattr(matrix, "dtype", "") or "")

    backing = ""
    bf = getattr(matrix, "backing_file", None)
    if bf:
        backing = "RAM" if bf == ":memory:" else f"disk ({bf})"

    return " ".join(part for part in (name, shape, dtype, backing) if part)


class PycausetModule(types.ModuleType):
    """The package's module class: `pycauset.debug_mode` is a property, so that setting it switches
    the engine's own events too (DebugTrace.hpp: the routine a call chose, an object placed in a
    file)."""

    @property
    def debug_mode(self) -> bool:
        return bool(self.__dict__.get("_debug_mode", False))

    @debug_mode.setter
    def debug_mode(self, on: bool) -> None:
        if not isinstance(on, bool):
            raise TypeError(f"debug_mode: expected a bool, got {type(on).__name__}")
        from .context import native

        self.__dict__["_debug_mode"] = on
        native._set_debug_events(on)
