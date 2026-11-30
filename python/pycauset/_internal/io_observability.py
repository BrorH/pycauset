"""IO traces: what an operation read and how the engine ran it (review F-100).

One trace is written around each traced ``pycauset.<op>(...)`` call. It holds facts only:

- ``operands``: shape, dtype and storage (``"memory"``, ``"file"`` or ``"temp"``) of each input;
- ``kernels``: every kernel the engine ran for the call, in order (the engine's kernel log);
(Out of core, kernels run on the mapped files and the OS pages; the operands' ``storage``
says which they were.)

Nothing here plans, routes or tunes anything.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from pycauset import _storage


def _facts(obj: Any) -> tuple[Any, Any, Any]:
    """What a trace keeps of an operand at call time: shape, dtype and backing file, raw.
    Formatting them waits for `last()` (each traced call paid ~1 us for it, F-096)."""
    try:
        # A lazy product's storage does not exist yet: asking for its file would compute it.
        if getattr(obj, "_pending", False):
            return obj.shape, obj.dtype, ":pending:"
        return obj.shape, obj.dtype, obj.get_backing_file()
    except AttributeError:
        return getattr(obj, "shape", None), getattr(obj, "dtype", None), None


def _snapshot(facts: tuple[Any, Any, Any]) -> dict[str, Any]:
    shape, dtype, backing = facts
    if backing == ":pending:":
        storage, backing = "pending", None
    elif not backing or backing == ":memory:":
        storage, backing = "memory", None
    else:
        storage = "temp" if _storage.is_temporary_file(Path(backing)) else "file"
    return {
        "shape": tuple(int(x) for x in shape) if shape is not None else None,
        "dtype": str(dtype) if dtype is not None else None,
        "storage": storage,
        "backing_file": backing,
    }


class IOObservability:
    def __init__(self, native: Any) -> None:
        self._native = native
        # op -> (op, operand facts, kernels, timestamp); the record dict is built by last()
        self._last: dict[str, tuple[str, list[Any], list[str], float]] = {}
        # Per thread: a traced op calling another traced op logs only the outer one, and the
        # engine's kernel log is per thread too. One counter for the process dropped every
        # other thread's traces while one call ran (review 3.8 C-12).
        self._local = threading.local()
        self._lock = threading.Lock()

    def clear(self) -> None:
        self._last.clear()

    def last(self, op: str | None = None) -> dict[str, Any] | None:
        raw = self._last.get(op or "__latest__")
        if raw is None:
            return None
        name, facts, kernels, stamp = raw
        return {
            "op": name,
            "operands": [_snapshot(f) for f in facts],
            "kernels": list(kernels),
            "timestamp": stamp,
        }

    def trace(self, op: str, operands: list[Any]) -> _Trace:
        """Context manager recording `op`'s operands and the kernels the engine ran. A class,
        not a generator: it wraps every traced call (per-call overhead, F-096)."""
        return _Trace(self, op, operands)


class _Trace:
    __slots__ = ("obs", "op", "operands", "facts", "stamp", "outer")

    def __init__(self, obs: IOObservability, op: str, operands: list[Any]) -> None:
        self.obs, self.op, self.operands = obs, op, operands
        self.outer = False

    def __enter__(self) -> None:
        local = self.obs._local
        if getattr(local, "depth", 0):  # nested in a traced op of this thread: the outer logs
            return None
        self.outer = True
        self.facts = [_facts(o) for o in self.operands]
        self.stamp = time.time()
        local.depth = 1
        self.obs._native._debug_kernel_log_start()
        return None

    def __exit__(self, *exc: Any) -> bool:
        if not self.outer:
            return False
        obs = self.obs
        kernels = obs._native._debug_kernel_log_stop()
        obs._local.depth = 0
        raw = (self.op, self.facts, kernels, self.stamp)
        with obs._lock:  # "the last trace" is of any thread
            obs._last[self.op] = raw
            obs._last["__latest__"] = raw
        return False
