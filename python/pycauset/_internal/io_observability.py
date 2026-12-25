"""IO traces: what an operation read and how the engine ran it.

One trace is written around each traced ``pycauset.<op>(...)`` call. It holds facts only:

- ``operands``: shape, dtype and storage (``"memory"``, ``"file"`` or ``"temp"``) of each input;
- ``kernels``: every kernel the engine ran for the call, in order (the engine's kernel log);
- ``plan``: the memory plan made at the call's entry (core/MemoryPlan.hpp), or None;
(Out of core, kernels run on the mapped files and the OS pages; the operands' ``storage``
says which they were.)

Nothing here plans, routes or tunes anything.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from . import storage as _storage


def _facts(obj: Any) -> tuple[Any, Any, Any]:
    """What a trace keeps of an operand at call time: shape, dtype and backing file, raw.
    Formatting them waits for `last()` (each traced call paid ~1 us for it)."""
    try:
        # A lazy product's storage does not exist yet: asking for its file would compute it.
        if getattr(obj, "_pending", False):
            return obj.shape, obj.dtype, ":pending:"
        return obj.shape, obj.dtype, obj.backing_file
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


def _plan(entry: str) -> dict[str, Any]:
    """The engine's plan entry ("plan: op; route r; claim c; result b; passes p | decision: ...",
    MemoryPlan.cpp: the decision's routes, each storage's place and the predicted bytes; a part of a
    composed plan "| part ...")."""
    head, _, tail = entry[len("plan: "):].partition(" | ")
    op, route, claim, result, passes = head.rsplit("; ", 4)
    return {
        "op": op,
        "route": route.split(" ", 1)[1],
        "claim": int(claim.split(" ", 1)[1]),
        "result_bytes": int(result.split(" ", 1)[1]),
        "passes": float(passes.split(" ", 1)[1]),
        "decision": tail.removeprefix("decision: ") if tail else None,
    }


class IOObservability:
    def __init__(self, native: Any) -> None:
        self._native = native
        # op -> (op, operand facts, kernels, timestamp); the record dict is built by last()
        self._last: dict[str, tuple[str, list[Any], list[str], float]] = {}
        # Per thread (in the engine, `_trace_open`): a traced op calling another traced op logs
        # only the outer one, and the engine's kernel log is per thread too. One counter for the
        # process dropped every other thread's traces while one call ran.
        self._lock = threading.Lock()

    def clear(self) -> None:
        self._last.clear()

    def last(self, op: str | None = None) -> dict[str, Any] | None:
        raw = self._last.get(op or "__latest__")
        if raw is None:
            return None
        name, facts, kernels, stamp = raw
        plans = [_plan(k) for k in kernels if k.startswith("plan: ")]
        return {
            "op": name,
            "operands": [_snapshot(f) for f in facts],
            "kernels": [k for k in kernels if not k.startswith("plan: ")],
            "plan": plans[0] if plans else None,
            "timestamp": stamp,
        }

    def trace(self, op: str, operands: tuple[Any, ...]) -> _Trace:
        """Context manager recording `op`'s operands and the kernels the engine ran. A class,
        not a generator: it wraps every traced call (per-call overhead)."""
        return _Trace(self, op, operands)


class _Trace:
    __slots__ = ("obs", "op", "operands", "facts", "stamp")

    def __init__(self, obs: IOObservability, op: str, operands: tuple[Any, ...]) -> None:
        self.obs, self.op, self.operands = obs, op, operands
        self.facts = None

    def __enter__(self) -> None:
        # One native call: None when nested in a traced op of this thread (the outer logs);
        # otherwise the kernel log is started and each PyCauset operand's facts come back.
        facts = self.obs._native._trace_open(self.operands)
        if facts is None:
            return None
        if None in facts:  # NumPy arrays, lists, block matrices: described here
            facts = [f if f is not None else _facts(o) for f, o in zip(facts, self.operands)]
        self.facts = facts
        self.stamp = time.time()
        return None

    def __exit__(self, *_exc: Any) -> bool:
        if self.facts is None:
            return False
        obs = self.obs
        raw = (self.op, self.facts, obs._native._trace_close(), self.stamp)
        with obs._lock:  # "the last trace" is of any thread
            obs._last[self.op] = raw
            obs._last["__latest__"] = raw
        return False
