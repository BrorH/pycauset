"""The I/O ledger, measured around one call (include/pycauset/core/IoLedger.hpp; design
documentation/dev/design/ONE_PASS.md, D5).

    from pycauset import _ledger
    m = _ledger.measure(lambda: pc.trace(A @ A), A=A)
    m.passes("A")      # reads of A's storage / its bytes: explicit reads + mapped page faults
    m.written          # bytes the call wrote through the shared writer (put), and created files
    print(m)           # one line per storage

Reads are counted two ways and added: explicit reads (the stored-rows source's pread / ReadFile:
the route of a file the call's plan takes as streamed) by the engine's ledger, and reads through
the mapping (page faults) by the read gate over the operands' storage (`gate=True`, the default:
every page taken away, a `window` share given back at a time, first in first out, as a page cache
under pressure evicts). So a re-read is counted whether it comes from the device or from a page
cache that would not hold it past the memory. Works on Linux and Windows, on files and RAM.

`squeeze()` is the condition the gate runs under: the memory limit below the operands, explicit
reads from 1 MiB, so even a small file takes the explicit, streamed routes. Measurement only:
nothing here changes a value.
"""
from __future__ import annotations

import contextlib
import dataclasses
import time

from . import _native

PAGE = 4096


@dataclasses.dataclass
class Storage:
    name: str          # the operand's name, or "result"/"temp #k" for a storage made by the call
    bytes: int         # its stored bytes (operands; created size otherwise)
    explicit: int = 0  # bytes read by explicit reads
    mapped: int = 0    # bytes read through the mapping (gate faults x page)
    put: int = 0       # bytes handed to the shared writer
    written: int = 0   # bytes written to its file by explicit writes
    created: int = 0   # its size, when a file was made for it during the call

    @property
    def read(self) -> int:
        return self.explicit + self.mapped

    @property
    def passes(self) -> float:
        return self.read / self.bytes if self.bytes else 0.0


@dataclasses.dataclass
class Measure:
    seconds: float
    storages: list[Storage]
    gate_capped: bool = False
    result: object = None

    def of(self, name: str) -> Storage:
        for s in self.storages:
            if s.name == name:
                return s
        raise KeyError(name)

    def passes(self, name: str) -> float:
        return self.of(name).passes

    @property
    def made(self) -> list[Storage]:
        """Storages the call created (files) or wrote through the sink, besides its operands."""
        return [s for s in self.storages if s.name.startswith(("result", "temp"))]

    @property
    def temps(self) -> list[Storage]:
        """Storages made or written by the call that are neither an operand nor its result."""
        return [s for s in self.storages if s.name.startswith("temp")]

    @property
    def written(self) -> int:
        return sum(s.put for s in self.storages)

    @property
    def files_created(self) -> int:
        return sum(s.created for s in self.storages)

    @property
    def raw_written(self) -> list[Storage]:
        """Files the call created whose bytes did not go through the shared writer (raw pointers,
        the audit's W-list): created, nothing put."""
        return [s for s in self.storages if s.created and s.put == 0]

    def __str__(self) -> str:
        rows = [f"{self.seconds:.3f} s" + (" (gate capped)" if self.gate_capped else "")]
        for s in self.storages:
            rows.append(f"  {s.name:12s} {s.bytes / 2**20:10.1f} MiB  read {s.passes:6.2f}x "
                        f"(explicit {s.explicit / 2**20:.1f} MiB, mapped {s.mapped / 2**20:.1f} MiB)  "
                        f"put {s.put / 2**20:.1f} MiB  written {s.written / 2**20:.1f} MiB  "
                        f"created {s.created / 2**20:.1f} MiB")
        return "\n".join(rows)


def _evaluate(r) -> list:
    """The result's objects, each computed (a lazy or pending result materialized: the object
    that holds its values, which may be a new one)."""
    out = []
    for x in (r if isinstance(r, tuple) else (r,)):
        if isinstance(x, (_native.MatrixBase, _native.VectorBase)):
            y = _native.materialize(x)
            out.append(x)
            if y is not None and y is not x:
                out.append(y)
    return out


def measure(fn, *, gate: bool = True, window: float = 0.125, cap: float = 400.0, **operands) -> Measure:
    """Runs fn() (its result materialized) and returns what it read of each named operand and what
    it wrote. Operands are PyCauset matrices or vectors (views name their base's storage)."""
    keys = {}
    for name, o in operands.items():
        k = _native._storage_key(o)
        if k is not None:
            keys[k[0]] = (name, o, k[1])
    gated = [o for _, o, _ in keys.values()]
    if gate and gated:
        _native._debug_read_gate_start(gated, window, cap, True)
    slot = _native._io_ledger_start()
    t0 = time.perf_counter()
    g = None
    try:
        r = fn()
        made = _evaluate(r)
    finally:
        seconds = time.perf_counter() - t0
        entries = _native._io_ledger_stop(slot)
        if gate and gated:
            g = _native._debug_read_gate_stop()
    out: list[Storage] = []
    by_key = {e["key"]: e for e in entries}
    for k, (name, o, size) in keys.items():
        e = by_key.pop(k, {})
        out.append(Storage(name, size, e.get("read", 0), 0, e.get("put", 0), e.get("written", 0),
                           e.get("created", 0)))
    if g is not None:
        for s, faults in zip(out, g["per_region"]):  # (one region per operand, in order)
            s.mapped = faults * PAGE
    results = {}
    for x in made:
        k = _native._storage_key(x)
        if k is not None:
            results[k[0]] = "result" if not results else f"result {len(results)}"
    temps = 0
    for key, e in by_key.items():
        name = results.get(key)
        if name is None:
            # A storage the call wrote but did not make (a save's section in the file being
            # saved, out=): its destination; one it made: a temporary.
            name, temps = (f"temp #{temps}", temps + 1) if e.get("created") else ("destination", temps)
        out.append(Storage(name, e.get("created", 0), e.get("read", 0), 0, e.get("put", 0),
                           e.get("written", 0), e.get("created", 0)))
    return Measure(seconds, out, bool(g and g["capped"]), r)


@contextlib.contextmanager
def squeeze(limit: int = 1, explicit_min: int = 0):
    """The gate's conditions, the atlas's past-memory ones (tests/atlas/atlas.py past_memory):
    every new object a file, no room (the memory limit and the machine's available figure below
    what the process holds), the explicit read route for every walk that can take it (even where
    its buffers find no room) and explicit writes for every fresh file. So a past-the-memory
    run's routes are the ones measured; reads the code makes through the mapping are the gate's
    faults. Restored on exit."""
    threshold = _native._set_thread_placement(0)
    old, reads = _native._memory_limit(), _native._explicit_reads()
    _native._set_memory_limit(limit)
    _native._set_available_override(limit)
    _native._set_explicit_reads(2, explicit_min)
    _native._set_explicit_writes(2)
    try:
        yield
    finally:
        _native._set_explicit_writes(1)
        _native._set_explicit_reads(*reads)
        _native._set_available_override(0)
        _native._set_memory_limit(old)
        _native._set_thread_placement(threshold)


def breaches() -> list[str]:
    """The engine's I/O-check breaches since the last call (PYCAUSET_IO_CHECK=1): operands read
    past their plan's declared passes, storage placed with no plan."""
    return list(_native._io_ledger_breaches())
