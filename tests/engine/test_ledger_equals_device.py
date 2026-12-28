"""Phase M of the one read path: the I/O ledger equals the device (LAYER_ENFORCEMENT.md §4.10;
documentation/dev/design/ONE_READ_PATH.md).

The ledger (core/IoLedger.hpp) counts the bytes the engine asked for: explicit reads and writes.
The operating system moves bytes of its own that the ledger cannot see: a page-in through a
mapping, zero fill below a file's valid length, the dirty pages of a mapping written back. Only
the device's counters see those, so per call the two are held against each other: where the call
moves its data by explicit reads and writes only, they agree, and where they do not, the
difference is the OS's bytes and the test names the call.

The ledger also counts what the engine asked of a mapping (mapped_read: the bytes the shared
reader or the value reader handed out of a file's mapping; mapped_written: bytes written into one
and reported to the write-behind). For a call that still goes through the mapping, the device's
bytes are held against explicit + mapped: the engine sees its own traffic on every route, and what
is left is the system's own (read-around, write-back of pages the engine never asked for).

Linux: the process's own counters (/proc/<pid>/io read_bytes / write_bytes: storage I/O it caused,
page-ins included), with the file's cached pages dropped first (posix_fadvise DONTNEED) so every
byte read comes from the device. Windows: the test is skipped for reads (dropping the standby list
needs administrator rights) and writes are held against the volume's counters (psutil), so a
Windows runner does not pass on a Linux-only meter.

Each case runs in a child process that loads a saved operand, so its pages start outside the
process; `strict` cases are routes the plan reads or writes explicitly, the others are the record
of what still goes through a mapping (xfail, strict: a case that starts agreeing must move up).
"""
from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import pinned_room
from tests.engine._own_memory import own_memory_env

MIB = 1 << 20
ROOT = Path(__file__).resolve().parents[2]  # (the child imports tests.conftest)

CHILD = textwrap.dedent(
    """
    import json, os, sys, time
    import pycauset as pc
    from tests.conftest import pinned_room
    native = pc._native
    path, expr, kind = sys.argv[1], sys.argv[2], sys.argv[3]

    def proc_io():
        d = {}
        with open("/proc/self/io") as f:
            for line in f:
                k, v = line.split(":")
                d[k] = int(v)
        return d

    def volume_writes():
        import psutil
        return psutil.disk_io_counters().write_bytes

    A = pc.load(path + ".warm")
    # Past the memory, where the rule holds (in RAM a value that fits is mapped whole): the
    # operand and the result do not fit in the room. (Pinned. A limit over the private memory of
    # this moment let the room grow when that memory fell: under ASan the operand then fit, was
    # mapped whole, and the ledger rightly had none of its 70.6 MiB. For the process's life.)
    pinned = pinned_room(int(os.environ.get("ROOM_MIB", "48")) * (1 << 20))
    pinned.__enter__()
    # What the device reads beside the call's own bytes, kept out of the figure (each measured alone):
    # - the system's read-ahead past a thread's piece, dropped with the neighbour's pages and read again:
    #   0.5 to 3.9 MiB for a sum along an axis on 2 or 4 threads, 0.0 on one. One thread, then: the
    #   ledger's own bytes do not depend on it.
    # - the engine's code, read from the disk by an operation's first call when it is not in the page
    #   cache: 1.5 MiB for a sum. Once on another file first.
    if kind == "read":
        pc.set_num_threads(1)
        eval(expr)
    A = pc.load(path)
    if kind == "read" and sys.platform.startswith("linux"):
        fd = os.open(path, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    native._io_ledger_start()
    before = proc_io() if sys.platform.startswith("linux") else {"write_bytes": volume_writes(), "read_bytes": 0}
    r = eval(expr)
    if kind == "write":
        native._write_behind_flush_now()
        if hasattr(r, "flush"):
            r.flush()
        os.sync() if hasattr(os, "sync") else None
        time.sleep(0.5)
    after = proc_io() if sys.platform.startswith("linux") else {"write_bytes": volume_writes(), "read_bytes": 0}
    entries = native._io_ledger_stop()
    ledger_read = sum(e["read"] for e in entries)
    ledger_written = sum(e["written"] for e in entries)
    print(json.dumps(dict(device_read=after["read_bytes"] - before["read_bytes"],
                          device_written=after["write_bytes"] - before["write_bytes"],
                          ledger_read=ledger_read, ledger_written=ledger_written,
                          mapped_read=sum(e["mapped_read"] for e in entries),
                          mapped_written=sum(e["mapped_written"] for e in entries),
                          routes=sorted({e["route"] for e in entries if e["route"]}))))
    """
)


def _measure(tmp_path, operand, expr: str, kind: str, room_mib: int = 48) -> dict:
    p = tmp_path / "a.pycauset"
    pc.save(operand, p)
    pc.save(operand, f"{p}.warm")
    env = dict(own_memory_env(), ROOM_MIB=str(room_mib))
    r = subprocess.run([sys.executable, "-c", CHILD, str(p), expr, kind], env=env, cwd=ROOT,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, (r.stdout + r.stderr)[-4000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def _written(tmp_path, expr: str) -> dict:
    """One call's writes. The volume's counter (Windows) has every other program's writes in it
    (14 MB in one CI run), and they only add: the least of three runs there."""
    operand = _operand()
    runs = 3 if sys.platform == "win32" else 1
    return min((_measure(tmp_path, operand, expr, "write") for _ in range(runs)), key=lambda m: m["device_written"])


def _agree(measured: float, ledger: float, size: float) -> bool:
    # Within 5% of the operand's size and 4 MiB: the file's header, metadata and sector rounding.
    return abs(measured - ledger) <= max(4 * MIB, 0.05 * size)


N = 3000  # 72 MB of float64: well past any read-ahead window, quick to save


def _operand():
    return pc.matrix(np.arange(N * N, dtype=np.float64).reshape(N, N) % 7)


def _mapped(why: str):
    return pytest.mark.xfail(strict=True, reason=f"through the mapping past RAM: {why}")


READS = [
    pytest.param("pc.sum(A)", id="sum"),
    pytest.param("A.sum(axis=0)", id="sum_axis0"),
    # The record of what still reads through a mapping past RAM (2026-12-25, r2 1cc5964: the
    # device read the operand, the ledger 0 bytes). Each moves up when its route reads explicitly.
    # The matrix-vector product (the Krylov solvers' step) reads its pieces of whole gemv blocks
    # explicitly: a sixteenth of a file, within the walk's eighth (ONE_READ_PATH.md, part 6).
    pytest.param("A @ pc.vector([1.0] * A.shape[1])", id="matvec"),
    pytest.param("pc.det(A)", id="det", marks=_mapped("69 MiB, ledger 0 (slab LU)")),
]


@pytest.mark.skipif(not sys.platform.startswith("linux"),
                    reason="Linux: dropping a file's cached pages needs no rights")
@pytest.mark.parametrize("expr", READS)
def test_bytes_read_are_the_ledgers(tmp_path, expr):
    m = _measure(tmp_path, _operand(), expr, "read")
    size = N * N * 8
    assert m["device_read"] >= 0.5 * size, m  # (the operand came from the device: the drop worked)
    assert _agree(m["device_read"], m["ledger_read"], size), (
        f"{expr}: the device read {m['device_read'] / MIB:.1f} MiB, the ledger {m['ledger_read'] / MIB:.1f} MiB "
        "(the difference is the OS's: page-ins through a mapping)", m)


WRITES = [
    # (made here: A + A is lazy, and unread it wrote nothing: 0 equalled 0)
    pytest.param("native.materialize(A + A)", id="add"),
    # Written through the mapping past RAM: the device wrote the result, the ledger 0 bytes.
    pytest.param("native.materialize(A @ A)", id="matmul", marks=_mapped("the result's 69 MiB, ledger 0")),
]


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS: no meter")
@pytest.mark.parametrize("expr", WRITES)
def test_bytes_written_are_the_ledgers(tmp_path, expr):
    if not sys.platform.startswith("linux"):
        pytest.importorskip("psutil")
    m = _written(tmp_path, expr)
    size = N * N * 8
    assert m["ledger_written"] + m["mapped_written"] + m["device_written"] >= 0.5 * size, m  # (it wrote its result)
    assert _agree(m["device_written"], m["ledger_written"], size), m


# The engine's own account of the routes that still go through a mapping: the device's bytes
# against explicit + mapped (Windows' 54k inverse showed 47.5 GB read with every explicit count 0).
# (160 MiB of room: the slab LU's claim, 89 MB, fits beside the process and the 72 MB operand does
# not, so it is read streamed through its mapping.)
MAPPED_READS = [pytest.param("pc.det(A)", id="det")]
MAPPED_WRITES = [
    pytest.param("native.materialize(A @ A)", id="matmul", marks=pytest.mark.xfail(
        strict=True, reason="the product writes its result's file through raw pointers and reports none of it to "
                            "the write-behind (the W-list): only the device sees those bytes")),
]


@pytest.mark.skipif(not sys.platform.startswith("linux"),
                    reason="Linux: dropping a file's cached pages needs no rights")
@pytest.mark.parametrize("expr", MAPPED_READS)
def test_the_ledger_sees_mapped_reads(tmp_path, expr):
    m = _measure(tmp_path, _operand(), expr, "read", room_mib=160)
    size = N * N * 8
    assert m["device_read"] >= 0.5 * size, m
    assert _agree(m["device_read"], m["ledger_read"] + m["mapped_read"], size), (
        f"{expr}: the device read {m['device_read'] / MIB:.1f} MiB, the ledger {m['ledger_read'] / MIB:.1f} MiB "
        f"explicit + {m['mapped_read'] / MIB:.1f} MiB mapped", m)


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS: no meter")
@pytest.mark.parametrize("expr", MAPPED_WRITES)
def test_the_ledger_sees_mapped_writes(tmp_path, expr):
    if not sys.platform.startswith("linux"):
        pytest.importorskip("psutil")
    m = _written(tmp_path, expr)
    size = N * N * 8
    assert _agree(m["device_written"], m["ledger_written"] + m["mapped_written"], size), m


def test_the_ledger_counts_a_reported_mapped_write():
    """(The mapped-write count itself: an inverse past the memory writes its result's columns
    into the file's mapping and reports them to the write-behind; the ledger has them, and the
    operand's mapped reads, with no explicit count.)"""
    n = 3000
    a = pc.matrix(np.random.default_rng(0).standard_normal((n, n)) + n * np.eye(n), storage="disk")
    slab = pc._native._set_slab_bytes(2 << 20)  # (the slab routes at this size: 2 MB slabs)
    try:
        with pinned_room(100 * MIB):  # (the factor fits, the result does not)
            slot = pc._native._io_ledger_start()
            x = pc.inv(a)
            x[0, 0]
            entries = pc._native._io_ledger_stop(slot)
    finally:
        pc._native._set_slab_bytes(slab)
    size = n * n * 8
    assert sum(e["mapped_written"] for e in entries) >= 0.9 * size, entries
    assert sum(e["mapped_read"] for e in entries) >= 0.9 * size, entries
