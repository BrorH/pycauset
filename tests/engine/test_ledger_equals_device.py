"""Phase M of the one read path: the I/O ledger equals the device (LAYER_ENFORCEMENT.md §4.10;
documentation/dev/design/ONE_READ_PATH.md).

The ledger (core/IoLedger.hpp) counts the bytes the engine asked for: explicit reads and writes.
The operating system moves bytes of its own that the ledger cannot see: a page-in through a
mapping, zero fill below a file's valid length, the dirty pages of a mapping written back. Only
the device's counters see those, so per call the two are held against each other: where the call
moves its data by explicit reads and writes only, they agree, and where they do not, the
difference is the OS's bytes and the test names the call.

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

import pycauset as pc

import numpy as np
import pytest

from tests.engine._own_memory import own_memory_env

MIB = 1 << 20

CHILD = textwrap.dedent(
    """
    import json, os, sys, time
    import pycauset as pc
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

    A = pc.load(path)
    # Past the memory, where the rule holds (in RAM a value that fits is mapped whole): the
    # operand and the result do not fit under the limit.
    room = int(os.environ.get("ROOM_MIB", "48")) * (1 << 20)
    pc.set_memory_limit(native._memory_pressure()["process_private"] + room)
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
                          ledger_read=ledger_read, ledger_written=ledger_written)))
    """
)


def _measure(tmp_path, operand, expr: str, kind: str) -> dict:
    p = tmp_path / "a.pycauset"
    pc.save(operand, p)
    r = subprocess.run([sys.executable, "-c", CHILD, str(p), expr, kind], env=own_memory_env(),
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, (r.stdout + r.stderr)[-4000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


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
    # (The Krylov solvers' step: its 64 MB panels are past the explicit route's eighth of a file
    # under 512 MB. Its read buffers, a second claim on the room its plan held, are lent by the
    # plan now: core::Plan::draw_work. ONE_READ_PATH.md, part 5.)
    pytest.param("A @ pc.vector([1.0] * A.shape[1])", id="matvec", marks=_mapped("69 MiB, ledger 0: 64 MB panels")),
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
    pytest.param("A + A", id="add"),
    # Written through the mapping past RAM: the device wrote the result, the ledger 0 bytes.
    pytest.param("native.materialize(A @ A)", id="matmul", marks=_mapped("the result's 69 MiB, ledger 0")),
]


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS: no meter")
@pytest.mark.parametrize("expr", WRITES)
def test_bytes_written_are_the_ledgers(tmp_path, expr):
    if not sys.platform.startswith("linux"):
        pytest.importorskip("psutil")
    m = _measure(tmp_path, _operand(), expr, "write")
    size = N * N * 8
    assert _agree(m["device_written"], m["ledger_written"], size), m
