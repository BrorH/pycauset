"""The machine stays usable while PyCauset works on data larger than RAM (documentation/dev/design/MEMORY_SAFETY.md).

PyCauset itself must keep the machine usable: no external tool, a headroom that adapts to the
machine and to what else runs on it. This test is the proof. Each case runs a worker process
that sprinkles a causal set whose file is ~1.5x the memory it may use (the machine's RAM, or a
cgroup's limit), then scans it twice (a sum and a matrix-vector product), while a sampler thread
records every 100 ms what PyCauset's memory governor reads from the operating system (the
pressure level, the available memory, PyCauset's private memory and unwritten bytes) and how
long a 16 MB allocation takes (a stand-in for "the rest of the machine still works").

- `machine`: the whole machine, nothing else running.
- `balloon`: a second program takes 40% of the memory mid-run and holds it (a user's browser and
  video): PyCauset must give way.
- `cgroup` / `cgroup_balloon` (Linux, where a memory cgroup can be made): the worker in a cgroup
  limited to a few GB, so the limit is what runs short (containers, Slurm); no OOM kill.

Asserted: the run completes; memory is "short" (the OS's pressure signal, or the available
memory below the floor) for at most a few seconds in a row; PyCauset's unwritten data stays
within its budget; a 16 MB allocation elsewhere never takes a second.

Long: set PYCAUSET_LONG=1 (minutes and a file of 1.5x the RAM; skipped without the disk space).
PYCAUSET_MEMTEST_DIR picks the directory for the file (default: the test's tmp_path).
PYCAUSET_MEMTEST_FRACTION scales the file (default 1.5 x the memory).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

LONG = os.environ.get("PYCAUSET_LONG") is not None
FRACTION = float(os.environ.get("PYCAUSET_MEMTEST_FRACTION", "1.5"))
REPO = Path(__file__).resolve().parents[2]
MIB = 1 << 20


# ----------------------------------------------------------------------------------- the OS's figures
def _psi() -> tuple[int, int] | None:
    """Linux PSI memory totals (some, full) in microseconds; None without PSI."""
    try:
        text = Path("/proc/pressure/memory").read_text()
    except OSError:
        return None
    tot = [int(line.rsplit("total=", 1)[1]) for line in text.splitlines()]
    return tot[0], tot[1]


def _cg(d: Path, v1: str, v2: str) -> int | None:
    for name in (v1, v2):
        try:
            word = (d / name).read_text().split()[0]
            return None if word == "max" else int(word)
        except (OSError, IndexError, ValueError):
            continue
    return None


def _available(cgroup_dir: Path | None) -> int:
    """The OS's available memory; inside the test's cgroup its room (limit minus working set)."""
    import psutil

    avail = psutil.virtual_memory().available
    if cgroup_dir is not None:
        limit = _cg(cgroup_dir, "memory.limit_in_bytes", "memory.max")
        usage = _cg(cgroup_dir, "memory.usage_in_bytes", "memory.current") or 0
        inactive = 0
        try:
            for line in (cgroup_dir / "memory.stat").read_text().splitlines():
                k, v = line.split()
                if k in ("total_inactive_file", "inactive_file"):
                    inactive = int(v)
                    break
        except OSError:
            pass
        if limit:
            avail = min(avail, max(0, limit - max(0, usage - inactive)))
    return avail


def _limit(cgroup_dir: Path | None) -> int:
    import psutil

    total = psutil.virtual_memory().total
    if cgroup_dir is not None:
        total = min(total, _cg(cgroup_dir, "memory.limit_in_bytes", "memory.max") or total)
    else:
        import pycauset as pc

        total = min(total, int(getattr(pc._native, "_memory_pressure", lambda: {"total": total})()["total"]))
    return total


# ----------------------------------------------------------------------------------- the worker
def _worker(args: list[str]) -> None:
    """In the child: join the cgroup (if any), run the workload, write the samples as JSON."""
    out, workdir, balloon_frac, cgroup_procs = args[0], args[1], float(args[2]), args[3]
    if cgroup_procs != "-":
        Path(cgroup_procs).write_text(str(os.getpid()))
    import pycauset as pc  # after joining the cgroup: the governor reads its limit

    import numpy as np

    native = pc._native
    pc.set_progress(False)
    pc.set_backing_dir(workdir)
    total = _limit(Path(cgroup_procs).parent if cgroup_procs != "-" else None)
    n = int(math.sqrt(FRACTION * total * 16))
    samples: list[dict] = []
    stop = threading.Event()
    t0 = time.perf_counter()
    phase = {"name": "start"}

    cgroup_dir = Path(cgroup_procs).parent if cgroup_procs != "-" else None
    floor = pc.get_memory_reserve()
    has_reading = hasattr(native, "_memory_pressure")

    def sample() -> None:
        # The machine's state read from the OS directly, not through PyCauset (which is what is
        # being judged): available memory (the cgroup's room inside one), PSI's stalled time.
        last_psi = _psi()
        last_t = time.perf_counter()
        while not stop.is_set():
            q = {"available": _available(cgroup_dir), "floor": floor}
            psi = _psi()
            now = time.perf_counter()  # after the read: a sampler that waited counts its wait
            if psi is not None and last_psi is not None:
                us = (now - last_t) * 1e6
                q["some"] = (psi[0] - last_psi[0]) / us
                q["full"] = (psi[1] - last_psi[1]) / us
            last_psi, last_t = psi, now
            if has_reading:  # PyCauset's own counters (its unwritten data), where it has them
                r = native._memory_pressure()
                q.update(level=r["level"], pending=r["pending"], private=r["process_private"])
            t = time.perf_counter()
            b = bytearray(16 * MIB)
            b[::4096] = b"\x01" * len(range(0, len(b), 4096))  # every page written
            del b
            q["probe"] = time.perf_counter() - t
            q["t"] = time.perf_counter() - t0
            q["phase"] = phase["name"]
            samples.append(q)
            stop.wait(0.1)

    balloon = None

    def start_balloon() -> None:
        nonlocal balloon
        size = int(balloon_frac * total)
        code = (
            "import sys\n"
            f"b = bytearray({size})\n"
            "b[::4096] = b'\\x01' * len(range(0, len(b), 4096))\n"
            "sys.stdout.write('ready\\n'); sys.stdout.flush()\n"
            "sys.stdin.read()\n"
        )
        balloon = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    th = threading.Thread(target=sample, daemon=True)
    th.start()
    timer = None
    if balloon_frac > 0:
        timer = threading.Timer(8.0, start_balloon)  # mid-sprinkle
        timer.start()
    result: dict = {"n": n, "total": total, "floor": floor}
    try:
        phase["name"] = "sprinkle"
        t = time.perf_counter()
        cs = pc.spacetime.MinkowskiDiamond(4).sprinkle(n, seed=7)
        native._build_bits(cs.C)  # the file: the set stores points, its bits are written here
        result["t_sprinkle"] = time.perf_counter() - t
        C = cs.C
        phase["name"] = "sum"
        t = time.perf_counter()
        relations = int(C.sum())
        result["t_sum"] = time.perf_counter() - t
        phase["name"] = "matvec"
        t = time.perf_counter()
        y = C @ pc.vector(np.ones(n))
        result["t_matvec"] = time.perf_counter() - t
        # The two scans agree: every relation counted once by each.
        result["consistent"] = abs(float(np.asarray(y).sum()) - relations) < 0.5
        del y, C, cs
    finally:
        stop.set()
        th.join()
        if timer is not None:
            timer.cancel()
        if balloon is not None:
            result["balloon_ready"] = balloon.stdout.readline().strip() == b"ready" if balloon.poll() is None else False
            balloon.kill()
            balloon.wait()
        result["samples"] = samples
        result["final"] = native._memory_pressure() if has_reading else {}
        Path(out).write_text(json.dumps(result))


# ----------------------------------------------------------------------------------- cgroups
def _make_cgroup(limit: int) -> tuple[str, callable] | None:
    """A memory cgroup limited to `limit` bytes that a process joins by writing its pid to the
    returned cgroup.procs path; None where none can be made (not root, no writable hierarchy)."""
    if not sys.platform.startswith("linux"):
        return None
    name = f"pycauset-memtest-{os.getpid()}"
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        hid, controllers, path = line.split(":", 2)
        if "memory" in controllers.split(","):  # v1
            d = Path("/sys/fs/cgroup/memory") / path.lstrip("/") / name
            limit_file = "memory.limit_in_bytes"
        elif hid == "0" and controllers == "":  # v2
            parent = Path("/sys/fs/cgroup") / path.lstrip("/")
            if "memory" not in (parent / "cgroup.subtree_control").read_text(errors="ignore"):
                continue
            d = parent / name
            limit_file = "memory.max"
        else:
            continue
        try:
            d.mkdir()
            (d / limit_file).write_text(str(limit))
        except OSError:
            continue

        def remove(d=d) -> None:
            for _ in range(50):
                try:
                    d.rmdir()
                    return
                except OSError:
                    time.sleep(0.1)

        return str(d / "cgroup.procs"), remove
    return None


# ----------------------------------------------------------------------------------- checks
def _longest(samples: list[dict], cond) -> float:
    """The longest stretch of time (s) over which `cond(sample)` held in consecutive samples."""
    best, since = 0.0, None
    for s in samples:
        if cond(s):
            since = s["t"] if since is None else since
            best = max(best, s["t"] - since)
        else:
            since = None
    return best


def _run(tmp_path: Path, balloon: float, cgroup_procs: str = "-") -> dict:
    workdir = Path(os.environ.get("PYCAUSET_MEMTEST_DIR", str(tmp_path))) / f"memtest-{os.getpid()}"
    workdir.mkdir(parents=True, exist_ok=True)
    out = tmp_path / "result.json"
    env = dict(os.environ, PYTHONPATH=str(REPO / "python") + os.pathsep + str(REPO))
    try:
        proc = subprocess.run(
            [sys.executable, __file__, "worker", str(out), str(workdir), str(balloon), cgroup_procs],
            env=env, cwd=str(REPO), timeout=3 * 3600,
        )
        assert proc.returncode == 0, f"the worker ended with {proc.returncode} (an OOM kill is -9)"
        return json.loads(out.read_text())
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def _check(r: dict) -> None:
    s = r["samples"]
    assert len(s) > 20 and r["consistent"]
    assert r.get("balloon_ready", True), "the balloon did not take its memory"
    floor = r["floor"]
    # Memory short for at most a few seconds in a row: the OS's own measure (PSI: every task
    # waiting for memory a tenth of the time, over a one-second window) and the available
    # memory below the floor.
    full = [q.get("full", 0.0) for q in s]
    for i, q in enumerate(s):
        window = full[max(0, i - 9): i + 1]
        q["full_1s"] = sum(window) / len(window)
    stalled = _longest(s, lambda q: q["full_1s"] >= 0.10)
    below = _longest(s, lambda q: q["available"] < floor)
    probes = sorted(q["probe"] for q in s)
    p99 = probes[int(0.99 * (len(probes) - 1))]
    fin = r["final"]
    summary = (f"n={r['n']} sprinkle {r['t_sprinkle']:.0f} s, sum {r['t_sum']:.0f} s, matvec {r['t_matvec']:.0f} s; "
               f"stalled {stalled:.1f} s (max full {max(full) * 100:.0f}%), below floor {below:.1f} s, "
               f"max unwritten {fin.get('max_pending', 0) / MIB:.0f} MB, pauses {fin.get('pauses', '-')}, "
               f"probe p99 {p99 * 1e3:.0f} ms max {probes[-1] * 1e3:.0f} ms, "
               f"min available {min(q['available'] for q in s) / 2**30:.2f} GB")
    print(summary)
    assert stalled <= 5.0, summary
    assert below <= 5.0, summary
    if fin:
        # Unwritten data within the budget: its ceiling (1/16 of the memory, at least 256 MB)
        # plus at most one 32 MB report step per thread.
        assert fin["max_pending"] <= max(r["total"] // 16, 256 * MIB) + 64 * 32 * MIB, summary
    assert p99 < 1.0 and probes[-1] < 3.0, summary


def _need_disk(tmp_path: Path, total_guess: int) -> None:
    d = Path(os.environ.get("PYCAUSET_MEMTEST_DIR", str(tmp_path)))
    d.mkdir(parents=True, exist_ok=True)
    need = int(FRACTION * total_guess * 1.2)
    free = shutil.disk_usage(d).free
    if free < need:
        pytest.skip(f"needs {need / 2**30:.0f} GB free in {d}, has {free / 2**30:.0f} GB")


def _total_memory() -> int:
    return _limit(None)


pytestmark = pytest.mark.skipif(not LONG, reason="scale: set PYCAUSET_LONG=1 (minutes; a file of 1.5x the RAM)")


@pytest.mark.parametrize("balloon", [0.0, 0.4], ids=["machine", "balloon"])
def test_machine_stays_usable(tmp_path, balloon):
    _need_disk(tmp_path, _total_memory())
    _check(_run(tmp_path, balloon))


@pytest.mark.parametrize("balloon", [0.0, 0.4], ids=["cgroup", "cgroup_balloon"])
def test_cgroup_limit_is_respected(tmp_path, balloon):
    limit = min(3 << 30, _total_memory() // 3)
    cg = _make_cgroup(limit)
    if cg is None:
        pytest.skip("no memory cgroup can be made here (needs root and a writable cgroup hierarchy)")
    procs, remove = cg
    try:
        _need_disk(tmp_path, limit)
        r = _run(tmp_path, balloon, procs)
        assert r["total"] <= limit  # the governor saw the limit
        _check(r)
    finally:
        remove()


_COMMIT_BALLOON = r"""
import ctypes, sys
k = ctypes.windll.kernel32
k.VirtualAlloc.restype = ctypes.c_void_p
p = k.VirtualAlloc(None, ctypes.c_size_t(int(sys.argv[1])), 0x1000, 0x04)  # MEM_COMMIT: charged, untouched
print("READY" if p else "FAILED", flush=True)
sys.stdin.readline()
"""


@pytest.mark.skipif(sys.platform != "win32", reason="Windows' commit limit")
def test_a_short_commit_room_sends_new_objects_to_files(tmp_path):
    # Another program commits memory it does not touch: the physical memory stays free, the
    # commit room runs short. A new 2 GiB object then goes to a file (the budget counts the
    # commit room, MemoryGovernor); in RAM it would make Windows grow the page file.
    import ctypes

    import pycauset as pc

    class MS(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (k, ctypes.c_ulonglong) for k in ("phys", "aphys", "page", "apage", "virt", "avirt", "aext")]

    def commit_room() -> int:
        m = MS()
        m.len = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return int(m.apage)

    pc.set_backing_dir(tmp_path)
    take = commit_room() - (3 << 30)  # leaves 3 GiB: less than 2 GiB above the reserve
    if take < (1 << 30):
        pytest.skip("the commit room is already short")
    b = subprocess.Popen([sys.executable, "-c", _COMMIT_BALLOON, str(take)], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True)
    try:
        assert b.stdout.readline().strip() == "READY"
        M = pc.zeros((16384, 16384))  # 2 GiB
        assert M.backing_file not in ("", ":memory:"), "placed in RAM with 3 GiB of commit room"
        del M
    finally:
        b.stdin.write("\n")
        b.stdin.close()
        b.wait()


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "worker":
    _worker(sys.argv[2:])
