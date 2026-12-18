"""Residency: what PyCauset's choice of RAM or file costs (the memory audit, 2026-12-18).

    python benchmarks/residency.py                       # every case but matmul_ooc
    python benchmarks/residency.py --cases threshold lazy
    python benchmarks/residency.py --cases matmul_ooc    # A @ B past a 3 GB limit (minutes)

Each measurement runs in a fresh process (optionally inside a memory cgroup of its own, as
benchmarks/massive.py makes them, which needs root) and records: wall time (the benchmark's
stats), and in `extra_info` the peak growth of the resident set, the bytes the process wrote
and read (`/proc/self/io` write_bytes / read_bytes: pages dirtied for a file and pages read from
the disk), the device's own sectors written and read during the call (machine-wide), the
temporary files alive at the peak and the write-behind's passes. Linux only.

Cases (documentation/dev/design/RESIDENCY_AUDIT.md; bug catalog entries 520-527):
- `threshold`: element-wise results of 1.1 GB (n = 12,000 float64) with the memory free, at the
  default 1 GiB threshold (a file) and with the threshold above them (RAM);
- `writebehind`: `A @ B` at n = 16,000 (three 1.95 GB matrices) inside a 12 GB limit: files with
  the write-behind on, files with it off, RAM;
- `matmul_ooc`: the same product inside a 3 GB limit;
- `causal_axis`: row sums of a sprinkled 2D set (n = 150,000) by `sum(axis=1)` and by `C @ ones`;
- `lazy`: lazy results consumed whole at n = 8,000 (`(A+B) @ v`, `sum(A*B)`, `trace(A@B)`,
  `A+B+A`, a column window @ v; `A @ v` for scale);
- `load_npy`: importing a 1.95 GB `.npy` (copied, and mapped with `mmap_mode="c"`) against
  opening the same matrix as `.pycauset`;
- `iadd`: `A += 1.0` at n = 8,000.
(The first recorded run also had a `pressure` case: a 256 MB object's placement while another
process read a file in a 256 MB cgroup. It saw no pressure, so it was dropped.)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))
import benchdb  # noqa: E402

GiB = 1 << 30

CHILD = r'''
import os, sys, time, threading, json
sys.path.insert(0, {python!r})
import numpy as np, pycauset as pc
rng = np.random.default_rng(0)
def _io():
    d = {{}}
    for line in open("/proc/self/io"):
        k, v = line.split(":"); d[k] = int(v)
    return d
def _status(key):
    for line in open("/proc/self/status"):
        if line.startswith(key): return int(line.split()[1]) * 1024
_disks = [d for d in os.listdir("/sys/block") if not d.startswith(("loop", "ram", "zram", "dm-"))]
def _dev():
    w = r = 0
    for line in open("/proc/diskstats"):
        p = line.split()
        if p[2] in _disks:
            r += int(p[5]) * 512; w += int(p[9]) * 512
    return w, r
_peak_files = [0]
_stop = False
def _watch():
    while not _stop:
        _peak_files[0] = max(_peak_files[0], len(pc._native._live_temp_files()))
        time.sleep(0.02)
{setup}
os.sync()
rss0 = _status("VmRSS:")
open("/proc/self/clear_refs", "w").write("5")
pc._native._reset_write_behind_stats()
d0 = _dev(); io0 = _io()
th = threading.Thread(target=_watch, daemon=True); th.start()
t0 = time.perf_counter()
{code}
t = time.perf_counter() - t0
_stop = True; th.join()
io1 = _io(); d1 = _dev()
print("RESULT " + json.dumps(dict(
    seconds=t, peak_growth_bytes=_status("VmHWM:") - rss0,
    written_bytes=io1["write_bytes"] - io0["write_bytes"], read_bytes=io1["read_bytes"] - io0["read_bytes"],
    device_written_bytes=d1[0] - d0[0], device_read_bytes=d1[1] - d0[1],
    temp_files_peak=_peak_files[0], write_behind_passes=pc._native._write_behind_passes(),
    pressure=pc._native._memory_pressure()["level"], extra=globals().get("EXTRA"))))
'''


def _make_cgroup(limit: int):
    sys.path.insert(0, str(ROOT))
    try:
        from tests.scale.test_memory_safety import _make_cgroup as make
    except Exception:  # noqa: BLE001
        return None
    return make(limit)


def drop_caches() -> None:
    os.sync()
    try:
        Path("/proc/sys/vm/drop_caches").write_text("3")
    except OSError:
        pass


def measure(setup: str, code: str, workdir: Path, limit: int | None = None) -> dict:
    src = CHILD.format(python=str(ROOT / "python"), setup=textwrap.dedent(setup), code=textwrap.dedent(code))
    cg = _make_cgroup(limit) if limit else None
    if limit and cg is None:
        raise SystemExit(f"a {limit} byte memory limit needs a writable memory cgroup (root)")
    pre = (lambda: Path(cg[0]).write_text(str(os.getpid()))) if cg else None
    try:
        drop_caches()
        p = subprocess.run([sys.executable, "-c", src], capture_output=True, text=True, preexec_fn=pre,
                           cwd=workdir, env=dict(os.environ, PYTHONPATH=str(ROOT / "python")))
    finally:
        if cg:
            cg[1]()
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    raise RuntimeError(p.stderr[-3000:])


def make_npy(path: Path, n: int, seed: int) -> None:
    if path.exists():
        return
    import numpy as np
    rng = np.random.default_rng(seed)
    m = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64, shape=(n, n))
    for i in range(0, n, 1000):
        m[i:i + 1000] = rng.random((min(1000, n - i), n))
    m.flush()
    del m


def cases(work: Path) -> dict:
    big = 64 * GiB
    m12 = "N = 12000\nA = pc.matrix(rng.random((N, N))); B = pc.matrix(rng.random((N, N)))\n"
    m8 = ("N = 8000\nA = pc.matrix(rng.random((N, N))); B = pc.matrix(rng.random((N, N)))\n"
          "v = pc.vector(rng.random(N))\n")
    ab16 = "A = pc.load_npy('a16k.npy'); B = pc.load_npy('b16k.npy'); A[0, 0]; B[0, 0]\n"
    out = {}
    th = {}
    for where, pre in (("file", ""), ("ram", f"pc.set_memory_threshold({big})\n")):
        th[f"from_numpy[{where}]"] = (pre + "N = 12000\na = rng.random((N, N))\n", "A = pc.matrix(a)", None)
        th[f"add[{where}]"] = (pre + m12, "C = A + B", None)
        th[f"multiply[{where}]"] = (pre + m12, "C = A * B", None)
        th[f"copy[{where}]"] = (pre + m12, "C = A.copy()", None)
        th[f"transpose_copy[{where}]"] = (pre + m12, "C = A.T.copy()", None)
        th[f"inv[{where}]"] = (pre + m12, "C = pc.inv(A)", None)
    out["threshold"] = (th, 3)
    out["writebehind"] = ({
        "matmul[file]": (ab16, "C = A @ B; C[0, 0]", 12 * GiB),
        "matmul[file,write_behind_off]": (ab16 + "pc._native._set_io_hints(False, True, True)\n",
                                          "C = A @ B; C[0, 0]", 12 * GiB),
        "matmul[ram]": (f"pc.set_memory_threshold({big})\n" + ab16, "C = A @ B; C[0, 0]", 12 * GiB),
    }, 1)
    out["matmul_ooc"] = ({"matmul[file,3GB]": (ab16, "C = A @ B; C[0, 0]", 3 * GiB)}, 1)
    sprinkle = ("N = 150000\nc = pc.spacetime.MinkowskiDiamond(2).sprinkle(N, seed=1); C = c.C\n"
                "ones = pc.vector(np.ones(N))\n")
    out["causal_axis"] = ({
        "sum_axis1[file]": (sprinkle, "s = pc.sum(C, axis=1)", None),
        "sum_axis1[ram]": (f"pc.set_memory_threshold({big})\n" + sprinkle, "s = pc.sum(C, axis=1)", None),
        "C@ones": (sprinkle, "s = C @ ones", None),
    }, 1)
    out["lazy"] = ({
        "A@v": (m8, "w = A @ v", None),
        "(A+B)@v": (m8, "w = (A + B) @ v", None),
        "sum(A*B)": (m8, "s = pc.sum(A * B)", None),
        "trace(A@B)": (m8, "t = pc.trace(A @ B)", None),
        "A+B+A": (m8, "C = A + B + A; C[0, 0]", None),
        "A[:,:half]@v": (m8 + "h = pc.vector(np.ones(N // 2))\n", "w = A[:, : N // 2] @ h", None),
    }, 3)
    out["load_npy"] = ({
        "load_npy": ("", "A = pc.load_npy('a16k.npy'); A[5, 5]", None),
        "load_npy[mmap_mode=c]": ("", "A = pc.load_npy('a16k.npy', mmap_mode='c'); A[5, 5]", None),
        "load_npy[mmap_mode=c]+sum": ("", "A = pc.load_npy('a16k.npy', mmap_mode='c'); s = pc.sum(A)", None),
        "load[.pycauset]": ("", "A = pc.load('a16k.pycauset'); A[5, 5]", None),
    }, 1)
    out["iadd"] = ({
        "iadd": (m8, "A += 1.0; A[0, 0]", None),
        "add_into_new": (m8, "C = A + 1.0; C[0, 0]", None),
    }, 3)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--dir", default=None, help="working directory for the files (default: a temporary one)")
    benchdb.add_arguments(ap)
    a = ap.parse_args(argv)
    if not sys.platform.startswith("linux"):
        raise SystemExit("Linux only (/proc counters)")
    work = Path(a.dir or tempfile.mkdtemp(prefix="pycauset-residency-"))
    work.mkdir(parents=True, exist_ok=True)
    allc = cases(work)
    chosen = a.cases or [c for c in allc if c != "matmul_ooc"]
    if any(c in chosen for c in ("writebehind", "matmul_ooc", "load_npy")):
        make_npy(work / "a16k.npy", 16000, 0)
        make_npy(work / "b16k.npy", 16000, 1)
    if "load_npy" in chosen and not (work / "a16k.pycauset").exists():
        save = "import pycauset as pc; pc.save(pc.load_npy('a16k.npy'), 'a16k.pycauset')"
        subprocess.run([sys.executable, "-c", save],
                       cwd=work, env=dict(os.environ, PYTHONPATH=str(ROOT / "python")), check=True)
    run = benchdb.Run("residency", a)
    for case in chosen:
        table, repeat = allc[case]
        for name, (setup, code, limit) in table.items():
            rs = [measure(setup, code, work, limit) for _ in range(repeat)]
            last = rs[-1]
            extra = {k: last[k] for k in ("peak_growth_bytes", "written_bytes", "read_bytes", "device_written_bytes",
                                          "device_read_bytes", "temp_files_peak", "write_behind_passes", "pressure")}
            if last.get("extra"):
                extra["observed"] = last["extra"]
            if limit:
                extra["memory_limit_bytes"] = limit
            run.add(name, [r["seconds"] for r in rs], group=case, **extra)
            best = min(r["seconds"] for r in rs)
            print(f"{case:12} {name:44} {best:8.3f} s  peak +{last['peak_growth_bytes'] / 2**20:7.0f} MB"
                  f"  wrote {last['written_bytes'] / 2**20:7.0f} MB  read {last['read_bytes'] / 2**20:8.0f} MB"
                  f"  passes {last['write_behind_passes']}", flush=True)
    path = run.save()
    if path:
        print("recorded", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
