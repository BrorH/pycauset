"""Residency: what PyCauset's choice of RAM or file costs (the memory audit, 2026-12-18).

    python benchmarks/residency.py                       # every case but matmul_ooc
    python benchmarks/residency.py --cases placement lazy
    python benchmarks/residency.py --cases matmul_ooc    # A @ B past a 3 GB limit (minutes)

Each measurement runs in a fresh process (optionally inside a memory cgroup of its own, as
benchmarks/massive.py makes them, which needs root) and records: wall time (the benchmark's
stats), and in `extra_info` the peak growth of the resident set, the bytes the process wrote
and read (`/proc/self/io` write_bytes / read_bytes: pages dirtied for a file and pages read from
the disk), the device's own sectors written and read during the call (machine-wide), the
temporary files alive at the peak and the write-behind's passes. Linux only.

Cases (documentation/dev/design/RESIDENCY_AUDIT.md; bug catalog entries 520-527):
- `placement`: element-wise results of 1.1 GB (n = 12,000 float64) with the memory free, sent to
  files by a placement request (files above 1 MiB; until memory plan step 2 the default 1 GiB
  threshold did this) and placed by the memory budget (RAM, the default);
- `writebehind`: `A @ B` at n = 16,000 (three 1.95 GB matrices) inside a 12 GB limit: files (by
  request) with the write-behind on, files with it off, RAM (the budget's choice);
- `matmul_ooc`: the same product inside a 3 GB limit;
- `causal_axis`: row sums of a sprinkled 2D set (n = 150,000) by `sum(axis=1)` and by `C @ ones`;
- `lazy`: lazy results consumed whole at n = 8,000 (`(A+B) @ v`, `sum(A*B)`, `trace(A@B)`,
  `A+B+A`, a column window @ v; `A @ v` for scale);
- `load_npy`: importing a 1.95 GB `.npy` (copied, and mapped with `mmap_mode="c"`) against
  opening the same matrix as `.pycauset`;
- `iadd`: `A += 1.0` at n = 8,000.
Round 2 (entries 527-539): every case on a file-backed 1.95 GB matrix (n = 16,000, opened from
`.pycauset`) runs with the memory free and inside a 1 GiB limit (the file does not fit: the
read bytes over 1.95 GB are the passes):
- `reduce`: whole and axis reductions (`sum`, `max` (no axis: it has none), `norm`, `sum(A.T, axis=0)`), and axis
  reductions of a sprinkled causal set (n = 150,000);
- `chain`: lazy chains at n = 8,000 in RAM (`(A@B)@v`, `A@B@A@v`, `matrix_power(A, 3)@v`,
  `eigvals_arnoldi(2*(A+B), 4)`);
- `linalg`: `solve`, `det`, `slogdet`, `lu`, `qr` at n = 12,000 (1.15 GB: files by request, and
  the budget's choice), and `eigvalsh(S, k=4)` of a file-backed symmetric n = 16,000
  (1.02 GB packed; also in 512 MB);
- `io`: `save` of a lazy sum and of a file-backed matrix, `save_npy`, `convert_file`,
  `load_npz`, `pickle`.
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


def measure(setup: str, code: str, workdir: Path, limit: int | None = None, timeout: float | None = None) -> dict:
    """One measurement in a fresh process. Past `timeout` seconds the process is stopped and the
    result says so (`timed_out`): its seconds are a lower bound, its read / written bytes those of
    the whole process so far, and `observed` the engine's last progress line (its estimate)."""
    src = CHILD.format(python=str(ROOT / "python"), setup=textwrap.dedent(setup), code=textwrap.dedent(code))
    cg = _make_cgroup(limit) if limit else None
    if limit and cg is None:
        raise SystemExit(f"a {limit} byte memory limit needs a writable memory cgroup (root)")
    pre = (lambda: Path(cg[0]).write_text(str(os.getpid()))) if cg else None
    try:
        drop_caches()
        p = subprocess.Popen([sys.executable, "-c", src], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             preexec_fn=pre, cwd=workdir, env=dict(os.environ, PYTHONPATH=str(ROOT / "python")))
        try:
            out, err = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            io = {}
            for line in open(f"/proc/{p.pid}/io"):
                k, v = line.split(":")
                io[k] = int(v)
            p.kill()
            out, err = p.communicate()
            progress = [x for x in err.replace("\r", "\n").splitlines() if "%" in x]
            return dict(seconds=float(timeout), timed_out=True, peak_growth_bytes=0,
                        written_bytes=io["write_bytes"], read_bytes=io["read_bytes"], device_written_bytes=0,
                        device_read_bytes=0, temp_files_peak=0, write_behind_passes=0, pressure="?",
                        extra=progress[-1].strip() if progress else None)
    finally:
        if cg:
            cg[1]()
    for line in out.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    raise RuntimeError(err[-3000:])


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
    files = "pc._native._set_thread_placement(1 << 20)\n"  # a placement request: files above 1 MiB
    m12 = "N = 12000\nA = pc.matrix(rng.random((N, N))); B = pc.matrix(rng.random((N, N)))\n"
    m8 = ("N = 8000\nA = pc.matrix(rng.random((N, N))); B = pc.matrix(rng.random((N, N)))\n"
          "v = pc.vector(rng.random(N))\n")
    ab16 = "A = pc.load_npy('a16k.npy'); B = pc.load_npy('b16k.npy'); A[0, 0]; B[0, 0]\n"
    out = {}
    th = {}
    for where, pre in (("file", files), ("ram", "")):
        th[f"from_numpy[{where}]"] = (pre + "N = 12000\na = rng.random((N, N))\n", "A = pc.matrix(a)", None)
        th[f"add[{where}]"] = (pre + m12, "C = A + B", None)
        th[f"multiply[{where}]"] = (pre + m12, "C = A * B", None)
        th[f"copy[{where}]"] = (pre + m12, "C = A.copy()", None)
        th[f"transpose_copy[{where}]"] = (pre + m12, "C = A.T.copy()", None)
        th[f"inv[{where}]"] = (pre + m12, "C = pc.inv(A)", None)
    out["placement"] = (th, 3)
    out["writebehind"] = ({
        "matmul[file]": (files + ab16, "C = A @ B; C[0, 0]", 12 * GiB),
        "matmul[file,write_behind_off]": (files + ab16 + "pc._native._set_io_hints(False, True, True)\n",
                                          "C = A @ B; C[0, 0]", 12 * GiB),
        "matmul[ram]": (ab16, "C = A @ B; C[0, 0]", 12 * GiB),
    }, 1)
    out["matmul_ooc"] = ({"matmul[file,3GB]": (files + ab16, "C = A @ B; C[0, 0]", 3 * GiB)}, 1)
    sprinkle = ("N = 150000\nc = pc.spacetime.MinkowskiDiamond(2).sprinkle(N, seed=1); C = c.C\n"
                "ones = pc.vector(np.ones(N))\n")
    out["causal_axis"] = ({
        "sum_axis1[file]": (files + sprinkle, "s = pc.sum(C, axis=1)", None),
        "sum_axis1[ram]": (sprinkle, "s = pc.sum(C, axis=1)", None),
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
    a16 = "A = pc.load('a16k.pycauset'); A[0, 0]\n"
    red = {}
    for where, lim in (("free", None), ("1GB", GiB)):
        red[f"sum[{where}]"] = (a16, "s = pc.sum(A)", lim)
        red[f"sum_axis0[{where}]"] = (a16, "s = pc.sum(A, axis=0)", lim)
        red[f"sum_axis1[{where}]"] = (a16, "s = pc.sum(A, axis=1)", lim)
        red[f"max[{where}]"] = (a16, "s = pc.max(A)", lim)
        red[f"norm[{where}]"] = (a16, "s = pc.norm(A)", lim)
        red[f"sum(A.T,axis=0)[{where}]"] = (a16, "s = pc.sum(A.T, axis=0)", lim)
    red["causal_sum"] = (sprinkle, "s = pc.sum(C)", None)
    red["causal_sum_axis0"] = (sprinkle, "s = pc.sum(C, axis=0)", None)
    red["causal_sum_axis1"] = (sprinkle, "s = pc.sum(C, axis=1)", None)
    out["reduce"] = (red, 1)
    out["chain"] = ({
        "A@v": (m8, "w = A @ v", None),
        "A@(B@v)": (m8, "w = A @ (B @ v)", None),
        "(A@B)@v": (m8, "w = (A @ B) @ v", None),
        "A@B@A@v": (m8, "w = A @ B @ A @ v", None),
        "matrix_power(A,3)@v": (m8, "w = pc.matrix_power(A, 3) @ v", None),
        "eigvals_arnoldi(A,4)": (m8, "e = pc.eigvals_arnoldi(A, 4)", None),
        "eigvals_arnoldi(2*(A+B),4)": (m8, "e = pc.eigvals_arnoldi(2 * (A + B), 4)", None),
    }, 1)
    lin = {}
    m12v = m12 + "b = pc.vector(rng.random(N))\n"
    for where, pre in (("file", files), ("ram", "")):
        lin[f"solve[{where}]"] = (pre + m12v, "x = pc.solve(A, b)", None)
        lin[f"det[{where}]"] = (pre + m12, "d = pc.det(A)", None)
        lin[f"slogdet[{where}]"] = (pre + m12, "d = pc.slogdet(A)", None)
        lin[f"lu[{where}]"] = (pre + m12, "f = pc.lu(A)", None)
        lin[f"qr[{where}]"] = (pre + m12, "f = pc.qr(A)", None)
    s16 = "S = pc.load('s16k.pycauset'); S[0, 0]\n"
    for where, lim in (("free", None), ("1GB", GiB), ("512MB", GiB // 2)):
        lin[f"eigvalsh_k4[{where}]"] = (s16, "e = pc.eigvalsh(S, k=4)", lim)
    out["linalg"] = (lin, 1)
    io = {}
    io["save(A+B)"] = (m12, "pc.save(A + B, 'tmp_out.pycauset')", None)
    io["save(C=A+B)"] = (m12 + "C = A + B; C[0, 0]\n", "pc.save(C, 'tmp_out.pycauset')", None)
    for where, lim in (("free", None), ("1GB", GiB)):
        io[f"save(file)[{where}]"] = (a16, "pc.save(A, 'tmp_out.pycauset')", lim)
        io[f"save_npy(file)[{where}]"] = (a16, "pc.save_npy(A, 'tmp_out.npy')", lim)
        io[f"convert_file(npy)[{where}]"] = ("", "pc.convert_file('a16k.npy', 'tmp_out.pycauset')", lim)
    io["load_npz(8k)"] = ("", "A = pc.load_npz('a8k.npz'); A[5, 5]", None)
    io["pickle(8k)"] = (m8 + "import pickle\n", "b = pickle.dumps(A)", None)
    out["io"] = (io, 1)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--only", nargs="*", default=None, help="only these measurements of the chosen cases (by name)")
    ap.add_argument("--timeout", type=float, default=600.0,
                    help="seconds before a measurement is stopped and recorded as timed out (default 600)")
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
    if any(c in chosen for c in ("reduce", "linalg", "io")):
        make_npy(work / "a16k.npy", 16000, 0)
        make_npy(work / "a8k.npy", 8000, 2)
        if not (work / "a8k.npz").exists():
            import numpy as np
            np.savez(work / "a8k.npz", array=np.load(work / "a8k.npy"))
        if not (work / "s16k.pycauset").exists():
            sym = ("import pycauset as pc; A = pc.load_npy('a16k.npy')\n"
                   "pc.save(pc.matrix(A + A.T), 's16k.pycauset')")
            subprocess.run([sys.executable, "-c", sym],
                           cwd=work, env=dict(os.environ, PYTHONPATH=str(ROOT / "python")), check=True)
    if any(c in chosen for c in ("load_npy", "reduce", "io")) and not (work / "a16k.pycauset").exists():
        save = "import pycauset as pc; pc.save(pc.load_npy('a16k.npy'), 'a16k.pycauset')"
        subprocess.run([sys.executable, "-c", save],
                       cwd=work, env=dict(os.environ, PYTHONPATH=str(ROOT / "python")), check=True)
    run = benchdb.Run("residency", a)
    for case in chosen:
        table, repeat = allc[case]
        for name, (setup, code, limit) in table.items():
            if a.only and name not in a.only:
                continue
            try:
                rs = [measure(setup, code, work, limit, a.timeout) for _ in range(repeat)]
            except RuntimeError as e:  # a refusal is a result too (recorded with 0 s and its error)
                msg = str(e).strip().splitlines()[-1]
                run.add(name, [0.0], group=case, error=msg, **({"memory_limit_bytes": limit} if limit else {}))
                print(f"{case:12} {name:44} REFUSED: {msg[:200]}", flush=True)
                continue
            last = rs[-1]
            extra = {k: last[k] for k in ("peak_growth_bytes", "written_bytes", "read_bytes", "device_written_bytes",
                                          "device_read_bytes", "temp_files_peak", "write_behind_passes", "pressure")}
            if last.get("extra"):
                extra["observed"] = last["extra"]
            if limit:
                extra["memory_limit_bytes"] = limit
            if last.get("timed_out"):
                extra["timed_out"] = True
            run.add(name, [r["seconds"] for r in rs], group=case, **extra)
            best = min(r["seconds"] for r in rs)
            print(f"{case:12} {name:44} {best:8.3f} s  peak +{last['peak_growth_bytes'] / 2**20:7.0f} MB"
                  f"  wrote {last['written_bytes'] / 2**20:7.0f} MB  read {last['read_bytes'] / 2**20:8.0f} MB"
                  f"  passes {last['write_behind_passes']}" + ("  TIMED OUT" if last.get("timed_out") else ""),
                  flush=True)
    path = run.save()
    if path:
        print("recorded", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
