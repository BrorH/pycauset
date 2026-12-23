"""Explicit reads against the mapping, old against new, on a file past the memory (P16).

    python benchmarks/explicit_reads.py --file /scratch/c600k.pycauset [--rounds 3] [--ops rowsum matvec]
    python benchmarks/explicit_reads.py --n 600000 --dir /scratch          # sprinkles and saves the file first
    python benchmarks/explicit_reads.py --dense 48000 --dir /scratch --ops sum rowsum colsum max add1 winsum
    python benchmarks/explicit_reads.py --dense 30000 --dir /scratch --ops sum --squeeze 9   # E4 site 28

Each measurement runs in a fresh process that loads the saved matrix (a causal matrix, or with
--dense a random float64 one: the reductions and element-wise families; copy-on-write, as a
user's `pc.load`), drops the file's pages from the system cache (`posix_fadvise(DONTNEED)`), then
times one cold pass of the operation with explicit reads switched off (`mapped`, the old route)
or automatic (`explicit` past the memory). Routes alternate within each round, so a drift of the
disk (a cloud disk's burst allowance) shows in both. Records the wall time, the process's CPU
seconds, the device's bytes read during the call (machine-wide: run it on an idle machine) and
the route the kernel log names. `--squeeze GB`: the file fits when it is loaded, then the process
takes GB of memory (a touched NumPy array) so that it does not when it is read (E4 site 28: Linux
kept a read descriptor only for a file past the memory when mapped, so such a file was read
through the mapping where Windows read it explicitly). Linux only (Windows: benchmarks/windows_ooc.py).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from benchdb import Run, add_arguments

CHILD = r"""
import json, os, sys, time, warnings
warnings.simplefilter("ignore")
import pycauset as pc
import numpy as np
import psutil
path, op, mode, tmp, squeeze = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], float(sys.argv[5])
pc._native._set_derived_cache(False)
pc._native._set_explicit_reads(mode)
fd = os.open(path, os.O_RDONLY)
os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
pc.set_backing_dir(tmp)  # element-wise results past the memory go to files here
C = pc.load(path)
n = C.shape[0]
balloon = np.ones(int(squeeze * 1e9) // 8) if squeeze else None  # (touched: taken from the free memory)
v = pc.vector(np.random.default_rng(1).random(n))
fns = {"rowsum": lambda: pc.sum(C, axis=1), "colsum": lambda: pc.sum(C, axis=0), "count": lambda: pc.sum(C),
       "matvec": lambda: pc.materialize(C @ v), "vecmat": lambda: pc.materialize(v @ C),
       # a float32 vector: the typed panels' route (the solver matvec's stored panels, not ?gemv)
       "vecmat32": lambda: pc.materialize(v.astype("float32") @ C),
       # dense files: the single-scan families (reductions, element-wise into a file past the memory)
       "sum": lambda: pc.sum(C), "max": lambda: pc.max(C), "norm": lambda: pc.norm(C),
       "add1": lambda: pc.materialize(C + 1.0), "square": lambda: pc.materialize(C * C),
       # CPU-heavier single scans (a flat part's work per byte above sum's: catalog-free, 515's review)
       "var": lambda: pc.var(C), "argmax": lambda: pc.argmax(C),
       # a narrow window of a file (its rows' runs asked for, not whole rows: catalog 551)
       "winsum": lambda: pc.sum(C[:, : n // 8]),
       # reductions of pending element-wise results (the made rows' walk and its inputs)
       "sumsq": lambda: pc.sum(C * C), "maxabs": lambda: pc.max(pc.abs(C)), "nested": lambda: pc.sum((C + C) * C),
       # the payload's walks as plain bytes: save's (written into a file in tmp) and load's checksum
       "save": lambda: pc.save(C, os.path.join(tmp, "explicit_reads_save.pycauset")),
       "checksum": lambda: pc._native._payload_checksum(C)}
d0 = psutil.disk_io_counters().read_bytes
c0 = time.process_time()
pc._native._debug_kernel_log_start()
t0 = time.perf_counter()
fns[op]()
dt = time.perf_counter() - t0
log = pc._native._debug_kernel_log_stop()
if op == "save":
    os.remove(os.path.join(tmp, "explicit_reads_save.pycauset"))
read = psutil.disk_io_counters().read_bytes - d0
print(json.dumps({"s": dt, "cpu_s": time.process_time() - c0, "disk_read_bytes": read,
                  "routes": sorted({k for k in log if k.startswith("io.")}), "n": n}))
"""


def raw_read_gbps(path: str, gb: float) -> float:
    """The disk's cold read speed right now: 4 threads, 4 MB `pread` pieces, `gb` GB from the start of
    the file with its pages dropped first (rp.c's pread mode). A cloud disk's burst allowance runs out
    partway; this puts the disk speed beside every pass."""
    import threading
    import time
    piece = 4 << 20
    fd = os.open(path, os.O_RDONLY)
    try:
        total = min(int(gb * 1e9), os.fstat(fd).st_size) // piece * piece
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        per = total // piece // 4 * piece

        def worker(k):
            for off in range(k * per, (k + 1) * per, piece):
                os.pread(fd, piece, off)
        threads = [threading.Thread(target=worker, args=(k,)) for k in range(4)]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        dt = time.perf_counter() - t0
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        return 4 * per / dt / 1e9
    finally:
        os.close(fd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", help="a saved causal matrix (bigger than the memory)")
    ap.add_argument("--n", type=int, help="sprinkle a 4D causal set of this size and save its matrix first")
    ap.add_argument("--dense", type=int, help="make a random float64 n x n matrix file of this size first")
    ap.add_argument("--dir", help="where --n / --dense save the file")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--ops", nargs="*", default=["rowsum", "matvec"])
    ap.add_argument("--squeeze", type=float, default=0.0,
                    help="GB the process takes after loading the file and before the pass "
                         "(a file that fit when mapped)")
    ap.add_argument("--disk-check", type=float, default=2.0,
                    help="GB of raw cold reads before and after each pass, to record the disk's speed (0: off)")
    add_arguments(ap)
    a = ap.parse_args()
    if not sys.platform.startswith("linux"):
        sys.exit("Linux only (Windows: benchmarks/windows_ooc.py)")
    root = Path(__file__).resolve().parent.parent
    env = {**os.environ, "PYTHONPATH": str(root / "python") + os.pathsep + os.environ.get("PYTHONPATH", "")}
    path = a.file
    if path is None and a.dense:
        if not a.dir:
            sys.exit("--dense needs --dir")
        from residency import make_pycauset
        name = f"dense_f64_{a.dense}"
        make_pycauset(Path(a.dir), name, a.dense, 2026)
        path = str(Path(a.dir) / f"{name}.pycauset")
    if path is None:
        if not (a.n and a.dir):
            sys.exit("give --file, --dense and --dir, or --n and --dir")
        path = str(Path(a.dir) / f"causal_4d_{a.n}.pycauset")
        subprocess.run([sys.executable, "-c", "import sys, pycauset as pc; pc.set_backing_dir(sys.argv[2]); "
                        "cs = pc.spacetime.MinkowskiDiamond(4).sprinkle(int(sys.argv[1]), seed=2026); "
                        "pc._native._build_bits(cs.C); pc.save(cs.C, sys.argv[3])", str(a.n), a.dir, path],
                       env=env, check=True)
    size = os.path.getsize(path)
    import psutil
    rec = Run("explicit_reads", a, settings={"file_bytes": size, "ram_bytes": psutil.virtual_memory().total,
                                             "rounds": a.rounds, "squeeze_gb": a.squeeze})
    print(f"{path}: {size / 1e9:.1f} GB, RAM {psutil.virtual_memory().total / 1e9:.1f} GB")
    for op in a.ops:
        got = {"mapped": [], "explicit": []}
        before = raw_read_gbps(path, a.disk_check) if a.disk_check else None
        for r in range(a.rounds):
            for route, mode in (("mapped", 0), ("explicit", 1)):
                child = [sys.executable, "-c", CHILD, path, op, str(mode), a.dir or str(Path(path).parent),
                         str(a.squeeze)]
                out = subprocess.run(child, env=env, check=True, capture_output=True,
                                     text=True).stdout.strip().splitlines()[-1]
                m = json.loads(out)
                if a.disk_check:
                    m["disk_gbps_before"] = before
                    m["disk_gbps_after"] = before = raw_read_gbps(path, a.disk_check)
                got[route].append(m)
                print(f"{op:7s} round {r + 1} {route:8s} {m['s']:7.2f} s  cpu {m['cpu_s']:6.1f} s  "
                      f"read {m['disk_read_bytes'] / 1e9:5.1f} GB  {m['routes']}"
                      + (f"  disk {m['disk_gbps_before']:.2f} -> {m['disk_gbps_after']:.2f} GB/s"
                         if a.disk_check else ""),
                      flush=True)
        for route, ms in got.items():
            rec.add(op, [m["s"] for m in ms], group="explicit_reads", params={"route": route, "n": ms[0]["n"]},
                    cpu_s=[m["cpu_s"] for m in ms], disk_read_bytes=[m["disk_read_bytes"] for m in ms],
                    routes=ms[0]["routes"], file_bytes=size,
                    **({"disk_gbps_before": [m["disk_gbps_before"] for m in ms],
                        "disk_gbps_after": [m["disk_gbps_after"] for m in ms]} if a.disk_check else {}))
        rec.save()
    rec.save()


if __name__ == "__main__":
    main()
