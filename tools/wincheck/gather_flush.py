"""A.T[p] (or A[p]: --op rows; A[mask], a random half of the rows: --op mask) of a float64 n x n matrix past a memory limit, timed through the
flush: the call, then the write-behind flush, and the disk's bytes written and read over both (the
volume's counters: a mapped file's page writes are paging I/O, outside the process's own), the
process's counters and the explicit route's bytes. 16 random rows of the result are checked
against the operand's hash. Recorded in the benchmark database (the measured tree's benchdb).

    python gather_flush.py TREE --dir D --n 40000 --limit 4e9 [--op transposed|rows]   (cwd: anywhere)
Prints one RESULT line.
"""

import argparse
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("tree")
ap.add_argument("--dir", required=True)
ap.add_argument("--n", type=int, default=40000)
ap.add_argument("--limit", type=float, default=4e9)
ap.add_argument("--op", choices=["transposed", "rows", "mask"], default="transposed")
a = ap.parse_args()
tree = os.path.abspath(a.tree)
sys.path[:0] = [os.path.join(tree, "python"), os.path.join(tree, "benchmarks")]
import pycauset as pc  # noqa: E402

import numpy as np  # noqa: E402
import psutil  # noqa: E402
from benchdb import Run  # noqa: E402

os.makedirs(a.dir, exist_ok=True)
pc.set_backing_dir(a.dir)
pc.set_memory_limit(int(a.limit))
pc._native._set_derived_cache(False)
n = a.n
cols = np.arange(n, dtype=np.uint64)


def noise(rows, c=cols):
    h = ((rows[:, None] * np.uint64(n) + c) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)
    return h.astype(np.float64) / float(1 << 24) - 0.5


A = pc.zeros((n, n), dtype=pc.float64)
panel = max(1, (64 << 20) // (8 * n))
t = time.perf_counter()
for r0 in range(0, n, panel):
    A[r0 : min(n, r0 + panel), :] = noise(np.arange(r0, min(n, r0 + panel), dtype=np.uint64))
pc._native._write_behind_flush_now()
print(f"A {8 * n * n / 1e9:.1f} GB made in {time.perf_counter() - t:.0f} s", flush=True)
p = np.random.default_rng(2026).permutation(n)
mask = np.random.default_rng(11).random(n) < 0.5
sel = np.flatnonzero(mask) if a.op == "mask" else p  # the result's rows: operand rows sel[i]
probe = np.random.default_rng(7).choice(len(sel), 16, replace=False)
time.sleep(5)
ewb = getattr(pc._native, "_explicit_write_bytes", lambda: 0)
d0, p0, e0 = psutil.disk_io_counters(), psutil.Process().io_counters(), ewb()
t0 = time.perf_counter()
R = A.T[p] if a.op == "transposed" else (A[p] if a.op == "rows" else A[mask])
t1 = time.perf_counter()
pc._native._write_behind_flush_now()
t2 = time.perf_counter()
d1, p1, e1 = psutil.disk_io_counters(), psutil.Process().io_counters(), ewb()
if a.op == "transposed":
    bad = sum(not np.array_equal(np.asarray(R[int(i)]), noise(cols, np.uint64(p[i]))[:, 0]) for i in probe)
else:
    bad = sum(not np.array_equal(np.asarray(R[int(i)]), noise(np.array([sel[i]], dtype=np.uint64))[0]) for i in probe)
GB = 1e9
res = {
    "op": a.op, "n": n, "result_GB": round(8 * n * len(sel) / GB, 2), "limit_GB": round(a.limit / GB, 2),
    "call_s": round(t1 - t0, 1), "flush_s": round(t2 - t1, 1), "seconds": round(t2 - t0, 1),
    "written_GB": round((d1.write_bytes - d0.write_bytes) / GB, 2),
    "read_GB": round((d1.read_bytes - d0.read_bytes) / GB, 2),
    "process_written_GB": round((p1.write_bytes - p0.write_bytes) / GB, 2),
    "process_write_calls": p1.write_count - p0.write_count,
    "explicit_written_GB": round((e1 - e0) / GB, 2),
    "check": "ok (16 rows)" if bad == 0 else f"WRONG: {bad} of 16 rows",
    "cpus": os.cpu_count(),
}
res["written_x_result"] = round(res["written_GB"] / res["result_GB"], 2)
print("RESULT " + json.dumps(res), flush=True)
rec = Run("gather_flush", None, settings={"n": n, "engine_limit_bytes": int(a.limit), "threads": os.cpu_count()})
rec.add(a.op, res["seconds"], group="gather_through_flush", params={"n": n},
        call_s=res["call_s"], flush_s=res["flush_s"], written_bytes=d1.write_bytes - d0.write_bytes,
        read_bytes=d1.read_bytes - d0.read_bytes, explicit_written_bytes=e1 - e0, result=res["check"])
rec.save()
sys.exit(0 if bad == 0 else 1)
