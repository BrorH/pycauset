"""A + 1 (or A.copy(), or load_npy(mmap_mode=None) of A's .npy: --op) past the RAM or a limit:
time and the disk's bytes written (system-wide counters: a mapped file's
page writes are paging I/O, outside the process's counters), against the result's size.

    python add_bytes.py TREE --dir D --n 48000 [--limit BYTES] [--op add|copy|load_npy]  (cwd: anywhere)
Prints one RESULT line: seconds, GB written / result GB, GB read, and the process's own I/O counters
(its explicit writes; mapped page writes are not in them).
"""

import argparse
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("tree")
ap.add_argument("--dir", required=True)
ap.add_argument("--n", type=int, default=48000)
ap.add_argument("--op", choices=["add", "copy", "load_npy"], default="add")
ap.add_argument("--limit", type=float, default=0, help="pc.set_memory_limit (bytes), 0: none")
a = ap.parse_args()
sys.path.insert(0, os.path.join(os.path.abspath(a.tree), "python"))
import pycauset as pc  # noqa: E402

import numpy as np  # noqa: E402
import psutil  # noqa: E402

os.makedirs(a.dir, exist_ok=True)
pc.set_backing_dir(a.dir)
if a.limit:
    pc.set_memory_limit(int(a.limit))
n = a.n
A = pc.zeros((n, n), dtype=pc.float64)
panel = max(1, (128 << 20) // (8 * n))
cols = np.arange(n, dtype=np.uint64)
t = time.perf_counter()
for r0 in range(0, n, panel):
    rows = np.arange(r0, min(n, r0 + panel), dtype=np.uint64)[:, None]
    A[r0 : r0 + len(rows), :] = (
        ((rows * np.uint64(n) + cols) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)
    ) % np.uint64(1000)
pc._native._write_behind_flush_now()
print(f"A {8 * n * n / 1e9:.1f} GB made in {time.perf_counter() - t:.0f} s", flush=True)
npy = os.path.join(a.dir, "A.npy")
if a.op == "load_npy":
    pc.save_npy(A, npy)
    del A
    pc._native._write_behind_flush_now()
time.sleep(5)
ewb = getattr(pc._native, "_explicit_write_bytes", lambda: 0)
d0, p0, e0 = psutil.disk_io_counters(), psutil.Process().io_counters(), ewb()
t = time.perf_counter()
if a.op == "add":
    B = pc.materialize(A + 1)
elif a.op == "copy":
    B = A.copy()
else:
    B = pc.load_npy(npy, mmap_mode=None)
pc._native._write_behind_flush_now()
secs = time.perf_counter() - t
d1, p1, e1 = psutil.disk_io_counters(), psutil.Process().io_counters(), ewb()
res = {
    "op": a.op,
    "n": n,
    "result_GB": round(8 * n * n / 1e9, 2),
    "seconds": round(secs, 1),
    "written_GB": round((d1.write_bytes - d0.write_bytes) / 1e9, 2),
    "read_GB": round((d1.read_bytes - d0.read_bytes) / 1e9, 2),
    "process_written_GB": round((p1.write_bytes - p0.write_bytes) / 1e9, 2),
    "process_read_GB": round((p1.read_bytes - p0.read_bytes) / 1e9, 2),
    "explicit_written_GB": round((e1 - e0) / 1e9, 2),
    "limit_GB": round(a.limit / 1e9, 2),
}
res["written_x_result"] = round(res["written_GB"] / res["result_GB"], 2)
print("RESULT " + json.dumps(res), flush=True)
s = float(pc.sum(B[:: max(1, n // 97), :]))
print(f"(a sample sum of B: {s:.0f})")
