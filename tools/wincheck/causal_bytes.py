"""A causal set's causal matrix built past a memory limit: time and bytes written against the
result's size (the volume's counters: a mapped file's page writes are paging I/O, outside the
process's own counters, which are printed too).

    python causal_bytes.py TREE --dir D --n 200000 --p 0.001 --limit 1e9      (cwd: anywhere)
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
ap.add_argument("--n", type=int, default=200000)
ap.add_argument("--p", type=float, default=0.001)
ap.add_argument("--limit", type=float, default=1e9)
a = ap.parse_args()
sys.path.insert(0, os.path.join(os.path.abspath(a.tree), "python"))
import pycauset as pc  # noqa: E402

import psutil  # noqa: E402

os.makedirs(a.dir, exist_ok=True)
pc.set_backing_dir(a.dir)
pc.set_memory_limit(int(a.limit))
ewb = getattr(pc._native, "_explicit_write_bytes", lambda: 0)
result_gb = a.n * (a.n - 1) / 2 / 8 / 1e9
d0, p0, e0 = psutil.disk_io_counters(), psutil.Process().io_counters(), ewb()
t = time.perf_counter()
c = pc.synthetic.transitive_percolation(a.p, a.n, seed=1)
C = c.causal_matrix
x = C[0, 1]
pc._native._write_behind_flush_now()
secs = time.perf_counter() - t
d1, p1, e1 = psutil.disk_io_counters(), psutil.Process().io_counters(), ewb()
res = {
    "n": a.n,
    "p": a.p,
    "limit_GB": round(a.limit / 1e9, 2),
    "result_GB": round(result_gb, 2),
    "seconds": round(secs, 1),
    "written_GB": round((d1.write_bytes - d0.write_bytes) / 1e9, 2),
    "read_GB": round((d1.read_bytes - d0.read_bytes) / 1e9, 2),
    "process_written_GB": round((p1.write_bytes - p0.write_bytes) / 1e9, 2),
    "explicit_written_GB": round((e1 - e0) / 1e9, 2),
}
res["written_x_result"] = round(res["written_GB"] / res["result_GB"], 2)
print("RESULT " + json.dumps(res), flush=True)
print(f"(C[0, 1] = {x}; C is {type(C).__name__})")
