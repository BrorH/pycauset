"""Moving a few points of a sprinkled set whose bits are built, past a memory limit: the time and
the disk's bytes written for the rewritten causal matrix (the volume's counters, the process's and
the explicit route's), and its rows checked against the diamond's pair test on the new points.

    python moved_bytes.py TREE --dir D --n 100000 --limit 4e8 --moves 5      (cwd: anywhere)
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
ap.add_argument("--n", type=int, default=100000)
ap.add_argument("--limit", type=float, default=4e8)
ap.add_argument("--moves", type=int, default=5)
a = ap.parse_args()
sys.path.insert(0, os.path.join(os.path.abspath(a.tree), "python"))
import pycauset as pc  # noqa: E402
from pycauset._internal.context import native  # noqa: E402
from pycauset.spacetime import MinkowskiDiamond  # noqa: E402

import numpy as np  # noqa: E402
import psutil  # noqa: E402

os.makedirs(a.dir, exist_ok=True)
pc.set_backing_dir(a.dir)
pc.set_memory_limit(int(a.limit))
n = a.n
c = MinkowskiDiamond(2).sprinkle(n, seed=1)
native._build_bits(c.C)
native._write_behind_flush_now()
X0 = np.array(c.coordinates())
rng = np.random.default_rng(1)
idx = np.sort(rng.choice(np.arange(1, n - 1), size=a.moves, replace=False))
new = X0.copy()
for i in idx:  # inside the diamond and between the neighbours' times (the labels stay)
    lo, hi = new[i - 1, 0], new[i + 1, 0]
    for _ in range(1000):
        p = new[i] + rng.normal(scale=0.05, size=2)
        p[0] = rng.uniform(lo, hi)
        if abs(p[1]) < min(p[0], 1 - p[0]):
            new[i] = p
            break
time.sleep(3)
ewb = native._explicit_write_bytes
d0, p0, e0 = psutil.disk_io_counters(), psutil.Process().io_counters(), ewb()
t = time.perf_counter()
X = c.coordinates()
X[idx] = new[idx]
c.C[0, 1]
native._write_behind_flush_now()
secs = time.perf_counter() - t
d1, p1, e1 = psutil.disk_io_counters(), psutil.Process().io_counters(), ewb()
# Check: the moved rows and columns and 40 other rows against the pair test on the new points.
rows = sorted(set(idx.tolist()) | set(rng.choice(n, 40, replace=False).tolist()))
bad = 0
for i in rows:
    got = pc.to_numpy(c.C[int(i)]).astype(bool)
    dt = new[:, 0] - new[i, 0]
    want = (dt > 0) & (dt * dt > (new[:, 1] - new[i, 1]) ** 2)
    want[: i + 1] = False
    bad += int((got != want).sum())
for j in idx:
    got = pc.to_numpy(c.C[:, int(j)]).astype(bool)
    dt = new[j, 0] - new[:, 0]
    want = (dt > 0) & (dt * dt > (new[j, 1] - new[:, 1]) ** 2)
    want[j:] = False
    bad += int((got != want).sum())
result_gb = n * (n - 1) / 2 / 8 / 1e9
res = {
    "n": n,
    "moves": a.moves,
    "limit_GB": round(a.limit / 1e9, 2),
    "bits_GB": round(result_gb, 3),
    "seconds": round(secs, 2),
    "written_GB": round((d1.write_bytes - d0.write_bytes) / 1e9, 3),
    "read_GB": round((d1.read_bytes - d0.read_bytes) / 1e9, 3),
    "process_written_GB": round((p1.write_bytes - p0.write_bytes) / 1e9, 3),
    "explicit_written_GB": round((e1 - e0) / 1e9, 3),
    "rows_checked": len(rows) + len(idx),
    "wrong": bad,
}
res["written_x_bits"] = round(res["written_GB"] / result_gb, 2)
print("RESULT " + json.dumps(res), flush=True)
sys.exit(1 if bad else 0)
