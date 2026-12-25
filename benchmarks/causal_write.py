"""A causal matrix built past the memory limit: wall time and the disk's bytes written and read
against the result's size, for one or more source trees in turns (old vs new).

    python benchmarks/causal_write.py --trees OLD NEW --labels r2 head --n 120000 --limit 4e8 --dir D

Each build is a fresh process per tree and round: `pc.synthetic.transitive_percolation(p, n)` (its
rows built by the closure from the last up, ORing rows above: order/families/Closure.cpp), its
causal matrix stored (C[0, 1]) and the write-behind flushed. Bytes come from
psutil.disk_io_counters (a mapped file's page writes are paging I/O, which the process's own
counters leave out), so run it on an otherwise idle machine. Recorded in benchmarks/db (suite
causal_write).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

from benchdb import Run, add_arguments

CASE = r"""
import json, sys, time
sys.path.insert(0, sys.argv[1])
import pycauset as pc
import psutil
pc.set_backing_dir(sys.argv[2])
pc.set_memory_limit(int(float(sys.argv[3])))
n, p = int(sys.argv[4]), float(sys.argv[5])
ewb = getattr(pc._native, "_explicit_write_bytes", lambda: 0)
d0, e0 = psutil.disk_io_counters(), ewb()
t = time.perf_counter()
c = pc.synthetic.transitive_percolation(p, n, seed=1)
C = c.causal_matrix
C[0, 1]
pc._native._write_behind_flush_now()
s = time.perf_counter() - t
d1 = psutil.disk_io_counters()
print(json.dumps({"s": s, "written": d1.write_bytes - d0.write_bytes, "read": d1.read_bytes - d0.read_bytes,
                  "explicit": ewb() - e0}), flush=True)
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trees", nargs="+", required=True, help="source trees (their python/ is imported)")
    ap.add_argument("--labels", nargs="+", help="a name per tree (default: the trees' names)")
    ap.add_argument("--n", type=int, nargs="+", default=[120000])
    ap.add_argument("--p", type=float, default=0.001)
    ap.add_argument("--limit", type=float, nargs="+", default=[4e8], help="the memory limit per n (bytes)")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--dir", required=True, help="the backing directory")
    add_arguments(ap)
    a = ap.parse_args()
    labels = a.labels or [os.path.basename(os.path.abspath(t)) for t in a.trees]
    run = Run("causal_write", a)
    os.makedirs(a.dir, exist_ok=True)
    for n, limit in zip(a.n, a.limit * len(a.n) if len(a.limit) == 1 else a.limit):
        result = n * (n - 1) / 16
        recs = {lab: [] for lab in labels}
        for _ in range(a.rounds):
            for tree, lab in zip(a.trees, labels):
                py = os.path.join(os.path.abspath(tree), "python")
                out = subprocess.run([sys.executable, "-c", CASE, py, a.dir, str(limit), str(n), str(a.p)],
                                     capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
                r = json.loads(out)
                r["written_x_result"] = round(r["written"] / result, 3)
                print(lab, n, json.dumps(r), flush=True)
                recs[lab].append(r)
        for lab, rs in recs.items():
            run.add("percolation causal matrix", [r["s"] for r in rs], group=lab,
                    params={"tree": lab, "n": n, "limit_bytes": int(limit)}, result_bytes=int(result),
                    disk_written_bytes=[r["written"] for r in rs], disk_read_bytes=[r["read"] for r in rs],
                    explicit_written_bytes=[r["explicit"] for r in rs],
                    written_x_result=[r["written_x_result"] for r in rs])
    path = run.save()
    if path:
        print("recorded", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
