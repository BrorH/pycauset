"""How much memory heavy calls leave the rest of the machine (benchmarks/guard.py, the engine's
reserves: documentation/internals/Memory and Data.md).

    python benchmarks/headroom.py                      # default sizes
    python benchmarks/headroom.py --causal-n 200000 --dense-n 20000 --limit 2G

Each case runs in its own process; this one samples the machine every 0.1 s meanwhile (a thread
in the case's process cannot: the engine may hold the GIL). Recorded per case: the wall time of
the call (seconds), and in extra_info the lowest available memory seen, the case's peak working
set and the system's disk writes during the call.

* ``C@X``: a causal matrix of n points of the 2-d Minkowski diamond times an n x 8 float64
  matrix (the call whose old route wrote a ~320 GB dense temporary at n = 200,000 and froze the
  PC on 2026-12-07 and 2026-12-19);
* ``A+A.T to a file``: a dense float64 n x n sum under a memory limit (`--limit`), so the
  result is a file and the write-behind keeps its written pages from filling the memory.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time

import psutil

from benchdb import Run, add_arguments

CASE = r"""
import json, sys, time, warnings
import pycauset as pc
import numpy as np
warnings.simplefilter("ignore")
case, n = sys.argv[1], int(sys.argv[2])
rng = np.random.default_rng(19)
if case == "C@X":
    C = pc.materialize(pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=19).C)
    X = pc.matrix(rng.standard_normal((n, 8)))
    f = lambda: pc.materialize(C @ X)
else:
    A = pc.matrix(rng.standard_normal((n, n)))
    f = lambda: pc.materialize(A + A.T)
print("READY", flush=True); sys.stdin.readline()
t0 = time.perf_counter(); R = f(); dt = time.perf_counter() - t0
print("DONE", json.dumps({"s": dt, "class": type(R).__name__}), flush=True)
"""


def run_case(case: str, n: int, env: dict) -> dict:
    p = subprocess.Popen([sys.executable, "-c", CASE, case, str(n)], env=env, text=True,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    assert p.stdout.readline().strip() == "READY", "the case did not start"
    ps = psutil.Process(p.pid)
    io0 = psutil.disk_io_counters()
    min_avail, peak_ws = psutil.virtual_memory().available, 0
    p.stdin.write("\n"); p.stdin.flush()
    line = []
    reader = threading.Thread(target=lambda: line.append(p.stdout.readline()), daemon=True)
    reader.start()
    while reader.is_alive():
        min_avail = min(min_avail, psutil.virtual_memory().available)
        try:
            peak_ws = max(peak_ws, ps.memory_info().rss)
        except psutil.Error:
            pass
        reader.join(0.1)
    io1 = psutil.disk_io_counters()
    p.wait()
    out = line[0] if line else ""
    if not out.startswith("DONE"):
        raise RuntimeError(f"{case} n={n} ended without a result (exit {p.returncode})")
    res = json.loads(out[4:])
    return {"s": res["s"], "result_class": res["class"], "min_available_gib": round(min_avail / 2**30, 2),
            "peak_ws_gib": round(peak_ws / 2**30, 2),
            "disk_write_gib": round((io1.write_bytes - io0.write_bytes) / 2**30, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--causal-n", type=int, nargs="*", default=[20000, 200000])
    ap.add_argument("--dense-n", type=int, nargs="*", default=[16000])
    ap.add_argument("--limit", default="2G", help="PYCAUSET_MEMORY_LIMIT for the file-backed sum")
    add_arguments(ap)
    a = ap.parse_args()
    rec = Run("headroom", a, settings={"limit": a.limit})
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [os.path.join(os.path.dirname(__file__), "..", "python"),
                                                                    os.environ.get("PYTHONPATH")])))
    jobs = [("C@X", n, env) for n in a.causal_n] + [("A+A.T to a file", n, dict(env, PYCAUSET_MEMORY_LIMIT=a.limit))
                                                   for n in a.dense_n]
    for case, n, e in jobs:
        r = run_case("C@X" if case == "C@X" else "sum", n, e)
        print(json.dumps({"case": case, "n": n, **r}), flush=True)
        rec.add(case, r.pop("s"), params={"n": n}, **r)
        time.sleep(5)  # let the machine settle between cases
    rec.save()


if __name__ == "__main__":
    main()
