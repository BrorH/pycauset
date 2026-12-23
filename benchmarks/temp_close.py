"""How fast a large written temporary goes, and its disk space with it (documentation/internals/
Memory and Data.md: temporaries are deleted at once, and closed on a thread of their own).

    python benchmarks/temp_close.py [--gib 1 4 8] [--dir DIR]

Each size runs in its own process: a dense float64 result in a file (pc.zeros, then fill: every
page written), then one of
* ``del``: `del` of it, then the process waits until the volume's free space is back;
* ``kill``: the process is killed (SIGKILL / TerminateProcess) with the result alive, and this
  process waits until the free space is back.
Recorded per case: the seconds from `del` (or the kill) until the space is back, and in
extra_info the time `del` itself took and the system's disk writes meanwhile (bytes: the file's
pages written out for nothing on Windows while temporaries were deleted with POSIX semantics).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

import psutil
from benchdb import Run, add_arguments

CASE = r"""
import json, sys, time, warnings
import pycauset as pc
warnings.simplefilter("ignore")
pc.set_backing_dir(sys.argv[1])
n = int(sys.argv[2])
pc._native._set_thread_placement(0)
Z = pc.zeros((n, n))
Z.fill(1.5)
print("READY", flush=True)
if sys.argv[3] == "kill":
    time.sleep(3600)
t = time.perf_counter()
del Z
print(json.dumps({"del_s": time.perf_counter() - t}), flush=True)
sys.stdin.readline()
"""


def wait_back(d, free0, need, cap=600.0):
    t0 = time.perf_counter()
    while shutil.disk_usage(d).free < free0 - need and time.perf_counter() - t0 < cap:
        time.sleep(0.02)
    return time.perf_counter() - t0 if shutil.disk_usage(d).free >= free0 - need else math.nan


def one(d, gib, how):
    n = int(math.sqrt(gib * 2**30 / 8))
    size = n * n * 8
    free0 = shutil.disk_usage(d).free
    env = dict(os.environ)
    p = subprocess.Popen([sys.executable, "-c", CASE, d, str(n), how], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True, env=env)
    assert p.stdout.readline().strip() == "READY"
    w0 = psutil.disk_io_counters().write_bytes
    t0 = time.perf_counter()
    info = {}
    if how == "kill":
        p.kill()
        p.wait()
    else:
        info = json.loads(p.stdout.readline())
    back = wait_back(d, free0, size // 50)
    if how != "kill":
        back = time.perf_counter() - t0 if not math.isnan(back) else back
        p.stdin.write("\n")
        p.stdin.flush()
        p.wait()
    written = psutil.disk_io_counters().write_bytes - w0
    rec = {"case": how, "gib": round(size / 2**30, 2), "space_back_s": round(back, 3),
           "del_s": round(info.get("del_s", math.nan), 3), "disk_written_bytes": written}
    print(json.dumps(rec), flush=True)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gib", type=float, nargs="+", default=[1, 4, 8])
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--dir", default=None, help="the backing directory (default: a new one under TEMP)")
    add_arguments(ap)
    a = ap.parse_args()
    run = Run("temp_close", a)
    d = a.dir or tempfile.mkdtemp(prefix="temp_close_")
    os.makedirs(d, exist_ok=True)
    for gib in a.gib:
        for how in ("del", "kill"):
            recs = [one(d, gib, how) for _ in range(a.repeat)]
            run.add(f"{how}: space back", [r["space_back_s"] for r in recs], group=how, params={"gib": gib},
                    del_s=[r["del_s"] for r in recs], disk_written_bytes=[r["disk_written_bytes"] for r in recs])
    path = run.save()
    if path:
        print("recorded", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
