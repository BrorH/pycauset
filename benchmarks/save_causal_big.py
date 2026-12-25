"""save(C) of a big 2D causal set, then load + sum: time and machine-wide device bytes (catalog 853).

    PYTHONPATH=<build>/python python benchmarks/save_causal_big.py --n 1000000 --dir C:/scratch/big --build r2

The device counters are machine-wide (psutil.disk_io_counters): run it on an idle machine.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pycauset as pc  # noqa: E402

from benchdb import Run, add_arguments  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--build", default="", help="a label for the build measured (its pycauset path is recorded too)")
    add_arguments(ap)
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    os.chdir(a.dir)
    rec = Run("save_causal_big", a, settings={"n": a.n, "build": a.build, "pycauset": pc.__file__})
    out = f"C_{a.n}.pycauset"
    c = pc.spacetime.MinkowskiDiamond(2).sprinkle(a.n, seed=1)
    steps = [
        ("sprinkle(N).C", lambda: c.C),
        ("save(C)", lambda: pc.save(c.C, out)),
        ("sum(load(C))", lambda: pc.sum(pc.load(out))),
    ]
    for name, fn in steps:
        print(f">>> {name}", flush=True)
        d0 = psutil.disk_io_counters()
        t = time.perf_counter()
        v = fn()
        dt = time.perf_counter() - t
        d1 = psutil.disk_io_counters()
        r, w = d1.read_bytes - d0.read_bytes, d1.write_bytes - d0.write_bytes
        print(
            f"{name:16} {dt:8.1f} s  device read {r / 1e9:7.1f} GB  written {w / 1e9:7.1f} GB  {repr(v)[:60]}",
            flush=True,
        )
        rec.add(name, dt, group="save_causal_big", params={"n": a.n}, device_read_bytes=r, device_written_bytes=w)
        rec.save()
    os.remove(out)


if __name__ == "__main__":
    main()
