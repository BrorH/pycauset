"""Load of a file saved with derived values, and the first use of one, recorded in the database.

    python benchmarks/load_derived.py                 # a 2 GB float64 file (16384 x 16384)
    python benchmarks/load_derived.py --n 8192 --repeat 5

The file is written once (its 1-norm computed first, so it is saved with it). Each sample runs in
a fresh process: `load` (the time to an object), then the first `norm(A, 1)` (a saved value: the
check of the payload against its checksum, wherever it runs, then the hit). E6e moved that check
from load to the first use: the sum of the two is the same read, load alone is not.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchdb import Run, add_arguments

CHILD = """
import sys, time, json
import pycauset as pc
t0 = time.perf_counter(); A = pc.load(sys.argv[1]); t1 = time.perf_counter()
hits = pc._native._derived_cache_stats()[0]
v = pc.norm(A, 1); t2 = time.perf_counter()
print(json.dumps({"load": t1 - t0, "first_use": t2 - t1, "hit": pc._native._derived_cache_stats()[0] - hits}))
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=16384)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--dir", default=tempfile.gettempdir())
    add_arguments(ap)
    a = ap.parse_args()
    path = Path(a.dir) / f"load_derived_{a.n}.pycauset"
    if not path.exists():
        subprocess.run([sys.executable, "-c", "import sys, numpy as np, pycauset as pc\n"
                        "n = int(sys.argv[1]); A = pc.matrix(np.random.default_rng(0).random((n, n)))\n"
                        "pc.norm(A, 1); pc.save(A, sys.argv[2])", str(a.n), str(path)], check=True)
    rec = Run("load_derived", a, settings={"file_bytes": path.stat().st_size, "n": a.n})
    samples: dict[str, list[float]] = {"load": [], "first_use": []}
    for _ in range(a.repeat):
        out = subprocess.run([sys.executable, "-c", CHILD, str(path)], check=True, capture_output=True, text=True)
        m = json.loads(out.stdout.strip().splitlines()[-1])
        assert m["hit"] == 1, m  # the saved value served
        for k in samples:
            samples[k].append(m[k])
    for k, s in samples.items():
        rec.add(k, s, group="load_derived", params={"n": a.n})
        print(f"{k}: median {sorted(s)[len(s) // 2]:.4f} s over {len(s)}")
    rec.save()


if __name__ == "__main__":
    main()
