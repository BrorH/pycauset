"""A cold matrix-vector product of a file past the memory, two builds in turns (Linux).

    python benchmarks/matvec_cold.py --builds base=/tmp/oldpy head=python --n 7000 --dir /tmp/fm [--rounds 3]

Saves a random float64 n x n matrix to DIR (once), then for each round and build runs a fresh
process that loads it, sets the memory limit to the process's own memory plus `--room-mb` (the
file does not fit), drops the file's cached pages (posix_fadvise DONTNEED) and times one A @ v.
Records the wall time, the device's bytes read (/proc/self/io) and whether the result is NumPy's
bits (`a @ v` of the same values, saved with the file). The builds alternate within a round.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from benchdb import Run, add_arguments

MAKE = r"""
import sys, numpy as np, pycauset as pc
n, path = int(sys.argv[1]), sys.argv[2]
a = np.random.default_rng(1).standard_normal((n, n))
pc.save(pc.matrix(a), path)
np.save(path + ".ref.npy", a @ np.ones(n))
"""

CHILD = r"""
import json, os, sys, time, numpy as np, pycauset as pc
native = pc._native
path, room = sys.argv[1], int(sys.argv[2])
A = pc.load(path)
pc.set_memory_limit(native._memory_pressure()["process_private"] + room * (1 << 20))
fd = os.open(path, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
def device():
    return int([l for l in open("/proc/self/io") if l.startswith("read_bytes")][0].split()[1])
x = pc.vector([1.0] * A.shape[1])
b = device(); t = time.perf_counter(); y = A @ x; t = time.perf_counter() - t
print(json.dumps(dict(s=t, read=device() - b, bits=bool(np.array_equal(np.asarray(y), np.load(path + ".ref.npy"))))))
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--builds", nargs="+", required=True, help="name=PYTHONPATH of each build")
    ap.add_argument("--n", type=int, default=7000)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--room-mb", type=int, default=100)
    add_arguments(ap)
    args = ap.parse_args()
    builds = dict(b.split("=", 1) for b in args.builds)
    path = Path(args.dir) / f"matvec_cold_{args.n}.pycauset"
    first = next(iter(builds.values()))
    if not path.exists():
        subprocess.run([sys.executable, "-c", MAKE, str(args.n), str(path)], check=True,
                       env={**os.environ, "PYTHONPATH": first})
    samples: dict[str, list[dict]] = {name: [] for name in builds}
    for _ in range(args.rounds):
        for name, pp in builds.items():
            r = subprocess.run([sys.executable, "-c", CHILD, str(path), str(args.room_mb)], check=True,
                               capture_output=True, text=True, env={**os.environ, "PYTHONPATH": pp})
            m = json.loads(r.stdout.strip().splitlines()[-1])
            samples[name].append(m)
            print(name, json.dumps(m), flush=True)
    run = Run("matvec_cold", args, settings={"room_mb": args.room_mb})
    for name, ms in samples.items():
        params = {"build": name, "n": args.n, "mb": path.stat().st_size >> 20}
        run.add("A@v cold", [m["s"] for m in ms], group="matvec", params=params,
                device_mb=max(m["read"] for m in ms) / (1 << 20), numpy_bits=all(m["bits"] for m in ms))
    print(run.save())


if __name__ == "__main__":
    main()
