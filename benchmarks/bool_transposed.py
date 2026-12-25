"""Maps of a transposed bool dense matrix past the memory (catalog 780): B.T.astype(int8), square(B.T).

    PYTHONPATH=<build>/python python benchmarks/bool_transposed.py --n 60000 --dir DIR --label old|new

Run inside a memory limit smaller than B's bits plus the page cache a result needs (a cgroup), so
every pass over B's storage reads the disk. B (n x n bits, 30% set) is made once in DIR and kept;
its pages are dropped from the cache before each operation. Records the time and the bytes the
process read (/proc/self/io), each against B's size: a read of B's bits once is 1x.

    --ram: in memory instead (n = 20,000), narrow and wide results: astype float64 / int32 / int8
    and square of B.T, best of --repeat (PR 706's review: a route for every width).
"""

from __future__ import annotations

import argparse
import os
import time

import pycauset as pc  # noqa: I001 (before NumPy)

import numpy as np  # noqa: E402
from benchdb import Run, add_arguments


def read_bytes() -> int:
    with open("/proc/self/io") as f:
        return int(dict(line.split(": ") for line in f.read().splitlines())["read_bytes"])


def drop_cache(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--label", default="head")
    ap.add_argument("--timeout", type=float, default=600.0, help="(recorded as a lower bound past it)")
    ap.add_argument("--ram", action="store_true", help="in memory: astype float64 / int32 / int8, square")
    ap.add_argument("--repeat", type=int, default=5)
    add_arguments(ap)
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    pc.set_backing_dir(a.dir)
    path = os.path.join(a.dir, f"bits_{a.n}.pycauset")
    if not os.path.exists(path):
        B = pc.zeros((a.n, a.n), dtype="bool")
        rng = np.random.default_rng(0)
        for i0 in range(0, a.n, 2000):
            B[i0:i0 + 2000, :] = rng.random((min(2000, a.n - i0), a.n)) < 0.3
        pc.save(B, path)
        del B
    B = pc.load(path)
    size = os.path.getsize(path)
    run = Run("bool_transposed", a, settings={"label": a.label, "n": a.n, "bits_bytes": size, "ram": a.ram})
    if a.ram:
        for dt in ("float64", "int32", "int8", None):
            name = f"B.T.astype({dt})" if dt else "square(B.T)"
            f = (lambda d=dt: B.T.astype(d)) if dt else (lambda: pc.square(B.T))
            ts = run.time(lambda f=f: pc.materialize(f()), a.repeat, name, group="maps in memory", params={"n": a.n})
            print(f"{name}: best {min(ts) * 1e3:.0f} ms, {sorted(ts)[1] * 1e3:.0f}", flush=True)
        run.save()
        return
    for name, f in [("B.T.astype(int8)", lambda: B.T.astype("int8")), ("square(B.T)", lambda: pc.square(B.T))]:
        drop_cache(path)
        r0, t0 = read_bytes(), time.perf_counter()
        r = pc.materialize(f())
        dt, rd = time.perf_counter() - t0, read_bytes() - r0
        del r
        print(f"{name}: {dt:.1f} s, read {rd / 1e9:.2f} GB = {rd / size:.1f}x B's bits", flush=True)
        run.add(name, dt, group="maps", params={"n": a.n}, read_bytes=rd, reads=rd / size)
    run.save()


if __name__ == "__main__":
    main()
