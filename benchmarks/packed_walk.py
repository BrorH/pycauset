"""Packed products and solves of a file past the memory: S @ v of a symmetric float64 S and
solve_triangular(T, b) of an upper triangular float64 T (the packed kernels: CpuMatvecPacked.cpp),
each walking its stored rows once (io::walk_of: by pieces past the memory, one piece otherwise).

    PYTHONPATH=<build>/python python benchmarks/packed_walk.py --n 16000 --dir DIR --label old|new

Run inside a memory limit smaller than the operand (a cgroup) for the past-the-memory rows, or
without one for the rows of a file that stays in the page cache. S and T (noise; T with 2 sqrt(n)
on its diagonal) are made once in DIR and kept; each operation drops its file's pages from the
cache first when --cold. Records the time, the bytes the process read (/proc/self/io) against the
operand's file, and a checksum of the result (equal on every build: the walks' pieces do not change
the sums).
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
    ap.add_argument("--n", type=int, default=16000)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--label", default="head")
    ap.add_argument("--cold", action="store_true", help="drop the operand's pages before each call")
    ap.add_argument("--repeat", type=int, default=3)
    add_arguments(ap)
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    pc.set_backing_dir(a.dir)
    n = a.n
    paths = {k: os.path.join(a.dir, f"{k}_{n}.pycauset") for k in ("S", "T")}
    if not all(os.path.exists(p) for p in paths.values()):
        u = np.random.default_rng(0).random((n, n)) - 0.5
        pc.save(pc.symmetric(u + u.T), paths["S"])
        u[np.diag_indices(n)] += 2 * np.sqrt(n)
        pc.save(pc.triu(pc.matrix(u)), paths["T"])
        del u
    S, T = pc.load(paths["S"]), pc.load(paths["T"])
    v = np.random.default_rng(1).random(n)
    run = Run("packed_walk", a, settings={"label": a.label, "n": n, "cold": a.cold,
                                          "bytes": {k: os.path.getsize(p) for k, p in paths.items()}})
    for name, key, f in [("S @ v", "S", lambda: S @ v),
                         ("solve_triangular(T, b)", "T", lambda: pc.solve_triangular(T, v)),
                         ("T.T @ v", "T", lambda: T.T @ v)]:
        size = os.path.getsize(paths[key])
        times, reads = [], []
        for _ in range(a.repeat):
            if a.cold:
                drop_cache(paths[key])
            r0, t0 = read_bytes(), time.perf_counter()
            x = np.asarray(f())
            times.append(time.perf_counter() - t0)
            reads.append(read_bytes() - r0)
        print(f"{name}: {min(times):.3f} s (of {', '.join(f'{t:.3f}' for t in times)}), read {min(reads) / size:.2f}x, "
              f"sum {float(x.sum())!r}", flush=True)
        run.add(name, times, group="packed", params={"n": n}, read_bytes=min(reads), reads=min(reads) / size,
                checksum=float(x.sum()))
    run.save()


if __name__ == "__main__":
    main()
