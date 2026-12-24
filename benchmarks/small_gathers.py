"""Gathers in RAM at small and medium sizes: flatten, A[p] (p a permutation), flip and flatnonzero
of a dense float64, a symmetric float64 and a bool matrix at n = 8, 64 and 1,024. At 64 a call is
microseconds of work, so a loop handed to the thread pool (a worker wakes ~25-35 us later) shows
as a 3-10x slowdown (PRs 587 / 597: a 64 x 64 flatten 3.6 us to 47); at 1,024 the pool pays.

    PYTHONPATH=<build>/python python benchmarks/small_gathers.py --label old|new

Each row's time is the best of 5 rounds of a batch of calls (about 2e5 elements a batch).
"""

from __future__ import annotations

import argparse
import time
import warnings

import pycauset as pc  # noqa: I001 (before NumPy)

import numpy as np  # noqa: E402
from benchdb import Run, add_arguments


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="head")
    ap.add_argument("--sizes", type=int, nargs="*", default=[8, 64, 1024])
    add_arguments(ap)
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(0)
    run = Run("small_gathers", a, settings={"label": a.label, "threads": pc.get_num_threads()})
    for n in a.sizes:
        x = rng.standard_normal((n, n))
        operands = {"dense": pc.matrix(x), "sym": pc.symmetric(pc.matrix(x + x.T)), "bits": pc.matrix(x > 0)}
        p = rng.permutation(n)
        for kind, A in operands.items():
            for op, f in (("flatten", lambda: A.flatten()), ("A[p]", lambda: A[p]),
                          ("flip", lambda: pc.flip(A, 0)), ("flatnonzero", lambda: pc.flatnonzero(A))):
                reps = max(3, int(2e5 / n**2))
                for _ in range(2):
                    f()
                times = []
                for _ in range(5):
                    t = time.perf_counter()
                    for _ in range(reps):
                        f()
                    times.append((time.perf_counter() - t) / reps)
                print(f"n = {n:>5} {kind:<5} {op:<11} {min(times) * 1e6:10.1f} us", flush=True)
                run.add(f"{kind} {op}", times, group="small_gathers", params={"n": n})
    run.save()


if __name__ == "__main__":
    main()
