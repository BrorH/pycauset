"""Cholesky of a dense SPD matrix at n, three calls, optionally under a memory limit and a slab size.

    PYTHONPATH=<build>/python python benchmarks/cholesky_room.py N LABEL SLAB_MB [LIMIT_MB]

The gate's bisect of 23 December (PR 418): SLAB_MB 24 and LIMIT_MB 600 put the panels on the
budgeted route; 0 keeps the default. LABEL names the build measured (kept in the profile).
"""

import os
import sys
import time

import pycauset as pc  # noqa: I001 (before NumPy)

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchdb import Run  # noqa: E402


def main() -> None:
    n, label, slab = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    lim = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    if slab:
        pc._native._set_slab_bytes(slab << 20)
    if lim:
        pc.set_memory_limit(lim << 20)
    pc._native._set_derived_cache(False)
    rng = np.random.default_rng(1)
    g = rng.standard_normal((n, n))
    S = pc.matrix(g @ g.T / n + np.eye(n))
    del g
    ts = []
    for _ in range(3):
        t = time.perf_counter()
        L = pc.cholesky(S)
        ts.append(time.perf_counter() - t)
        del L
    settings = {"build": label, "slab_mb": slab or "default", "n": n, "memory_limit_mb": lim or "none"}
    run = Run("chol_gate", profile="chol-bisect", settings=settings)
    params = {"n": n, "slab_mb": slab or "default", "limit_mb": lim or "none"}
    run.add("cholesky", ts, group="linalg", params=params, build=label)
    run.save()
    print(label, slab, " ".join(f"{x:.2f}" for x in ts), flush=True)


if __name__ == "__main__":
    main()
