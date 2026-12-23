"""Dense linear algebra at n = 6000 under a memory limit and a slab size, three calls per operation.

    PYTHONPATH=<build>/python python benchmarks/linalg_room.py LABEL LIMIT_MB SLAB_MB OP [OP ...]

OP is cholesky, solve, lu, slogdet, inv or eigvalsh (eigvalsh at n = 2500). Run one OP per process
when the limit is tight: an operation's result and the factors it leaves count against the limit
for the next. LIMIT_MB / SLAB_MB 0 keep the defaults. LABEL names the build measured (kept in the
profile). The slowdown watch of 23 December ran 600 MB / 24 MB slabs (solve, lu and inv refuse
there, in every build: use 800 MB for them).
"""

import os
import sys
import time

import pycauset as pc  # noqa: I001 (before NumPy)

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchdb import Run  # noqa: E402

N = 6000
N_EIG = 2500


def main() -> None:
    label, lim, slab, ops = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
    if slab:
        pc._native._set_slab_bytes(slab << 20)
    if lim:
        pc.set_memory_limit(lim << 20)
    pc._native._set_derived_cache(False)
    rng = np.random.default_rng(1)
    g = rng.standard_normal((N, N))
    S = pc.matrix(g @ g.T / N + np.eye(N))
    del g
    b = pc.vector(rng.standard_normal(N))
    H = None
    if "eigvalsh" in ops:
        h = rng.standard_normal((N_EIG, N_EIG))
        H = pc.matrix(h + h.T)
        del h
    M = pc.materialize
    cases = {
        "cholesky": lambda: M(pc.cholesky(S)),
        "solve": lambda: M(pc.solve(S, b)),
        "lu": lambda: pc.lu(S),
        "slogdet": lambda: pc.slogdet(S),
        "inv": lambda: M(pc.inv(S)),
        "eigvalsh": lambda: M(pc.eigvalsh(H)),
    }
    settings = {"build": label, "slab_mb": slab or "default", "memory_limit_mb": lim or "none"}
    run = Run("linalg_room", profile="linalg-room", settings=settings)
    out = []
    for op in ops:
        ts = []
        for _ in range(3):
            t = time.perf_counter()
            r = cases[op]()
            ts.append(time.perf_counter() - t)
            del r
        params = {"n": N_EIG if op == "eigvalsh" else N, "limit_mb": lim or "none", "slab_mb": slab or "default"}
        run.add(op, ts, group="linalg", params=params, build=label)
        out.append(f"{op}={min(ts):.2f}")
    run.save()
    print(label, lim, slab, " ".join(out), flush=True)


if __name__ == "__main__":
    main()
