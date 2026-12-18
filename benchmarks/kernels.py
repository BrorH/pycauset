"""The engine's own kernels on causal-set workloads (the speed work of perf.md, P1-P18): one row
per workload, the best of --repeat wall-clock times, recorded in the database.

    python benchmarks/kernels.py                    # every row
    python benchmarks/kernels.py --only popcount    # the rows of one group (or several)

Groups (``--only``):

* ``popcount``: bit-count kernels: interval abundances (4D n = 40,000 bounded at 10; 2D n = 20,000
  all), a bit dot product (n = 10^8), bit x bit products (n = 4096), the bit count of a causal
  matrix (n = 40,000).
* ``sweep``: the dominance sweeps of 2D points (n = 10^5, 10^6): a 4-wide block-product pass,
  ``C @ x`` and the top-10 Pauli-Jordan eigenvalues.
* ``bitprod``: the bit block product on stored bits (4D n = 10^5, 2D n = 10^5 and 20,000):
  ``C - C.T`` at widths 4, 8, 16 and ``C`` at width 4.

Compare two builds on one machine with nothing else running:
``python benchmarks/benchdb.py compare OLD NEW``.
"""

from __future__ import annotations

import argparse
import json
import warnings

import pycauset as pc  # noqa: I001 (before NumPy)

from benchdb import Run, add_arguments

pc._native._set_derived_cache(False)  # time the computation, not a cached answer
warnings.simplefilter("ignore")

import numpy as np  # noqa: E402

REC: Run | None = None
REPEAT = 3


def row(group: str, name: str, fn, repeat: int | None = None, **params) -> None:
    fn()  # warm: pages, pools
    t = min(REC.time(fn, repeat or REPEAT, name, group=group, params=params))
    print(json.dumps({"group": group, "op": name, **params, "ms": round(t * 1e3, 3)}), flush=True)


def stored(d: int, n: int, seed: int):
    """A sprinkle as a causal set over stored bits (the bit kernels; a sprinkle keeps its points)."""
    return pc.causet(pc.spacetime.MinkowskiDiamond(d).sprinkle(n, seed=seed).C.copy(), validate=False)


def popcount_rows() -> None:
    d4 = stored(4, 40000, 1)
    row("popcount", "interval_abundances(10)", lambda: d4.interval_abundances(10), d=4, n=40000)
    d2 = stored(2, 20000, 1)
    row("popcount", "interval_abundances()", lambda: d2.interval_abundances(), d=2, n=20000)
    rng = np.random.default_rng(1)
    a, b = pc.vector(rng.random(10**8) < 0.5), pc.vector(rng.random(10**8) < 0.5)
    row("popcount", "bit dot", lambda: a @ b, n=10**8)
    A = pc.matrix(rng.random((4096, 4096)) < 0.5)
    B = pc.matrix(rng.random((4096, 4096)) < 0.5)
    row("popcount", "bit @ bit (int32)", lambda: pc.materialize(A @ B), n=4096)
    C4 = d4.C
    row("popcount", "C.sum() (bit count)", lambda: C4.sum(), d=4, n=40000)


def sweep_rows() -> None:
    # The chart's sweeps (2D from points): a block product pass, and the top-10 solve built on it.
    st = pc.spacetime.MinkowskiDiamond(2)
    rng = np.random.default_rng(2)
    for n in (10**5, 10**6):
        C = st.sprinkle(n, seed=2).C
        P = C - C.T
        X = rng.standard_normal((n, 4))
        row("sweep", "block(C-C.T) pass, w=4", lambda: pc._native._matrix_block_multiply(P, X), d=2, n=n)
        x = pc.vector(rng.standard_normal(n))
        row("sweep", "C @ x", lambda: C @ x, d=2, n=n)
        iD = 0.5j * (C - C.T)
        row("sweep", "eigvalsh(iD, k=10)", lambda: pc.eigvalsh(iD, k=10), repeat=1, d=2, n=n)


def bitprod_rows() -> None:
    # The bit block product (stored bits): the eigensolvers' pass, widths 4 / 8 / 16.
    rng = np.random.default_rng(3)
    for d, n in ((4, 100_000), (2, 100_000), (2, 20_000)):
        C = stored(d, n, 3).C
        P = C - C.T
        for w in (4, 8, 16):
            X = rng.standard_normal((n, w))
            row("bitprod", "block(C-C.T) bits", lambda: pc._native._matrix_block_multiply(P, X), d=d, n=n, w=w)
        X = rng.standard_normal((n, 4))
        row("bitprod", "C @ X bits", lambda: pc._native._matrix_block_multiply(C, X), d=d, n=n, w=4)


GROUPS = {"popcount": popcount_rows, "sweep": sweep_rows, "bitprod": bitprod_rows}


def main() -> None:
    global REC, REPEAT
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=[], help="groups: " + " ".join(GROUPS))
    ap.add_argument("--repeat", type=int, default=3)
    add_arguments(ap)
    args = ap.parse_args()
    REPEAT = args.repeat
    REC = Run("kernels", args, settings={"repeat": args.repeat})
    for name, fn in GROUPS.items():
        if not args.only or name in args.only:
            fn()
    REC.save()


if __name__ == "__main__":
    main()
