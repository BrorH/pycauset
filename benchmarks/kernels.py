"""The engine's own kernels on causal-set workloads (the speed work of perf.md, P1-P18): one row
per workload, the best of --repeat wall-clock times, recorded in the database.

    python benchmarks/kernels.py                    # every row
    python benchmarks/kernels.py --only popcount    # the rows of one group (or several)

Groups (``--only``):

* ``popcount``: bit-count kernels: interval abundances (4D n = 40,000 bounded at 10; 2D n = 20,000
  all), a bit dot product (n = 10^8), bit x bit products (n = 4096), the bit count of a causal
  matrix (n = 40,000).
* ``products``: kron and outer of every kind of dtype, and the vector norms (``norm(axis=)``, the
  matrix 1-norm, a vector 3-norm), each beside NumPy's.
* ``lines``: sort and argsort along each axis (n = 2048, every kind of dtype), each beside NumPy's
  (argsort beside NumPy's stable one, the order PyCauset gives).
* ``sweep``: the dominance sweeps of 2D points (n = 10^5, 10^6): a 4-wide block-product pass,
  ``C @ x`` and the top-10 Pauli-Jordan eigenvalues.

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


def products_rows() -> None:
    # kron and outer (outer is kron of a column and a row) against NumPy's, every kind of dtype.
    for dt in ("bool", "uint8", "int16", "int64", "float32", "float64", "complex128"):
        v = (np.arange(1024) % 3).astype(dt)
        pv = pc.vector(v)
        row("products", "outer", lambda pv=pv: pc.outer(pv, pv), dtype=dt, n=1024, impl="pycauset")
        row("products", "outer", lambda v=v: np.outer(v, v), dtype=dt, n=1024, impl="numpy")
        a = (np.random.default_rng(3).random((48, 48)) * 3).astype(dt)
        pa = pc.matrix(a)
        row("products", "kron", lambda pa=pa: pc.kron(pa, pa), dtype=dt, n=48, impl="pycauset")
        row("products", "kron", lambda a=a: np.kron(a, a), dtype=dt, n=48, impl="numpy")
    rng = np.random.default_rng(4)
    a = rng.random((2048, 2048))
    pa = pc.matrix(a)
    for ordv in (1, 3):
        row("products", f"norm(ord={ordv}, axis=0)", lambda o=ordv: pc.norm(pa, o, axis=0), n=2048, impl="pycauset")
        row("products", f"norm(ord={ordv}, axis=0)", lambda o=ordv: np.linalg.norm(a, o, axis=0), n=2048,
            impl="numpy")
    row("products", "norm(ord=1) (matrix)", lambda: pc.norm(pa, 1), n=2048, impl="pycauset")
    row("products", "norm(ord=1) (matrix)", lambda: np.linalg.norm(a, 1), n=2048, impl="numpy")
    v = rng.random(10**6)
    pv = pc.vector(v)
    row("products", "norm(vector, ord=3)", lambda: pc.norm(pv, 3), n=10**6, impl="pycauset")
    row("products", "norm(vector, ord=3)", lambda: np.linalg.norm(v, 3), n=10**6, impl="numpy")


def lines_rows() -> None:
    rng = np.random.default_rng(5)
    for dt in ("bool", "int16", "int64", "float32", "float64", "complex128"):
        a = (rng.random((2048, 2048)) * 1000).astype(dt)
        pa = pc.matrix(a)
        for axis in (1, 0):
            row("lines", f"sort(axis={axis})", lambda pa=pa, ax=axis: pc.sort(pa, axis=ax), dtype=dt, n=2048,
                impl="pycauset")
            row("lines", f"sort(axis={axis})", lambda a=a, ax=axis: np.sort(a, axis=ax), dtype=dt, n=2048, impl="numpy")
            row("lines", f"argsort(axis={axis})", lambda pa=pa, ax=axis: pc.argsort(pa, axis=ax), dtype=dt, n=2048,
                impl="pycauset")
            row("lines", f"argsort(axis={axis})", lambda a=a, ax=axis: np.argsort(a, axis=ax, kind="stable"), dtype=dt,
                n=2048, impl="numpy")


GROUPS = {"popcount": popcount_rows, "sweep": sweep_rows, "products": products_rows, "lines": lines_rows}


def main() -> None:
    global REC, REPEAT
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=[], help="groups: " + " ".join(GROUPS))
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--threads", type=int, default=0, help="PyCauset's thread count (0: its default)")
    add_arguments(ap)
    args = ap.parse_args()
    REPEAT = args.repeat
    if args.threads:
        pc.set_num_threads(args.threads)  # the algorithm alone, beside NumPy's one-thread sorts
    REC = Run("kernels", args, settings={"repeat": args.repeat, "threads": args.threads or pc.get_num_threads()})
    for name, fn in GROUPS.items():
        if not args.only or name in args.only:
            fn()
    REC.save()


if __name__ == "__main__":
    main()
