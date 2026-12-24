"""Order products after a causal set's bits are built (catalog 854): the dominance chart kept vs
the stored rows.

    python benchmarks/built_bits.py                 # n = 100,000 and 300,000, 2D
    python benchmarks/built_bits.py --n 1000000

A sprinkle's bits are built by `save(C)` (as in the PC's n = 10^6 run), then the Pauli-Jordan
real form P = C - C^T is multiplied by an n x 16 block (the block Krylov solver's product) and by
one vector, and `eigvals_skew(P, 10)` is timed whole, once per order route: `bits` reads the
stored rows in every product (the route every product took after a build before 2026-12-24:
4 h 13 min, 7.8 TB read at n = 10^6), `auto` keeps the relation's chart (Order Layer.md, "Built
bits keep the relation's shortcuts"). The values are the same, bit for bit (checked).
"""

from __future__ import annotations

import argparse
import os
import tempfile
import time
import warnings

import numpy as np

import pycauset as pc
from benchdb import Run, add_arguments


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, nargs="+", default=[100_000, 300_000])
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--no-eig", action="store_true", help="time the products only")
    add_arguments(ap)
    a = ap.parse_args()
    rec = Run("built_bits", a, settings={"repeat": a.repeat})
    warnings.simplefilter("ignore", pc.PyCausetPerformanceWarning)
    for n in a.n:
        c = pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=1)
        with tempfile.TemporaryDirectory() as d:
            pc.save(c.C, os.path.join(d, "c.pyc"))  # builds the bits
            assert not c.C._pending
            X = pc.matrix(np.random.default_rng(0).standard_normal((n, 16)))
            x = pc.vector(np.random.default_rng(1).standard_normal(n))
            got = {}
            for route in ("bits", "auto"):
                before = pc.set_order_route(route)
                try:
                    P = c.C - c.C.T
                    pc.matmul(P, X)  # (warm)
                    p = {"n": n, "route": route}
                    t = rec.time(lambda: pc.matmul(P, X), a.repeat, "block product n x 16", group="products", params=p)
                    v = rec.time(lambda: pc.matmul(P, x), a.repeat, "vector product", group="products", params=p)
                    got[route] = [np.asarray(pc.matmul(P, X)), np.asarray(pc.matmul(P, x))]
                    line = f"n={n:>9,} {route:>4}: block {min(t):8.3f} s  vector {min(v):8.3f} s"
                    if not a.no_eig:
                        e = rec.time(lambda: pc.eigvals_skew(P, 10), 1, "eigvals_skew k=10", group="eigen", params=p)
                        got[route].append(np.asarray(pc.eigvals_skew(P, 10)))
                        line += f"  eigvals_skew(P, 10) {e[0]:8.2f} s"
                    print(line, flush=True)
                finally:
                    pc.set_order_route(before)
            for u, w in zip(got["bits"], got["auto"]):
                assert np.array_equal(u, w), "the routes differ"
    rec.save()


if __name__ == "__main__":
    main()
