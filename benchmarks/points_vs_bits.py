"""Points or bits: the cost of a sprinkled causal set's products from its points against its
stored causal matrix (review/features/POINTS_VS_BITS.md has the results and what they mean).

    python benchmarks/points_vs_bits.py                       # in RAM: d = 2, 3, 4
    python benchmarks/points_vs_bits.py --d 4 --n 300000 --cold   # one size, the stored pass
                                                                   # also after dropping the page
                                                                   # cache (Linux, root)

For each dimension `--d` and size `--n` it sprinkles a Minkowski diamond (the time includes
writing the bits, to a file above the memory threshold) and times one 4-wide block product of
C - C^T (the eigensolvers' operator) from the stored bits and from the points, and of C alone from
the points. One JSON line per size.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import pycauset as pc
from pycauset import _pycauset as _native

import numpy as np


def best(f, repeat: int) -> float:
    t = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        f()
        t = min(t, time.perf_counter() - t0)
    return t


def drop_page_cache() -> None:
    os.sync()
    with open("/proc/sys/vm/drop_caches", "w") as f:
        f.write("3\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--n", type=int, nargs="+", default=[20000, 50000, 100000])
    ap.add_argument("--cold", action="store_true", help="also time the stored pass from a cold page cache")
    ap.add_argument("--eig", action="store_true", help="also time the top 10 eigenvalues from the stored bits")
    a = ap.parse_args()
    for d in a.d:
        for n in a.n:
            t0 = time.perf_counter()
            c = pc.causet(n=n, spacetime=pc.spacetime.MinkowskiDiamond(d), seed=1)
            row = {"d": d, "n": n, "sprinkle_s": time.perf_counter() - t0, "bits_bytes": n * n / 16,
                   "relation_fraction": float(c.relation_fraction())}
            x = c.coordinates(force=True)
            op = _native._LightConeOrder2D(x[:, 0], x[:, 1]) if d == 2 else _native._MinkowskiPointsOrder(x)
            X = np.random.default_rng(0).standard_normal((n, 4))
            D = c.C - c.C.T
            row["stored_pass_s"] = best(lambda: _native._matrix_block_multiply(D, X), 3)
            if a.cold:
                drop_page_cache()
                row["stored_pass_cold_s"] = best(lambda: _native._matrix_block_multiply(D, X), 1)
            if a.eig:
                if a.cold:
                    drop_page_cache()
                row["stored_eig10_s"] = best(lambda: pc.eigvals(D, k=10), 1)
            slow = d > 2 and n >= 100000
            row["points_pass_s"] = best(lambda: op.multiply(X, "antisymmetric"), 1 if slow else 3)
            row["points_pass_C_s"] = best(lambda: op.multiply(X, "causal"), 1 if slow else 3)
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
