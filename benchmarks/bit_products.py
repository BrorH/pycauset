"""Bit-matrix products with float vectors: the stored kernels of the order layer's products
family (documentation/internals/Order Layer.md; issue #8, exact sums).

    python benchmarks/bit_products.py                     # default sizes, d = 2 and 4
    python benchmarks/bit_products.py --n 4000 50000 --d 4 --repeat 7

For each causal matrix C (a sprinkle into the d-dimensional Minkowski diamond) and size n, the
best of --repeat wall-clock times of:

* ``C @ x`` and ``x @ C`` (a float64 vector),
* ``(C - C.T) @ x`` (the lazy closure),
* the block product of ``C - C.T`` with w = 4, 8, 16 vectors (the eigensolvers' product,
  ``_matrix_block_multiply``),
* ``C @ X`` with a float64 matrix X of w columns (one pass over the bits, catalog 485).

One JSON line per (d, n, product, w): compare two builds on one machine, nothing else running.
"""

from __future__ import annotations

import argparse
import json
import warnings

import pycauset as pc  # noqa: I001 (before NumPy)

from benchdb import Run, add_arguments

pc._native._set_derived_cache(False)
warnings.simplefilter("ignore")

import numpy as np  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[4000, 20000, 60000, 100000])
    ap.add_argument("--d", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--widths", type=int, nargs="+", default=[4, 8, 16])
    add_arguments(ap)
    args = ap.parse_args()
    rec = Run("bit_products", args, settings={"repeat": args.repeat})
    rng = np.random.default_rng(8)
    for d in args.d:
        st = pc.spacetime.MinkowskiDiamond(d)
        for n in args.n:
            C = st.sprinkle(n, seed=8).C
            x = pc.vector(rng.standard_normal(n))
            P = C - C.T
            rows = [
                ("C@x", 1, lambda: C @ x),
                ("x@C", 1, lambda: x @ C),
                ("(C-C.T)@x", 1, lambda: P @ x),
            ]
            for w in args.widths:
                X = rng.standard_normal((n, w))
                rows.append(("block(C-C.T)", w, lambda X=X: pc._native._matrix_block_multiply(P, X)))
                rows.append(("C@X", w, lambda PX=pc.matrix(X): C @ PX))
            for name, w, f in rows:
                f()  # warm: pages, pools
                t = min(rec.time(f, args.repeat, name, group="bits", params={"d": d, "n": n, "w": w}))
                print(json.dumps({"d": d, "n": n, "op": name, "w": w, "s": round(t, 6)}), flush=True)
    rec.save()


if __name__ == "__main__":
    main()
