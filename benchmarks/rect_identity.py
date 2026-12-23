"""Products with a rectangular (scaled) identity, against the square one.

    python benchmarks/rect_identity.py
    python benchmarks/rect_identity.py --shape 20000 10000 --label new

`k * pc.identity((m, n))` holds no values; its product with a vector is a scaling of
min(m, n) entries. Times `I @ v` and `x @ I` for complex128 and float64 at `--shape` and the
square identity of the larger side, and `pc.sum(I)` (a reduction over the identity's values).
`--label` names the build measured (old / new) in the run's profile.
"""

from __future__ import annotations

import argparse

import pycauset as pc  # noqa: I001 (before NumPy: its BLAS thread defaults must be set first)

from benchdb import Run, add_arguments

pc._native._set_derived_cache(False)  # every call computes

import numpy as np  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", type=int, nargs=2, default=[20_000, 10_000])
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--label", default="", help="the build measured (old / new)")
    add_arguments(ap)
    a = ap.parse_args()
    rec = Run("rect_identity", a, settings={"label": a.label})
    m, n = a.shape
    print(f"{'shape':>14} {'dtype':>10} {'I @ v':>9} {'x @ I':>9} {'sum(I)':>9}")
    for shape in ((m, n), (max(m, n), max(m, n))):
        for dt in ("complex128", "float64"):
            identity = pc.identity(shape, dtype=dt) * 0.5
            v = pc.vector(np.ones(shape[1], dt))
            x = pc.vector(np.ones(shape[0], dt))
            params = {"m": shape[0], "n": shape[1], "dtype": dt}
            t1 = rec.time(lambda identity=identity, v=v: identity @ v, a.repeat, "I @ v", group="identity", params=params)
            t2 = rec.time(lambda identity=identity, x=x: x @ identity, a.repeat, "x @ I", group="identity", params=params)
            t3 = rec.time(lambda identity=identity: pc.sum(identity), a.repeat, "sum(I)", group="identity", params=params)
            print(f"{str(shape):>14} {dt:>10} {min(t1):9.4f} {min(t2):9.4f} {min(t3):9.4f}", flush=True)
    rec.save()


if __name__ == "__main__":
    main()
