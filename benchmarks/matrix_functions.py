"""pc.expm / pc.sqrtm / pc.logm against scipy.linalg's (ops B17).

    python benchmarks/matrix_functions.py                 # n = 500 and 1000
    python benchmarks/matrix_functions.py --n 200 --repeat 5

Float64 operands: a dense matrix (eigenvalues around 2, so sqrtm and logm are real) and a
symmetric positive definite one, a `SymmetricMatrix` for PyCauset (its eigh route) and the same
values as an ndarray for SciPy (which has no symmetric route). Each row prints the best of
`--repeat` wall-clock runs and scipy / pycauset (above 1: PyCauset is faster). Inputs are made
outside the timed calls; the derived-value cache is off (eigh would be cached).
"""

from __future__ import annotations

import argparse
import warnings

import pycauset as pc

from benchdb import Run, add_arguments

pc._native._set_derived_cache(False)

import numpy as np  # noqa: E402
import scipy.linalg as sl  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, nargs="+", default=[500, 1000])
    ap.add_argument("--repeat", type=int, default=3)
    add_arguments(ap)
    a = ap.parse_args()
    rec = Run("matrix_functions", a, settings={"repeat": a.repeat})
    warnings.simplefilter("ignore")
    print(f"{'function':8} {'operand':10} {'n':>5} {'pycauset s':>11} {'scipy s':>9} {'scipy/pc':>9}")
    for n in a.n:
        rng = np.random.default_rng(n)
        dense = rng.standard_normal((n, n)) / np.sqrt(n) + 2 * np.eye(n)
        x = rng.standard_normal((n, n)) / np.sqrt(n)
        spd = x @ x.T + np.eye(n)
        operands = {"dense": (pc.matrix(dense), dense), "symmetric": (pc.symmetric(spd), spd)}
        for fn in ("expm", "sqrtm", "logm"):
            for kind, (pm, nm) in operands.items():
                params = {"op": fn, "operand": kind, "n": n}
                tp = min(rec.time(lambda: pc.to_numpy(getattr(pc, fn)(pm), allow_huge=True), a.repeat, fn,
                                  group=f"{fn}-{kind}", params={**params, "impl": "pycauset"}))
                ts = min(rec.time(lambda: getattr(sl, fn)(nm), a.repeat, fn, group=f"{fn}-{kind}",
                                  params={**params, "impl": "scipy"}))
                print(f"{fn:8} {kind:10} {n:5d} {tp:11.3f} {ts:9.3f} {ts / tp:9.2f}", flush=True)
    path = rec.save()
    if path:
        print(f"recorded: {path}")


if __name__ == "__main__":
    main()
