"""The dense LAPACK entries against NumPy: det, solve, eigh, svd at chosen sizes (best or median of
repeats, each call on a fresh matrix so the derived-value cache answers nothing).

    python benchmarks/dense_linalg.py --ops det solve --n 1024 1500 3000 4096
    python benchmarks/dense_linalg.py --ops eigh svd --n 256 1024 2000
    python benchmarks/dense_linalg.py --ops eigvals_skew eig_skew --n 1000 2000 4000

Each benchmark records PyCauset's time (`<op>`) and NumPy's (`<op> numpy`) at the same n; the
ratio is in `extra_info.ratio` (PyCauset over NumPy: below 1 is faster). svd is of a 1.5n x n
matrix, reduced (full_matrices=False); eigh of a random symmetric one; eigvals_skew and eig_skew
(the whole spectrum) of a random antisymmetric one, against NumPy's eigvalsh / eigh of -iA; inv_sym
the inverse of a random symmetric matrix held as the symmetric class (the class kept: ?sytri);
expm_causal the matrix exponential of a 2D sprinkle's causal matrix (a strict triangle), against
scipy.linalg.expm of it dense.
"""
from __future__ import annotations

import argparse
import statistics
import time

import pycauset as pc  # noqa: I001 (before NumPy: its BLAS thread defaults must be set first)

import numpy as np  # noqa: E402
from benchdb import Run, add_arguments


def _calls(op: str, a: np.ndarray, rhs: np.ndarray):
    if op == "det":
        return (lambda m: pc.det(m)), (lambda: np.linalg.det(a))
    if op == "solve":
        return (lambda m: pc.solve(m, rhs)), (lambda: np.linalg.solve(a, rhs))
    if op == "eigh":
        return (lambda m: pc.eigh(m)), (lambda: np.linalg.eigh(a))
    if op == "svd":
        return (lambda m: pc.svd(m, full_matrices=False)), (lambda: np.linalg.svd(a, full_matrices=False))
    if op == "inv":
        return (lambda m: pc.inv(m)), (lambda: np.linalg.inv(a))
    if op == "inv_sym":  # the symmetric class (?sytri), against NumPy's general inverse
        return (lambda m: pc.inv(m)), (lambda: np.linalg.inv(a))
    if op == "eigvals_skew":
        return (lambda m: pc.eigvals_skew(m, len(a))), (lambda: np.linalg.eigvalsh(-1j * a))
    if op == "eig_skew":
        return (lambda m: pc.eig_skew(m, len(a))), (lambda: np.linalg.eigh(-1j * a))
    if op == "expm_causal":
        import scipy.linalg

        return (lambda m: pc.expm(m)), (lambda: scipy.linalg.expm(a))
    raise SystemExit(f"unknown op {op}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ops", nargs="*", default=["det", "solve", "eigh", "svd"])
    ap.add_argument("--n", type=int, nargs="*", default=[256, 1024, 2000])
    ap.add_argument("--repeat", type=int, default=0, help="0: 15 below n = 512, 7 to 2048, 4 above")
    add_arguments(ap)
    args = ap.parse_args()
    rec = Run("dense_linalg", args)
    pc.set_progress(False)
    rng = np.random.default_rng(0)
    print(f"{'op':>6} {'n':>6} {'pycauset s':>11} {'numpy s':>9} {'ratio':>6}")
    for n in args.n:
        r = args.repeat or (15 if n < 512 else 7 if n <= 2048 else 4)
        for op in args.ops:
            a = rng.standard_normal((n + n // 2, n) if op == "svd" else (n, n))
            if op in ("eigh", "inv_sym"):
                a = a + a.T
            elif op.endswith("_skew"):
                a = np.triu(a, 1) - np.triu(a, 1).T
            if op == "expm_causal":
                causal = [pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=s).C for s in range(r)]
                a = np.asarray(causal[0]).astype(np.float64)
            rhs = rng.standard_normal((n, 1))
            fp, fn = _calls(op, a, rhs)
            if op == "expm_causal":
                mats = causal
            else:
                mats = [pc.symmetric(a) if op == "inv_sym" else pc.matrix(a) for _ in range(r)]
            tp, tn = [], []
            for m in mats:
                t0 = time.perf_counter()
                fp(m)
                tp.append(time.perf_counter() - t0)
                t0 = time.perf_counter()
                fn()
                tn.append(time.perf_counter() - t0)
            del mats
            ratio = statistics.median(tp) / statistics.median(tn)
            print(f"{op:>6} {n:6d} {statistics.median(tp):11.5f} {statistics.median(tn):9.5f} {ratio:6.2f}", flush=True)
            rec.add(op, tp, group=op, params={"n": n}, ratio=ratio)
            rec.add(f"{op} numpy", tn, group=op, params={"n": n})
    rec.save()


if __name__ == "__main__":
    main()
