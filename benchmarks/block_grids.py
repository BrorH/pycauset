"""Block matrices: the workloads their block structure speeds up (math/BlockOps.hpp), each timed on
the grid and, for the reference, on the assembled matrix (`<op> assembled`, the same values as a
plain DenseMatrix or causal matrix: what a grid costs without block routes).

    python benchmarks/block_grids.py --n 1500
    python benchmarks/block_grids.py --n 3000 --ops det inv matmul eigvalsh_k

Leaves are n x n (two diagonal blocks, so the grid is 2n x 2n):
* det, slogdet, solve (one right-hand side), inv, eigvals: a block upper triangle [[A, X], [0, B]];
* matmul: G @ G of a block-diagonal [[A, 0], [0, B]];
* eigvalsh_k: the 4 largest of a symmetric block-diagonal [[S, 0], [0, T]];
* dilation_k: the 4 largest of [[0, A], [A^T, 0]] (the singular values of A);
* skew_k: the 4 largest |eigenvalues| of an antisymmetric [[D, 0], [0, D]], D = C - C^T;
* causal_matvec: a causal matrix C (2n) cut into a 2 x 2 grid, times a vector (its lower-left
  block is a zero block).
"""
from __future__ import annotations

import argparse
import statistics
import time

import pycauset as pc  # noqa: I001 (before NumPy: its BLAS thread defaults must be set first)

import numpy as np  # noqa: E402
from benchdb import Run, add_arguments

OPS = ("det", "slogdet", "solve", "inv", "eigvals", "matmul", "eigvalsh_k", "dilation_k", "skew_k", "causal_matvec")


def _zero(r, c):
    return 0 * pc.identity((r, c))


def _workload(op: str, n: int, rng):
    """(grid, assembled, call): call(m) runs the op on either."""
    a = rng.standard_normal((n, n)) + 4 * np.eye(n)
    b = rng.standard_normal((n, n)) + 4 * np.eye(n)
    if op in ("det", "slogdet", "solve", "inv", "eigvals"):
        x = rng.standard_normal((n, n)) / n
        G = pc.BlockMatrix([[pc.matrix(a), pc.matrix(x)], [_zero(n, n), pc.matrix(b)]])
        full = pc.matrix(np.block([[a, x], [np.zeros((n, n)), b]]))
        rhs = pc.matrix(rng.standard_normal((2 * n, 1)))
        fn = {"det": pc.det, "slogdet": pc.slogdet, "inv": pc.inv, "eigvals": pc.eigvals,
              "solve": lambda m: pc.solve(m, rhs)}[op]
        return G, full, fn
    if op == "matmul":
        G = pc.BlockMatrix([[pc.matrix(a), _zero(n, n)], [_zero(n, n), pc.matrix(b)]])
        full = pc.matrix(np.block([[a, np.zeros((n, n))], [np.zeros((n, n)), b]]))
        return G, full, lambda m: pc.materialize(m @ m)
    if op == "eigvalsh_k":
        s, t = a + a.T, b + b.T
        G = pc.BlockMatrix([[pc.matrix(s), _zero(n, n)], [_zero(n, n), pc.matrix(t)]])
        full = pc.matrix(np.block([[s, np.zeros((n, n))], [np.zeros((n, n)), t]]))
        return G, full, lambda m: pc.eigvalsh(m, k=4)
    if op == "dilation_k":
        A = pc.matrix(a)
        G = pc.BlockMatrix([[_zero(n, n), A], [A.T, _zero(n, n)]])
        full = pc.matrix(np.block([[np.zeros((n, n)), a], [a.T, np.zeros((n, n))]]))
        return G, full, lambda m: pc.eigvalsh(m, k=4)
    if op == "skew_k":
        C = pc.causal_matrix(np.triu(rng.random((n, n)) < 0.5, 1))
        D = C - C.T
        G = pc.BlockMatrix([[D, _zero(n, n)], [_zero(n, n), D]])
        d = np.asarray(D)
        full = pc.matrix(np.block([[d, np.zeros((n, n))], [np.zeros((n, n)), d]]))
        return G, full, lambda m: pc.eigvals_arnoldi(m, 4)
    if op == "causal_matvec":
        C = pc.causal_matrix(np.triu(rng.random((2 * n, 2 * n)) < 0.5, 1))
        G = pc.BlockMatrix([[C]]).refine_partitions([0, n, 2 * n], [0, n, 2 * n])
        v = pc.vector(rng.standard_normal(2 * n))
        return G, C, lambda m: m @ v
    raise SystemExit(f"unknown op {op}")


def _time(fn, m, repeat):
    out = []
    for _ in range(repeat):
        mm = m.copy()  # a fresh version: the derived-value cache answers nothing
        t0 = time.perf_counter()
        fn(mm)
        out.append(time.perf_counter() - t0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ops", nargs="*", default=list(OPS))
    ap.add_argument("--n", type=int, nargs="*", default=[1500])
    ap.add_argument("--repeat", type=int, default=3)
    add_arguments(ap)
    args = ap.parse_args()
    rec = Run("block_grids", args)
    pc.set_progress(False)
    print(f"{'op':>14} {'n':>6} {'grid s':>9} {'assembled s':>12} {'ratio':>6}")
    for n in args.n:
        for op in args.ops:
            G, full, fn = _workload(op, n, np.random.default_rng(0))
            tg = _time(fn, G, args.repeat)
            tf = _time(fn, full, args.repeat)
            ratio = statistics.median(tg) / statistics.median(tf)
            print(f"{op:>14} {n:6d} {statistics.median(tg):9.4f} {statistics.median(tf):12.4f} {ratio:6.2f}", flush=True)
            rec.add(op, tg, group=op, params={"n": n}, ratio=ratio)
            rec.add(f"{op} assembled", tf, group=op, params={"n": n})
    rec.save()


if __name__ == "__main__":
    main()
