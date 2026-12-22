"""The top-k SVD (`pc.svdvals(a, k=)` / `pc.svd(a, k=)`, block Krylov-Schur on the Jordan-Wielandt
operator) against the dense SVD and SciPy's `svds`, timed, for a random dense matrix and the
causal matrix of a 2D sprinkle (bits).

    python benchmarks/svd_topk.py --kind dense --n 2000 4000 --k 5 20 100
    python benchmarks/svd_topk.py --kind causal --n 4000 20000 --k 5 20 --vectors

Each records PyCauset's top-k time (`topk`), the dense SVD's (`dense`, all values, for the
crossover rule in CpuSvdTopk.cpp) where n <= --dense-max, and SciPy's svds (`svds`) where
SciPy is installed and n <= --svds-max.
"""
from __future__ import annotations

import argparse
import time

import pycauset as pc  # noqa: I001 (before NumPy: its BLAS thread defaults must be set first)

import numpy as np  # noqa: E402
from benchdb import Run, add_arguments

pc._native._set_derived_cache(False)  # every call computes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["dense", "causal"], default="dense")
    ap.add_argument("--n", type=int, nargs="*", default=[2000])
    ap.add_argument("--k", type=int, nargs="*", default=[5, 20, 100])
    ap.add_argument("--vectors", action="store_true")
    ap.add_argument("--dense-max", type=int, default=4000)
    ap.add_argument("--svds-max", type=int, default=20000)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    add_arguments(ap)
    a = ap.parse_args()
    rec = Run("svd_topk", a, settings={"kind": a.kind, "vectors": a.vectors, "seed": a.seed})
    pc.set_progress(False)
    try:
        from scipy.sparse.linalg import svds
    except ImportError:
        svds = None
    print(f"{'n':>7} {'k':>5} {'topk s':>9} {'dense s':>9} {'svds s':>9}")
    for n in a.n:
        if a.kind == "dense":
            x = np.random.default_rng(a.seed).standard_normal((n, n))
            A = pc.matrix(x)
        else:
            A = pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=a.seed).causal_matrix
            x = None
        td = None
        if n <= a.dense_max:
            t0 = time.perf_counter()
            pc.svd(A, full_matrices=False, compute_uv=a.vectors)
            td = time.perf_counter() - t0
            rec.add("dense", td, group=a.kind, params={"n": n})
        for k in a.k:
            ts = []
            for _ in range(a.repeat):
                t0 = time.perf_counter()
                (pc.svd(A, k=k) if a.vectors else pc.svdvals(A, k=k))
                ts.append(time.perf_counter() - t0)
            rec.add("topk", ts, group=a.kind, params={"n": n, "k": k})
            tsv = None
            if svds is not None and n <= a.svds_max:
                xs = x if x is not None else np.asarray(A).astype(np.float64)
                t0 = time.perf_counter()
                svds(xs, k=k, return_singular_vectors=a.vectors)
                tsv = time.perf_counter() - t0
                rec.add("svds", tsv, group=a.kind, params={"n": n, "k": k})
            fmt = lambda t: f"{t:9.3f}" if t is not None else f"{'-':>9}"  # noqa: E731
            print(f"{n:7d} {k:5d} {min(ts):9.3f} {fmt(td)} {fmt(tsv)}", flush=True)
    rec.save()


if __name__ == "__main__":
    main()
