"""The top-k eigensolver (block Krylov-Schur) on the lazy Pauli-Jordan operator of a sprinkle:
`pc.eigvalsh(iD, k=k)` (values) or `pc.eigh(iD, k=k)` (with vectors), timed, with its count of
operator passes.

    python benchmarks/topk_eigen.py --n 20000 --k 20 100 200
    python benchmarks/topk_eigen.py --n 2000 4000 --k 50 100 --dense   # where the dense solve pays

Values at k past the dense crossover rule (CpuIterative.cpp, dense_from) are the dense solve's.
"""
from __future__ import annotations

import argparse
import time

import pycauset as pc  # noqa: I001 (before NumPy: its BLAS thread defaults must be set first)

from benchdb import Run, add_arguments

pc._native._set_derived_cache(False)  # every call computes

import numpy as np  # noqa: E402,F401

PASSES = ("cpu.matvec.bit_closure", "cpu.matvec.bit_closure_block")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="*", default=[20_000])
    ap.add_argument("--k", type=int, nargs="*", default=[20, 100, 200])
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--vectors", action="store_true")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--dense", action="store_true", help="also time the whole spectrum (the dense solve)")
    add_arguments(ap)
    a = ap.parse_args()
    rec = Run("topk_eigen", a, settings={"d": a.d, "seed": a.seed, "vectors": a.vectors})
    pc.set_progress(False)
    op = "eigh" if a.vectors else "eigvalsh"
    print(f"{'n':>7} {'k':>4} {'passes':>7} {'seconds':>8}")
    for n in a.n:
        iD = pc.pauli_jordan(pc.spacetime.MinkowskiDiamond(a.d).sprinkle(n, seed=a.seed))
        if a.dense:
            t0 = time.perf_counter()
            (pc.eigh if a.vectors else pc.eigvalsh)(iD)
            t = time.perf_counter() - t0
            print(f"{n:7d} {'all':>4} {'-':>7} {t:8.2f}", flush=True)
            rec.add(f"{op} dense", t, group="topk", params={"n": n, "d": a.d})
        for k in a.k:
            ts, p = [], 0
            for _ in range(a.repeat):
                pc._native._debug_kernel_log_start()
                t0 = time.perf_counter()
                try:
                    (pc.eigh if a.vectors else pc.eigvalsh)(iD, k=k)
                finally:
                    log = pc._native._debug_kernel_log_stop()
                ts.append(time.perf_counter() - t0)
                p = sum(e in PASSES for e in log)
            print(f"{n:7d} {k:4d} {p:7d} {min(ts):8.2f}", flush=True)
            params = {"n": n, "k": k, "d": a.d}
            rec.add(op, ts, group="topk", params=params)
            rec.add(f"{op} passes", p, group="topk", params=params, unit="passes")
    rec.save()


if __name__ == "__main__":
    main()
