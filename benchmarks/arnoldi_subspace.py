"""How many passes over C the top-k Pauli-Jordan eigenvalues take, by Krylov subspace size.

    python benchmarks/arnoldi_subspace.py
    python benchmarks/arnoldi_subspace.py --n 20000 50000 --m 0 64 96 --k 10 --width 8 4

Out of core every pass is a read of the causal matrix's file (about 31 s at n = 10^6), so the
pass count is the cost of `pc.eigvals_arnoldi`. This sprinkles 4D diamond causal sets of the
sizes `--n` in RAM and, for each block width `--width` (vectors multiplied in one pass; 1: one
product a pass) and subspace size `--m` (0: the engine's default), counts the passes of
`pc.eigvals_arnoldi(0.5 * (C - C.T), k, m)` (the kernel log records one entry per single
product and one per block pass), its wall time, and the largest difference of its eigenvalues
from those of the last run (relative to the largest eigenvalue), compared as sorted imaginary
parts. Block widths apply from 32,768 elements (below, single products). The default `m` of the
single-product solver, max(2k + 1, 30), and of the 8-wide one, max(64, 2k + 32), come from this
table and the block solver's measurements.
"""

from __future__ import annotations

import argparse
import time

import pycauset as pc  # noqa: I001 (before NumPy: its BLAS thread defaults must be set first)

from benchdb import Run, add_arguments

pc._native._set_derived_cache(False)  # every call computes; a cached answer counts no products

import numpy as np  # noqa: E402

PASSES = ("cpu.matvec.bit_closure", "cpu.matvec.bit_closure_block")  # one product, w products


def products(D, k, m, tol):
    pc._native._debug_kernel_log_start()
    t0 = time.perf_counter()
    try:
        w = np.asarray(pc.eigvals_arnoldi(D, k, m, tol))
    finally:
        log = pc._native._debug_kernel_log_stop()
    return w, sum(e in PASSES for e in log), time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="*", default=[20_000, 50_000, 100_000, 200_000])
    ap.add_argument("--m", type=int, nargs="*", default=[0, 64, 96])
    ap.add_argument("--width", type=int, nargs="*", default=[8, 1])
    ap.add_argument("--k", type=int, nargs="*", default=[10])
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--d", type=int, default=4)
    ap.add_argument("--seed", type=int, nargs="*", default=[2026])
    add_arguments(ap)
    a = ap.parse_args()
    rec = Run("arnoldi_subspace", a, settings={"d": a.d, "tol": a.tol})
    pc.set_progress(False)

    print(f"{'n':>8} {'seed':>5} {'k':>3} {'w':>3} {'m':>4} {'passes':>7} {'seconds':>8} {'max diff':>9}")
    for n in a.n:
        for seed in a.seed:
            cs = pc.causet(n=n, spacetime=pc.spacetime.MinkowskiDiamond(a.d), seed=seed)
            D = 0.5 * (cs.C - cs.C.T)  # real antisymmetric, a view over C's bits
            for k in a.k:
                runs = {}
                for w in a.width:
                    pc._native._set_eigen_block_width(w)
                    for m in a.m:
                        runs[w, m] = products(D, k, m or None, a.tol)
                pc._native._set_eigen_block_width(0)
                ref = np.sort(runs[a.width[-1], a.m[-1]][0].imag)
                scale = float(np.abs(ref).max())
                for (w, m), (vals, p, t) in runs.items():
                    diff = float(np.abs(np.sort(vals.imag) - ref).max()) / scale
                    print(f"{n:8d} {seed:5d} {k:3d} {w:3d} {m:4d} {p:7d} {t:8.2f} {diff:9.1e}", flush=True)
                    params = {"n": n, "seed": seed, "k": k, "w": w, "m": m}
                    rec.add("eigvals_arnoldi", t, group="arnoldi", params=params, max_diff=diff)
                    rec.add("eigvals_arnoldi passes", p, group="arnoldi", params=params, unit="passes")
            del D, cs
    rec.save()


if __name__ == "__main__":
    main()
