"""How many matrix-vector products the top-k Pauli-Jordan eigenvalues take, by Krylov subspace size.

    python benchmarks/arnoldi_subspace.py
    python benchmarks/arnoldi_subspace.py --n 20000 50000 --m 21 30 40 60 --k 10

Out of core every product is a pass over the causal matrix's file (about 31 s at n = 10^6), so
the product count is the cost of `pc.eigvals_arnoldi`. This sprinkles 4D diamond causal sets of
the sizes `--n` in RAM and, for each subspace size `--m`, counts the products of
`pc.eigvals_arnoldi(0.5 * (C - C.T), k, m)` (the kernel log records one entry per product),
its wall time, and the largest difference of its eigenvalues from those of the largest `m`
(relative to the largest eigenvalue). The eigenvalues are +-i mu pairs, compared as sorted
imaginary parts: the order within a pair rests on real parts that are rounding noise. The
default `m` of `eigvals_arnoldi`, max(2k + 1, 30), comes from this table (values of `--m` below
2k + 1 are raised to it, as `eigvals_arnoldi` does).
"""

from __future__ import annotations

import argparse
import time

import pycauset as pc  # noqa: I001 (before NumPy: its BLAS thread defaults must be set first)

pc._native._set_derived_cache(False)  # every call computes; a cached answer counts no products

import numpy as np  # noqa: E402

PRODUCT = "cpu.matvec.bit_closure"  # the Pauli-Jordan closure's product kernel


def products(D, k, m, tol):
    pc._native._debug_kernel_log_start()
    t0 = time.perf_counter()
    try:
        w = np.asarray(pc.eigvals_arnoldi(D, k, m, tol))
    finally:
        log = pc._native._debug_kernel_log_stop()
    return w, sum(e == PRODUCT for e in log), time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="*", default=[20_000, 50_000, 100_000, 200_000])
    ap.add_argument("--m", type=int, nargs="*", default=[21, 30, 40, 60])
    ap.add_argument("--k", type=int, nargs="*", default=[10])
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--d", type=int, default=4)
    ap.add_argument("--seed", type=int, nargs="*", default=[2026])
    a = ap.parse_args()
    pc.set_progress(False)

    print(f"{'n':>8} {'seed':>5} {'k':>3} {'m':>4} {'products':>9} {'seconds':>8} {'max diff':>9}")
    for n in a.n:
        for seed in a.seed:
            cs = pc.causet(n=n, spacetime=pc.spacetime.MinkowskiDiamond(a.d), seed=seed)
            D = 0.5 * (cs.C - cs.C.T)  # real antisymmetric, a view over C's bits
            for k in a.k:
                ms = sorted({max(m, 2 * k + 1) for m in a.m})
                runs = {m: products(D, k, m, a.tol) for m in ms}
                ref = np.sort(runs[ms[-1]][0].imag)
                scale = float(np.abs(ref).max())
                for m in ms:
                    w, p, t = runs[m]
                    diff = float(np.abs(np.sort(w.imag) - ref).max()) / scale
                    print(f"{n:8d} {seed:5d} {k:3d} {m:4d} {p:9d} {t:8.2f} {diff:9.1e}", flush=True)
            del D, cs


if __name__ == "__main__":
    main()
