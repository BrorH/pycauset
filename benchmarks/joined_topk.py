"""Top-k eigenvalues of two causal sets joined into one block matrix, against those of one part.

    python benchmarks/joined_topk.py
    python benchmarks/joined_topk.py --n 20000 --limit 1000000000 --label new

Two 2D diamond sets of `--n` and `--n` / 2 elements, their Pauli-Jordan matrices iD joined with
`pc.zeros` off-diagonal blocks (complex128, stored: 3.2 GB each at n = 20,000) by `pc.block`, the
way a researcher builds a union. Times `pc.eigvalsh(union, k)` and `pc.eigvalsh(part, k)` for the
larger part, and the union's matrix-vector product, with `--limit` as the memory limit (bytes;
past it the zero blocks are files). The union's top values equal the larger part's (checked).
`--zeros none` joins them with None zero blocks (no storage) instead. `--label` names the build
measured (old / new) in the run's profile.
"""

from __future__ import annotations

import argparse
import time

import pycauset as pc  # noqa: I001 (before NumPy: its BLAS thread defaults must be set first)

from benchdb import Run, add_arguments

pc._native._set_derived_cache(False)  # every call computes

import numpy as np  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="*", default=[20_000])
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="memory limit in bytes (default: none)")
    ap.add_argument("--label", default="", help="the build measured (old / new)")
    ap.add_argument("--zeros", choices=("stored", "none"), default="stored",
                    help="the off-diagonal blocks: pc.zeros (stored), or None in pc.block (zero blocks, no storage)")
    add_arguments(ap)
    a = ap.parse_args()
    if a.limit is not None:
        pc.set_memory_limit(a.limit)
    rec = Run("joined_topk", a, settings={"limit": a.limit, "label": a.label, "zeros": a.zeros})
    pc.set_progress(False)
    print(f"{'n':>7} {'union @ x':>10} {'union top-k':>12} {'part top-k':>11}  agree")
    for n in a.n:
        n2 = n // 2
        D1 = pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=21).pauli_jordan()
        D2 = pc.spacetime.MinkowskiDiamond(2).sprinkle(n2, seed=22).pauli_jordan()
        if a.zeros == "stored":
            Z12, Z21 = pc.zeros((n, n2), dtype="complex128"), pc.zeros((n2, n), dtype="complex128")
        else:
            Z12 = Z21 = None
        U = pc.block([[D1, Z12], [Z21, D2]])
        x = pc.vector(np.ones(n + n2, complex))
        params = {"n": n, "limit": a.limit, "zeros": a.zeros}
        tm = rec.time(lambda U=U, x=x: U @ x, 3, "union matvec", group="joined", params=params)
        t0 = time.perf_counter()
        wu = np.asarray(pc.to_numpy(pc.eigvalsh(U, k=a.k)))
        tu = time.perf_counter() - t0
        t0 = time.perf_counter()
        w1 = np.asarray(pc.to_numpy(pc.eigvalsh(D1, k=a.k)))
        tp = time.perf_counter() - t0
        agree = bool(np.allclose(np.sort(np.abs(wu)), np.sort(np.abs(w1)), rtol=1e-6))
        rec.add("eigvalsh union", tu, group="joined", params=params, agree=agree)
        rec.add("eigvalsh part", tp, group="joined", params=params)
        print(f"{n:7d} {min(tm):10.3f} {tu:12.3f} {tp:11.3f}  {agree}", flush=True)
        del U, Z12, Z21, D1, D2
    rec.save()


if __name__ == "__main__":
    main()
