"""The top-k eigensolvers' time and accuracy against their residual tolerance `tol`.

For the default-tol decision (1e-6, 1e-8 or 1e-10 for eigenvectors and values): eigvalsh / eigh
with k on a random symmetric float64 matrix (the slow case: a dense spectrum) and on the
Pauli-Jordan iD of sprinkled causal sets (2D and 4D Minkowski diamonds, several seeds), and
eigvals / eig with k on the real antisymmetric D itself. Each call at each tol, timed once
(a warm-up call first at the smallest n), with the error of its values (relative to the
largest) and of its vectors (the sine of the angle to the reference vector, the largest of the
k), the error of the span of each cluster of close values, and the bound tol |w| / gap,
against a reference: NumPy's full solve up to --full-max, else the same call at tol=1e-13.

    PYTHONPATH=python python benchmarks/eig_tolerance.py [--n 2000 6000 20000] [--k 10 50 200]

The route (block Krylov or the dense solve, which some (n, k) take and where tol does nothing)
is recorded from the kernel trace.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import pycauset as pc  # noqa: E402

from benchdb import Run, add_arguments  # noqa: E402

TOLS = (1e-6, 1e-8, 1e-10)


def top(w, v, k):
    order = np.argsort(-np.abs(w), kind="stable")[:k]
    return w[order], (None if v is None else v[:, order])


CLOSE = 1e-3  # values within this relative distance form one cluster for the subspace error


def errors(w, v, wr, vr, tol):
    """Values: max |w - w_ref| / max |w_ref|, each value against its nearest reference value
    (a general matrix's k-th and (k+1)-th can be a conjugate pair of equal size, so a top-k cut
    may keep either: the references are completed by their conjugates). Vectors: the largest
    sine of the angle between a vector and the reference one of its matched value; the largest
    sine of the angle between a vector and the span of the reference vectors of its cluster
    (values within CLOSE of it, relatively: a rotation inside a close pair is no error there);
    and the a-priori bound, the largest tol |w| / gap (gap to the nearest other reference value:
    sin <= residual / gap)."""
    extra = [t for t in range(len(wr)) if np.min(np.abs(wr - np.conj(wr[t]))) > 1e-12 * np.max(np.abs(wr))]
    ws = np.concatenate([wr, np.conj(wr[extra])])
    j = np.array([int(np.argmin(np.abs(ws - z))) for z in w])
    ev = float(np.max(np.abs(w - ws[j])) / np.max(np.abs(wr)))
    if v is None:
        return ev, None, None, None
    vs = np.concatenate([vr, np.conj(vr[:, extra])], axis=1)
    a, b = v, vs[:, j]
    r = a - b * np.sum(np.conj(b) * a, axis=0)  # a's part off b (unit vectors): the sine, to rounding
    vec = float(np.max(np.linalg.norm(r, axis=0)))
    sub, bound = 0.0, 0.0
    for t in range(len(w)):
        d = np.abs(ws - ws[j[t]])
        q = vs[:, np.flatnonzero(d <= CLOSE * abs(ws[j[t]]))]
        sub = max(sub, float(np.linalg.norm(a[:, t] - q @ (np.conj(q).T @ a[:, t]))))
        d[j[t]] = np.inf
        bound = max(bound, tol * abs(ws[j[t]]) / max(float(d.min()), 1e-300))
    return ev, vec, sub, min(bound, 1.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, nargs="+", default=[2000, 6000, 20000])
    ap.add_argument("--k", type=int, nargs="+", default=[10, 50, 200])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--full-max", type=int, default=2000, help="largest n with NumPy's full solve as reference")
    ap.add_argument("--random-max", type=int, default=20000, help="largest n of the random dense matrix")
    ap.add_argument("--dims", type=int, nargs="*", default=[2, 4], help="the sprinkles' dimensions")
    ap.add_argument("--tols", type=float, nargs="+", default=list(TOLS))
    ap.add_argument("--dtype", default="float64",
                    help="the random matrices' dtype (float32: a tol of at least 1.19e-7)")
    ap.add_argument("--general-max", type=int, default=0, help="largest n of the random general (non-symmetric) matrix")
    ap.add_argument("--general-m", type=str, nargs="+", default=["0"],
                    help="Arnoldi subspace sizes for the general matrix: 0 the default, an integer, or "
                         "'2k+1' (the old default, max(2k + 1, 60))")
    add_arguments(ap)
    a = ap.parse_args()
    rec = Run("eig_tolerance", a, settings={"tols": a.tols, "seeds": a.seeds, "full_max": a.full_max, "dtype": a.dtype})
    warnings.simplefilter("ignore")
    native = pc._native
    print(f"{'case':28} {'call':9} {'n':>6} {'k':>4} {'tol':>6} {'s':>8} {'val err':>9} {'vec err':>9} "
          f"{'subspace':>9} {'bound':>9} route", flush=True)

    def run(case, call, fn, n, k, ref, params):
        for tol in a.tols:
            native._debug_clear_kernel_trace()
            t0 = time.perf_counter()
            out = fn(tol)
            dt = time.perf_counter() - t0
            route = native._debug_last_kernel_trace() or ""
            w, v = (out if isinstance(out, tuple) else (out, None))
            w = np.asarray(pc.to_numpy(w))
            v = None if v is None else np.asarray(pc.to_numpy(v))
            ev, evec, esub, bound = errors(w, v, *ref, tol)
            p = {**params, "call": call, "n": n, "k": k, "tol": tol}
            rec.add(call, [dt], group=f"{case}-{call}", params=p, values_error=ev, vectors_error=evec,
                    subspace_error=esub, vectors_bound=bound, route=route)
            def f(x):
                return "" if x is None else f"{x:9.1e}"

            print(f"{case:28} {call:9} {n:6d} {k:4d} {tol:6.0e} {dt:8.2f} {ev:9.1e} {f(evec):>9} {f(esub):>9} "
                  f"{f(bound):>9} {route}", flush=True)
        rec.save()

    def reference(full, fn, k, vectors):
        if full is not None:
            w, v = full  # the whole spectrum: each value is matched to its nearest
            return w, (v if vectors else None)
        out = fn(1e-13)
        w, v = (out if isinstance(out, tuple) else (out, None))
        return np.asarray(pc.to_numpy(w)), (None if v is None else np.asarray(pc.to_numpy(v)))

    for n in a.n:
        # A random symmetric matrix: eigvalsh and eigh with k.
        if n <= a.random_max:
            rng = np.random.default_rng(n)
            x = rng.standard_normal((n, n))
            x = (x + x.T) / np.sqrt(2 * n)
            A = pc.matrix(x.astype(a.dtype))
            full = np.linalg.eigh(x) if n <= a.full_max else None
            del x
            for k in a.k:
                for call, vec in (("eigvalsh", False), ("eigh", True)):
                    def f(t, k=k, vec=vec):
                        return (pc.eigh if vec else pc.eigvalsh)(A, k=k, tol=t)
                    run("random symmetric", call, f, n, k, reference(full, f, k, vec), {"matrix": "random"})
            del A, full
        # A random general matrix (Arnoldi): eigvals and eig with k, values not guaranteed by the
        # residual (their error is about the residual times the value's condition number).
        if n <= a.general_max:
            for seed in a.seeds:
                rng = np.random.default_rng(n + 1 + 1000 * (seed - 1))  # seed 1: the first runs' matrix
                x = rng.standard_normal((n, n)) / np.sqrt(n)
                G = pc.matrix(x)
                full = np.linalg.eig(x) if n <= a.full_max else None
                del x
                for k in a.k:
                    for call, vec in (("eigvals", False), ("eig", True)):
                        ref = None
                        for gm in a.general_m:
                            m = max(2 * k + 1, 60) if gm == "2k+1" else (int(gm) or None)

                            def f(t, k=k, vec=vec, m=m):
                                return (pc.eig if vec else pc.eigvals)(G, k=k, tol=t, m=m)
                            if ref is None:  # one reference for every m: the default m's, at tol=1e-13
                                def g(t, k=k, vec=vec):
                                    return (pc.eig if vec else pc.eigvals)(G, k=k, tol=t)
                                ref = reference(full, g, k, vec)
                            params = {"matrix": "general", "seed": seed, "m": gm}
                            run(f"random general seed {seed} m {gm}", call, f, n, k, ref, params)
                del G, full
        # Pauli-Jordan: iD (Hermitian, eigh / eigvalsh) and D (antisymmetric, eig / eigvals).
        for dim in a.dims:
            for seed in a.seeds:
                cs = pc.spacetime.MinkowskiDiamond(dim).sprinkle(n, seed=seed)
                D = 0.5 * (cs.C - cs.C.T)
                iD = 1j * D
                full = None
                if n <= a.full_max:
                    c = np.asarray(pc.to_numpy(cs.C), dtype=float)
                    full = np.linalg.eigh(0.5j * (c - c.T))
                    del c
                for k in a.k:
                    case = f"pauli-jordan {dim}D seed {seed}"
                    for call, vec in (("eigvalsh", False), ("eigh", True)):
                        def f(t, k=k, vec=vec):
                            return (pc.eigh if vec else pc.eigvalsh)(iD, k=k, tol=t)
                        run(case, call, f, n, k, reference(full, f, k, vec), {"matrix": f"pj{dim}d", "seed": seed})
                    for call, vec in (("eigvals", False), ("eig", True)):
                        def f(t, k=k, vec=vec):
                            return (pc.eig if vec else pc.eigvals)(D, k=k, tol=t)
                        ref = None
                        if full is not None:  # D = -i iD: values -i w, the same vectors
                            ref = top(-1j * full[0], full[1] if vec else None, k)
                        run(case, call, f, n, k, reference(ref, f, k, vec) if ref is None else ref,
                            {"matrix": f"pj{dim}d", "seed": seed})
    path = rec.save()
    if path:
        print(f"recorded: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
