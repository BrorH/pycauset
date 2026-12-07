"""How many passes over the causal matrix a block eigensolver would take (NumPy prototype).

    python benchmarks/block_krylov_prototype.py
    python benchmarks/block_krylov_prototype.py --n 2000 10000 --k 10 --b 4 8 --m 40 60

`pc.eigvals_arnoldi` reads the causal matrix once per matrix-vector product: the top 10
eigenvalues of a 4D Pauli-Jordan matrix take 31 products, so 31 passes over the file out of
core (benchmarks/arnoldi_subspace.py). A block method multiplies b vectors per pass. This counts,
for the top-k of D = 0.5 * (C - C.T) of 4D diamond causal sets sprinkled here in NumPy:

- `ks`: block Krylov-Schur (thick restart) for a real skew-symmetric operator: a block Arnoldi
  basis V with W = A V kept (every residual is W y - theta V y from real products, not from a
  recurrence), Ritz values from the skew projection H = V^T W through the Hermitian iH, and
  restarts that keep the real invariant subspaces (Re y, Im y) of the wanted pairs. b = 1 is the
  single-vector method (it should land near today's 31).
- `si`: block subspace iteration with Rayleigh-Ritz (p = k + guard vectors), the simple
  alternative.

A value counts as converged as in Spectra: ||A x - theta x|| <= tol * max(|theta|, eps^(2/3)) for
its unit Ritz vector x. "check" is the passes an independent residual check would add: the
returned values' real Ritz vectors (k of them) multiplied afresh, b per pass. The reference
eigenvalues come from SciPy's `svds` (the singular values of D are its |mu|, each twice).
NumPy and SciPy only: no PyCauset, nothing written to disk.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

EPS23 = np.finfo(float).eps ** (2.0 / 3.0)


def sprinkle_4d_diamond(n: int, seed: int) -> sp.csr_matrix:
    """The causal matrix (upper triangular, time order) of n points uniform in the 4D Alexandrov
    interval |t| + |x| < 1."""
    rng = np.random.default_rng(seed)
    pts = np.empty((0, 4))
    while len(pts) < n:
        c = rng.uniform(-1.0, 1.0, size=(4 * n, 4))
        c = c[np.abs(c[:, 0]) + np.linalg.norm(c[:, 1:], axis=1) < 1.0]
        pts = np.vstack([pts, c])
    pts = pts[:n]
    pts = pts[np.argsort(pts[:, 0])]
    t, x = pts[:, 0], pts[:, 1:]
    rows, cols = [], []
    step = max(1, 2_000_000 // n)
    for i0 in range(0, n, step):
        i1 = min(n, i0 + step)
        dt = t[None, :] - t[i0:i1, None]
        dx2 = ((x[None, :, :] - x[i0:i1, None, :]) ** 2).sum(axis=2)
        r, c = np.nonzero((dt > 0) & (dt * dt > dx2))
        rows.append(r + i0)
        cols.append(c)
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    return sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n))


class Counted:
    """The operator X -> D X, counting passes (one per call) and vector products (columns)."""

    def __init__(self, d: sp.csr_matrix):
        self.d = d
        self.passes = 0
        self.products = 0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        self.passes += 1
        self.products += x.shape[1]
        return np.asarray(self.d @ x)


def orth_against(v: np.ndarray, z: np.ndarray, rank_tol: float = 1e-10) -> np.ndarray:
    """An orthonormal basis of z's part outside span(v) (two Gram-Schmidt rounds), columns of
    negligible norm (deflation) dropped."""
    nz0 = np.linalg.norm(z) or 1.0
    for _ in range(2):
        if v.shape[1]:
            z = z - v @ (v.T @ z)
    u, s, _ = np.linalg.svd(z, full_matrices=False)
    return u[:, s > rank_tol * nz0]


def ritz_skew(h: np.ndarray):
    """Pairs of the real skew h: mu > 0 descending (the eigenvalues are +-i mu) and the
    complex eigenvectors y of +i mu (h y = i mu y)."""
    h = 0.5 * (h - h.T)
    w, y = np.linalg.eigh(-1j * h)  # -i h y = mu y  <=>  h y = i mu y
    order = np.argsort(-w)
    w, y = w[order], y[:, order]
    pos = w > 0
    return w[pos], y[:, pos]


def converged(op_v, op_w, y, mu, tol):
    """Residuals ||W y - i mu V y|| / ||V y|| of the Ritz pairs and whether each passes."""
    x = op_v @ y
    r = op_w @ y - x * (1j * mu)[None, :]
    res = np.linalg.norm(r, axis=0) / np.linalg.norm(x, axis=0)
    return res, res <= tol * np.maximum(np.abs(mu), EPS23)


def block_krylov_schur(op, n, pairs, b, m, tol, seed=0, keep_pairs=None, max_passes=2000):
    """Top `pairs` +-i mu pairs of a real skew operator. Returns (mu, passes, products)."""
    rng = np.random.default_rng(seed)
    v = np.linalg.qr(rng.standard_normal((n, b)))[0]
    w = op(v)
    last = slice(0, b)
    if keep_pairs is None:
        keep_pairs = pairs + max(1, (m // 2 - pairs) // 2)
    while op.passes < max_passes:
        h = v.T @ w
        mu, y = ritz_skew(h)
        if len(mu) >= pairs:
            res, ok = converged(v, w, y[:, :pairs], mu[:pairs], tol)
            if ok.all():
                return mu[:pairs], y, v
        if v.shape[1] + b > m:  # restart: keep the real invariant subspaces of the leading pairs
            p = min(keep_pairs, len(mu), (m - b) // 2)
            yk = y[:, :p]
            yr = np.linalg.qr(np.hstack([yk.real, yk.imag]))[0]
            v, w = v @ yr, w @ yr
            z = w - v @ (v.T @ w)  # the residual of the kept subspace: rank <= b
            q = orth_against(v, z)
            q = q[:, :b]
        else:
            z = w[:, last]
            q = orth_against(v, z)
        if q.shape[1] == 0:  # invariant subspace found
            q = orth_against(v, rng.standard_normal((n, b)))
        last = slice(v.shape[1], v.shape[1] + q.shape[1])
        v = np.hstack([v, q])
        w = np.hstack([w, op(q)])
    raise RuntimeError("no convergence")


def block_subspace_iteration(op, n, pairs, p, tol, seed=0, max_passes=3000):
    rng = np.random.default_rng(seed)
    x = np.linalg.qr(rng.standard_normal((n, p)))[0]
    while op.passes < max_passes:
        w = op(x)
        mu, y = ritz_skew(x.T @ w)
        if len(mu) >= pairs:
            res, ok = converged(x, w, y[:, :pairs], mu[:pairs], tol)
            if ok.all():
                return mu[:pairs]
        # next block: the Ritz-rotated products, orthonormalized (W Y spans A X)
        x = np.linalg.qr(w)[0]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="*", default=[2000, 5000, 10000, 20000, 30000])
    ap.add_argument("--k", type=int, nargs="*", default=[2, 4, 10, 20])
    ap.add_argument("--b", type=int, nargs="*", default=[1, 4, 6, 8, 12, 16])
    ap.add_argument("--m", type=int, nargs="*", default=[30, 48, 64, 96])
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--si", action="store_true", help="also block subspace iteration")
    a = ap.parse_args()
    print(f"{'n':>6} {'k':>3} {'method':>6} {'b':>3} {'m':>4} {'passes':>6} {'check':>5} {'products':>8} "
          f"{'max rel err':>11} {'s':>6}", flush=True)
    for n in a.n:
        t0 = time.perf_counter()
        c = sprinkle_4d_diamond(n, a.seed)
        d = (0.5 * (c - c.T)).tocsr()
        kmax = max(a.k) // 2
        sv = svds(d, k=min(n - 2, 2 * kmax + 4), tol=1e-13, random_state=0, return_singular_vectors=False)
        sv = np.sort(sv)[::-1]
        ref = sv[::2][: kmax + 1]  # each |mu| twice
        print(f"# n = {n}: {c.nnz} relations ({c.nnz / (n * (n - 1) / 2):.3f} of pairs), "
              f"mu = {', '.join(f'{v:.4g}' for v in ref[:6])} ... ({time.perf_counter() - t0:.0f} s)", flush=True)
        for k in a.k:
            pairs = max(1, k // 2)
            for b in a.b:
                for m in a.m:
                    if m < max(2 * pairs * 2 + b, 3 * b):
                        continue
                    op = Counted(d)
                    t1 = time.perf_counter()
                    try:
                        mu = block_krylov_schur(op, n, pairs, b, m, a.tol)[0]
                    except RuntimeError:
                        print(f"{n:6d} {k:3d} {'ks':>6} {b:3d} {m:4d} {'-':>6} (no convergence)", flush=True)
                        continue
                    err = float(np.max(np.abs(mu - ref[:pairs]) / ref[0]))
                    check = -(-k // b)
                    print(f"{n:6d} {k:3d} {'ks':>6} {b:3d} {m:4d} {op.passes:6d} {check:5d} {op.products:8d} "
                          f"{err:11.1e} {time.perf_counter() - t1:6.1f}", flush=True)
            if a.si:
                for guard in (4, 8, 16):
                    p = 2 * pairs + guard
                    op = Counted(d)
                    mu = block_subspace_iteration(op, n, pairs, p, a.tol)
                    err = float(np.max(np.abs(mu - ref[:pairs]) / ref[0])) if mu is not None else float("nan")
                    print(f"{n:6d} {k:3d} {'si':>6} {p:3d} {'-':>4} {op.passes:6d} {'-':>5} {op.products:8d} "
                          f"{err:11.1e}", flush=True)


if __name__ == "__main__":
    main()
