"""Helpers shared by the regression test files (test_regress_*.py)."""
from __future__ import annotations

import pycauset as pc

import numpy as np

# np.longdouble is float64 where the C long double is 64-bit (MSVC: Windows), a stored dtype there.
_LONGDOUBLE_IS_WIDER = np.dtype(np.longdouble).itemsize > np.dtype(np.float64).itemsize


native = pc._native


def _tri(n, dtype, diag, seed):
    rng = np.random.default_rng(seed)
    ref = np.triu(rng.integers(1, 5, (n, n)), 0 if diag else 1).astype(dtype)
    m = pc.TriangularMatrix(n, dtype=dtype, has_diagonal=diag)
    for i in range(n):
        for j in range(i if diag else i + 1, n):
            m[i, j] = ref[i, j].item()
    return m, ref


def _topk_reference(A, k, hermitian):
    w = np.linalg.eigvalsh(A) if hermitian else np.linalg.eigvals(A)
    return w[np.lexsort((-w.real, -np.abs(w)))][:k]  # |w| descending, ties the larger first


def _assert_eigenpairs(A, w, V, k, tol=1e-6):
    w, V = np.asarray(w), np.asarray(V)
    assert w.shape == (k,) and V.shape == (A.shape[0], k)
    np.testing.assert_allclose(np.linalg.norm(V, axis=0), 1.0, atol=1e-12)
    for j in range(k):
        r = np.linalg.norm(A @ V[:, j] - w[j] * V[:, j])
        assert r <= 2 * tol * max(abs(w[j]), 1e-12), (j, r, w[j])
