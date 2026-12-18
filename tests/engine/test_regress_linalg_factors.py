"""Factor reuse: lu_factor / lu_solve and cho_factor / cho_solve (SciPy's names and results), and
solve / det / lu reading the one cached LU factorization."""
from __future__ import annotations

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import to_np


def _cache_stats() -> tuple[int, int]:
    hits, stores = pc._native._derived_cache_stats()
    return hits, stores


def _scipy_lu_factor(a):
    """SciPy's lu_factor from NumPy alone (the tests do not depend on SciPy): partial pivoting
    on the first largest |a| (|re| + |im| for complex, as ?getrf), unblocked."""
    lu = np.array(a, dtype=a.dtype, copy=True)
    m, n = lu.shape
    piv = np.zeros(min(m, n), dtype=np.int32)
    mag = (lambda v: np.abs(v.real) + np.abs(v.imag)) if np.iscomplexobj(lu) else np.abs
    for j in range(min(m, n)):
        p = j + int(np.argmax(mag(lu[j:, j])))
        piv[j] = p
        lu[[j, p]] = lu[[p, j]]
        if lu[j, j] != 0:
            lu[j + 1:, j] /= lu[j, j]
        lu[j + 1:, j + 1:] -= np.outer(lu[j + 1:, j], lu[j, j + 1:])
    return lu, piv


@pytest.mark.parametrize("dtype", ["float64", "float32", "complex128", "complex64"])
@pytest.mark.parametrize("shape", [(6, 6), (7, 4), (4, 7), (1, 1)])
def test_lu_factor_matches_scipy(dtype, shape):
    rng = np.random.default_rng(1)
    a = rng.standard_normal(shape)
    if dtype.startswith("complex"):
        a = a + 1j * rng.standard_normal(shape)
    a = a.astype(dtype)
    lu, piv = pc.lu_factor(pc.matrix(a))
    want_lu, want_piv = _scipy_lu_factor(a)
    assert np.asarray(piv).dtype == np.int32 and np.array_equal(np.asarray(piv), want_piv)
    tol = 1e-5 if dtype in ("float32", "complex64") else 1e-13
    np.testing.assert_allclose(to_np(lu), want_lu, rtol=tol, atol=tol)
    assert to_np(lu).dtype == want_lu.dtype
    # SciPy's documented example values
    lu, piv = pc.lu_factor(pc.matrix([[1.0, 2.0], [3.0, 4.0]]))
    np.testing.assert_allclose(to_np(lu), [[3.0, 4.0], [1.0 / 3.0, 2.0 / 3.0]], rtol=1e-15)
    assert np.asarray(piv).tolist() == [1, 1]


def _op(a, trans):
    return a if trans == 0 else a.T if trans == 1 else a.conj().T


@pytest.mark.parametrize("dtype", ["float64", "complex128", "float32"])
@pytest.mark.parametrize("trans", [0, 1, 2])
def test_lu_solve_matches_scipy(dtype, trans):
    rng = np.random.default_rng(2)
    n = 40
    a = rng.standard_normal((n, n)) + n * np.eye(n)
    b = rng.standard_normal((n, 3))
    if dtype == "complex128":
        a = a + 1j * rng.standard_normal((n, n))
        b = b + 1j * rng.standard_normal((n, 3))
    a, b = a.astype(dtype), b.astype(dtype)
    f = pc.lu_factor(pc.matrix(a))
    want = np.linalg.solve(_op(a, trans), b)
    tol = 1e-4 if dtype == "float32" else 1e-11
    x = pc.lu_solve(f, pc.matrix(b), trans=trans)
    assert type(x).__name__ == "DenseMatrix" and to_np(x).dtype == want.dtype
    np.testing.assert_allclose(to_np(x), want, rtol=tol, atol=tol)
    xv = pc.lu_solve(f, pc.vector(b[:, 0]), trans=trans)  # a vector b gives a vector
    np.testing.assert_allclose(to_np(xv), want[:, 0], rtol=tol, atol=tol)
    # SciPy's (lu, piv) as arrays work too
    np.testing.assert_allclose(to_np(pc.lu_solve(_scipy_lu_factor(a), b, trans=trans)), want, rtol=tol, atol=tol)


def test_lu_solve_complex_b_with_a_real_factor_and_singular():
    rng = np.random.default_rng(3)
    a = rng.standard_normal((5, 5)) + 5 * np.eye(5)
    b = rng.standard_normal(5) + 1j * rng.standard_normal(5)
    np.testing.assert_allclose(to_np(pc.lu_solve(pc.lu_factor(a), b)), np.linalg.solve(a, b), rtol=1e-12)
    s = np.ones((3, 3))  # singular: factors (SciPy warns), and lu_solve gives inf / nan as SciPy's
    with pytest.warns(pc.PyCausetWarning, match="Diagonal number 2 is exactly zero"):
        f = pc.lu_factor(s)
    assert not np.isfinite(to_np(pc.lu_solve(f, np.ones(3)))).all()
    with pytest.raises(np.linalg.LinAlgError):
        pc.solve(pc.matrix(s), pc.vector(np.ones(3)))
    with pytest.raises(TypeError, match="pair"):
        pc.lu_solve(pc.matrix(s), np.ones(3))
    with pytest.raises(ValueError, match="trans"):
        pc.lu_solve(pc.lu_factor(a), np.ones(5), trans=3)
    with pytest.raises(ValueError, match="trans"):
        pc.lu_solve(pc.lu_factor(a), np.ones(5), trans="T")
    with pytest.raises(ValueError, match="row interchange"):
        pc.lu_solve((pc.matrix(a), np.array([0, 9, 2, 3, 4])), np.ones(5))


@pytest.mark.parametrize("dtype", ["float64", "complex128", "float32"])
@pytest.mark.parametrize("lower", [False, True])
def test_cho_factor_and_solve_match_scipy(dtype, lower):
    rng = np.random.default_rng(4)
    n = 30
    g = rng.standard_normal((n, n))
    if dtype == "complex128":
        g = g + 1j * rng.standard_normal((n, n))
    a = (g @ g.conj().T + n * np.eye(n)).astype(dtype)
    b = rng.standard_normal((n, 2)).astype(dtype)
    c, low = pc.cho_factor(pc.hermitian(a) if dtype == "complex128" else pc.symmetric(a), lower=lower)
    assert low is lower and type(c).__name__ == "TriangularMatrix"
    L = np.linalg.cholesky(a)
    want_c = L if lower else L.conj().T
    tol = 1e-4 if dtype == "float32" else 1e-11
    np.testing.assert_allclose(to_np(c), want_c, rtol=tol, atol=tol)
    want = np.linalg.solve(a, b)
    np.testing.assert_allclose(to_np(pc.cho_solve((c, low), b)), want, rtol=tol, atol=tol)
    # only the named triangle is read (SciPy's c has unspecified values in the other one)
    junk = want_c + (np.triu if lower else np.tril)(np.full((n, n), 7.0), 1 if lower else -1)
    np.testing.assert_allclose(to_np(pc.cho_solve((pc.matrix(junk), lower), b)), want, rtol=tol, atol=tol)


def test_solve_reuses_the_cached_lu():
    # solve(A, b) factored A on every call (n = 2000: 0.13-0.16 s each, also after pc.lu(A)).
    # The factor is now a derived value: a second solve, det or lu of A reads it.
    rng = np.random.default_rng(5)
    a = rng.standard_normal((300, 300))
    A = pc.matrix(a)
    b1, b2 = rng.standard_normal(300), rng.standard_normal((300, 2))
    x1 = to_np(pc.solve(A, b1))
    hits, stores = _cache_stats()
    x2 = to_np(pc.solve(A, b2))
    assert _cache_stats() == (hits + 1, stores)  # the factor read, nothing new kept
    hits = _cache_stats()[0]
    d = pc.det(A)
    assert _cache_stats()[0] == hits + 1
    hits = _cache_stats()[0]
    P, L, U = pc.lu(A)
    assert _cache_stats()[0] == hits + 1
    np.testing.assert_allclose(x1, np.linalg.solve(a, b1), rtol=1e-10)
    np.testing.assert_allclose(x2, np.linalg.solve(a, b2), rtol=1e-10)
    assert d == pytest.approx(np.linalg.det(a), rel=1e-10)
    np.testing.assert_allclose(to_np(P) @ to_np(L) @ to_np(U), a, atol=1e-12)
    f, piv = pc.lu_factor(A)  # the same factor solve used
    assert np.array_equal(to_np(pc.lu_solve((f, piv), b1)), x1)
    A[0, 0] = 5.0  # a write drops it
    a[0, 0] = 5.0
    np.testing.assert_allclose(to_np(pc.solve(A, b1)), np.linalg.solve(a, b1), rtol=1e-10)
