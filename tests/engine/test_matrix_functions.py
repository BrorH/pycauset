"""Matrix functions pc.expm, pc.sqrtm, pc.logm (math/MatrixFunctions.cpp,
compute/cpu/CpuMatrixFunctions.cpp): values against scipy.linalg for every class route
(dense, symmetric, Hermitian, diagonal, identity, triangular, causal), the result dtypes and
classes, views, errors and the identities expm(logm(A)) = A and sqrtm(A) @ sqrtm(A) = A.
"""
from __future__ import annotations

import warnings

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import to_np

sl = pytest.importorskip("scipy.linalg")


def _pc(dt) -> str:
    name = str(np.dtype(dt))
    return {"complex64": "complex_float32", "complex128": "complex_float64"}.get(name, name)


def _ref(fn, a):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(sl, fn)(a)


def _close(x, ref, rtol):
    got = to_np(x)
    ref = np.asarray(ref)
    scale = max(1.0, float(np.max(np.abs(ref)))) if ref.size else 1.0
    np.testing.assert_allclose(got, ref, rtol=rtol, atol=rtol * scale)


def _rtol(dt):
    return 2e-4 if np.dtype(dt) in (np.float32, np.complex64) else 1e-9


def _dense(n, dtype, seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n)) / np.sqrt(n)
    if np.dtype(dtype).kind == "c":
        a = a + 1j * rng.standard_normal((n, n)) / np.sqrt(n)
    return (a + shift * np.eye(n)).astype(dtype)


def _upper(a, has_diagonal=True):
    n = a.shape[0]
    t = pc.TriangularMatrix(n, dtype=_pc(a.dtype), has_diagonal=has_diagonal)
    for i in range(n):
        for j in range(i if has_diagonal else i + 1, n):
            t[i, j] = a[i, j]
    return t


# --- dense --------------------------------------------------------------------------------

@pytest.mark.parametrize("fn", ["expm", "sqrtm", "logm"])
@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
@pytest.mark.parametrize("n", [1, 2, 3, 7, 40])
def test_dense_values_and_dtypes(fn, dtype, n):
    a = _dense(n, dtype, seed=n, shift=3.0)  # eigenvalues near 3: real sqrtm / logm
    # (scipy's logm returns double precision, but rounds through single precision on the way)
    ref = _ref(fn, a.astype(np.complex128 if a.dtype.kind == "c" else np.float64) if fn == "logm" else a)
    got = getattr(pc, fn)(pc.matrix(a))
    assert type(got).__name__ == "DenseMatrix"
    assert got.dtype == _pc(ref.dtype)
    _close(got, ref, _rtol(ref.dtype))


@pytest.mark.parametrize("n", [5, 30, 120])
@pytest.mark.parametrize("scale", [1e-3, 1.0, 30.0])
def test_expm_degrees_and_squarings(n, scale):
    # small norms take low Pade degrees, large ones squarings
    a = _dense(n, "float64", seed=7) * scale
    _close(pc.expm(pc.matrix(a)), _ref("expm", a), 1e-9)


def test_expm_large_uses_the_estimator():
    a = _dense(420, "float64", seed=3) * 4
    _close(pc.expm(pc.matrix(a)), _ref("expm", a), 1e-8)


@pytest.mark.filterwarnings("ignore::pycauset.PyCausetLinAlgWarning")
@pytest.mark.parametrize("dtype", ["int64", "int8", "bool", "uint16"])
def test_integers_compute_in_float64(dtype):
    a = (np.arange(9).reshape(3, 3) % 3 == 0) if dtype == "bool" else (np.arange(9).reshape(3, 3) % 4).astype(dtype)
    for fn in ("expm", "sqrtm"):
        got = getattr(pc, fn)(pc.matrix(a))
        ref = _ref(fn, a.astype(np.float64))
        assert got.dtype == _pc(ref.dtype)
        _close(got, ref, 1e-9)


def test_float16_computes_in_float32():
    a = _dense(4, "float16", shift=2.0)
    assert pc.expm(pc.matrix(a)).dtype == "float32"
    assert pc.sqrtm(pc.matrix(a)).dtype == "float32"
    assert pc.logm(pc.matrix(a)).dtype == "float64"


def test_logm_is_double_for_single_input():
    a = _dense(5, "float32", shift=3.0)
    got = pc.logm(pc.matrix(a))
    assert got.dtype == "float64"
    _close(got, _ref("logm", a.astype(np.float64)), 1e-9)


def test_real_with_complex_pairs_stays_real():
    a = np.array([[1.0, -2.0, 0.3], [2.0, 1.0, 0.1], [0.0, 0.2, 2.0]])  # eigenvalues 1 +- 2i, ~2
    for fn in ("sqrtm", "logm"):
        got = getattr(pc, fn)(pc.matrix(a))
        assert got.dtype == "float64"
        _close(got, _ref(fn, a), 1e-10)


def test_negative_eigenvalue_gives_complex():
    a = np.array([[-2.0, 1.0], [0.5, 3.0]])
    for fn in ("sqrtm", "logm"):
        got = getattr(pc, fn)(pc.matrix(a))
        assert got.dtype == "complex_float64"
        _close(got, _ref(fn, a), 1e-10)
    s = pc.sqrtm(pc.matrix(a.astype(np.float32)))
    assert s.dtype == "complex_float32"


def test_identities():
    a = _dense(25, "float64", seed=11, shift=2.0)
    A = pc.matrix(a)
    np.testing.assert_allclose(to_np(pc.expm(pc.logm(A))), a, atol=1e-10)
    s = pc.sqrtm(A)
    np.testing.assert_allclose(to_np(s @ s), a, atol=1e-10)
    c = _dense(20, "complex128", seed=12)
    C = pc.matrix(c)
    np.testing.assert_allclose(to_np(pc.expm(pc.logm(C))), c, atol=1e-10)
    s = pc.sqrtm(C)
    np.testing.assert_allclose(to_np(s @ s), c, atol=1e-10)


@pytest.mark.parametrize("fn", ["expm", "sqrtm", "logm"])
def test_views(fn):
    a = _dense(6, "complex128", seed=2, shift=3.0)
    A = pc.matrix(a)
    for view, ref in ((A.T, a.T), (2 * A, 2 * a), (A.conj(), a.conj()), (A[1:5, 1:5], a[1:5, 1:5])):
        _close(getattr(pc, fn)(view), _ref(fn, ref), 1e-9)


def test_array_like_input():
    a = [[1.0, 2.0], [0.5, 3.0]]
    _close(pc.expm(a), _ref("expm", np.array(a)), 1e-12)


def test_errors():
    for fn in (pc.expm, pc.sqrtm, pc.logm):
        with pytest.raises(np.linalg.LinAlgError):
            fn(pc.matrix(np.ones((2, 3))))
        with pytest.raises(np.linalg.LinAlgError):
            fn(pc.vector([1.0, 2.0]))
    bad = pc.matrix(np.array([[1.0, np.nan], [0.0, 1.0]]))
    for fn in (pc.sqrtm, pc.logm):
        with pytest.raises(ValueError):
            fn(bad)
    with pytest.raises(np.linalg.LinAlgError):
        pc.logm(pc.matrix(np.array([[1.0, 2.0], [2.0, 4.0]])))  # singular (exact 0 in the Schur form)


def test_expm_nonfinite_gives_nan():
    got = to_np(pc.expm(pc.matrix(np.array([[1.0, np.nan], [0.5, 2.0]]))))
    assert np.isnan(got).all()


def test_empty():
    for fn in (pc.expm, pc.sqrtm, pc.logm):
        r = fn(pc.matrix(np.zeros((0, 0))))
        assert r.shape == (0, 0) and r.dtype == "float64"


def test_sqrtm_singular_warns():
    with pytest.warns(pc.PyCausetLinAlgWarning):
        r = pc.sqrtm(pc.matrix(np.array([[0.0, 1.0], [0.0, 0.0]])))
    assert np.isinf(to_np(r)[0, 1])


# --- diagonal and identity ----------------------------------------------------------------

def _double(a):
    return a.astype(np.complex128 if a.dtype.kind == "c" else np.float64)


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex128", "int32"])
def test_diagonal_keeps_its_class(dtype):
    d = np.array([1.0, 2.0, 3.0, 1.5] if dtype == "int32" else [0.5, 2.0, 3.0, 1.5]).astype(dtype)
    D = pc.diag(d)
    for fn in ("expm", "sqrtm", "logm"):
        got = getattr(pc, fn)(D)
        assert type(got).__name__ == "DiagonalMatrix"
        ref = _ref(fn, _double(np.diag(d)) if fn == "logm" else np.diag(d))
        assert got.dtype == _pc(ref.dtype)
        _close(got, ref, _rtol(ref.dtype))


def test_diagonal_negative_entry():
    D = pc.diag([4.0, -1.0])
    for fn in ("sqrtm", "logm"):
        got = getattr(pc, fn)(D)
        assert type(got).__name__ == "DiagonalMatrix" and got.dtype == "complex_float64"
        _close(got, _ref(fn, np.diag([4.0, -1.0])), 1e-12)
    with pytest.raises(np.linalg.LinAlgError):
        pc.logm(pc.diag([1.0, 0.0]))


def test_identity():
    for fn, f in (("expm", np.exp), ("sqrtm", np.sqrt), ("logm", np.log)):
        got = getattr(pc, fn)(2.5 * pc.identity(3))
        assert type(got).__name__ == "IdentityMatrix"
        np.testing.assert_allclose(to_np(got), f(2.5) * np.eye(3), rtol=1e-14)
    got = pc.sqrtm(-4 * pc.identity(2))
    assert got.dtype == "complex_float64"
    np.testing.assert_allclose(to_np(got), 2j * np.eye(2))


# --- symmetric family -------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_symmetric_keeps_its_class(dtype):
    rng = np.random.default_rng(4)
    x = rng.standard_normal((8, 8))
    s = (x @ x.T / 8 + np.eye(8)).astype(dtype)
    S = pc.symmetric(s)
    for fn in ("expm", "sqrtm", "logm"):
        got = getattr(pc, fn)(S)
        assert type(got).__name__ == "SymmetricMatrix"
        ref = _ref(fn, _double(s) if fn == "logm" else s)
        assert got.dtype == _pc(ref.dtype)
        _close(got, ref, _rtol(ref.dtype))


def test_symmetric_negative_eigenvalue_is_complex_symmetric():
    s = np.array([[1.0, 2.0], [2.0, -3.0]])
    for fn in ("sqrtm", "logm"):
        got = getattr(pc, fn)(pc.symmetric(s))
        assert type(got).__name__ == "SymmetricMatrix" and got.dtype == "complex_float64"
        _close(got, _ref(fn, s), 1e-10)


def test_hermitian():
    rng = np.random.default_rng(5)
    x = rng.standard_normal((6, 6)) + 1j * rng.standard_normal((6, 6))
    h = x @ x.conj().T / 6 + np.eye(6)
    H = pc.hermitian(h)
    for fn in ("expm", "sqrtm", "logm"):
        got = getattr(pc, fn)(H)
        assert type(got).__name__ == "HermitianMatrix"
        _close(got, _ref(fn, h), 1e-10)
    hn = h - 3 * np.eye(6)  # some negative eigenvalues: neither Hermitian nor symmetric
    got = pc.sqrtm(pc.hermitian(hn))
    assert type(got).__name__ == "DenseMatrix"
    # The principal branch on the negative axis: sqrt(-x + 0j) = +i sqrt(x). (scipy's Schur form
    # gives those eigenvalues imaginary parts of either sign at rounding level, so its root takes
    # -i for some.)
    w, v = np.linalg.eigh(hn)
    _close(got, v @ np.diag(np.sqrt(w.astype(complex))) @ v.conj().T, 1e-10)
    np.testing.assert_allclose(to_np(got @ got), hn, atol=1e-10)
    # a complex factor makes it non-Hermitian: the dense route
    _close(pc.expm(1j * H), _ref("expm", 1j * h), 1e-10)


# --- triangular and causal ----------------------------------------------------------------------

@pytest.mark.parametrize("dtype", ["float64", "complex128", "float32"])
def test_triangular_keeps_the_triangle(dtype):
    rng = np.random.default_rng(6)
    a = np.triu(rng.standard_normal((7, 7)) + 2 * np.eye(7))
    a[np.diag_indices(7)] = np.abs(a[np.diag_indices(7)]) + 0.5
    if dtype == "complex128":
        a = a + 1j * np.triu(rng.standard_normal((7, 7)))
    a = a.astype(dtype)
    T = _upper(a)
    for fn in ("expm", "sqrtm", "logm"):
        got = getattr(pc, fn)(T)
        assert type(got).__name__ == "TriangularMatrix"
        ref = _ref(fn, _double(a) if fn == "logm" else a)
        _close(got, ref, _rtol(ref.dtype))
        # a lower triangle (a transposed view) stays lower
        low = getattr(pc, fn)(T.T)
        _close(low, ref.T, _rtol(ref.dtype))


def test_triangular_large_scaling():
    a = np.triu(_dense(12, "float64", seed=9)) * 20 + np.diag(np.linspace(-5, 5, 12))
    _close(pc.expm(_upper(a)), _ref("expm", a), 1e-9)


def test_triangular_negative_diagonal_is_complex():
    a = np.array([[-1.0, 2.0, 0.5], [0.0, 2.0, 1.0], [0.0, 0.0, 3.0]])
    for fn in ("sqrtm", "logm"):
        got = getattr(pc, fn)(_upper(a))
        assert type(got).__name__ == "TriangularMatrix" and got.dtype == "complex_float64"
        _close(got, _ref(fn, a), 1e-10)


def test_strictly_triangular():
    rng = np.random.default_rng(8)
    a = np.triu(rng.standard_normal((9, 9)), 1)
    got = pc.expm(_upper(a, has_diagonal=False))
    assert type(got).__name__ == "TriangularMatrix"
    _close(got, _ref("expm", a), 1e-12)
    with pytest.raises(np.linalg.LinAlgError):
        pc.logm(_upper(a, has_diagonal=False))


def test_causal_matrix():
    c = pc.causal_matrix(np.triu(np.random.default_rng(1).random((30, 30)) < 0.3, 1))
    e = pc.expm(c)
    assert type(e).__name__ == "TriangularMatrix" and e.dtype == "float64"
    ref = _ref("expm", to_np(c).astype(np.float64))
    _close(e, ref, 1e-12)
    np.testing.assert_array_equal(np.diag(to_np(e)), np.ones(30))
    _close(pc.expm(c.T), ref.T, 1e-12)


def test_causet():
    cs = pc.spacetime.MinkowskiDiamond(2).sprinkle(200, seed=3)
    e = pc.expm(cs.C)
    _close(e, _ref("expm", to_np(cs.C).astype(np.float64)), 1e-10)


def test_expm_of_a_causal_matrix_is_planned_like_the_dense_one():
    # The strictly triangular series (one product per chain length, about n^3.1) skipped the
    # memory plan: under a 1 MB limit, and at n = 40,000, it ran on (docs test). It is the
    # triangular scaling and squaring now, refused up front like the dense route.
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(1000, seed=1).C
    old = pc.get_memory_limit()
    pc.set_memory_limit(1 << 20)
    try:
        with pytest.raises(MemoryError):
            pc.expm(C)
    finally:
        pc.set_memory_limit(old)


@pytest.mark.parametrize("v", [np.inf, -np.inf, 2.0, -3.0, 1 + 2j])
def test_expm_of_a_1x1_matrix_is_exp_of_its_value_as_scipys(v):
    """Catalog 687 (hunt 18, H18-3): the Pade route gave nan for [[inf]] and [[-inf]]; scipy
    takes exp of the value (inf, 0), as a DiagonalMatrix already did."""
    a = np.array([[v]])
    for make in (pc.matrix, _upper):
        assert pc.to_numpy(pc.expm(make(a))).item() == sl.expm(a).item()


@pytest.mark.parametrize("fn", ["sqrtm", "logm"])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_sqrtm_and_logm_refuse_infs_and_nans_in_every_class(fn, bad):
    """Catalog 687: a SymmetricMatrix (and a diagonal) returned nan, with LAPACK printing a DLASCL
    complaint; scipy refuses the input (check_finite), as the dense route did."""
    s = np.array([[4.0, 1.0], [1.0, bad]])
    for m in (pc.matrix(s), pc.symmetric(s), pc.diag([4.0, bad]), _upper(np.triu(s))):
        with pytest.raises(ValueError, match="infs or NaNs"):
            getattr(pc, fn)(m)
