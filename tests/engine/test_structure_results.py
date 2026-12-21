"""Results that keep their structure (R2.md §6): the class of a result follows from the operation's
declared algebra (Pattern.hpp, StructureResolver.hpp), not from a rule per operation."""
import pycauset as pc

import numpy as np
import pytest

rng = np.random.default_rng(2026)


def _complex(shape):
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def _hermitian(n):
    z = _complex((n, n))
    return z + z.conj().T


@pytest.mark.parametrize("dtype", ["complex_float32", "complex_float64"])
@pytest.mark.parametrize("f, kind", [
    (lambda h: 1j * h, pc.SkewHermitianMatrix),
    (lambda h: h * -2j, pc.SkewHermitianMatrix),
    (lambda h: h / 1j, pc.SkewHermitianMatrix),
    (lambda h: 1j * (1j * h), pc.HermitianMatrix),
    (lambda h: h * (1 + 1j), pc.DenseMatrix),
])
def test_an_imaginary_factor_swaps_the_hermitian_kinds(dtype, f, kind):
    x = _hermitian(5).astype(np.complex64 if dtype == "complex_float32" else np.complex128)
    r = f(pc.hermitian(x))
    assert type(r) is kind
    np.testing.assert_allclose(pc.to_numpy(r), f(x), rtol=1e-6)


def test_a_zero_on_the_diagonal_keeps_s_over_h_dense():
    # 2 / 0 is inf + nan j: not a Hermitian diagonal value.
    x = _hermitian(4)
    x[1, 1] = 0
    r = 2 / pc.hermitian(x)
    assert type(r) is pc.DenseMatrix
    assert np.isnan(pc.to_numpy(r)[1, 1].imag)
    assert type(2 / pc.hermitian(_hermitian(4) + 20 * np.eye(4))) is pc.HermitianMatrix


@pytest.mark.parametrize("f, kind", [
    (lambda a: a + a.H, pc.HermitianMatrix),
    (lambda a: a - a.H, pc.SkewHermitianMatrix),
    (lambda a: a.H - a, pc.SkewHermitianMatrix),
    (lambda a: a * a.H, pc.HermitianMatrix),
    (lambda a: a + a.T, pc.SymmetricMatrix),
    (lambda a: a - a.T, pc.AntiSymmetricMatrix),
    (lambda a: a + a.conj(), pc.DenseMatrix),
])
def test_a_matrix_with_its_conjugate_transpose(f, kind):
    z = _complex((6, 6))
    r = f(pc.matrix(z))
    assert type(r) is kind
    np.testing.assert_allclose(pc.to_numpy(r), f(_NpView(z)).a, rtol=1e-15, atol=1e-15)


class _NpView:
    """NumPy's array with .H / .T as the engine names them."""

    def __init__(self, a):
        self.a = a

    H = property(lambda self: _NpView(self.a.conj().T))
    T = property(lambda self: _NpView(self.a.T))
    conj = lambda self: _NpView(self.a.conj())  # noqa: E731
    __add__ = lambda self, o: _NpView(self.a + o.a)  # noqa: E731
    __sub__ = lambda self, o: _NpView(self.a - o.a)  # noqa: E731
    __mul__ = lambda self, o: _NpView(self.a * (o.a if isinstance(o, _NpView) else o))  # noqa: E731


def test_an_infinite_diagonal_keeps_a_minus_a_h_dense():
    z = _complex((4, 4))
    z[2, 2] = complex(np.inf, 1.0)
    assert type(pc.matrix(z) - pc.matrix(z).H) is pc.DenseMatrix


@pytest.mark.parametrize("f", [lambda a: a + a.H, lambda a: a - a.H, lambda a: (a * 2) - (a * 2).T])
def test_the_class_reads_the_diagonal_by_the_diagonal_reader(f):
    """The finite-diagonal check of f(A, A^H) / f(A, A^T) reads the diagonal in one call, its pages
    asked for together: an element at a time, each fault on a mapped file read around it, and
    `A + A.H` of a 2 GB complex64 file read it three times (catalog 578)."""
    n = 512
    A = pc.matrix(_complex((n, n)))
    pc._native._debug_access_count_start()
    r = f(A)
    r[0, 1]
    reads = pc._native._debug_access_count_stop()
    assert reads < n, f"{reads} per-element reads"
    np.testing.assert_allclose(pc.to_numpy(r), f(_NpView(pc.to_numpy(A))).a, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128, np.int64])
@pytest.mark.parametrize("shape", [(5, 5), (7, 4), (4, 7), (300, 260)])
def test_a_matrix_times_its_own_transpose_is_symmetric(dtype, shape):
    a = (rng.standard_normal(shape) * 4).astype(dtype)
    if np.iscomplexobj(a):
        a = a + 1j * rng.standard_normal(shape).astype(dtype)
    A = pc.matrix(a)
    for got, want in ((A @ A.T, a @ a.T), (A.T @ A, a.T @ a)):
        assert type(got) is pc.SymmetricMatrix
        g = pc.to_numpy(got)
        # NumPy's routine (?syrk on the upper triangle, copied down). Exact for integers; float64
        # to the last ulps: NumPy's OpenBLAS and the engine's may pick other kernels on another
        # CPU (300 x 260 on a CI runner: 206 elements 1 ulp apart).
        if dtype == np.int64:
            np.testing.assert_array_equal(g, want)
        elif dtype == np.float64:
            np.testing.assert_allclose(g, want, rtol=1e-14, atol=1e-14 * np.abs(want).max())
        else:
            np.testing.assert_allclose(g, want, rtol=1e-4, atol=1e-3)
    if np.iscomplexobj(a):
        h = A @ A.H
        assert type(h) is pc.HermitianMatrix
        np.testing.assert_allclose(pc.to_numpy(h), a @ a.conj().T, rtol=1e-4, atol=1e-3)


def test_one_symmetric_matrix_times_itself():
    s = rng.standard_normal((6, 6))
    s = s + s.T
    S = pc.symmetric(s)
    assert type(S @ S) is pc.SymmetricMatrix
    np.testing.assert_allclose(pc.to_numpy(S @ S), s @ s)
    t = pc.symmetric(s + np.eye(6))
    assert type(S @ t) is pc.DenseMatrix  # two symmetric matrices: not symmetric in general
    k = s - s.T + np.triu(s, 1) - np.triu(s, 1).T
    K = pc.matrix(k)
    K = K - K.T
    assert type(K) is pc.AntiSymmetricMatrix
    assert type(K @ K) is pc.SymmetricMatrix
    H = pc.hermitian(_hermitian(5))
    assert type(H @ H) is pc.HermitianMatrix


@pytest.mark.parametrize("make, kind", [
    (lambda x: pc.symmetric(x + x.T + 9 * np.eye(5)), pc.SymmetricMatrix),
    (lambda x: pc.hermitian(_hermitian(5) + 9 * np.eye(5)), pc.HermitianMatrix),
    (lambda x: 1j * pc.hermitian(_hermitian(5) + 9 * np.eye(5)), pc.SkewHermitianMatrix),
])
def test_an_inverse_keeps_its_class(make, kind):
    M = make(rng.standard_normal((5, 5)))
    r = pc.inv(M)
    assert type(r) is kind
    np.testing.assert_allclose(pc.to_numpy(r), np.linalg.inv(pc.to_numpy(M)), rtol=1e-10, atol=1e-12)


def test_an_antisymmetric_inverse_is_antisymmetric():
    x = rng.standard_normal((6, 6))
    A = pc.matrix(x)
    r = pc.inv(A - A.T)
    assert type(r) is pc.AntiSymmetricMatrix
    np.testing.assert_allclose(pc.to_numpy(r), np.linalg.inv(x - x.T), rtol=1e-9, atol=1e-9)


def test_a_lower_triangle_inverse_is_lower():
    u = np.triu(rng.standard_normal((5, 5))) + 5 * np.eye(5)
    L = pc.matrix(u).T  # a dense view; its triangle:
    T = pc.TriangularMatrix(5, has_diagonal=True)
    pc._native._debug_fill(T, u)
    r = pc.inv(T.T)
    assert type(r) is pc.TriangularMatrix
    np.testing.assert_allclose(pc.to_numpy(r), np.linalg.inv(u.T), rtol=1e-12)
    np.testing.assert_allclose(pc.to_numpy(r), np.linalg.inv(pc.to_numpy(L)), rtol=1e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
@pytest.mark.parametrize("shape", [(6, 6), (7, 5), (5, 7)])
def test_factors_are_triangles(dtype, shape):
    a = rng.standard_normal(shape).astype(dtype)
    if np.iscomplexobj(a):
        a = a + 1j * rng.standard_normal(shape)
    A = pc.matrix(a)
    m, n = shape
    tol = dict(rtol=1e-4, atol=1e-4)
    q, r = pc.qr(A)
    assert type(r) is (pc.TriangularMatrix if m >= n else pc.DenseMatrix)
    np.testing.assert_allclose(pc.to_numpy(q) @ pc.to_numpy(r), a, **tol)
    p, lo, up = pc.lu(A)
    assert type(lo) is (pc.TriangularMatrix if m <= n else pc.DenseMatrix)
    assert type(up) is (pc.TriangularMatrix if m >= n else pc.DenseMatrix)
    np.testing.assert_allclose((pc.to_numpy(lo) @ pc.to_numpy(up))[pc.to_numpy(p)], a, **tol)
    if m == n:
        s = a @ a.conj().T + m * np.eye(m)
        L = pc.cholesky(pc.matrix(s))
        assert type(L) is pc.TriangularMatrix and L.is_transposed()
        np.testing.assert_allclose(pc.to_numpy(L), np.linalg.cholesky(s), **tol)
        assert type(L @ L.H) is (pc.HermitianMatrix if np.iscomplexobj(a) else pc.SymmetricMatrix)
