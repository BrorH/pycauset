"""A15 (catalog 501): a stepped selection of a dense float / complex matrix is a pending copy that a
matrix-vector product reads where it is used (cpu::selection_gemv), and any other use gathers."""

import pycauset as pc

import numpy as np
import pytest

KEYS = [
    (slice(None, None, 2), slice(None)),
    (slice(None), slice(None, None, 2)),
    (slice(None, None, -1), slice(None)),
    (slice(None), slice(None, None, -1)),
    (slice(None, None, 2), slice(None, None, 3)),
    (slice(3, 600, 2), slice(500, 3, -2)),
    (slice(None, None, -3), slice(None, None, -1)),
]


def _trace():
    return pc._native._debug_last_kernel_trace()


def _source(dt, tr, rng):
    a = rng.standard_normal((700, 640))
    if dt.startswith("complex"):
        a = a + 1j * rng.standard_normal(a.shape)
    a = a.astype(dt)
    A = pc.matrix(a)
    return (A.T, a.T) if tr else (A, a)


@pytest.mark.parametrize("dt", ["float64", "float32", "complex128", "complex64"])
@pytest.mark.parametrize("tr", [False, True])
@pytest.mark.parametrize("key", KEYS)
def test_products_read_the_selection(dt, tr, key):
    rng = np.random.default_rng(5)
    A, a = _source(dt, tr, rng)
    S, s = A[key], a[key]
    assert _trace() == "lazy.selection"
    tol = 1e-4 if dt in ("float32", "complex64") else 1e-12
    x = rng.standard_normal(s.shape[1]).astype(dt)
    y = S @ pc.vector(x)
    assert _trace() == "cpu.matvec.selection_panels"
    assert np.abs(np.asarray(y) - s @ x).max() <= tol * np.abs(s @ x).max()
    xl = rng.standard_normal(s.shape[0]).astype(dt)
    yl = pc.vector(xl) @ S
    assert _trace() == "cpu.matvec.selection_panels"
    assert np.abs(np.asarray(yl) - xl @ s).max() <= tol * np.abs(xl @ s).max()
    y2 = S.T @ pc.vector(xl)
    assert _trace() == "cpu.matvec.selection_panels"
    assert np.abs(np.asarray(y2) - s.T @ xl).max() <= tol * np.abs(s.T @ xl).max()
    # Any other use reads the gathered copy: its values, bit for bit.
    assert np.array_equal(np.asarray(S), s)


def test_product_is_the_copys():
    """The selection's panels are the gathered copy's: the same values, bit for bit."""
    rng = np.random.default_rng(2)
    A, a = _source("float64", False, rng)
    for key in KEYS:
        S = A[key]
        x = pc.vector(rng.standard_normal(S.shape[1]))
        lazy = np.asarray(S @ x)
        copy = A[key].copy()
        assert np.array_equal(np.asarray(copy @ x), lazy)


def test_a_copy_not_a_view():
    """The selection keeps the values it was taken with (copy-on-write), as the eager gather."""
    rng = np.random.default_rng(3)
    A, a = _source("float64", False, rng)
    S = A[::2]
    A[0, 0] = 1e6
    assert S[0, 0] == a[0, 0]
    x = np.ones(640)
    assert np.allclose(np.asarray(S @ pc.vector(x)), a[::2] @ x)
    S[1, 1] = 7.0  # a write to the selection does not reach A
    assert A[2, 1] == a[2, 1]
    assert S[1, 1] == 7.0


def test_declines():
    """Unit steps stay windows; a factor, small selections, integers and arrays gather now; a
    scaled selection or a vector of another dtype multiplies the gathered copy."""
    rng = np.random.default_rng(4)
    A, a = _source("float64", False, rng)
    A[:, 1:5]
    assert _trace() != "lazy.selection"
    (2.0 * A)[::2]
    assert _trace() == "gather_dense"
    A[:20:2]
    assert _trace() == "gather_dense"
    pc.matrix(a.astype(np.int64))[::2]
    assert _trace() == "gather_dense"
    A[[0, 2, 4]]
    assert _trace() == "gather_dense"
    S = A[::2]
    y = (2.0 * S) @ pc.vector(np.ones(640))
    assert np.allclose(np.asarray(y), 2.0 * a[::2].sum(axis=1))
    with pytest.warns(pc.PyCausetDTypeWarning):  # (pycauset's float32 result)
        y = S @ pc.vector(np.ones(640, dtype=np.float32))
    assert np.allclose(np.asarray(y), a[::2].sum(axis=1), rtol=1e-4, atol=1e-3)


def test_file_backed(tmp_path):
    rng = np.random.default_rng(6)
    a = rng.standard_normal((900, 800))
    pc.save(pc.matrix(a), str(tmp_path / "a.pycauset"))
    A = pc.load(str(tmp_path / "a.pycauset"))
    x = rng.standard_normal(400)
    S = A[::-2, ::2]
    y = S @ pc.vector(x)
    assert _trace() == "cpu.matvec.selection_panels"
    assert np.allclose(np.asarray(y), a[::-2, ::2] @ x)
    pc.save(S, str(tmp_path / "s.pycauset"))
    assert np.array_equal(np.asarray(pc.load(str(tmp_path / "s.pycauset"))), a[::-2, ::2])
