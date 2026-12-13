"""The 2D causal matrix computed from the points (R2: coordinates instead of a stored matrix).

`_LightConeOrder2D` multiplies by C, C^T, C - C^T and C + C^T by dominance sums over the points,
with no n x n matrix; its relations are the sprinkle's bit for bit, and its products equal the
stored matrix's (exactly, for integer vectors).
"""

from __future__ import annotations

import pycauset as pc
from pycauset import _pycauset as _native

import numpy as np
import pytest

FORMS = ("causal", "transpose", "antisymmetric", "symmetric")


def _sprinkled(n: int, seed: int):
    c = pc.causet(n=n, spacetime=pc.spacetime.MinkowskiDiamond(2), seed=seed)
    x = c.coordinates(force=True)
    return c, _native._LightConeOrder2D(x[:, 0], x[:, 1])


def _dense(C: np.ndarray, form: str) -> np.ndarray:
    return {"causal": C, "transpose": C.T, "antisymmetric": C - C.T, "symmetric": C + C.T}[form]


@pytest.mark.parametrize("n", [1, 2, 63, 64, 65, 700])
def test_relations_are_the_sprinkles(n):
    c, op = _sprinkled(n, seed=n)
    C = np.asarray(c.C).astype(bool)
    got = np.array([[op.precedes(i, j) for j in range(n)] for i in range(n)], dtype=bool)
    np.testing.assert_array_equal(got, C)


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("w", [1, 3, 4])
def test_products_equal_the_stored_matrix(form, w):
    n = 900
    c, op = _sprinkled(n, seed=7)
    C = np.asarray(c.C).astype(np.float64)
    rng = np.random.default_rng(1)
    x = rng.integers(-50, 50, size=(n, w)).astype(np.float64)  # integer sums are exact in any order
    np.testing.assert_array_equal(op.multiply(x, form), _dense(C, form) @ x)
    np.testing.assert_array_equal(op.multiply(x[:, 0], form), _dense(C, form) @ x[:, 0])
    xf = rng.standard_normal((n, w))
    np.testing.assert_allclose(op.multiply(xf, form), _dense(C, form) @ xf, rtol=1e-12, atol=1e-10)


def test_ties_in_u_v_and_t():
    """Points on each other's light cone (equal u or equal v), at equal times, and repeated
    points: none of them related; the sweep queries a group of equal u before inserting it."""
    t = np.array([0.0, 1.0, 1.0, 1.0, 2.0, 0.5, 0.5, 3.0, 3.0, 1.5])
    x = np.array([0.0, 1.0, -1.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.2])
    op = _native._LightConeOrder2D(t, x)
    u, v = t - x, t + x
    C = ((u[:, None] < u[None, :]) & (v[:, None] < v[None, :])).astype(np.float64)
    assert not C[0, 1] and not C[0, 2] and C[0, 3]  # on the cone: not related
    assert not C[5, 6] and not C[7, 8]  # the same point twice
    x_ = np.arange(1.0, 11.0)[:, None] * np.array([[1.0, 100.0]])
    for form in FORMS:
        np.testing.assert_array_equal(op.multiply(x_, form), _dense(C, form) @ x_)


def test_any_labelling():
    """The labels need not be the time order: the operator is C in the labels given."""
    c, _ = _sprinkled(400, seed=3)
    x = c.coordinates(force=True)
    perm = np.random.default_rng(0).permutation(400)
    op = _native._LightConeOrder2D(x[perm, 0], x[perm, 1])
    C = np.asarray(c.C).astype(np.float64)[np.ix_(perm, perm)]
    v = np.arange(400.0)
    np.testing.assert_array_equal(op.multiply(v, "causal"), C @ v)


def test_top_eigenvalues_of_the_pauli_jordan_form():
    """The block eigensolver on the operator: the k largest eigenvalues of i (C - C^T)."""
    n, k = 1500, 8
    c, op = _sprinkled(n, seed=11)
    C = np.asarray(c.C).astype(np.float64)
    want = np.sort(np.abs(np.linalg.eigvalsh(1j * (C - C.T))))[::-1][:k]
    got = np.asarray(op.eigvals(k, "antisymmetric"))
    assert np.allclose(got.real, 0.0)  # i mu
    np.testing.assert_allclose(np.sort(np.abs(got.imag))[::-1][:k], want, rtol=1e-9)


def test_top_eigenvalues_of_the_symmetric_form():
    n, k = 800, 5
    c, op = _sprinkled(n, seed=5)
    C = np.asarray(c.C).astype(np.float64)
    w = np.linalg.eigvalsh(C + C.T)
    want = w[np.argsort(-np.abs(w))][:k]
    got = np.asarray(op.eigvals(k, "symmetric")).real
    np.testing.assert_allclose(got[:k], want, rtol=1e-9)


def test_bad_input():
    with pytest.raises(ValueError, match="inf or nan"):
        _native._LightConeOrder2D(np.array([0.0, np.nan]), np.array([0.0, 0.0]))
    with pytest.raises(ValueError, match="same length"):
        _native._LightConeOrder2D(np.zeros(3), np.zeros(2))
    op = _native._LightConeOrder2D(np.zeros(3), np.zeros(3))
    with pytest.raises(ValueError, match="form must be"):
        op.multiply(np.zeros(3), "upper")
    with pytest.raises(ValueError, match="n or n x w"):
        op.multiply(np.zeros(4), "causal")
    with pytest.raises(ValueError, match="'antisymmetric' or 'symmetric'"):
        op.eigvals(1, "causal")
    with pytest.raises(IndexError):
        op.precedes(0, 3)
