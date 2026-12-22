"""Group A speed corners (catalog 277, 345, 397, 409, 411): the routes they take now, and their
values against NumPy."""

import pycauset as pc
from pycauset._internal.context import native

import numpy as np
import pytest


def _bool_symmetric(a):
    s = pc.SymmetricMatrix(a.shape[0], dtype="bool")
    native._debug_fill(s, a.astype(np.complex128))
    return s


@pytest.mark.parametrize("dtype", ["bool", "int8", "int64", "float32", "float64", "complex128"])
def test_any_and_all_read_until_decided(dtype):
    rng = np.random.default_rng(0)
    for case in ("zeros", "ones", "one_nonzero", "one_zero", "random"):
        x = np.ones((9, 70)) if case in ("ones", "one_zero") else np.zeros((9, 70))
        if case == "one_nonzero":
            x[8, 69] = 1
        if case == "one_zero":
            x[4, 33] = 0
        if case == "random":
            x = rng.integers(0, 2, (9, 70)).astype(float)
        x = x.astype(dtype)
        m = pc.matrix(x)
        views = [(m, x), (m.T, x.T)] + ([] if dtype == "bool" else [(m * 0, x * 0), (m * 2, x * 2)])
        for got, want in views:
            assert bool(got.any()) == bool(want.any())
            assert bool(got.all()) == bool(want.all())
            assert native._debug_last_kernel_trace() == "reduce.contains"
    assert pc.matrix(np.array([[np.nan]])).any() and pc.matrix(np.array([[np.nan]])).all()
    v = pc.vector(np.array([0.0, 0.0, 1.0]))
    assert v.any() and not v.all()


def test_any_and_all_of_structured_matrices():
    n = 67
    c = pc.causal_matrix(n, populate=False)
    assert not c.any() and not c.all()
    c[0, 5] = True
    assert c.any() and not c.all()
    assert pc.identity(n).any() and not pc.identity(n).all()
    assert pc.identity(1).all()


def test_causal_block_writes_pack_words_and_keep_the_triangle_rule():
    rng = np.random.default_rng(3)
    upper = np.triu(np.ones((150, 150), bool), 1)
    for _ in range(150):
        n = int(rng.integers(1, 150))
        c, ref = pc.causal_matrix(n, populate=False), np.zeros((n, n), bool)
        for _ in range(4):
            r0, r1 = sorted(rng.integers(0, n + 1, 2))
            c0, c1 = sorted(rng.integers(0, n + 1, 2))
            val = bool(rng.integers(0, 2)) if rng.random() < 0.3 else (rng.random((r1 - r0, c1 - c0)) < 0.5)
            if not isinstance(val, bool) and rng.random() < 0.8:
                val &= upper[r0:r1, c0:c1]
            want = ref.copy()
            want[r0:r1, c0:c1] = val
            legal = (r1 - r0) * (c1 - c0) == 0 or not np.tril(want).any()
            if legal:
                c[r0:r1, c0:c1] = val
                ref = want
            else:
                with pytest.raises(ValueError):
                    c[r0:r1, c0:c1] = val
            np.testing.assert_array_equal(np.asarray(c), ref)


def test_symmetric_block_and_paired_writes():
    rng = np.random.default_rng(4)
    for _ in range(60):
        n = int(rng.integers(1, 60))
        s, ref = pc.SymmetricMatrix(n), np.zeros((n, n))
        r0, r1 = sorted(rng.integers(0, n + 1, 2))
        s[r0:r1, r0:r1] = 0.5
        ref[r0:r1, r0:r1] = 0.5
        i, j = rng.integers(0, n, 3), rng.integers(0, n, 3)
        s[i, j] = 7.0
        ref[i, j] = 7.0
        ref[j, i] = 7.0
        np.testing.assert_array_equal(np.asarray(s), ref)


def test_a_bool_symmetric_operand_is_read_as_bits_under_a_dense_result():
    rng = np.random.default_rng(5)
    for n in (1, 63, 64, 65, 130):
        a = rng.random((n, n)) < 0.5
        a |= a.T
        s = _bool_symmetric(a)
        row, d, f = rng.random((1, n)) < 0.5, rng.random((n, n)) < 0.5, rng.random((n, n))
        for x, xv in ((s, a), (s * 2, a * 2), (s * 1j, a * 1j)):
            for o, ov in ((pc.matrix(row), row), (pc.matrix(d), d), (pc.matrix(f), f)):
                xi = xv.astype(np.int64) if xv.dtype == bool else xv
                np.testing.assert_allclose(np.asarray(x + o), xi + ov)
                np.testing.assert_allclose(np.asarray(o * x), ov * xv)
                if not np.iscomplexobj(xv):
                    np.testing.assert_array_equal(np.asarray(x < o), xv < ov)
            np.testing.assert_array_equal(np.asarray(s | pc.matrix(d)), a | d)


def test_a_diagonal_compared_with_a_scalar_reads_the_scalar_once():
    rng = np.random.default_rng(6)
    for n in (1, 5, 4097):
        d = rng.integers(0, 3, n).astype(float)
        D = pc.diag(pc.vector(d))
        for k in (0, 1, 0.5):
            for got, want in ((D == k, np.diag(d) == k), (D >= k, np.diag(d) >= k), (k < D, k < np.diag(d))):
                np.testing.assert_array_equal(np.asarray(got), want)
