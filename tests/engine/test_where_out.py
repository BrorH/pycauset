"""NumPy's `where=` on the element-wise functions and ufuncs (with `out=`): against NumPy, for
masks of every form, every kind of function, structures and the argument rules."""
import pycauset as pc

import numpy as np
import pytest


def _pair(dt="float64", shape=(5, 7), seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(shape) * 3).astype(dt), (rng.standard_normal(shape) * 3).astype(dt)


# (Transcendental functions: the platform's C library, within a few units in the last place of
# NumPy's; the masked elements compared exactly.)
_LIBM = {"hypot", "arctan2", "sin", "exp", "sqrt"}


def _check(got, ref, fn, mask):
    if fn in _LIBM:
        np.testing.assert_allclose(got, ref, rtol=1e-14, atol=0)
        np.testing.assert_array_equal(got[~np.broadcast_to(mask, got.shape)], ref[~np.broadcast_to(mask, ref.shape)])
    else:
        np.testing.assert_array_equal(got, ref)


@pytest.mark.parametrize("fn", ["add", "subtract", "multiply", "divide", "maximum", "hypot", "arctan2"])
def test_binary_where_matches_numpy(fn):
    a, b = _pair()
    mask = np.random.default_rng(1).random(a.shape) < 0.5
    base = np.full(a.shape, -7.0)
    out = pc.matrix(base.copy())
    r = getattr(pc, fn)(pc.matrix(a), pc.matrix(b), out=out, where=pc.matrix(mask))
    assert r is out
    ref = base.copy()
    getattr(np, fn)(a, b, out=ref, where=mask)
    _check(np.asarray(out), ref, fn, mask)


@pytest.mark.parametrize("fn", ["sin", "exp", "sqrt", "absolute", "negative"])  # (negative: the ufunc protocol)
def test_unary_where_matches_numpy(fn):
    a, _ = _pair()
    a = np.abs(a) if fn == "sqrt" else a
    mask = np.random.default_rng(2).random(a.shape) < 0.5
    out = pc.matrix(np.zeros(a.shape))
    getattr(pc, fn, getattr(np, fn))(pc.matrix(a), out=out, where=mask)
    ref = np.zeros(a.shape)
    getattr(np, fn)(a, out=ref, where=mask)
    _check(np.asarray(out), ref, fn, mask)


def test_numpy_ufunc_protocol_where():
    a, b = _pair()
    mask = a > 0
    out = pc.matrix(np.ones(a.shape))
    r = np.add(pc.matrix(a), pc.matrix(b), out=out, where=mask)
    assert r is out
    ref = np.ones(a.shape)
    np.add(a, b, out=ref, where=mask)
    np.testing.assert_array_equal(np.asarray(out), ref)
    out2 = pc.matrix(np.ones(a.shape))
    np.exp(pc.matrix(a), out=(out2,), where=mask)
    ref2 = np.ones(a.shape)
    np.exp(a, out=ref2, where=mask)
    np.testing.assert_array_equal(np.asarray(out2), ref2)


def test_the_safe_divide_idiom():
    a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    b = np.array([[0.0, 2.0, 0.0], [4.0, 0.0, 3.0]])
    out = pc.matrix(np.zeros_like(a))
    pc.divide(pc.matrix(a), pc.matrix(b), out=out, where=pc.matrix(b) != 0)
    np.testing.assert_array_equal(np.asarray(out), np.divide(a, b, out=np.zeros_like(a), where=b != 0))


def test_masks_broadcast_and_scalars():
    a, b = _pair()
    for mask in (np.array([True, False, True, False, True, False, True]), np.array([[True], [False], [True],
                                                                                    [False], [True]]),
                 False, np.False_):
        out = pc.matrix(np.full(a.shape, 2.5))
        pc.add(pc.matrix(a), pc.matrix(b), out=out, where=mask)
        ref = np.full(a.shape, 2.5)
        np.add(a, b, out=ref, where=mask)
        np.testing.assert_array_equal(np.asarray(out), ref)
    out = pc.matrix(np.zeros(a.shape))  # True (and NumPy's True) is no mask at all
    pc.add(pc.matrix(a), pc.matrix(b), out=out, where=np.True_)
    np.testing.assert_array_equal(np.asarray(out), a + b)


def test_vectors_and_integers():
    x = np.arange(6, dtype=np.int64)
    out = pc.vector(np.full(6, 100, np.int64))
    pc.multiply(pc.vector(x), 3, out=out, where=x % 2 == 0)
    ref = np.full(6, 100, np.int64)
    np.multiply(x, 3, out=ref, where=x % 2 == 0)
    np.testing.assert_array_equal(np.asarray(out), ref)


def test_out_is_its_own_operand():
    a, b = _pair()
    mask = a > b
    m = pc.matrix(a.copy())
    pc.add(m, pc.matrix(b), out=m, where=mask)
    ref = a.copy()
    np.add(ref, b, out=ref, where=mask)
    np.testing.assert_array_equal(np.asarray(m), ref)


def test_a_bool_output_and_a_bool_mask_of_bits():
    a, b = _pair()
    out = pc.matrix(np.zeros(a.shape, bool))
    mask = pc.matrix(np.random.default_rng(3).random(a.shape) < 0.5)
    np.greater(pc.matrix(a), pc.matrix(b), out=out, where=mask)
    ref = np.zeros(a.shape, bool)
    np.greater(a, b, out=ref, where=np.asarray(mask))
    np.testing.assert_array_equal(np.asarray(out), ref)


def test_a_triangle_into_a_dense_output():
    a, _ = _pair(shape=(6, 6))
    t = pc.triu(pc.matrix(a))
    mask = np.random.default_rng(4).random((6, 6)) < 0.5
    out = pc.matrix(np.full((6, 6), 9.0))
    pc.multiply(t, 2.0, out=out, where=mask)
    ref = np.full((6, 6), 9.0)
    np.multiply(np.triu(a), 2.0, out=ref, where=mask)
    np.testing.assert_array_equal(np.asarray(out), ref)


def test_rules():
    a, b = _pair()
    with pytest.raises(TypeError, match="needs out="):
        pc.add(pc.matrix(a), pc.matrix(b), where=a > 0)
    with pytest.raises(TypeError, match="no casting"):
        pc.add(pc.matrix(a), pc.matrix(b), out=pc.matrix(np.zeros(a.shape, np.float32)), where=a > 0)
    out = pc.matrix(np.zeros(a.shape))
    with pytest.raises(ValueError):
        pc.add(pc.matrix(a), pc.matrix(b), out=out, where=np.ones((2, 2), bool))
