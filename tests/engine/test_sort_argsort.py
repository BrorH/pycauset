"""sort and argsort (the lines family) against NumPy: every dtype, both axes and None, NumPy's
nan and complex orders, structures and views read as values, long lines, argument rules."""
import pycauset as pc

import numpy as np
import pytest

DTYPES = ["bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "float16", "float32",
          "float64", "complex64", "complex128"]


def _data(dt, shape, seed=0):
    rng = np.random.default_rng(seed)
    if dt == "bool":
        return rng.integers(0, 2, shape).astype(bool)
    if dt.startswith("complex"):
        return (rng.integers(-3, 4, shape) + 1j * rng.integers(-3, 4, shape)).astype(dt)
    if dt.startswith("u"):
        return rng.integers(0, 50, shape).astype(dt)
    return rng.integers(-50, 50, shape).astype(dt)


@pytest.mark.parametrize("dt", DTYPES)
@pytest.mark.parametrize("axis", [-1, 0, 1, None])
def test_sort_and_argsort_match_numpy(dt, axis):
    a = _data(dt, (7, 70))  # 70 columns: bool rows past a word
    m = pc.matrix(a)
    s = np.asarray(pc.sort(m, axis=axis))
    np.testing.assert_array_equal(s, np.sort(a, axis=axis))
    assert s.dtype == a.dtype
    p = np.asarray(pc.argsort(m, axis=axis))
    np.testing.assert_array_equal(p, np.argsort(a, axis=axis, kind="stable"))
    assert p.dtype == np.int64


@pytest.mark.parametrize("dt", ["float16", "float32", "float64"])
def test_nan_and_inf_sort_last_as_numpy(dt):
    a = np.array([[np.nan, 1, -np.inf, np.inf, -0.0, np.nan, -2, 0.0]], dt)
    np.testing.assert_array_equal(np.asarray(pc.sort(pc.matrix(a))), np.sort(a))
    np.testing.assert_array_equal(np.asarray(pc.argsort(pc.matrix(a))), np.argsort(a, kind="stable"))


@pytest.mark.parametrize("dt", ["complex64", "complex128"])
def test_complex_nan_order_is_numpys(dt):
    n = np.nan
    vals = [complex(n, n), complex(n, 1), complex(1, n), complex(1, 1), complex(1, -1), complex(-1, 2),
            complex(n, -1), complex(-1, n), complex(0, 0)]
    a = np.array([vals], dt)
    np.testing.assert_array_equal(np.asarray(pc.sort(pc.matrix(a))), np.sort(a))
    np.testing.assert_array_equal(np.asarray(pc.argsort(pc.matrix(a))), np.argsort(a, kind="stable"))


def test_vectors():
    v = np.array([3.0, -1, 2, 2, 0])
    np.testing.assert_array_equal(np.asarray(pc.sort(pc.vector(v))), np.sort(v))
    np.testing.assert_array_equal(np.asarray(pc.argsort(pc.vector(v))), np.argsort(v, kind="stable"))
    assert isinstance(pc.sort(pc.vector(v)), pc.VectorBase)
    row = pc.vector(v).T  # a transposed vector: NumPy's (1, n)
    np.testing.assert_array_equal(np.asarray(pc.sort(row)).reshape(1, -1), np.sort(v.reshape(1, -1)))
    np.testing.assert_array_equal(np.asarray(pc.sort(row, axis=0)).reshape(1, -1), v.reshape(1, -1))
    np.testing.assert_array_equal(np.asarray(pc.sort([3, 1, 2])), [1, 2, 3])


def test_structures_and_views_are_read_as_values():
    a = _data("float64", (9, 9), 3)
    for m, ref in [(pc.triu(pc.matrix(a)), np.triu(a)), (pc.symmetric(a + a.T), a + a.T),
                   (pc.diag(pc.vector(a[0])), np.diag(a[0])), (pc.matrix(a).T, a.T),
                   (pc.matrix(a)[1:7, 2:8], a[1:7, 2:8])]:
        for axis in (0, 1, None):
            np.testing.assert_array_equal(np.asarray(pc.sort(m, axis=axis)), np.sort(ref, axis=axis))
            np.testing.assert_array_equal(np.asarray(pc.argsort(m, axis=axis)),
                                          np.argsort(ref, axis=axis, kind="stable"))


def test_causal_matrix_bits():
    c = pc.causal_matrix(130, seed=4)
    ref = np.asarray(c)
    for axis in (0, 1):
        np.testing.assert_array_equal(np.asarray(pc.sort(c, axis=axis)), np.sort(ref, axis=axis))
        np.testing.assert_array_equal(np.asarray(pc.argsort(c, axis=axis)), np.argsort(ref, axis=axis, kind="stable"))


def test_long_lines_and_many_lines():
    long = _data("int32", (3, 70000), 5)  # a line past one block of values
    np.testing.assert_array_equal(np.asarray(pc.sort(pc.matrix(long))), np.sort(long))
    tall = _data("float32", (5000, 3), 6)  # many short lines: many blocks
    np.testing.assert_array_equal(np.asarray(pc.sort(pc.matrix(tall), axis=0)), np.sort(tall, axis=0))
    np.testing.assert_array_equal(np.asarray(pc.argsort(pc.matrix(tall))), np.argsort(tall, kind="stable"))


def test_empty():
    for shape in [(0, 4), (3, 0)]:
        a = np.zeros(shape)
        for axis in (0, 1):
            assert np.asarray(pc.sort(pc.matrix(a), axis=axis)).shape == shape
            assert np.asarray(pc.argsort(pc.matrix(a), axis=axis)).shape == shape


def test_argument_rules_are_numpys():
    m = pc.matrix(np.ones((2, 2)))
    with pytest.raises(ValueError, match="no fields"):
        pc.sort(m, order="x")
    with pytest.raises(ValueError, match="sort kind"):
        pc.sort(m, kind="bogus")
    with pytest.raises(ValueError, match="at the same time"):
        pc.argsort(m, kind="quicksort", stable=True)
    with pytest.raises(np.exceptions.AxisError):
        pc.sort(m, axis=2)
    with pytest.raises(np.exceptions.AxisError):
        pc.argsort(pc.vector([1.0, 2.0]), axis=1)
    for kind in ("quicksort", "mergesort", "heapsort", "stable"):
        np.testing.assert_array_equal(np.asarray(pc.sort(m, kind=kind)), np.ones((2, 2)))


@pytest.mark.parametrize("dt", ["float16", "float32", "float64"])
@pytest.mark.parametrize("n", [8, 300])  # the comparison route and the radix route
def test_signed_zeros_nan_inf_on_both_routes(dt, n):
    rng = np.random.default_rng(7)
    pool = np.array([np.nan, -0.0, 0.0, np.inf, -np.inf, 1.5, -1.5, 2.0, -3.25], dt)
    a = pool[rng.integers(0, len(pool), (4, n))]
    s = np.asarray(pc.sort(pc.matrix(a)))
    np.testing.assert_array_equal(s, np.sort(a))
    # Signed zeros are kept, each row's as many as it had (NumPy holds them equal: any order).
    np.testing.assert_array_equal(((s == 0) & np.signbit(s)).sum(axis=1), ((a == 0) & np.signbit(a)).sum(axis=1))
    np.testing.assert_array_equal(np.asarray(pc.argsort(pc.matrix(a))), np.argsort(a, kind="stable"))


@pytest.mark.parametrize("dt", ["int8", "uint16", "int32", "uint64", "int64"])
def test_integer_extremes_on_the_radix_route(dt):
    info = np.iinfo(dt)
    rng = np.random.default_rng(8)
    pool = np.array([info.min, info.max, 0, 1, info.min + 1, info.max - 1] + ([-1] if info.min < 0 else []), dt)
    a = pool[rng.integers(0, len(pool), (3, 200))]
    np.testing.assert_array_equal(np.asarray(pc.sort(pc.matrix(a))), np.sort(a))
    np.testing.assert_array_equal(np.asarray(pc.argsort(pc.matrix(a))), np.argsort(a, kind="stable"))
