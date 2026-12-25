"""NumPy's reductions (R2 B6 / B7): prod, count_nonzero, std / var (ddof), ptp, argmax / argmin,
the nan forms, every reduction along an axis with keepdims. The semantics the atlas does not see:
exact integer products and their OverflowError, ddof, NumPy's warnings, empty input, errors,
views read in place, bits by popcount, the methods NumPy's functions call."""
from __future__ import annotations

import warnings

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import to_np
from tests.engine._regress import native

REDUCTIONS = ["sum", "prod", "max", "min", "mean", "std", "var", "argmax", "argmin", "count_nonzero", "ptp",
              "nansum", "nanmax", "nanmin", "nanmean"]


def same(got, want):
    """Values, shape and (for arrays) dtype as NumPy's."""
    g = np.asarray(to_np(got) if isinstance(got, (pc.MatrixBase, pc.VectorBase)) else got)
    w = np.asarray(want)
    assert g.shape == w.shape, (g.shape, w.shape)
    if g.ndim:
        assert g.dtype == w.dtype, (g.dtype, w.dtype)
    np.testing.assert_allclose(g.astype(complex), w.astype(complex), rtol=1e-6, equal_nan=True)


def caught(fn):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = fn()
    return r, [str(x.message) for x in w if issubclass(x.category, RuntimeWarning)]


@pytest.mark.parametrize("dt", ["int8", "int64", "uint8", "uint64", "float32", "float64", "complex128", "bool"])
def test_every_reduction_whole_and_along_each_axis_as_numpy(dt):
    a = np.random.default_rng(1).integers(0, 4, (3, 5)).astype(dt)
    m = pc.matrix(a)
    for f in REDUCTIONS:
        if f == "ptp" and dt == "bool":
            continue
        for axis in (None, 0, 1, -1):
            same(getattr(pc, f)(m, axis=axis), getattr(np, f)(a, axis=axis))
        for axis in (0, 1):
            same(getattr(pc, f)(m, axis=axis, keepdims=True), getattr(np, f)(a, axis=axis, keepdims=True))


def test_whole_results_are_python_scalars():
    m = pc.matrix(np.array([[1, -2], [3, 4]], dtype=np.int8))
    assert type(pc.prod(m)) is int and pc.prod(m) == -24
    assert type(pc.argmax(m)) is int and pc.argmax(m) == 3
    assert type(pc.count_nonzero(m)) is int and pc.count_nonzero(m) == 4
    assert type(pc.std(m)) is float and pc.ptp(m) == 6
    assert type(pc.var(pc.matrix(np.array([[1j, 1]])))) is float  # complex input: a real variance


def test_integer_products_are_exact_and_never_wrap():
    a = np.array([[2**31, 2**31 - 1]], dtype=np.int64)
    assert pc.prod(pc.matrix(a)) == 2**31 * (2**31 - 1)
    assert pc.prod(pc.matrix(np.array([[-(2**32), 2**31]], dtype=np.int64))) == -(2**63)
    assert pc.prod(pc.matrix(np.array([[0, 2**62, 2**62]], dtype=np.int64))) == 0  # a zero settles it
    assert pc.prod(pc.matrix(np.full((2, 3), 100, dtype=np.int8))) == 10**12  # int8 in int64, as NumPy
    for dt in ("int64", "uint64"):
        m = pc.matrix(np.full((2, 3), 2**40, dtype=dt))
        for axis in (None, 0, 1):
            with pytest.raises(OverflowError, match="does not fit"):
                pc.prod(m, axis=axis)
    with pytest.raises(OverflowError, match="prod: a column product does not fit"):
        pc.prod(pc.matrix(np.array([[2**62], [-4]], dtype=np.int64)), axis=0)
    same(pc.prod(pc.matrix(np.array([[2.0, 3.0]]))), 6.0)
    assert pc.prod(pc.matrix(np.zeros((0, 3)))) == 1.0


def test_ddof_and_its_warnings():
    a = np.arange(6.0).reshape(2, 3)
    m = pc.matrix(a)
    for ddof in (0, 1, 0.5):
        for f in ("std", "var"):
            for axis in (None, 0, 1):
                same(getattr(pc, f)(m, axis=axis, ddof=ddof), getattr(np, f)(a, axis=axis, ddof=ddof))
    assert m.var(ddof=1) == np.var(a, ddof=1) and m.std(axis=0, correction=1) is not None
    r, w = caught(lambda: pc.var(m, axis=0, ddof=2))
    assert np.isinf(to_np(r)).all() and w == ["Degrees of freedom <= 0 for slice"]
    r, w = caught(lambda: pc.std(pc.matrix(np.ones((1, 1))), ddof=1))
    assert np.isnan(r) and w == ["Degrees of freedom <= 0 for slice"]
    with pytest.raises(TypeError, match="ddof"):
        pc.var(m, ddof="1")
    with pytest.raises(ValueError, match="simultaneously"):
        m.std(ddof=1, correction=1)


def test_complex_variance_is_real_and_var_is_two_passes():
    a = np.array([[1 + 2j, 3 - 1j, 1e8 + 1j], [2, 1j, -1]])
    same(pc.var(pc.matrix(a)), np.var(a))
    same(pc.std(pc.matrix(a), axis=1), np.std(a, axis=1))
    big = np.array([[1e9 + 1, 1e9 + 2, 1e9 + 3]])  # one pass (E[x^2] - E[x]^2) loses these
    assert pc.var(pc.matrix(big)) == np.var(big)


def test_nan_rules_and_all_nan_warnings():
    nan = np.nan
    a = np.array([[nan, 1, 2], [nan, nan, nan], [3, nan, 0]])
    m = pc.matrix(a)
    for f in REDUCTIONS:
        for axis in (None, 0, 1):
            got, gw = caught(lambda: getattr(pc, f)(m, axis=axis))
            want, ww = caught(lambda: getattr(np, f)(a, axis=axis))
            same(got, want)
            assert set(gw) <= set(ww), (f, axis, gw, ww)
    assert pc.argmax(m) == 0 and pc.argmin(m, axis=1).tolist() == [0, 0, 1]  # the first nan wins
    r, w = caught(lambda: pc.nanmax(m, axis=1))
    assert w == ["All-NaN slice encountered"] and np.isnan(to_np(r)[1])
    r, w = caught(lambda: pc.nanmean(m))
    assert w == [] and r == 1.5
    r, w = caught(lambda: pc.nanmean(pc.matrix(np.full((2, 2), nan))))
    assert np.isnan(r) and w == ["Mean of empty slice"]
    c = np.array([[complex(nan, 1), 1 + 2j], [1 + 3j, 2]])  # complex: lexicographic, nan first
    for f in ("argmax", "argmin", "max", "min", "nanmax", "nanmin"):
        for axis in (None, 0, 1):
            same(getattr(pc, f)(pc.matrix(c), axis=axis), getattr(np, f)(c, axis=axis))
    assert pc.nansum(pc.matrix(np.array([[1, 2]], dtype=np.int32))) == 3  # integers have no nan


def test_empty_input_as_numpy():
    for shape in ((0, 3), (3, 0), (0, 0)):
        a = np.zeros(shape)
        m = pc.matrix(a)
        for f in REDUCTIONS:
            for axis in (None, 0, 1):
                try:
                    want = caught(lambda: getattr(np, f)(a, axis=axis))[0]
                except ValueError:
                    with pytest.raises(ValueError):
                        getattr(pc, f)(m, axis=axis)
                    continue
                same(caught(lambda: getattr(pc, f)(m, axis=axis))[0], want)
    with pytest.raises(ValueError, match="argmax of an empty sequence"):
        pc.argmax(pc.matrix(np.zeros((0, 0))), axis=0)


def test_keyword_errors():
    m = pc.matrix(np.eye(2))
    with pytest.raises(TypeError, match="keepdims=True is supported with an axis only"):
        pc.std(m, keepdims=True)
    with pytest.raises(TypeError, match="axis must be an integer"):
        pc.prod(m, axis=1.0)
    with pytest.raises(ValueError):
        pc.argmax(m, axis=2)
    with pytest.raises(TypeError, match="out=.* is not supported"):
        m.prod(out=np.zeros(2))
    with pytest.raises(TypeError):
        pc.ptp(pc.matrix(np.eye(2, dtype=bool)))  # NumPy: boolean subtract


def test_views_and_structures_are_read_in_place():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((7, 9))
    m = pc.matrix(x)
    s = x[:7, :7] + x[:7, :7].T
    u = np.triu(rng.integers(-3, 4, (6, 6))).astype(np.int16)
    cases = [(m.T, x.T), (m[1:5, 2:8], x[1:5, 2:8]), (pc.matrix(s), s), (2.5 * m, 2.5 * x),
             (pc.matrix(x + 1j * x).conj(), (x + 1j * x).conj()), (pc.matrix(u), u), (pc.matrix(u).T, u.T),
             (pc.identity(4) * 3, np.eye(4) * 3), (pc.diag(pc.vector(np.array([2.0, -1, 5]))), np.diag([2.0, -1, 5]))]
    for mm, xx in cases:
        for f in REDUCTIONS:
            for axis in (None, 0, 1):
                same(getattr(pc, f)(mm, axis=axis), getattr(np, f)(xx, axis=axis))


def test_bits_by_their_words():
    c = pc.causal_matrix(130, seed=3)
    a = to_np(c)
    i8 = a.astype(np.int8)
    cases = [(c, a), (c.T, a.T), (2.5 * c, 2.5 * a), (c - c.T, i8 - i8.T), (c + c.T, i8 + i8.T),
             (pc.matrix(a), a)]
    for mm, xx in cases:
        for f in REDUCTIONS:
            if f == "ptp" and xx.dtype == bool:
                continue
            for axis in (None, 0, 1):
                same(getattr(pc, f)(mm, axis=axis), getattr(np, f)(xx, axis=axis))
    native._debug_clear_kernel_trace()
    assert pc.count_nonzero(c) == int(a.sum())
    assert native._debug_last_kernel_trace() == "reduce.count"
    pc.count_nonzero(c, axis=0)
    assert native._debug_last_kernel_trace() == "reduce.columns"


def test_vectors():
    x = np.array([3.0, 1.0, 4.0, 1.0, 5.0])
    v = pc.vector(x)
    for f in REDUCTIONS:
        same(getattr(pc, f)(v), getattr(np, f)(x))
        same(getattr(pc, f)(v, axis=0), getattr(np, f)(x, axis=0))
        same(getattr(pc, f)(v, axis=0, keepdims=True), getattr(np, f)(x, axis=0, keepdims=True))
        same(getattr(pc, f)(v.reshape(1, -1), axis=1), getattr(np, f)(x[None, :], axis=1))
    same(pc.prod(pc.vector(np.array([2, 3, 7], dtype=np.int8))), 42)


def test_numpy_functions_reach_the_methods():
    x = np.random.default_rng(2).standard_normal((4, 6))
    m = pc.matrix(x)
    for f in ("sum", "prod", "mean", "std", "var", "argmax", "argmin", "max", "min"):
        same(getattr(np, f)(m), getattr(np, f)(x))
        same(getattr(np, f)(m, axis=0), getattr(np, f)(x, axis=0))
        same(getattr(m, f)(axis=1, keepdims=True), getattr(x, f)(axis=1, keepdims=True))
    same(np.std(m, ddof=1), np.std(x, ddof=1))
    same(m.ptp(axis=0), np.ptp(x, axis=0))
    same(np.any(m > 0, axis=0), np.any(x > 0, axis=0))
    same((m > 0).all(axis=1, keepdims=True), (x > 0).all(axis=1, keepdims=True))


@pytest.mark.parametrize("dt", ["float16", "float32", "complex64"])
def test_whole_ptp_is_rounded_to_the_dtype(dt):
    # Catalog 710: the whole range was hi - lo in float64, half an ulp from NumPy's float32 result.
    rng = np.random.default_rng(710)
    x = rng.standard_normal((600, 600)) * 4
    if dt == "complex64":
        x = x + 1j * rng.standard_normal((600, 600)) * 4
    x = x.astype(dt)
    want = np.ptp(x)
    got = pc.ptp(pc.matrix(x))
    assert got == want, (got, want)
    top = np.finfo("float32" if dt == "complex64" else dt).max
    big = np.array([[top, -top / 2]], dtype=dt)  # (the range overflows: inf, as NumPy)
    with np.errstate(over="ignore"):
        assert pc.ptp(pc.matrix(big)) == np.ptp(big)
