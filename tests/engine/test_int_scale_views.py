"""Every consumer reads a scaled integer matrix correctly (F-042 / LAZY.md L1).

`k * A` on an integer matrix may be an O(1) view (factor stored, storage shared). The failure
this guards against is F-001: readers that ignore the factor. Each consumer below is compared
with the exact computation. Integer arithmetic does not wrap (value bounds, PLAN F1.4a): `k * A`
whose values leave A's dtype is the view over a widened copy, and every result's dtype is the
bounds-chosen one (tests/value_bounds.py).
"""
from __future__ import annotations

import pycauset as pc

import numpy as np
import pytest

from tests import value_bounds
from tests.conftest import LAZY, requires_lazy, to_np

N = 9
DTYPES = ["int8", "int16", "int32", "int64", "uint8", "uint32", "uint64"]
FACTORS = [3, -2, 0, 127]


def _pair(dtype, rng):
    info = np.iinfo(dtype)
    lo, hi = max(info.min, -100), min(info.max, 100)
    a = rng.integers(lo, hi, size=(N, N)).astype(dtype)
    if dtype == "int64":
        a[0, 0] = 2**53 + 12345  # beyond 2**53: must stay exact (and x 127 x 5 fits int64)
    return a


def _scaled(a, k, dtype):
    """(dtype, exact values) of k * a, by the oracle."""
    dt, vals = value_bounds.expected_scalar("*", a, k, dtype)
    return dt, vals


def _x(a):
    return np.asarray(a).astype(object)


# Each consumer: (PyCauset, the exact result from the exact values of m and m's dtype).
CONSUMERS = {
    "getitem": (lambda m: np.array([[m[i, j] for j in range(N)] for i in range(N)], dtype=object), lambda a, dt: _x(a)),
    "get": (lambda m: np.array([[m.get(i, j) for j in range(N)] for i in range(N)], dtype=object), lambda a, dt: _x(a)),
    "to_numpy": (lambda m: to_np(m), lambda a, dt: _x(a)),
    "T": (lambda m: to_np(m.T), lambda a, dt: _x(a).T),
    "slice": (lambda m: to_np(m[2:7, 1:8]), lambda a, dt: _x(a)[2:7, 1:8]),
    "neg": (lambda m: to_np(-m), lambda a, dt: -_x(a)),
    "times_again": (lambda m: to_np(m * 5), lambda a, dt: _x(a) * 5),
    "plus_matrix": (lambda m: to_np(m + pc.matrix(np.ones((N, N), dtype=str(m.dtype)))), lambda a, dt: _x(a) + 1),
    "T_plus_matrix": (lambda m: to_np(m.T + pc.matrix(np.ones((N, N), dtype=str(m.dtype)))),
                      lambda a, dt: _x(a).T + 1),
    "plus_scalar": (lambda m: to_np(m + 1), lambda a, dt: _x(a) + 1),
    "matmul": (lambda m: to_np(m @ pc.matrix(np.eye(N, dtype=str(m.dtype)))), lambda a, dt: _x(a)),
    "matvec": (lambda m: to_np(m @ pc.vector(np.ones(N, dtype=str(m.dtype)))), lambda a, dt: _x(a).sum(axis=1)),
    "vecmat": (lambda m: to_np(pc.vector(np.ones(N, dtype=str(m.dtype))) @ m).ravel(),  # row vector
               lambda a, dt: _x(a).sum(axis=0)),
    "sum": (lambda m: np.asarray(pc.sum(m)), lambda a, dt: np.asarray(int(_x(a).sum()))),
    "invert": (lambda m: to_np(~m), lambda a, dt: _x(~np.array(a.tolist(), dtype=dt))),
}


def _save_load(m, tmp_path):
    p = tmp_path / "v.pycauset"
    pc.save(m, p)
    return to_np(pc.load(p))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("k", FACTORS)
@pytest.mark.parametrize("consumer", list(CONSUMERS))
def test_scaled_integer_matrix_consumers(dtype, k, consumer, rng):
    a = _pair(dtype, rng)
    m = pc.matrix(a) * k
    dt, ref = _scaled(a, k, dtype)
    assert ref is not None and m.dtype == dt
    pc_fn, np_fn = CONSUMERS[consumer]
    expected = np_fn(ref, dt)
    if consumer in ("matvec", "vecmat"):
        # M @ v is matmul (F-095): an integer result that overflows its dtype raises (F-055).
        info = np.iinfo(dt)
        if min(expected.flat) < info.min or max(expected.flat) > info.max:
            with pytest.raises(OverflowError):
                pc_fn(m)
            return
    got = pc_fn(m)
    np.testing.assert_array_equal(np.asarray(got).astype(object), expected)


@pytest.mark.parametrize("dtype", ["int32", "int64", "uint8"])
def test_scaled_integer_matrix_save_load(dtype, rng, tmp_path):
    a = _pair(dtype, rng)
    m = pc.matrix(a) * 3
    np.testing.assert_array_equal(_save_load(m, tmp_path).astype(object), _x(a) * 3)


@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_chained_scaling_folds_exactly(dtype, rng):
    a = _pair(dtype, rng)
    m = 2 * (3 * (5 * pc.matrix(a)))
    np.testing.assert_array_equal(to_np(m).astype(object), _x(a) * 30)


def test_source_unchanged_after_writing_into_scaled_view(rng):
    a = _pair("int32", rng)
    src = pc.matrix(a)
    v = src * 3
    v[0, 1] = 7
    assert v[0, 1] == 7 and src[0, 1] == a[0, 1]
    np.testing.assert_array_equal(to_np(src), a)


@requires_lazy
def test_integer_scaling_is_a_view():
    a = pc.matrix(np.arange(16, dtype=np.int32).reshape(4, 4))
    v = 5 * (3 * (2 * a))
    assert v.scalar == 30 and v.dtype == "int32"  # O(1): one folded factor, shared storage
    np.testing.assert_array_equal(to_np(v), np.arange(16, dtype=np.int32).reshape(4, 4) * 30)


@pytest.mark.parametrize("dtype", ["int16", "int64"])
def test_triangular_integer_views(dtype):
    t = pc.TriangularMatrix(6, dtype=dtype)
    t[0, 3] = 7
    t[1, 5] = -4
    tn = to_np(t)
    v = t * -5
    assert type(v) is pc.TriangularMatrix and v.dtype == dtype
    np.testing.assert_array_equal(to_np(v), tn * -5)
    np.testing.assert_array_equal(to_np(v + 1), tn * -5 + 1)
    np.testing.assert_array_equal(to_np(v @ t), (tn * -5) @ tn)
    np.testing.assert_array_equal(to_np(v.T), (tn * -5).T)


def test_mixed_consumers_of_integer_views(rng):
    a = rng.integers(-9, 9, (6, 6)).astype(np.int32)
    f = rng.standard_normal((6, 6))
    v, ref = pc.matrix(a) * 3, a * 3
    np.testing.assert_allclose(to_np(v @ pc.matrix(f)), ref @ f)
    np.testing.assert_allclose(to_np(v + pc.matrix(f)), ref + f)
    np.testing.assert_allclose(to_np(v * 2.5), ref * 2.5)
    np.testing.assert_allclose(to_np(v / 2), ref / 2)
    assert pc.trace(v) == np.trace(ref)
    np.testing.assert_allclose(pc.norm(v), np.linalg.norm(ref))
    c = pc.causal_matrix(6, seed=2)
    np.testing.assert_array_equal(to_np(c @ v), to_np(c).astype(np.int32) @ ref)


def _sym_int(kind, dtype, rng):
    m = (pc.SymmetricMatrix if kind == "symmetric" else pc.AntiSymmetricMatrix)(N, dtype=dtype)
    for i in range(N):
        for j in range(i if kind == "symmetric" else i + 1, N):
            m[i, j] = int(rng.integers(-40, 40))
    if dtype == "int64":
        m[0, 1] = 2**53 + 77
    return m


@pytest.mark.parametrize("kind", ["symmetric", "antisymmetric"])
@pytest.mark.parametrize("dtype", ["int8", "int32", "int64"])
@pytest.mark.parametrize("k", [3, -2])
def test_symmetric_integer_views(kind, dtype, k, rng, tmp_path):
    m = _sym_int(kind, dtype, rng)
    a = to_np(m)
    v = m * k
    dt, ref = _scaled(a, k, dtype)
    assert type(v) is type(m) and v.dtype == dt
    if LAZY and dt == dtype:  # O(1) view carrying the factor
        assert v.scalar == k
    np.testing.assert_array_equal(to_np(v).astype(object), ref)
    np.testing.assert_array_equal(np.array([[v[i, j] for j in range(N)] for i in range(N)], dtype=object), ref)
    np.testing.assert_array_equal(to_np(v.T).astype(object), ref.T)
    np.testing.assert_array_equal(to_np(-v).astype(object), -ref)
    np.testing.assert_array_equal(to_np(v * 5).astype(object), ref * 5)
    np.testing.assert_array_equal(to_np(v + 1).astype(object), ref + 1)
    np.testing.assert_array_equal(to_np(v + pc.matrix(np.ones((N, N), dtype=str(v.dtype)))).astype(object), ref + 1)
    p = tmp_path / "s.pycauset"
    pc.save(v, p)
    np.testing.assert_array_equal(to_np(pc.load(p)).astype(object), ref)
