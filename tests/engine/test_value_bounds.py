"""Value bounds (review PLAN F1, maintainer decision: integer arithmetic never wraps).

Soundness sweep (F1.5): random chains of integer operations over small dtypes and boundary
values. After each step the result must be exact (Python integers as the reference), its dtype
must hold its values and be no narrower than NumPy's, and `value_bounds` must be its exact
smallest and largest element (a wrongly recorded bound would show here).
"""
from __future__ import annotations

import random
import warnings

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import to_np

DTYPES = ["int8", "uint8", "int16", "uint16", "int32", "int64", "uint64"]
_ORDER = ["int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"]


def _start(dtype, rng, n=4):
    info = np.iinfo(dtype)
    pool = [info.min, info.min + 1, 0, 1, 2, info.max - 1, info.max, -1 if info.min < 0 else 3]
    vals = rng.choice(np.array(pool, dtype=object), size=(n, n))
    return np.array(vals.tolist(), dtype=dtype)


def _bits(d):
    return int("".join(c for c in d if c.isdigit()))


STEPS = {
    "a+b": lambda x, y: (x + y, None),
    "a-b": lambda x, y: (x - y, None),
    "a*b": lambda x, y: (x * y, None),
    "-a": lambda x, y: (-x, None),
    "a+3": lambda x, y: (x + 3, None),
    "a*-2": lambda x, y: (x * -2, None),
    "7-a": lambda x, y: (7 - x, None),
    "a.T": lambda x, y: (x.T, None),
}


@pytest.mark.parametrize("seed", range(40))
def test_random_integer_chains_are_exact_and_sound(seed):
    rng = np.random.default_rng(seed)
    r = random.Random(seed)
    da, db = r.choice(DTYPES), r.choice(DTYPES)
    a, b = _start(da, rng), _start(db, rng)
    x, y = pc.matrix(a), pc.matrix(b)
    ex, ey = a.astype(object), b.astype(object)
    for _ in range(4):
        name = r.choice(list(STEPS))
        uses_b = name in ("a+b", "a-b", "a*b")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                got, _ = STEPS[name](x, y)
            except OverflowError:
                # Only past 64 bits: the exact result must then leave int64 / uint64.
                want, _ = STEPS[name](ex, ey)
                assert min(want.flat) < -2**63 or max(want.flat) > 2**64 - 1 or (
                    min(want.flat) < 0 and max(want.flat) > 2**63 - 1), (seed, name)
                return
            except (TypeError, ValueError):
                return  # bool-only or unsupported pairs: not this sweep's subject
        want, _ = STEPS[name](ex, ey)
        dt = str(got.dtype)
        arr = to_np(got)
        assert np.array_equal(arr.astype(object), want), (seed, name, dt)
        info = np.iinfo(dt)
        assert info.min <= min(want.flat) and max(want.flat) <= info.max, (seed, name, dt)
        pair = {str(x.dtype), str(y.dtype)}
        mixed64 = "uint64" in pair and bool(pair & {"int8", "int16", "int32", "int64"})
        if uses_b and not mixed64:
            np_dt = np.result_type(np.dtype(str(x.dtype)), np.dtype(str(y.dtype))).name
            assert _bits(dt) >= _bits(np_dt), (seed, name, dt, np_dt)  # never narrower than NumPy
        assert got.value_bounds == (int(min(want.flat)), int(max(want.flat))), (seed, name)
        x, ex = got, want


def test_bounds_follow_writes():
    m = pc.matrix(np.array([[1, 2], [3, 4]], dtype=np.int8))
    assert m.value_bounds == (1, 4)
    m[0, 0] = 120
    r = m + m  # the write dropped the kept bounds: 240 needs int16
    assert r.dtype == "int16" and to_np(r)[0, 0] == 240
    m[0, 0] = 1
    assert (m + m).dtype == "int8"


def test_small_values_keep_numpys_dtype_and_views():
    lazy = pc._native._get_lazy()
    m = pc.matrix(np.arange(16, dtype=np.int8).reshape(4, 4))
    v = m * 3  # 45 fits int8: NumPy's dtype, an O(1) factor view
    assert v.dtype == "int8"
    if lazy:
        assert pc._native._storage_version(v) == pc._native._storage_version(m)
    assert (m * 10).dtype == "int16"  # 150 does not fit


@pytest.mark.parametrize("n, dt", [(2, "int8"), (129, "int8"), (130, "int16"), (400, "int16")])
def test_causal_path_counts_take_the_smallest_type(n, dt):
    # PLAN F1.4b: C @ C counts the elements strictly between i and j, at most n - 2.
    c = pc.causal_matrix(n, seed=n)
    r = c @ c
    assert type(r) is pc.TriangularMatrix and r.dtype == dt
    ci = to_np(c).astype(np.int64)
    np.testing.assert_array_equal(to_np(r), ci @ ci)
    r3 = r @ c  # an int8 / int16 count times bits: the bound widens as needed, exactly
    np.testing.assert_array_equal(to_np(r3), (ci @ ci) @ ci)


def test_scalar_results_carry_their_bounds():
    # PLAN F1.2: A + k, A * k, k - A, -A map elements monotonically; the result's extremes are
    # recorded from A's (no scan), and are the exact ones.
    hits = lambda: pc._native._derived_cache_stats()[0]  # noqa: E731
    m = pc.matrix(np.array([[1, -7], [3, 20]], dtype=np.int16))
    assert m.value_bounds == (-7, 20)
    for r, want in ((m + 3, (-4, 23)), (m * -2, (-40, 14)), (5 - m, (-15, 12)), (-m, (-20, 7)), (m * 0, (0, 0))):
        before = hits()
        assert r.value_bounds == want
        assert hits() == before + 1  # kept, not scanned
        a = to_np(r)
        assert (int(a.min()), int(a.max())) == want


@pytest.mark.parametrize("dt", ["int8", "uint8", "int16", "int32", "int64", "uint64", "bool"])
def test_integer_dot_matches_the_matmul_rule(dt):
    # Session 11: integer dot has its own kernel (the 1 x n @ n x 1 product wrote the column out:
    # 0.04x NumPy). The value and the dtype rule are matmul's (value bounds), exact.
    rng = np.random.default_rng(5)
    n = 3000
    hi = 2 if dt == "bool" else min(np.iinfo(dt).max, 100)
    a = rng.integers(0, hi, n).astype(dt)
    b = rng.integers(0, hi, n).astype(dt)
    x, y = pc.vector(a), pc.vector(b)
    exact = int(np.dot(a.astype(object), b.astype(object)))
    got = pc.dot(x, y)
    assert type(got) is int and got == exact
    prod = pc.matrix(a[None, :]) @ pc.matrix(b[:, None])  # the same rule as a product
    assert int(to_np(prod)[0, 0]) == exact
    if dt != "bool":
        assert pc.dot(x * 3, y) == 3 * exact  # a factor view: the typed reader
    big = pc.vector(np.full(4, 2**62, np.int64))
    with pytest.raises(OverflowError):
        pc.dot(big, big)
    u = pc.vector(np.array([2**63 + 1, 1], np.uint64))
    assert pc.dot(u, pc.vector(np.array([1, 0], np.uint64))) == 2**63 + 1


@pytest.mark.parametrize("dt", [np.complex64, np.complex128])
def test_complex_dot_as_numpy(dt):
    rng = np.random.default_rng(6)
    n = 20000
    a = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(dt)
    b = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(dt)
    got = pc.dot(pc.vector(a), pc.vector(b))
    want = np.dot(a.astype(np.complex128), b.astype(np.complex128))
    assert abs(complex(got) - want) <= (1e-4 if dt == np.complex64 else 1e-10) * np.abs(a).dot(np.abs(b))
    got_c = pc.dot(pc.vector(a).conj(), pc.vector(b))  # a conjugated operand: the product path
    want_c = np.dot(np.conj(a).astype(np.complex128), b.astype(np.complex128))
    assert abs(complex(got_c) - want_c) <= (1e-4 if dt == np.complex64 else 1e-10) * np.abs(a).dot(np.abs(b))


@pytest.mark.parametrize("da, db", [("int8", "int8"), ("uint8", "int8"), ("int16", "uint16"), ("int64", "int64"),
                                    ("uint64", "int8"), ("bool", "int8")])
def test_outer_and_cross_do_not_wrap(da, db):
    # PLAN F1.3 (session 11): outer and cross multiplied in NumPy's dtype and wrapped (int8 100 *
    # 100 was 16). The interval of the products chooses the dtype; values are exact.
    rng = np.random.default_rng(7)

    def vals(dt, n):
        if dt == "bool":
            return rng.integers(0, 2, n).astype(bool)
        info = np.iinfo(dt)
        pool = [info.min, info.max, 0, 1, 2] if dt != "uint64" else [2**63 + 3, 7, 0, 1]
        return np.array(rng.choice(np.array(pool, dtype=object), n).tolist(), dtype=dt)

    a, b = vals(da, 4), vals(db, 3)
    want = np.multiply.outer(a.astype(object), b.astype(object))
    fits = (-(2**63) <= min(want.flat) and max(want.flat) <= 2**64 - 1 and
            not (min(want.flat) < 0 and max(want.flat) > 2**63 - 1))
    if not fits:
        with pytest.raises(OverflowError):
            pc.outer(pc.vector(a), pc.vector(b))
    else:
        r = pc.outer(pc.vector(a), pc.vector(b))
        np.testing.assert_array_equal(to_np(r).astype(object), want)
        info = np.iinfo(str(r.dtype))
        assert info.min <= min(want.flat) and max(want.flat) <= info.max
    if da != "bool":
        x, y = vals(da, 3), vals(db if db != "bool" else da, 3)
        cw = np.cross(x.astype(object), y.astype(object))
        try:
            r = pc.cross(pc.vector(x), pc.vector(y))
        except OverflowError:
            assert min(cw) < -(2**63) or max(cw) > 2**64 - 1 or (min(cw) < 0 and max(cw) > 2**63 - 1)
        else:
            np.testing.assert_array_equal(to_np(r).astype(object), cw)


@pytest.mark.parametrize("dt", ["int8", "int32", "uint16", "int64"])
def test_elementwise_results_carry_measured_bounds(dt):
    # PLAN F1.2 (session 11): + - * of two integer arrays measure their result's extremes while
    # writing (a block at a time, in cache); a chain of operations scans its inputs once.
    hits = lambda: pc._native._derived_cache_stats()[0]  # noqa: E731
    rng = np.random.default_rng(8)
    info = np.iinfo(dt)
    a = rng.integers(max(info.min, -50), min(info.max, 50), (300, 300)).astype(dt)
    b = rng.integers(max(info.min, -50), min(info.max, 50), (300, 300)).astype(dt)
    x, y = pc.matrix(a), pc.matrix(b)
    for r, ref in ((x + y, a.astype(object) + b), (x * y, a.astype(object) * b), (x - y, a.astype(object) - b)):
        before = hits()
        assert r.value_bounds == (int(ref.min()), int(ref.max()))
        assert hits() == before + 1  # measured while written, not scanned
