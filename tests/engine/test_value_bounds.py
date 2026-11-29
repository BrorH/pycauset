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
