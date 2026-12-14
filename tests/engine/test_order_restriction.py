"""Restriction (M5, #12): `c.restrict(elements)`, the sub-order on a subset. Points restrict as
points (no bits built), any other set through the restriction family's stored bits."""
from __future__ import annotations

import pickle

import pycauset as pc
from pycauset.spacetime import MinkowskiDiamond

import numpy as np
import pytest


@pytest.mark.parametrize("d", [2, 4])
def test_a_sprinkle_restricts_to_its_points(d, tmp_path):
    c = MinkowskiDiamond(d).sprinkle(700, seed=d)
    C = np.asarray(c.C)
    idx = c.interval(2, 690)
    s = c.restrict(list(reversed(idx)) + [int(idx[0])])  # any order, repeats ignored
    assert s.C._pending  # held as points
    assert s.n == len(idx) and s.density == c.density and s.spacetime is c.spacetime
    np.testing.assert_array_equal(np.asarray(s.labels), idx)
    np.testing.assert_array_equal(s.coordinates(), c.coordinates()[idx])
    np.testing.assert_array_equal(np.asarray(s.C), C[np.ix_(idx, idx)])
    path = tmp_path / "s.pycauset"
    pc.save(s, path)
    t = pc.load(path)
    assert t.density == c.density
    np.testing.assert_array_equal(np.asarray(t.labels), idx)
    np.testing.assert_array_equal(np.asarray(t.C), C[np.ix_(idx, idx)])
    u = pickle.loads(pickle.dumps(s))
    assert u.density == c.density


def test_a_set_of_stored_bits_restricts_through_the_family():
    st = MinkowskiDiamond(3)
    r = pc.CausalSet(n=400, spacetime=st, seed=5)  # bits and a seed: coordinates exist
    m = pc.causet(np.asarray(r.C), labels=np.arange(400) * 3)  # a matrix alone
    rng = np.random.default_rng(1)
    idx = np.unique(rng.integers(0, 400, 150))
    C = np.asarray(r.C)
    for c in (r, m):
        s = c.restrict(idx)
        np.testing.assert_array_equal(np.asarray(s.C), C[np.ix_(idx, idx)])
    s = m.restrict(idx)
    np.testing.assert_array_equal(np.asarray(s.labels), idx * 3)
    s.validate()
    assert m.restrict(range(400)).n == 400
    assert isinstance(m.restrict(range(400)).labels, np.ndarray)


def test_small_and_bad_subsets():
    c = MinkowskiDiamond(2).sprinkle(50, seed=1)
    for c_ in (c, pc.causet(np.asarray(c.C))):
        assert c_.restrict([]).n == 0
        assert c_.restrict([-1]).n == 1
        assert list(c_.restrict(range(50)).labels) == list(range(50))
        with pytest.raises(IndexError):
            c_.restrict([50])
        with pytest.raises(TypeError):
            c_.restrict([1.5])
