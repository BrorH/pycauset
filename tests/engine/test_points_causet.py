"""A sprinkled causal set stores its points; its causal matrix is built from them when first
needed (review/features/POINTS_VS_BITS.md, CAUSAL_SETS_R2.md)."""

from __future__ import annotations

import copy
import pickle

import numpy as np
import pytest

import pycauset as pc
from pycauset import _pycauset as _native


@pytest.mark.parametrize("d", [2, 3, 4])
def test_a_sprinkle_stores_points_and_builds_the_bits_on_use(d):
    st = pc.spacetime.MinkowskiDiamond(d)
    c = st.sprinkle(400, seed=5)
    assert c._matrix is None  # nothing n^2 yet
    f = c.relation_fraction()  # from the points
    assert c._matrix is None
    x = c.coordinates()
    assert x.shape == (400, d) and np.all(np.diff(x[:, 0]) >= 0)
    # The stored points are the ones the seed regenerates.
    regenerated = np.array(_native._make_coordinates(st._native_spacetime(), 400, 5, list(range(400))))
    np.testing.assert_array_equal(x, regenerated)
    C = np.asarray(c.C).astype(bool)  # built now: the sprinkle's bits
    assert c._matrix is not None
    np.testing.assert_array_equal(C, np.asarray(pc.causal_matrix(_native._sprinkle(st._native_spacetime(), 400, 5))).astype(bool))
    assert f == C.sum() / (400 * 399 / 2)


def test_the_three_spellings_give_one_set():
    st = pc.spacetime.MinkowskiDiamond(3)
    a, b, c = st.sprinkle(200, seed=1), pc.sprinkle(st, 200, seed=1), pc.causet(n=200, spacetime=st, seed=1)
    np.testing.assert_array_equal(a.coordinates(), b.coordinates())
    np.testing.assert_array_equal(np.asarray(a.C), np.asarray(c.C))
    assert len(pc.sprinkle(st, density=500.0, seed=2)) > 0


def test_sprinkle_arguments():
    with pytest.raises(TypeError, match="region"):
        pc.sprinkle(None, 10)
    with pytest.raises(TypeError, match="region"):
        pc.sprinkle(pc.spacetime.MinkowskiDiamond, 10)
    with pytest.raises(ValueError, match="n or density"):
        pc.sprinkle(pc.spacetime.MinkowskiDiamond(2))


@pytest.mark.parametrize("build_first", [False, True])
def test_save_writes_the_points(tmp_path, build_first):
    st = pc.spacetime.MinkowskiDiamond(4)
    c = st.sprinkle(3000, seed=9)
    if build_first:
        c.C  # noqa: B018 (the bits built: still saved as points)
    p = tmp_path / "s.pycauset"
    c.save(p)
    assert p.stat().st_size < 3000 * 4 * 8 + 64 * 1024  # the points, not 3000^2 / 16 bytes of bits
    loaded = pc.CausalSet.load(p)
    assert loaded._matrix is None and loaded.seed == 9 and loaded.spacetime == st
    np.testing.assert_array_equal(loaded.coordinates(), c.coordinates())
    np.testing.assert_array_equal(np.asarray(loaded.C), np.asarray(c.C))


def test_a_set_written_to_is_saved_as_its_matrix(tmp_path):
    c = pc.spacetime.MinkowskiDiamond(2).sprinkle(300, seed=4)
    c.C[0, 299] = not c.C[0, 299]
    p = tmp_path / "w.pycauset"
    c.save(p)
    loaded = pc.CausalSet.load(p)
    np.testing.assert_array_equal(np.asarray(loaded.C), np.asarray(c.C))
    assert loaded.seed is None
    with pytest.raises(ValueError, match="written to"):
        c.coordinates()


def test_building_large_bits_is_announced(monkeypatch):
    c = pc.spacetime.MinkowskiDiamond(2).sprinkle(1000, seed=1)
    monkeypatch.setattr(pc.CausalSet, "_ANNOUNCE_BITS_BYTES", 1000)
    with pytest.warns(pc.PyCausetPerformanceWarning, match="building the causal matrix of 1000 elements"):
        c.C  # noqa: B018


def test_copies_keep_the_points_and_laziness():
    c = pc.spacetime.MinkowskiDiamond(3).sprinkle(250, seed=3)
    for d in (pickle.loads(pickle.dumps(c)), copy.deepcopy(c)):
        assert d._matrix is None and d.seed == 3
        np.testing.assert_array_equal(d.coordinates(), c.coordinates())
        np.testing.assert_array_equal(np.asarray(d.C), np.asarray(c.C))


def test_printing_an_unbuilt_set_does_not_build_it():
    c = pc.spacetime.MinkowskiDiamond(2).sprinkle(50, seed=2)
    assert "computed from its points" in str(c)
    assert c._matrix is None
