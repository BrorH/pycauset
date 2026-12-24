"""Routines moved onto shared layers by the shared-layer audit (2026-12-24,
/mnt/project-files/analysis/shared-layer-audit/): the derived-value cache for the top-k solvers,
chain ranks and pinv; out= for round and clip through the one destination rule; progress names
for pc.synthetic and Spacetime.sprinkle."""
from __future__ import annotations

import numpy as np
import pytest

import pycauset as pc

native = pc._native


def _hits():
    return native._derived_cache_stats()[0]


def _symmetric(n=40, seed=3):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n))
    return a + a.T


def test_topk_eigenvalues_are_cached_by_k_and_tolerance():
    a = _symmetric()
    m = pc.matrix(a)
    first = np.asarray(pc.eigvalsh(m, k=3))
    before = _hits()
    second = np.asarray(pc.eigvalsh(m, k=3))
    assert _hits() == before + 1
    np.testing.assert_array_equal(first, second)
    # Another k is another question.
    before = _hits()
    four = np.asarray(pc.eigvalsh(m, k=4))
    assert _hits() == before
    assert four.shape == (4,)
    ref = np.linalg.eigvalsh(a)
    np.testing.assert_allclose(np.sort(np.abs(first)), np.sort(np.abs(ref))[-3:], rtol=1e-8)


def test_topk_vectors_cached_as_independent_copies_and_dropped_by_a_write():
    a = _symmetric()
    m = pc.matrix(a)
    w1, v1 = pc.eigh(m, k=2)
    before = _hits()
    w2, v2 = pc.eigh(m, k=2)
    assert _hits() == before + 1
    np.testing.assert_array_equal(np.asarray(v1), np.asarray(v2))
    v2[0, 0] = 123.0  # a returned copy is the caller's own
    _, v3 = pc.eigh(m, k=2)
    assert np.asarray(v3)[0, 0] != 123.0
    m[0, 0] = m[0, 0] + 1.0  # a write drops the entry
    before = _hits()
    pc.eigh(m, k=2)
    assert _hits() == before


def test_pinv_is_cached_and_follows_a_factor():
    rng = np.random.default_rng(5)
    a = rng.standard_normal((7, 4))
    m = pc.matrix(a)
    p = np.asarray(pc.pinv(m))
    before = _hits()
    np.testing.assert_array_equal(np.asarray(pc.pinv(m)), p)
    assert _hits() == before + 1
    np.testing.assert_allclose(np.asarray(pc.pinv(2.0 * m)), np.linalg.pinv(2.0 * a), rtol=1e-10, atol=1e-12)


def test_chain_ranks_are_cached():
    c = pc.synthetic.transitive_percolation(0.2, 200, seed=7)
    first = c.longest_chain()
    before = _hits()
    np.testing.assert_array_equal(np.asarray(c.longest_chain()), np.asarray(first))
    assert _hits() > before


@pytest.mark.parametrize("fn", ["round", "clip"])
def test_round_and_clip_write_into_out(fn):
    a = np.array([[0.26, -1.74, 3.5], [2.49, -0.5, 7.0]])
    m = pc.matrix(a)
    out = pc.empty((2, 3), dtype="float64") if hasattr(pc, "empty") else pc.matrix(np.zeros((2, 3)))
    if fn == "round":
        r = pc.round(m, 1, out=out)
        want = np.round(a, 1)
    else:
        r = pc.clip(m, -1.0, 3.0, out=out)
        want = np.clip(a, -1.0, 3.0)
    assert r is out
    np.testing.assert_array_equal(np.asarray(out), want)


def test_out_of_another_dtype_is_refused():
    m = pc.matrix(np.array([[0.5, 1.5]]))
    out = pc.matrix(np.zeros((1, 2), dtype=np.int32))
    with pytest.raises(TypeError):
        pc.clip(m, 0.0, 1.0, out=out)


def test_synthetic_and_sprinkle_are_named_operations():
    assert getattr(pc.synthetic.transitive_percolation, "__pycauset_named__", False)
    assert getattr(pc.synthetic.chain, "__pycauset_named__", False)
    assert getattr(pc.spacetime.MinkowskiDiamond.sprinkle, "__pycauset_named__", False)
