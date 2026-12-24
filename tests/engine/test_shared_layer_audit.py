"""Routines moved onto shared layers by the shared-layer audit (2026-12-24,
/mnt/project-files/analysis/shared-layer-audit/): the derived-value cache for the top-k solvers,
chain ranks and pinv; out= for round and clip through the one destination rule; progress names
for pc.synthetic and Spacetime.sprinkle."""
from __future__ import annotations

import pycauset as pc

import numpy as np
import pytest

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


def test_topk_answers_are_per_view():
    a = _symmetric()
    m = pc.matrix(a)
    one = np.asarray(pc.eigvalsh(m, k=3))
    np.testing.assert_allclose(np.asarray(pc.eigvalsh(2.0 * m, k=3)), 2.0 * one, rtol=1e-10)
    # Values alone and values with vectors are two entries (neither answers for the other).
    before = _hits()
    w, v = pc.eigh(m, k=3)
    assert _hits() == before
    np.testing.assert_allclose(np.asarray(w), one, rtol=1e-10)
    assert np.asarray(v).shape == (40, 3)


@pytest.mark.parametrize("vectors", [False, True])
def test_topk_answers_are_saved_with_the_file(tmp_path, vectors):
    # (A values-only entry held as a pair with no vectors crashed save: the review of the audit's moves.)
    a = _symmetric()
    m = pc.matrix(a)
    ask = (lambda x: pc.eigh(x, k=3)) if vectors else (lambda x: pc.eigvalsh(x, k=3))
    first = ask(m)
    path = tmp_path / "m.pycauset"
    pc.save(m, path)
    back = pc.load(path)
    before = _hits()
    again = ask(back)
    assert _hits() == before + 1
    for x, y in zip(first if vectors else [first], again if vectors else [again]):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_largest_eigenvalues_are_cached_and_saved(tmp_path):
    rng = np.random.default_rng(11)
    a = rng.standard_normal((60, 60))
    m = pc.matrix(a)
    first = np.asarray(pc.eigvals_arnoldi(m, 4))
    before = _hits()
    np.testing.assert_array_equal(np.asarray(pc.eigvals_arnoldi(m, 4)), first)
    assert _hits() == before + 1
    path = tmp_path / "m.pycauset"
    pc.save(m, path)
    before = _hits()
    np.testing.assert_array_equal(np.asarray(pc.eigvals_arnoldi(pc.load(path), 4)), first)
    assert _hits() == before + 1


def test_pinv_is_cached_and_follows_a_factor():
    rng = np.random.default_rng(5)
    a = rng.standard_normal((7, 4))
    m = pc.matrix(a)
    p = np.asarray(pc.pinv(m))
    before = _hits()
    np.testing.assert_array_equal(np.asarray(pc.pinv(m)), p)
    assert _hits() == before + 1
    np.testing.assert_allclose(np.asarray(pc.pinv(2.0 * m)), np.linalg.pinv(2.0 * a), rtol=1e-10, atol=1e-12)


def test_pinv_of_every_view_of_a_cached_storage_is_numpys():
    # pinv(r op(A)) = (1 / r) op'(pinv(A)) from A's entry: every view against NumPy, a factor of
    # zero (no inverse of it: pinv(0) = 0) and an integer storage (by transposition only) too.
    rng = np.random.default_rng(6)
    a = rng.standard_normal((6, 4)) + 1j * rng.standard_normal((6, 4))
    m = pc.matrix(a)
    pc.pinv(m)
    views = {"transpose": (m.T, a.T), "conj": (m.conj(), a.conj()), "adjoint": (m.conj().T, a.conj().T),
             "negated": (-m, -a), "scaled": ((0.5 - 2j) * m, (0.5 - 2j) * a), "zero": (0.0 * m, 0.0 * a)}
    for name, (view, ref) in views.items():
        got = np.asarray(pc.pinv(view))
        assert got.shape == (ref.shape[1], ref.shape[0]), name
        np.testing.assert_allclose(got, np.linalg.pinv(ref), rtol=1e-9, atol=1e-11, err_msg=name)
    k = rng.integers(-4, 5, size=(5, 3))
    mk = pc.matrix(k)
    pc.pinv(mk)
    np.testing.assert_allclose(np.asarray(pc.pinv(mk.T)), np.linalg.pinv(k.T), rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(np.asarray(pc.pinv(3 * mk)), np.linalg.pinv(3 * k), rtol=1e-9, atol=1e-11)


def test_a_sum_of_products_is_the_products_sum():
    # (Its result is made under the first term's plan: the values are the terms' sum.)
    rng = np.random.default_rng(8)
    a, b, c, d = (rng.standard_normal((48, 48)) for _ in range(4))
    got = np.asarray(pc.matrix(a) @ pc.matrix(b) + pc.matrix(c) @ pc.matrix(d))
    np.testing.assert_allclose(got, a @ b + c @ d, rtol=1e-12, atol=1e-12)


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
