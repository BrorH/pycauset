"""Editing a causal set's source (maintainer, 2026-12-14): the object a set was made from is the
one that can change, and everything else follows it.

- A set made from a matrix: its causal matrix is the source. `c.C[i, j] = v` is checked on the
  way in (order::edit_violation: it must stay a strict partial order in natural labelling) and
  raises, changing nothing, when it would not; any other write (a slice, an in-place operation)
  is checked once before the next calculation that needs an order.
- A set made from a sprinkle or a random generator: the source is the points or the seed, so its
  causal matrix is read-only (tests/engine/test_points_causet.py).

The oracle is NumPy: a matrix is an order when it is strictly upper triangular and transitive.
"""
from __future__ import annotations

import copy
import pickle

import pycauset as pc
from pycauset.spacetime import MinkowskiDiamond

import numpy as np
import pytest


def _is_order(B):
    Bi = B.astype(np.int64)
    return not np.tril(B).any() and not (((Bi @ Bi) > 0) & ~B).any()


def _matrix_set(n, seed):
    M = np.asarray(MinkowskiDiamond(2).sprinkle(n, seed=seed).C).copy()
    return M, pc.causet(pc.causal_matrix(M))


@pytest.mark.parametrize("seed", range(12))
def test_a_single_write_is_accepted_exactly_when_the_result_is_an_order(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 150))  # across word boundaries
    M, c = _matrix_set(n, seed)
    assert c.C.writeable and c.seed is None
    for _ in range(120):
        i, j = sorted(rng.integers(0, n, 2).tolist())
        if rng.random() < 0.15:
            i, j = j, i
        v = bool(rng.random() < 0.5)
        want = M.copy()
        want[i, j] = v
        if _is_order(want):
            c.C[i, j] = v
            M = want
        else:
            with pytest.raises(ValueError):
                c.C[i, j] = v
        np.testing.assert_array_equal(np.asarray(c.C), M)  # a refused write changes nothing
    assert c.C._order_checked  # every write was checked: no validation pending


def test_a_refused_write_names_what_to_change_first():
    full = pc.causet(pc.causal_matrix(np.triu(np.ones((5, 5), bool), 1)))
    with pytest.raises(ValueError, match=r"unrelating 0 < 4 .* 1 lies between them"):
        full.C[0, 4] = False
    c = pc.causet(pc.causal_matrix(np.zeros((5, 5), bool)))
    c.C[1, 3] = True
    with pytest.raises(ValueError, match=r"relating 0 < 1 needs 0 < 3 too"):
        c.C[0, 1] = True
    c.C[0, 3] = True
    c.C[0, 1] = True  # its consequence first, then it
    with pytest.raises(ValueError, match="above the diagonal"):
        c.C[3, 2] = True
    c.C[3, 2] = False  # (a zero below the diagonal is what is there)


def test_the_set_follows_its_edited_matrix():
    M, c = _matrix_set(60, 3)
    links_before = np.asarray(c.links())
    i, j = map(int, np.argwhere(links_before)[0])  # a link: unrelating it keeps an order
    c.C[i, j] = False
    M[i, j] = False
    Mi = M.astype(np.int64)
    np.testing.assert_array_equal(np.asarray(c.links()), M & ~((Mi @ Mi) > 0))
    assert c.relation_fraction() == M.sum() / (60 * 59 / 2)
    assert j not in c.future(i) and i not in c.past(j)


def test_a_bulk_write_is_checked_before_the_next_calculation():
    c = pc.causet(pc.causal_matrix(np.triu(np.ones((6, 6), bool), 1)))
    c.C[0:2, 4:6] = False  # not an order: 0 < 2 < 4 needs 0 < 4
    assert not c.C._order_checked
    for method in (c.links, c.layers, c.longest_chain, c.relation_fraction):
        with pytest.raises(ValueError, match="not transitive"):
            method()
    c.C[0:2, 4:6] = True  # an order again
    c.links()
    assert c.C._order_checked
    c.C[0, 1] = False  # single writes are checked again
    with pytest.raises(ValueError):
        c.C[0, 5] = False


def test_writes_to_a_sets_matrix_leave_the_users_matrix_and_views_unchanged():
    M = pc.causal_matrix(np.triu(np.ones((4, 4), bool), 1))
    c = pc.causet(M)
    T = c.C.T  # a view taken before the write
    c.C[2, 3] = False  # a link: nothing between 2 and 3
    assert not c.C[2, 3]
    assert bool(M[2, 3]) and bool(T[3, 2])  # copy on write: the user's matrix and the view keep theirs
    c.C[2, 3] = True
    assert bool(c.C[2, 3])


def test_copies_keep_the_write_policy_and_the_pending_check(tmp_path):
    M, c = _matrix_set(30, 5)
    for d in (copy.deepcopy(c), pickle.loads(pickle.dumps(c))):
        assert d.C.writeable and d.C._order_checked
    c.C[0:30, 0:30] = c.C.copy()  # a bulk write (the same values): checked lazily
    for d in (copy.deepcopy(c), pickle.loads(pickle.dumps(c))):
        assert d.C.writeable and not d.C._order_checked
    c.save(tmp_path / "c.pycauset")  # validated first: a file holds an order
    assert c.C._order_checked
    e = pc.load(tmp_path / "c.pycauset")
    assert e.C.writeable and e.C._order_checked and e.seed is None
    for s in (MinkowskiDiamond(2).sprinkle(10, seed=1), pc.causet(n=10, seed=1),
              pc.synthetic.transitive_percolation(0.3, 10, seed=2)):
        for d in (s, copy.deepcopy(s), pickle.loads(pickle.dumps(s))):
            assert not d.C.writeable
    p = pc.synthetic.transitive_percolation(0.3, 10, seed=2)
    p.save(tmp_path / "p.pycauset")
    assert not pc.load(tmp_path / "p.pycauset").C.writeable
    assert pc.synthetic.chain(4).C.writeable  # a chain is its matrix
