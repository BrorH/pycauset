"""pc.natural_labelling: any order to natural labelling, and sets that keep the labels
(pc.causet(C, labels=...)). The oracle is NumPy indexing of the input."""
import pickle
import warnings

import pycauset as pc

import numpy as np
import pytest


def _random_order(n, p, rng):
    """A random order in natural labelling (transitive closure of random relations), then
    shuffled: (the shuffled matrix, the permutation used)."""
    R = np.triu(rng.random((n, n)) < p, 1)
    C = R.copy()
    while True:
        nxt = C | ((C.astype(np.int64) @ C.astype(np.int64)) > 0)
        if (nxt == C).all():
            break
        C = nxt
    perm = rng.permutation(n)
    return C[np.ix_(perm, perm)], perm


@pytest.mark.parametrize("n,p", [(1, 0.0), (2, 1.0), (7, 0.3), (64, 0.05), (65, 0.2), (200, 0.02), (300, 0.5)])
def test_any_order_comes_out_naturally_labelled(n, p):
    rng = np.random.default_rng(n)
    M, _ = _random_order(n, p, rng)
    C, labels = pc.natural_labelling(M)
    assert isinstance(C, pc.TriangularMatrix) and C.dtype == "bool" and labels.dtype == np.int64
    assert sorted(labels.tolist()) == list(range(n)) and not labels.flags.writeable
    np.testing.assert_array_equal(pc.to_numpy(C).astype(bool), M[np.ix_(labels, labels)])
    c = pc.causet(C, labels=labels)  # validates: an order
    np.testing.assert_array_equal(c.labels, labels)


def test_the_smallest_free_element_comes_first():
    # 3 < 1, 2 < 0 and nothing else: free first are 2 and 3 -> 2, then 0 (freed, smallest), 3, 1.
    M = np.zeros((4, 4), bool)
    M[3, 1] = M[2, 0] = True
    C, labels = pc.natural_labelling(M)
    assert labels.tolist() == [2, 0, 3, 1]
    assert pc.to_numpy(C).astype(bool)[0, 1] and pc.to_numpy(C).astype(bool)[2, 3]


def test_a_natural_matrix_keeps_its_labels():
    c = pc.spacetime.MinkowskiDiamond(3).sprinkle(150, seed=1)
    B = pc.to_numpy(c.C)
    C, labels = pc.natural_labelling(B)
    assert labels.tolist() == list(range(150))
    np.testing.assert_array_equal(pc.to_numpy(C), B)


def test_inputs_of_every_form_and_view():
    rng = np.random.default_rng(5)
    M, _ = _random_order(40, 0.1, rng)
    ref_C, ref_labels = pc.natural_labelling(M)
    for given in (M.astype(int), M.tolist(), pc.matrix(M), pc.matrix(M.astype(np.float64)),
                  pc.matrix(M.T).T):
        C, labels = pc.natural_labelling(given)
        np.testing.assert_array_equal(labels, ref_labels)
        np.testing.assert_array_equal(pc.to_numpy(C), pc.to_numpy(ref_C))
    # A causal matrix's transpose (the reversed order, all below the diagonal): reversed labels.
    C0 = pc.causal_matrix(np.triu(np.ones((5, 5), bool), 1))
    C, labels = pc.natural_labelling(C0.T)
    assert labels.tolist() == [4, 3, 2, 1, 0]
    np.testing.assert_array_equal(pc.to_numpy(C), np.triu(np.ones((5, 5), bool), 1))
    # A window.
    big = pc.matrix(np.pad(M, 3))
    C, labels = pc.natural_labelling(big[3:43, 3:43])
    np.testing.assert_array_equal(labels, ref_labels)


def test_a_cycle_is_named():
    M = np.zeros((6, 6), bool)
    M[0, 1] = M[1, 4] = M[4, 2] = M[2, 1] = True  # 1 < 4 < 2 < 1
    with pytest.raises(ValueError, match=r"cycle \((1 < 4 < 2 < 1|4 < 2 < 1 < 4|2 < 1 < 4 < 2)\)"):
        pc.natural_labelling(M)
    M = np.zeros((6, 6), bool)
    M[0, 3] = M[3, 5] = M[5, 3] = True  # both 3 < 5 and 5 < 3
    with pytest.raises(ValueError, match=r"cycle \((3 < 5 < 3|5 < 3 < 5)\)"):
        pc.natural_labelling(M)


def test_the_diagonal_is_dropped_with_a_warning_and_values_are_checked():
    M = np.array([[1, 0], [1, 0]])
    with pytest.warns(pc.PyCausetWarning, match="diagonal"):
        C, labels = pc.natural_labelling(M)
    assert labels.tolist() == [1, 0]
    with pytest.raises(ValueError, match="0 and 1 only"):
        pc.natural_labelling([[0, 2], [0, 0]])
    with pytest.raises(ValueError, match="square"):
        pc.natural_labelling(np.zeros((2, 3)))


def test_causet_points_to_natural_labelling():
    with pytest.raises(ValueError, match=r"pc.natural_labelling\(M\)"):
        pc.causet(np.array([[0, 0], [1, 0]]))


def test_labels_are_checked_and_kept():
    C = pc.causal_matrix(np.triu(np.ones((3, 3), bool), 1))
    c = pc.causet(C, labels=[10, -4, 7])
    assert c.labels.tolist() == [10, -4, 7] and not c.labels.flags.writeable
    assert pc.causet(C).labels == range(3)
    with pytest.raises(ValueError, match="distinct"):
        pc.causet(C, labels=[1, 1, 2])
    with pytest.raises(ValueError, match="3 integers"):
        pc.causet(C, labels=[1, 2])
    with pytest.raises(TypeError, match="integers"):
        pc.causet(C, labels=[0.5, 1.0, 2.0])
    with pytest.raises(ValueError, match="labels apply to a set built from a matrix"):
        pc.causet(n=3, seed=1, labels=[0, 1, 2])
    d = pickle.loads(pickle.dumps(c))
    assert d.labels.tolist() == [10, -4, 7]


def test_labels_survive_save_and_load(tmp_path):
    rng = np.random.default_rng(9)
    M, _ = _random_order(80, 0.1, rng)
    C, labels = pc.natural_labelling(M)
    c = pc.causet(C, labels=labels)
    p = tmp_path / "relabelled.pycauset"
    c.save(p)
    e = pc.load(p)
    np.testing.assert_array_equal(e.labels, labels)
    np.testing.assert_array_equal(pc.to_numpy(e.C), pc.to_numpy(c.C))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        e.C[0, 1] = e.C[0, 1]  # still a set made from a matrix: editable
