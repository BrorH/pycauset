"""Iteration and the libraries that test for it (hidden.md 10): without `__iter__` pandas took a
vector for one scalar (`pd.Series(v)`: one cell holding the vector) and `pd.DataFrame(A)` raised;
a SciPy sparse matrix failed with "expects 1-D or 2-D input"."""
import collections.abc

import pycauset as pc

import numpy as np
import pytest


def test_iteration_is_numpys():
    v = pc.vector(np.arange(4.0))
    m = pc.matrix(np.arange(6.0).reshape(2, 3))
    assert isinstance(v, collections.abc.Iterable) and isinstance(m, collections.abc.Iterable)
    assert list(v) == [0.0, 1.0, 2.0, 3.0]
    rows = list(m)
    assert len(rows) == 2
    np.testing.assert_array_equal(np.asarray(rows[1]), [3.0, 4.0, 5.0])
    c = pc.causet(5, spacetime=pc.spacetime.MinkowskiDiamond(2), seed=1).C
    np.testing.assert_array_equal(np.array([np.asarray(r) for r in c]), np.asarray(c))


def test_pandas_reads_vectors_and_matrices():
    pd = pytest.importorskip("pandas")
    v = pc.vector([0.0, 1, 2, 3, 4])
    s = pd.Series(v)
    assert len(s) == 5 and s.dtype == np.float64 and s.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    a = np.arange(6.0).reshape(2, 3)
    np.testing.assert_array_equal(pd.DataFrame(pc.matrix(a)).to_numpy(), a)


def test_a_sparse_matrix_is_refused_with_the_way_to_pass_it():
    sp = pytest.importorskip("scipy.sparse")
    s = sp.csr_matrix(np.triu(np.ones((3, 3)), 1))
    for make in (pc.matrix, pc.asarray, pc.causet):
        with pytest.raises(TypeError, match=r"sparse.*toarray"):
            make(s)
    np.testing.assert_array_equal(np.asarray(pc.matrix(s.toarray())), s.toarray())
