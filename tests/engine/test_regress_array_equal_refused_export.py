"""np.array_equal / np.array_equiv of PyCauset objects answer natively: NumPy's own versions
turned a refused export (past free memory, set_export_max_bytes) into False for identical
matrices. Every other NumPy function behaves as before (the export guard still applies)."""
import pycauset as pc

import numpy as np
import pytest


@pytest.fixture
def no_export():
    pc.set_export_max_bytes(1)
    yield
    pc.set_export_max_bytes(None)


def test_identical_matrices_are_equal_without_an_export(no_export):
    A = pc.matrix([[4.0, 1.0], [2.0, 3.0]])
    assert np.array_equal(A, A) is True
    assert np.array_equiv(A, A) is True
    assert np.array_equal(A, pc.matrix([[4.0, 1.0], [2.0, 3.0]]))
    assert not np.array_equal(A, pc.matrix([[4.0, 1.0], [2.0, 9.0]]))
    assert not np.array_equal(A, pc.matrix([[4.0, 1.0, 0.0], [2.0, 3.0, 0.0]]))  # shapes differ
    assert np.array_equiv(pc.matrix([[1.0, 2.0], [1.0, 2.0]]), pc.vector([1.0, 2.0]))  # broadcast
    assert not np.array_equiv(A, pc.vector([1.0, 2.0, 3.0]))


def test_against_numpy_values_and_nan():
    a = np.array([[1.0, np.nan], [3.0, 4.0]])
    M = pc.matrix(a)
    for other in (a, a.copy(), np.array([[1.0, np.nan], [3.0, 5.0]]), a[:1], [[1.0, np.nan], [3.0, 4.0]]):
        for nan in (False, True):
            assert np.array_equal(M, other, equal_nan=nan) == np.array_equal(a, other, equal_nan=nan)
        assert np.array_equiv(M, other) == np.array_equiv(a, other)
    v = np.array([1, 2, 3])
    assert np.array_equal(pc.vector(v), v) and not np.array_equal(pc.vector(v), v[None, :])
    assert np.array_equal(pc.triu(pc.matrix(np.ones((3, 3)))), np.triu(np.ones((3, 3))))
    c = pc.causal_matrix(70, seed=3)
    assert np.array_equal(c, c.copy())


def test_other_numpy_functions_unchanged(no_export):
    A = pc.matrix([[4.0, 1.0], [2.0, 3.0]])
    with pytest.raises(MemoryError):  # the export guard still decides for them
        np.trace(A)
    pc.set_export_max_bytes(None)
    assert np.trace(A) == 7.0
    assert isinstance(np.copy(A), np.ndarray)


def test_array_equiv_with_a_scalar():
    # Slot 13 on the first version: a scalar or 0-d array operand compared unequal.
    M = pc.matrix(np.full((3, 3), 2.0))
    for s in (2, np.float64(2), np.array(2.0)):
        assert np.array_equiv(M, s) and np.array_equiv(s, M)
        assert not np.array_equal(M, s)
        assert not np.array_equiv(M, s + 1)
    assert np.array_equiv(pc.vector(np.ones(4)), 1)
