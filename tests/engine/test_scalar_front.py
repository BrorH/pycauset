"""One scalar rule for the public functions (ops._is_scalar / _scalar): a Python or NumPy number
or a 0-d array is a scalar in every function form, the same as in the operators."""
import pycauset as pc

import numpy as np
import pytest

A = np.array([[1.0, 2.0], [3.0, 4.0]])
SCALARS = [2, 2.0, np.float32(2), np.int8(2), np.array(2.0), np.array(2, np.int8)]


@pytest.mark.parametrize("s", SCALARS, ids=repr)
def test_every_function_form_takes_the_same_scalars(s):
    M = pc.matrix(A)
    want = np.asarray(M * s)
    for got in (pc.multiply(M, s), pc.dot(M, s), pc.dot(s, M)):
        np.testing.assert_array_equal(np.asarray(got), want)
    np.testing.assert_array_equal(np.asarray(pc.maximum(M, s)), np.maximum(A, np.asarray(s)))
    np.testing.assert_array_equal(np.asarray(pc.clip(M, s, 3)), np.clip(A, np.asarray(s), 3))
    np.testing.assert_array_equal(np.asarray(pc.where(M > 2, M, s)), np.where(A > 2, A, np.asarray(s)))
    assert str((M // s).dtype) == str(pc.floor_divide(M, s).dtype)


@pytest.mark.parametrize("s", SCALARS, ids=repr)
def test_a_scalar_is_not_a_matrix(s):
    with pytest.raises(TypeError):
        pc.matrix(s)
    with pytest.raises(TypeError):
        pc.multiply(s, s)
