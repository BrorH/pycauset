"""Vector arithmetic runs through the matrix machinery (math/VectorOps.hpp).

Oracle: a vector op must give exactly what the same op gives on the 1 x n matrix holding the
same values (dtype and values), and NumPy's values. Matrix dtype rules are tested elsewhere
(conformance grid); here we check that vectors inherit them, plus vector-only concerns
(no orientation, bit padding, unit vectors, factors, errors).
"""
from __future__ import annotations

import warnings

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import to_np

DTYPES = ["bool", "int8", "int16", "int32", "int64", "uint8", "uint64",
          "float16", "float32", "float64", "complex64", "complex128"]

OPS = {
    "v+2": lambda x: x + 2, "2-v": lambda x: 2 - x, "v-3": lambda x: x - 3, "v*3": lambda x: x * 3,
    "v/2": lambda x: x / 2, "2/v": lambda x: 2 / x, "v*2.5": lambda x: x * 2.5, "-v": lambda x: -x,
    "v+v": lambda x: x + x, "v-v": lambda x: x - x, "v*v": lambda x: x * x, "v/v": lambda x: x / x,
    "v+1j": lambda x: x + 1j,
}


def _values(dtype, n=7):
    if dtype == "bool":
        return np.arange(n) % 3 == 0
    return (np.arange(n) + 1).astype(dtype)


def _run(fn, obj):
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        try:
            return fn(obj)
        except Exception as e:  # noqa: BLE001 - compared below
            return e


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("op", list(OPS))
def test_vector_op_equals_row_matrix_op(dtype, op):
    a = _values(dtype)
    got = _run(OPS[op], pc.vector(a))
    ref = _run(OPS[op], pc.matrix(a[None, :]))
    if isinstance(ref, Exception):
        assert type(got) is type(ref), (got, ref)
        return
    assert not isinstance(got, Exception), got
    assert isinstance(got, pc.DenseVector) and got.dtype == ref.dtype
    np.testing.assert_array_equal(to_np(got), to_np(ref)[0])
    with np.errstate(all="ignore"):
        expected = OPS[op](a.astype(np.int64) if dtype == "bool" and op != "v*v" else a)
    if dtype not in ("bool",) and np.asarray(expected).dtype.kind in "iu":
        expected = OPS[op](a.astype(object))  # exact: integer arithmetic does not wrap
    np.testing.assert_allclose(to_np(got).astype(complex), np.asarray(expected).astype(complex),
                               rtol=2e-3 if "16" in dtype else 1e-6, equal_nan=True)


def test_integers_are_exact_and_do_not_wrap():
    # Value bounds: exact, widened, or OverflowError past 64 bits.
    big = np.array([2**62 + 1, -(2**61) - 3], dtype=np.int64)
    with pytest.raises(OverflowError):
        pc.vector(big) * 3
    mid = np.array([2**60 + 1, -(2**60) - 3], dtype=np.int64)
    np.testing.assert_array_equal(to_np(pc.vector(mid) * 3).astype(object), mid.astype(object) * 3)
    with pytest.raises(OverflowError):
        pc.vector(big) + pc.vector(big)
    small = np.array([2**61, -(2**61) - 3], dtype=np.int64)
    np.testing.assert_array_equal(to_np(pc.vector(small) + pc.vector(small)), small + small)
    u = np.array([250, 3], dtype=np.uint8)
    r = pc.vector(u) + 10
    assert r.dtype == "uint16" and to_np(r).tolist() == [260, 13]
    r = -pc.vector(u)
    assert r.dtype == "int16" and to_np(r).tolist() == [-250, -3]


def test_orientation_and_factor_carry_over():
    v = pc.vector(np.arange(5, dtype=np.int32))
    w = pc.vector(np.arange(5, dtype=np.int32))
    w = w * 3  # an integer scale view: logical values 0, 3, 6, ...
    np.testing.assert_array_equal(to_np(w + 1), np.arange(5) * 3 + 1)
    np.testing.assert_array_equal(to_np(v * w), np.arange(5) ** 2 * 3)
    t = v.T + 1
    assert not hasattr(t, "is_transposed") and to_np(t).tolist() == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("n", [1, 63, 64, 65, 200])
def test_bit_vectors_of_any_length(n):
    a = np.arange(n) % 3 == 1
    b = np.arange(n) % 2 == 0
    np.testing.assert_array_equal(
        to_np(pc.vector(a) * pc.vector(b)), (a & b).astype(to_np(pc.vector(a) * pc.vector(b)).dtype)
    )
    np.testing.assert_array_equal(to_np(pc.vector(a) * 5), a.astype(np.int32) * 5)


def test_unit_vector_and_numpy_operands():
    e = pc.UnitVector(4, 2)
    np.testing.assert_array_equal(to_np(e * 2.0), [0, 0, 2, 0])
    v = pc.vector(np.ones(4))
    np.testing.assert_array_equal(to_np(v + np.arange(4.0)), 1 + np.arange(4.0))
    np.testing.assert_array_equal(to_np(np.arange(4.0) - v), np.arange(4.0) - 1)


def test_errors():
    v = pc.vector(np.ones(3))
    with pytest.raises(ValueError):
        v + pc.vector(np.ones(4))
    with pytest.raises(TypeError):
        v + "x"
    with pytest.raises(OverflowError):
        pc.vector(np.ones(3, dtype=np.int8)) + 2**70


def test_a_vector_has_no_orientation_as_numpys():
    # v.T was a (1, n) row vector: v @ w.T the outer product, v.T @ w the inner one, its own
    # indexing, writes and reductions. Now NumPy's: v.T is v, a row is a 1 x n matrix.
    x, y = np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])
    v, w = pc.vector(x), pc.vector(y)
    for t, ref in ((v.T, x.T), (v.transpose(), x.transpose()), (v.T.T, x.T.T)):
        assert type(t) is type(v) and t.shape == ref.shape == (3,) and t.ndim == 1 and len(t) == 3
        np.testing.assert_array_equal(to_np(t), ref)
    z = pc.vector([1j, 2.0])
    np.testing.assert_array_equal(to_np(z.H), np.conj([1j, 2.0]))
    assert v @ w.T == v.T @ w == x @ y.T
    M = pc.matrix(np.arange(9.0).reshape(3, 3))
    np.testing.assert_array_equal(to_np(M @ v.T), np.arange(9.0).reshape(3, 3) @ x.T)
    np.testing.assert_array_equal(to_np(pc.outer(v, w)), np.outer(x, y))
    assert v.T[2] == 3.0 and to_np(v.T[v.T > 1]).tolist() == [2.0, 3.0]
    assert v.reshape(1, -1).shape == (1, 3) and isinstance(v.reshape(1, -1), pc.MatrixBase)
    assert pc.sum(v.T, axis=0) == 6.0
    # No transposed vector can be made, also from a file or pickle saved before (refused).
    data = np.asarray(pc._native._storage_buffer(v))
    with pytest.raises(ValueError, match="no orientation"):
        pc._native._storage_from("vector", "float64", 3, 1, data, 0, 1.0, True, False, False)
