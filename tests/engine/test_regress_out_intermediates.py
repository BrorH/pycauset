"""out= and in place: a call's intermediate results never take its destination, and a packed
bool destination is written in place only when every operand is bits in its own layout (slot
13's hunt: M ^= True, logical_* with out=, a refused x -= D changing x, a compare whose output
is an operand, an operand cast taking the out=)."""
import pycauset as pc

import numpy as np
import pytest

A = np.array([[True, False, True], [False, False, True], [True, True, False]])


@pytest.mark.parametrize("n", [3, 600])
@pytest.mark.parametrize("how", ["ixor", "np_out", "logical_out", "np_true"])
def test_bool_xor_with_true_into_itself(n, how):
    a = np.random.default_rng(n).random((n, n)) < 0.5 if n > 3 else A.copy()
    M = pc.matrix(a)
    if how == "ixor":
        M ^= True
    elif how == "np_true":
        M ^= np.True_
    elif how == "np_out":
        np.bitwise_xor(M, True, out=M)
    else:
        pc.logical_xor(M, True, out=M)
    np.testing.assert_array_equal(np.asarray(M), ~a)


@pytest.mark.parametrize("fn", ["logical_and", "logical_or", "logical_xor"])
@pytest.mark.parametrize("dts", [("int32", "int32"), ("float64", "float64"), ("bool", "float64")])
def test_logical_out_with_operands_that_are_not_bool(fn, dts):
    x = np.array([[1, 0], [2, 0]]).astype(dts[0])
    y = np.array([[0, 0], [3, 1]]).astype(dts[1])
    out = pc.matrix(np.zeros((2, 2), bool))
    r = getattr(pc, fn)(pc.matrix(x), pc.matrix(y), out=out)
    assert r is out
    np.testing.assert_array_equal(np.asarray(out), getattr(np, fn)(x, y))


def test_square_of_a_causal_matrix_into_an_out():
    C = pc.causal_matrix(40, seed=2)
    want = pc.square(C)
    out = want.copy()
    pc.square(C, out=out)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(want))


@pytest.mark.parametrize("dt", ["float16", "float32"])
def test_a_refused_in_place_op_leaves_a_scaled_view_alone(dt):
    x = pc.matrix(np.array([[1, 2], [3, 4]]), dtype=dt) * 2
    before = np.asarray(x).copy()
    with pytest.raises(TypeError, match="no casting"):
        x -= pc.matrix(np.ones((2, 2), np.int32))
    np.testing.assert_array_equal(np.asarray(x), before)


def test_a_scaled_view_in_place_still_right():
    x = pc.matrix(np.array([[1.0, 2.0], [3.0, 4.0]]), dtype="float32") * 2
    x += pc.matrix(np.ones((2, 2), np.float32))
    np.testing.assert_array_equal(np.asarray(x), np.array([[3, 5], [7, 9]], np.float32))


@pytest.mark.parametrize("name", ["less", "not_equal"])
@pytest.mark.parametrize("swap", [False, True])
def test_compare_whose_output_is_a_bit_operand(name, swap):
    t = np.triu(np.ones((4, 4), bool), 1)
    t[0, 3] = False
    C = pc.causal_matrix(t)
    X = pc.TriangularMatrix(4, dtype="float64")
    X[0, 1] = 5.0
    X[0, 3] = -1.0
    a, b = (C, X) if swap else (X, C)
    want = np.asarray(getattr(np, name)(a, b)).copy()
    getattr(np, name)(a, b, out=C)
    np.testing.assert_array_equal(np.asarray(C), want)


def test_an_operand_cast_does_not_take_the_out():
    rng = np.random.default_rng(0)
    a = (rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))).astype(np.complex64)
    S = pc.symmetric(a + a.T)[1:6, 1:6]
    want = pc.subtract(S, np.uint64(3))
    out = want.copy() * 0
    pc.subtract(S, np.uint64(3), out=out)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(want))
    D = pc.diag(pc.vector(np.arange(1, 5).astype(np.complex128))).T
    want = pc.divide(D, np.float32(0.5))
    out = want.copy() * 0
    pc.divide(D, np.float32(0.5), out=out)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(want))


def test_same_shape_bits_still_in_place():
    c = pc.causal_matrix(70, seed=1)
    d = pc.causal_matrix(70, seed=2)
    want = np.asarray(c) | np.asarray(d)
    c |= d
    np.testing.assert_array_equal(np.asarray(c), want)
