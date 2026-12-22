"""In place and out= where the destination is an operand (prover 6, 2026-12-22): W1 (bool results
in packed words written over an operand they still read), W3 (an operand's widened copy written
into the destination), F2 (a strict triangle given a diagonal result)."""
import pycauset as pc

import numpy as np
import pytest

B = np.array([[True, True], [False, True]])


@pytest.mark.parametrize("op, ref", [("__iand__", np.logical_and), ("__ior__", np.logical_or),
                                     ("__ixor__", np.logical_xor), ("__imul__", np.logical_and)])
@pytest.mark.parametrize("form", ["dest_T", "other_T", "both_T"])
def test_bool_in_place_with_transposed_operands(op, ref, form):
    D = pc.matrix(B)
    Z = (D.T.copy() if form != "other_T" else D.copy())
    z = np.asarray(Z).copy()
    other, o = (D.T, B.T) if form != "dest_T" else (D, B)
    out = getattr(Z, op)(other)
    np.testing.assert_array_equal(np.asarray(out), ref(z, o))


def test_bool_in_place_with_a_causal_operand_and_larger_sizes():
    rng = np.random.default_rng(1)
    for n in (2, 70, 130):
        c = np.triu(rng.integers(0, 2, (n, n)).astype(bool), 1)
        z = rng.integers(0, 2, (n, n)).astype(bool)
        Z = pc.matrix(z)
        Z ^= pc.causal_matrix(c)
        np.testing.assert_array_equal(np.asarray(Z), z ^ c)
        Z = pc.matrix(z)
        Z &= pc.matrix(z).T
        np.testing.assert_array_equal(np.asarray(Z), z & z.T)
        Z = pc.matrix(z)
        Z |= Z.T
        np.testing.assert_array_equal(np.asarray(Z), z | z.T)


def test_int_triangle_minus_uint64_triangle_in_place():
    T1 = pc.TriangularMatrix(3, dtype="int64", has_diagonal=True)
    T1[0, 1] = 5
    T2 = pc.TriangularMatrix(3, dtype="uint64", has_diagonal=True)
    T2[0, 1] = 2
    T1 -= T2
    assert T1.dtype == "int64"
    np.testing.assert_array_equal(np.asarray(T1), [[0, 3, 0], [0, 0, 0], [0, 0, 0]])
    assert T2[0, 1] == 2


def test_strict_triangle_plus_full_triangle_is_a_type_error():
    S = pc.TriangularMatrix(3, dtype="float64", has_diagonal=False)
    S[0, 1] = 1.0
    T = pc.TriangularMatrix(3, dtype="float64", has_diagonal=True)
    T[0, 0] = 1.0
    before = np.asarray(S).copy()
    with pytest.raises(TypeError):
        S += T
    np.testing.assert_array_equal(np.asarray(S), before)
    # The other way the zero diagonal is written: a triangle with its diagonal times a strict one.
    T2 = pc.TriangularMatrix(3, dtype="float64", has_diagonal=True)
    T2[0, 0] = 2.0
    T2[0, 1] = 3.0
    T2 *= S
    np.testing.assert_array_equal(np.asarray(T2), [[0, 3, 0], [0, 0, 0], [0, 0, 0]])


def test_bool_in_place_word_for_word_keeps_the_storage():
    rng = np.random.default_rng(2)
    z, w = (rng.integers(0, 2, (130, 70)).astype(bool) for _ in range(2))
    Z, W = pc.matrix(z), pc.matrix(w)
    Z |= W
    np.testing.assert_array_equal(np.asarray(Z), z | w)
    Z ^= Z
    np.testing.assert_array_equal(np.asarray(Z), np.zeros_like(z))



_ONE_BY_ONE = {
    "identity": lambda: pc.identity(1, dtype="bool"),
    "diagonal": lambda: pc.DiagonalMatrix(1, dtype="bool"),
    "causal": lambda: pc.causal_matrix(1, seed=1),
}
_BITWISE, _ARITH = ("__ior__", "__iand__", "__ixor__"), ("__iadd__", "__isub__", "__imul__")
_CASES = ([(op, k, dt) for op in _BITWISE for k in _ONE_BY_ONE for dt in ("bool", "int8")] +
          [(op, k, dt) for op in _ARITH for k in _ONE_BY_ONE for dt in ("int8", "float64")] +
          [(op, "triangle", "float64") for op in _ARITH])


@pytest.mark.parametrize("op, kind, dt", _CASES)
def test_a_1x1_dense_destination_with_a_1x1_structured_operand(op, kind, dt):
    """Catalog 626: D += T of 1 x 1 operands raised "a result other than the call's was written
    into the destination": the question of the result's class (f(0, k), ZipEntry.hpp's
    result_class) ran inside the call and took D."""
    X = pc.TriangularMatrix(1, dtype="float64", has_diagonal=True) if kind == "triangle" else _ONE_BY_ONE[kind]()
    if kind == "triangle":
        X[0, 0] = 2.5
    D, d = pc.matrix(np.full((1, 1), 3, dtype=dt)), np.full((1, 1), 3, dtype=dt)
    D = getattr(D, op)(X)
    np.testing.assert_array_equal(np.asarray(D), getattr(d, op)(np.asarray(X)))
