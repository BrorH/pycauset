"""Element-wise functions of two operands (math/BinaryFunctions.hpp): //, %, fmod, <<, >>, M ** N.

Every function x dtype x structure x view x storage against NumPy is the atlas's
(tests/atlas/atlas.py, the "binary" group). Here: the corners NumPy wraps or warns at (PyCauset
widens instead), the operators and ufuncs reaching the engine, scalars on either side, vectors."""

import pycauset as pc

import numpy as np
import pytest


def test_integer_division_by_zero_is_zero_and_floats_follow_numpy():
    a = np.array([[7, -7, 0], [5, -5, 3]], dtype=np.int32)
    b = np.array([[0, 2, 0], [-2, 3, 0]], dtype=np.int32)
    A, B = pc.matrix(a), pc.matrix(b)
    with np.errstate(all="ignore"):
        for f in (np.floor_divide, np.remainder, np.fmod):
            got = f(A, B)
            assert isinstance(got, pc.DenseMatrix)
            assert got.dtype == "int32" and np.array_equal(np.asarray(got), f(a, b)), f
        x = np.array([[7.5, -7.5, 0.0, np.inf], [-0.0, 1.0, np.nan, -3.0]])
        y = np.array([[0.0, 2.0, 0.0, 2.0], [3.0, -0.0, 1.0, np.inf]])
        for f in (np.floor_divide, np.remainder, np.fmod):
            got = np.asarray(f(pc.matrix(x), pc.matrix(y)))
            want = f(x, y)
            assert np.array_equal(got, want, equal_nan=True), f
            # signed zeros too (a nan's sign bit is the C library's: it differs between platforms)
            num = ~np.isnan(want)
            assert np.array_equal(np.signbit(got[num]), np.signbit(want[num])), f


def test_most_negative_integer_floor_divided_by_minus_one_widens():
    # NumPy wraps (-128 // -1 is -128 in int8); PyCauset never wraps: the dtype widens.
    A = pc.matrix(np.array([[-128, 6]], dtype=np.int8))
    B = pc.matrix(np.array([[-1, -4]], dtype=np.int8))
    r = A // B
    assert r.dtype == "int16" and np.array_equal(np.asarray(r), [[128, -2]])
    assert (A % B).dtype == "int8"
    with pytest.raises(OverflowError):
        pc.matrix(np.array([[np.iinfo(np.int64).min]])) // pc.matrix(np.array([[-1]]))


def test_left_shift_is_exact_and_right_shift_is_numpys():
    a = np.array([1, -3, 100], dtype=np.int8)
    v = pc.vector(a)
    r = v << 4
    assert isinstance(r, pc.VectorBase) and r.dtype == "int16"
    assert np.array_equal(np.asarray(r), a.astype(np.int64) << 4)
    assert np.array_equal(np.asarray(v >> 1), a >> 1)
    # Counts past 63 or negative give 0 (-1 for a negative value shifted right), as NumPy's.
    k = pc.vector(np.array([64, -1, 70], dtype=np.int8))
    assert np.array_equal(np.asarray(v >> k), [0, -1, 0])
    with pytest.raises(TypeError):
        pc.matrix(np.ones((2, 2))) << 1


def test_power_of_two_matrices():
    a = np.array([[2, 3], [4, 0]], dtype=np.int16)
    b = np.array([[10, 3], [8, 0]], dtype=np.int16)
    r = pc.matrix(a) ** pc.matrix(b)
    assert r.dtype == "int32" and np.array_equal(np.asarray(r), a.astype(np.int64) ** b)  # 4 ** 8 widened
    with pytest.raises(ValueError, match="negative integer powers"):
        pc.matrix(a) ** pc.matrix(-b)
    x = np.array([[0.5, -2.0], [3.0, 0.0]])
    assert np.allclose(np.asarray(np.power(pc.matrix(x), x)), np.power(x, x))
    assert isinstance(x ** pc.matrix(x), pc.DenseMatrix)
    with pytest.raises(OverflowError):
        pc.matrix(np.array([[3]])) ** pc.matrix(np.array([[50]]))


def test_scalars_on_either_side_take_numpys_dtype():
    a = np.array([[7, -7], [2, 9]], dtype=np.int8)
    A = pc.matrix(a)
    assert (A // 2).dtype == "int8" and np.array_equal(np.asarray(A // 2), a // 2)
    assert np.array_equal(np.asarray(100 // A), 100 // a)
    assert (A % 2.5).dtype == "float64" and np.allclose(np.asarray(A % 2.5), a % 2.5)
    assert (A // 300).dtype == "int16"  # value bounds: NumPy raises OverflowError for 300 in int8
    assert (A // np.int64(2)).dtype == "int64"  # a NumPy scalar is strong
    f = pc.matrix(np.array([[1.5, -1.5]], dtype=np.float32))
    assert (f // 2).dtype == "float32"
    q, r = divmod(A, 3)
    assert np.array_equal(np.asarray(q), a // 3) and np.array_equal(np.asarray(r), a % 3)
    q, r = np.divmod(A, A)
    assert np.array_equal(np.asarray(q), np.ones((2, 2)))


def test_structures_keep_their_class_where_zeros_survive():
    t = np.triu(np.arange(1, 17).reshape(4, 4))
    T = pc._native._pack_as(pc.matrix(t), "triangular", True)
    assert type(T // T).__name__ == "TriangularMatrix"  # 0 // 0 is 0 for integers
    assert type(T << T).__name__ == "TriangularMatrix"
    Tf = T.astype("float64")
    assert type(Tf // Tf).__name__ == "DenseMatrix"  # 0.0 // 0.0 is nan
    with np.errstate(all="ignore"):
        assert np.array_equal(np.asarray(Tf // Tf), t.astype(float) // t.astype(float), equal_nan=True)
    assert type(T // 2).__name__ == "TriangularMatrix"  # f(0, 2) = 0
    D = pc.DiagonalMatrix(3, dtype="int32")
    assert type(D % 4).__name__ == "DiagonalMatrix"


def test_complex_has_no_floor_division():
    Z = pc.matrix(np.array([[1 + 1j]]))
    for f in (np.floor_divide, np.remainder, np.fmod):
        with pytest.raises(TypeError):
            f(Z, Z)
    with pytest.raises(TypeError):
        Z // 2
