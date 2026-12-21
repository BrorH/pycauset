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


# B4: maximum, minimum, fmax, fmin, gcd, lcm, logical_*, hypot, arctan2, copysign, float_power,
# logaddexp(2), heaviside, nextafter, ldexp.

NEW = ("maximum", "minimum", "fmax", "fmin", "gcd", "lcm", "logical_and", "logical_or", "logical_xor", "hypot",
       "arctan2", "copysign", "float_power", "logaddexp", "logaddexp2", "heaviside", "nextafter", "ldexp")


@pytest.mark.parametrize("name", NEW)
def test_numpys_ufunc_and_the_pc_function_reach_the_engine(name):
    ints = name in ("gcd", "lcm")
    if ints:
        a = np.array([[6, -4, 0], [9, 3, -7]], dtype=np.int16)
        b = np.array([[4, 6, 0], [-6, 0, 2]], dtype=np.int16)
    else:
        a = np.array([[1.5, -4.0, 0.0], [np.nan, 3.0, -0.5]])
        b = np.array([[2.0, -4.0, 0.0], [1.0, np.nan, 7.0]])
    if name == "ldexp":
        b = np.array([[2, -1, 0], [3, 1, 60]], dtype=np.int32)
    f = getattr(np, name)
    with np.errstate(all="ignore"):
        want = f(a, b)
        for got in (f(pc.matrix(a), pc.matrix(b)), getattr(pc, name)(pc.matrix(a), b), f(a, pc.matrix(b))):
            assert isinstance(got, pc.MatrixBase)
            assert np.asarray(got).dtype == want.dtype, name
            assert np.allclose(np.asarray(got), want, equal_nan=True, rtol=1e-15, atol=0), name


def test_extremes_propagate_or_ignore_nan_as_numpy():
    x = np.array([[np.nan, 1.0, np.nan, 2.0]], dtype=np.float32)
    y = np.array([[1.0, np.nan, np.nan, -3.0]], dtype=np.float32)
    X, Y = pc.matrix(x), pc.matrix(y)
    for f in (np.maximum, np.minimum, np.fmax, np.fmin):
        assert np.array_equal(np.asarray(f(X, Y)), f(x, y), equal_nan=True), f
    z = np.array([[1 + np.nan * 1j, 1 + 1j, 2 + 0j, 1 + 2j]])
    w = np.array([[0j, np.nan + 0j, 1 + 5j, 1 + 3j]])
    for f in (np.maximum, np.minimum, np.fmax, np.fmin):
        got = np.asarray(f(pc.matrix(z), pc.matrix(w)))
        assert np.array_equal(np.isnan(got), np.isnan(f(z, w))), f
        ok = ~np.isnan(got)
        assert np.array_equal(got[ok], f(z, w)[ok]), f
    b = pc.matrix(np.array([[True, False]]))
    c = pc.matrix(np.array([[False, False]]))
    assert pc.maximum(b, c).dtype == "bool" and np.array_equal(np.asarray(pc.maximum(b, c)), [[True, False]])
    assert np.array_equal(np.asarray(pc.minimum(b, c)), [[False, False]])


def test_gcd_and_lcm_widen_instead_of_wrapping():
    # NumPy: gcd(-128, 0) is -128 in int8, lcm(100, 99) wraps; PyCauset widens by value bounds.
    a = pc.matrix(np.array([[-128, 100, 12]], dtype=np.int8))
    b = pc.matrix(np.array([[0, 99, -18]], dtype=np.int8))
    g, m = pc.gcd(a, b), pc.lcm(a, b)
    assert g.dtype == "int16" and np.array_equal(np.asarray(g), [[128, 1, 6]])
    assert m.dtype == "int16" and np.array_equal(np.asarray(m), [[0, 9900, 36]])
    small = pc.matrix(np.array([[12, 9]], dtype=np.int8))
    assert pc.gcd(small, small).dtype == "int8"
    with pytest.raises(TypeError):
        pc.gcd(pc.matrix(np.ones((1, 2))), small)
    with pytest.raises(TypeError):
        pc.gcd(pc.matrix(np.array([[True]])), pc.matrix(np.array([[True]])))


def test_logical_functions_give_bool_for_any_dtypes():
    a = np.array([[0.0, 2.5, np.nan, 0.0]])
    b = np.array([[0, 0, 3, 1]], dtype=np.int64)
    for f in (np.logical_and, np.logical_or, np.logical_xor):
        got = f(pc.matrix(a), pc.matrix(b))
        assert got.dtype == "bool" and np.array_equal(np.asarray(got), f(a, b)), f
    t = np.triu(np.arange(1, 17, dtype=np.float64).reshape(4, 4))
    T = pc._native._pack_as(pc.matrix(t), "triangular", True)
    assert type(pc.logical_and(T, T)).__name__ == "TriangularMatrix"
    assert type(pc.logical_or(T, T)).__name__ == "TriangularMatrix"


def test_float_function_dtypes_are_numpys_loops():
    i8 = pc.matrix(np.array([[3, 4]], dtype=np.int8))
    u8 = pc.matrix(np.array([[3, 4]], dtype=np.uint8))
    i32 = pc.matrix(np.array([[3, 4]], dtype=np.int32))
    assert pc.hypot(i8, u8).dtype == "float16"  # NumPy's first loop both cast to (not int16's float32)
    assert pc.hypot(i8, i32).dtype == "float64"
    assert pc.float_power(pc.matrix(np.array([[2.0]], dtype=np.float32)), 2).dtype == "float64"
    assert pc.float_power(pc.matrix(np.array([[1j]])), 2).dtype == "complex128"
    assert pc.ldexp(i8, 3).dtype == "float16"
    with pytest.raises(TypeError):
        pc.ldexp(pc.matrix(np.ones((1, 2))), 1.5)
    with pytest.raises(TypeError):
        pc.ldexp(pc.matrix(np.ones((1, 2))), pc.matrix(np.ones((1, 2), dtype=np.uint64)))
    with pytest.raises(TypeError):
        pc.hypot(pc.matrix(np.array([[1j]])), 1.0)


def test_half_nextafter_steps_the_half():
    x = np.array([[1.0, 0.0, -0.0, -2.0, 65504.0]], dtype=np.float16)
    y = np.array([[2.0, -1.0, 1.0, 0.0, np.inf]], dtype=np.float16)
    got = np.asarray(pc.nextafter(pc.matrix(x), pc.matrix(y)))
    with np.errstate(all="ignore"):
        want = np.nextafter(x, y)
    assert got.dtype == np.float16 and np.array_equal(got.view(np.uint16), want.view(np.uint16))


def test_logaddexp_and_heaviside_corners():
    x = np.array([[np.inf, -np.inf, 1000.0, np.nan, 0.0, -2.0]])
    y = np.array([[np.inf, -np.inf, 1000.0, 1.0, 0.5, 3.0]])
    for f in (np.logaddexp, np.logaddexp2, np.heaviside, np.copysign, np.arctan2):
        with np.errstate(all="ignore"):
            want = f(x, y)
        assert np.allclose(np.asarray(f(pc.matrix(x), pc.matrix(y))), want, equal_nan=True, rtol=1e-15), f
