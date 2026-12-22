"""Element-wise math functions (np.exp(M), pc.sqrt(M), abs(M), ...): what the atlas cannot see.

Every function x dtype x structure x view x storage against NumPy (values within 4 units in the
last place, NumPy's dtypes, the classes a triangle or a diagonal keeps) is the atlas's
(tests/atlas/atlas.py, compare="ulp"). Here: the ufunc protocol, the symmetric family's
classes, value bounds at the most negative integer and the special values found by the fuzz
run."""

import sys

import pycauset as pc

import numpy as np
import pytest


def test_numpy_ufuncs_and_abs_reach_the_engine():
    M = pc.matrix(np.array([[1.0, -4.0], [9.0, 16.0]]))
    assert isinstance(np.exp(M), pc.DenseMatrix)
    assert isinstance(abs(M), pc.DenseMatrix)
    assert np.array_equal(np.asarray(abs(M)), np.abs(np.asarray(M)))
    v = pc.vector([1.0, 4.0])
    assert isinstance(np.sqrt(v), pc.VectorBase)
    assert np.array_equal(np.asarray(np.sqrt(v)), [1.0, 2.0])
    # ufuncs that are operators answer as the operators; others are refused (no silent export)
    arr = np.ones((2, 2))
    assert isinstance(arr + M, pc.DenseMatrix)
    assert isinstance(arr < M, pc.MatrixBase)
    with pytest.raises(TypeError):
        np.spacing(M)
    with pytest.raises(TypeError):
        np.exp(M, out=np.empty((2, 2)))


def test_structure_follows_the_function():
    c = pc.spacetime.MinkowskiDiamond(2).sprinkle(40, seed=1)
    C = c.C
    assert type(np.sqrt(C)).__name__ == "TriangularMatrix"
    assert type(np.exp(C)).__name__ == "DenseMatrix"
    iD = pc.materialize(c.pauli_jordan())  # antisymmetric
    assert type(np.sin(iD)).__name__ == type(iD).__name__
    assert type(np.cos(iD)).__name__ == "SymmetricMatrix"
    assert type(abs(iD)).__name__ == "SymmetricMatrix" and abs(iD).dtype == "float64"
    L = C.T  # a lower triangle keeps its class through the transpose
    assert type(np.sin(L)).__name__ == "TriangularMatrix"
    assert np.array_equal(np.asarray(np.sin(L)), np.sin(np.asarray(L)))


def test_abs_of_the_most_negative_integer_widens():
    M = pc.matrix(np.array([[-128, 3], [1, 2]], dtype=np.int8))
    r = abs(M)
    assert r.dtype == "int16" and np.array_equal(np.asarray(r), [[128, 3], [1, 2]])


def test_isinf_of_a_complex_value_with_a_nan_part():
    # NumPy: a complex value is infinite when either part is (nan + inf j too); a finite value
    # whose modulus overflows is not (found by the nightly fuzz run).
    inf, nan = np.inf, np.nan
    a = np.array([[complex(nan, inf), complex(inf, nan), complex(nan, 1)],
                  [complex(1e308, 1e308), complex(nan, nan), complex(-inf, 0)],
                  [0, complex(1, -inf), 1]])
    for x, ref in ((pc.matrix(a), a), (pc.matrix(a).T, a.T), (pc.vector(a[0]), a[0])):
        got = np.asarray(pc.isinf(x))
        assert got.dtype == bool and np.array_equal(got, np.isinf(ref))


def _special_grid():
    parts = [0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, np.nan]
    return np.array([[complex(re, im) for im in parts] for re in parts])


def _same_complex(got, ref):
    """Both parts equal, nan where NumPy's is nan (either part of a complex nan)."""
    got, ref = np.asarray(got), np.asarray(ref)
    nan = np.isnan(got) & np.isnan(ref)
    return bool(np.all(nan | ((got.real == ref.real) | np.isclose(got.real, ref.real))
                       & ((got.imag == ref.imag) | np.isclose(got.imag, ref.imag))))


def test_complex_sign_and_scalar_power_at_infinities():
    # NumPy's sign: an infinite part gives its sign alone; a modulus past the range is no
    # overflow. s ** z multiplies z by log(s) as C99 does (an infinite factor stays infinite).
    # Found by the nightly fuzz run.
    a = _special_grid()
    M = pc.matrix(a)
    with np.errstate(all="ignore"):
        assert _same_complex(pc.sign(M), np.sign(a))
        big = np.array([[1e308 + 1e308j, 3 + 4j]])
        assert _same_complex(pc.sign(pc.matrix(big)), np.sign(big))
        # NumPy's own s ** z differs by platform there: glibc's cpow on Linux (C99's product,
        # which PyCauset follows everywhere); on Windows NumPy's own fallback answers otherwise.
        if sys.platform.startswith("linux"):
            for s in (2, -3, 0.5, 1j):
                assert _same_complex(s ** M, s ** a), s


PREDICATES = ["isnan", "isinf", "isfinite", "signbit", "isposinf", "isneginf", "logical_not", "isreal", "iscomplex"]


def _specials(dtype):
    vals = np.array([0.0, -0.0, 1.0, -2.5, np.inf, -np.inf, np.nan, 3.0])
    if dtype.startswith("complex"):
        z = np.empty((8, 8), np.complex128)
        z.real, z.imag = vals[:, None], vals[None, :]
        return z.astype(np.complex128 if dtype.endswith("64") else np.complex64)
    return np.resize(vals, (8, 8)).astype(dtype)


@pytest.mark.parametrize("fn", PREDICATES)
@pytest.mark.parametrize("dtype", ["float32", "float64", "complex_float64", "int16", "uint64", "bool"])
def test_predicates_are_one_bool_pass(fn, dtype):
    # The map family writes a bool result as bits (B1): one pass, NumPy's values, for special values
    # too; signbit / isposinf / isneginf have no complex loop.
    if dtype in ("int16", "uint64", "bool"):
        a = np.array([[0, 1, 3], [2, 0, 1], [1, 1, 0]]).astype(dtype)
        if dtype == "uint64":
            a[0, 1] = 2**63 + 5  # no sign bit for an unsigned value past 2^63
    else:
        a = _specials(dtype)
    M = pc.matrix(a)
    ref_fn = getattr(np, fn)
    if dtype.startswith("complex") and fn in ("signbit", "isposinf", "isneginf"):
        with pytest.raises(TypeError):
            getattr(pc, fn)(M)
        return
    for x, ref in ((M, a), (M.T, a.T), (pc.vector(a[1]), a[1])):
        pc._native._debug_kernel_log_start()
        got = getattr(pc, fn)(x)
        kernels = pc._native._debug_kernel_log_stop()
        assert got.dtype == "bool"
        assert np.array_equal(np.asarray(got), ref_fn(ref)), (fn, dtype)
        assert "map.predicate" in kernels and "write_out" not in kernels


def test_predicate_bits_of_long_rows_and_triangles():
    # Column spans of a long vector own whole words; a triangle keeps its class (f(0) = 0) and its
    # padding stays clear.
    v = np.full(200_003, 1.0)
    v[[0, 63, 64, 65, 131_071, 200_002]] = np.nan
    got = np.asarray(pc.isnan(pc.vector(v)))
    assert np.array_equal(got, np.isnan(v))
    assert np.array_equal(np.asarray(pc.logical_not(pc.vector(v))), np.logical_not(v))
    t = np.triu(np.random.default_rng(1).normal(size=(130, 130)))
    t[3, 100] = -np.inf
    T = pc._native._pack_as(pc.matrix(t), "triangular", True)
    r = pc.isneginf(T)
    assert type(r).__name__ == "TriangularMatrix" and r.dtype == "bool"
    assert np.array_equal(np.asarray(r), np.isneginf(t))
    assert type(pc.isfinite(T)).__name__ == "DenseMatrix"
    assert np.array_equal(np.asarray(pc.isfinite(T.T)), np.isfinite(t.T))


def test_numpy_ufunc_predicates_reach_the_engine():
    M = pc.matrix(np.array([[-0.0, 1.0], [np.nan, -2.0]]))
    assert isinstance(np.signbit(M), pc.DenseMatrix)
    assert np.array_equal(np.asarray(np.signbit(M)), [[True, False], [False, True]])
    assert np.array_equal(np.asarray(np.logical_not(M)), [[True, False], [False, False]])


# B5: reciprocal, fabs, deg2rad / rad2deg, round, clip, nan_to_num, angle, real / imag, conjugate.


def test_reciprocal_follows_numpy_for_integers_floats_and_complex():
    a = np.array([[0, 1, -1, 2, -128]], dtype=np.int8)
    with np.errstate(all="ignore"):
        want = np.reciprocal(a)
    got = np.reciprocal(pc.matrix(a))
    assert got.dtype == "int8" and np.array_equal(np.asarray(got), want)
    z = np.array([[1e300 + 1e300j, 2 - 3j, 1e-300j]])
    assert np.allclose(np.asarray(pc.reciprocal(pc.matrix(z))), np.reciprocal(z), rtol=1e-15)
    x = np.array([[0.5, -4.0, 0.0]], dtype=np.float32)
    with np.errstate(all="ignore"):
        assert np.array_equal(np.asarray(pc.reciprocal(pc.matrix(x))), np.reciprocal(x))


def test_fabs_and_degrees_take_numpys_float_dtype():
    i8 = pc.matrix(np.array([[-3, 90]], dtype=np.int8))
    assert np.fabs(i8).dtype == "float16" and np.array_equal(np.asarray(np.fabs(i8)), [[3, 90]])
    assert np.deg2rad(i8).dtype == "float16"
    x = np.array([[180.0, -90.0, 1e-300]])
    assert np.array_equal(np.asarray(np.radians(pc.matrix(x))), np.radians(x))
    assert np.array_equal(np.asarray(pc.degrees(pc.matrix(x))), np.degrees(x))
    with pytest.raises(TypeError):
        np.fabs(pc.matrix(np.array([[1j]])))


def test_round_is_numpys_and_integers_widen_instead_of_wrapping():
    x = np.array([[1.25, 2.675, 0.125, -0.5, 1e300, 1250.0]])
    for d in (0, 2, -2):
        assert np.array_equal(np.asarray(pc.round(pc.matrix(x), d)), np.round(x, d)), d
    h = np.array([[1.25, 2.675, 0.125, 1000.0]], dtype=np.float16)
    with np.errstate(all="ignore"):
        assert np.array_equal(np.asarray(np.round(pc.matrix(h), 2)), np.round(h, 2), equal_nan=True)
    a = np.array([[15, 25, -15, -25, 127]], dtype=np.int8)
    r = pc.matrix(a).round(-1)
    assert r.dtype == "int16" and np.array_equal(np.asarray(r), [[20, 20, -20, -20, 130]])  # NumPy: -126
    assert pc.matrix(a).round(1).dtype == "int8"
    z = np.array([[1.234 - 5.678j]])
    assert np.array_equal(np.asarray(np.around(pc.matrix(z), 1)), np.around(z, 1))
    assert np.array_equal(np.asarray(round(pc.matrix(x))), np.round(x))
    t = np.triu(np.arange(1.0, 17.0).reshape(4, 4) / 3)
    T = pc._native._pack_as(pc.matrix(t), "triangular", True)
    assert type(np.round(T, 1)).__name__ == "TriangularMatrix"


def test_clip_scalar_and_matrix_bounds():
    a = np.array([[1.0, np.nan, -3.0, 7.0]])
    A = pc.matrix(a)
    for lo, hi in ((0, 2), (-1.5, None), (None, 2.5), (3, 1), (0, np.nan)):
        got = np.clip(A, lo, hi)
        assert np.array_equal(np.asarray(got), np.clip(a, lo, hi), equal_nan=True), (lo, hi)
    i = np.array([[1, 2, 3, -100]], dtype=np.int8)
    assert np.clip(pc.matrix(i), 0, 300).dtype == "int8"  # the bound past int8 is never reached
    r = pc.clip(pc.matrix(i), 200, 300)
    assert r.dtype == "int16" and np.array_equal(np.asarray(r), [[200] * 4])
    assert pc.clip(pc.matrix(i), 0.5, 2).dtype == "float64"
    lo = np.array([[0.0, 0.0, 0.0, 8.0]])
    assert np.array_equal(np.asarray(np.clip(A, lo, 2)), np.clip(a, lo, 2), equal_nan=True)
    v = pc.vector(np.array([1.0, 5.0]))
    assert isinstance(v.clip(0, 2), pc.VectorBase)
    z = np.array([[1 + 5j, 3 - 1j]])
    assert np.array_equal(np.asarray(np.clip(pc.matrix(z), 2, 2.5 + 1j)), np.clip(z, 2, 2.5 + 1j))
    t = np.triu(np.arange(1.0, 17.0).reshape(4, 4))
    T = pc._native._pack_as(pc.matrix(t), "triangular", True)
    assert type(pc.clip(T, -1, 5)).__name__ == "TriangularMatrix"
    assert type(pc.clip(T, 1, 5)).__name__ == "DenseMatrix"


def test_nan_to_num_angle_real_imag_conjugate():
    x = np.array([[np.nan, np.inf, -np.inf, 1.5]], dtype=np.float16)
    assert np.array_equal(np.asarray(pc.nan_to_num(pc.matrix(x))), np.nan_to_num(x))
    assert np.array_equal(np.asarray(pc.nan_to_num(pc.matrix(x), nan=-1, posinf=9)), np.nan_to_num(x, nan=-1, posinf=9))
    z = np.array([[complex(np.nan, np.inf), 1 - 2j, -1 + 0j, -0.0 + 0j]])
    Z = pc.matrix(z)
    assert np.array_equal(np.asarray(pc.nan_to_num(Z)), np.nan_to_num(z))
    assert np.allclose(np.asarray(pc.angle(Z[:, 1:])), np.angle(z[:, 1:]), rtol=1e-15)
    r = np.array([[-0.0, -1.0, 0.0, 2.0]])
    assert np.array_equal(np.asarray(pc.angle(pc.matrix(r), deg=True)), np.angle(r, deg=True))
    assert pc.angle(pc.matrix(np.array([[1, -2]], dtype=np.int8))).dtype == "float16"
    assert np.real(Z).dtype == "float64" and np.array_equal(np.asarray(np.real(Z)), np.real(z), equal_nan=True)
    assert np.array_equal(np.asarray(Z.imag), np.imag(z))
    R = pc.matrix(r)
    assert np.real(R) is R
    assert np.imag(R).dtype == "float64" and not np.asarray(np.imag(R)).any()
    assert np.array_equal(np.asarray(np.conjugate(Z)), np.conjugate(z), equal_nan=True)
    assert np.conj(pc.matrix(np.array([[True]]))).dtype == "int8"
