"""The matmul rules (dispatch_matmul): result structure and dtype.

Values for every dtype x structure x view are the atlas's job (tests/atlas); this file pins
what the atlas does not check: which structure each rule returns, and the overflow guards.
"""
from __future__ import annotations

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import to_np

REAL_TRI = ["float64", "float32", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"]


def _tri(n, dtype, diag, seed=0):
    rng = np.random.default_rng(seed)
    ref = np.triu(rng.integers(0, 3, (n, n)), 0 if diag else 1).astype(dtype)
    m = pc.TriangularMatrix(n, dtype=dtype, has_diagonal=diag)
    for i in range(n):
        for j in range(i if diag else i + 1, n):
            if ref[i, j]:
                m[i, j] = ref[i, j].item()
    return m, ref


@pytest.mark.parametrize("dtype", REAL_TRI)
@pytest.mark.parametrize("diags", [(True, True), (True, False), (False, False)])
def test_R3_upper_times_upper_stays_triangular(dtype, diags):
    a, ra = _tri(7, dtype, diags[0], 1)
    b, rb = _tri(7, dtype, diags[1], 2)
    c = a @ b
    assert isinstance(c, pc.TriangularMatrix)
    np.testing.assert_array_equal(to_np(c), ra @ rb)


def test_R3_mixed_dtypes_promote_and_stay_triangular():
    a, ra = _tri(6, "int8", True, 3)
    b, rb = _tri(6, "float32", True, 4)
    c = a @ b
    assert isinstance(c, pc.TriangularMatrix)
    np.testing.assert_allclose(to_np(c), ra.astype(np.float64) @ rb.astype(np.float64), rtol=1e-6)


def test_R3_lower_operand_goes_dense():
    a, ra = _tri(6, "float64", True, 5)
    b, rb = _tri(6, "float64", True, 6)
    c = a.T @ b
    assert not isinstance(c, pc.TriangularMatrix)
    np.testing.assert_allclose(to_np(c), ra.T @ rb)


def test_R3_integer_products_widen():
    # Value bounds: entries past int8 give an int16 triangle (it raised, F-055).
    a = pc.TriangularMatrix(3, dtype="int8", has_diagonal=True)
    a[0, 1] = 100
    a[1, 1] = 100
    r = a @ a
    assert type(r) is pc.TriangularMatrix and r.dtype == "int16"
    np.testing.assert_array_equal(to_np(r), to_np(a).astype(np.int64) @ to_np(a).astype(np.int64))
    big = pc.TriangularMatrix(2, dtype="int64", has_diagonal=True)
    big[0, 0] = 2**40
    with pytest.raises(OverflowError):  # past 64 bits
        big @ big


def test_R2_strict_bit_times_strict_bit_counts_paths():
    rng = np.random.default_rng(7)
    ref = np.triu(rng.integers(0, 2, (70, 70)), 1).astype(bool)
    c = pc.causal_matrix(ref)
    out = c @ c
    assert isinstance(out, pc.TriangularMatrix)
    np.testing.assert_array_equal(to_np(out), ref.astype(np.int32) @ ref.astype(np.int32))


@pytest.mark.parametrize("dtype", ["float64", "float32", "int32", "int16"])
def test_R2_bit_times_dense_keeps_dtype(dtype):
    rng = np.random.default_rng(8)
    ra = rng.integers(0, 2, (70, 65)).astype(bool)
    rb = rng.integers(-3, 4, (65, 9)).astype(dtype)
    c = pc.matrix(ra) @ pc.matrix(rb)
    assert c.dtype == dtype
    np.testing.assert_array_equal(to_np(c), ra.astype(dtype) @ rb)


@pytest.mark.parametrize("dtype", ["float64", "int32", "uint8", "int64"])
def test_R4_diag_times_diag_stays_diagonal(dtype):
    a = pc.DiagonalMatrix(5, dtype=dtype)
    b = pc.DiagonalMatrix(5, dtype=dtype)
    for i in range(5):
        a[i, i] = i + 1
        b[i, i] = 2
    c = a @ b
    assert isinstance(c, pc.DiagonalMatrix)
    np.testing.assert_array_equal(to_np(c), np.diag([2 * (i + 1) for i in range(5)]).astype(dtype))


def test_R4_integer_products_widen():
    a = pc.DiagonalMatrix(2, dtype="int8")
    a[0, 0] = 100
    r = a @ a
    assert type(r) is pc.DiagonalMatrix and r.dtype == "int16" and r[0, 0] == 10000


@pytest.mark.parametrize("dtype", ["float16", "complex_float16"])
def test_R5_half_precision_computes_wider_and_keeps_dtype(dtype):
    rng = np.random.default_rng(9)
    ra = rng.integers(-3, 4, (6, 6)).astype(np.float64)
    c = pc.matrix(ra, dtype=dtype) @ pc.matrix(ra, dtype=dtype)
    assert c.dtype == dtype
    np.testing.assert_allclose(to_np(c).real, ra @ ra)


def test_R5_complex_conjugate_view_is_normalised():
    rng = np.random.default_rng(10)
    ra = rng.standard_normal((5, 5)) + 1j * rng.standard_normal((5, 5))
    m = pc.matrix(ra)
    np.testing.assert_allclose(to_np(m.conj() @ m.H), ra.conj() @ ra.conj().T)


@pytest.mark.parametrize("shapes", [((3, 3), (4, 4)), ((2, 3), (2, 3)), ((5, 1), (2, 5))])
def test_matmul_shape_mismatch_raises_value_error(shapes):
    a, b = (pc.matrix(np.ones(s)) for s in shapes)
    with pytest.raises(ValueError):
        a @ b
    with pytest.raises(ValueError):
        np.ones(shapes[0]) @ np.ones(shapes[1])  # NumPy agrees


@pytest.mark.parametrize("dtype", ["float64", "float32", "complex128", "complex64"])
@pytest.mark.parametrize("left,right", [((3, 0), "T"), ((0, 3), "T_left"), ((3, 0), (0, 4))])
def test_empty_inner_dimension_is_zeros_without_a_blas_error(capfd, dtype, left, right):
    # (3, 0) @ its transpose took ?syrk with leading dimension 0: OpenBLAS's xerbla printed
    # "parameter number 7 had an illegal value" and the result was whatever the buffer held.
    a = np.ones(left, dtype=dtype)
    A = pc.matrix(a)
    if right == "T":
        got, ref = A @ A.T, a @ a.T
    elif right == "T_left":
        got, ref = A.T @ A, a.T @ a
    else:
        b = np.ones(right, dtype=dtype)
        got, ref = A @ pc.matrix(b), a @ b
    np.testing.assert_array_equal(to_np(got), ref)
    assert "illegal value" not in capfd.readouterr().err


@pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "int16"])
def test_bits_times_a_window_writes_the_window_out(dtype):
    # Bits @ dense keeps the bits packed (R2); its kernel reads whole storage, so a window of the
    # dense operand is written out first (a float32 window, and an empty float64 one, raised the
    # kernel's contract error). Plain, empty, strided windows, and a window with a factor.
    rng = np.random.default_rng(4)
    b = rng.random((7, 9)) < 0.4
    a = (rng.standard_normal((9, 8)) * 10).astype(dtype)
    for cols in (slice(0, 3), slice(0, 0), slice(2, 8, 2)):
        got = np.asarray(pc.to_numpy(pc.materialize(pc.matrix(b) @ pc.matrix(a)[:, cols])))
        want = b.astype(dtype) @ a[:, cols]
        assert got.shape == want.shape and got.dtype == want.dtype
        np.testing.assert_allclose(got, want, rtol=1e-5)
        got = np.asarray(pc.to_numpy(pc.materialize(pc.matrix(b) @ (pc.matrix(a)[:, cols] * 3))))
        np.testing.assert_allclose(got, b.astype(dtype) @ (a[:, cols] * 3), rtol=1e-5)


def test_an_integer_product_near_2_53_is_exact():
    # The exact float panels (CpuProductPanels.cpp) took A B formed in double: 321 * 28059810762433
    # = 2^53 + 1 rounded to 2^53 and passed the bound, and the product came out 2^53. An operand
    # past 2^53 is not exact in double either. The bound is integer now; NumPy's int64 is the oracle.
    big = (2**53 + 1) // 321
    cases = [([[321]], [[big]]), ([[2**53 + 1]], [[1]]), ([[1]], [[2**53 + 1]]), ([[2**24 + 1]], [[1]]),
             ([[3, 2**52]], [[2**52 // 3 + 1], [1]]), ([[2**62]], [[0]])]
    for x, y in cases:
        x, y = np.array(x, np.int64), np.array(y, np.int64)
        for fx in (np.int64, np.int32):
            if np.abs(x).max() >= 2**31:
                fx = np.int64
            got = np.asarray(pc.matrix(x.astype(fx)) @ pc.matrix(y))
            np.testing.assert_array_equal(got, x.astype(fx) @ y)
    k = 300  # a k past one 256-term panel, at the edge of the double bound
    a = np.full((2, k), 2**20, np.int64)
    b = np.full((k, 2), 2**32 // 7, np.int64)
    np.testing.assert_array_equal(np.asarray(pc.matrix(a) @ pc.matrix(b)), a @ b)


def test_a_bool_matrix_times_integers_past_one_panel_reads_each_rows_bits():
    # bool @ int64 with 256-term double panels (the bound near 2^53) and k > 256: the second
    # panel read a window of the bits, and a window of a bool matrix ignored its offsets (row 1
    # got row 0's first column, 9007199254741217 for 8972151786823936).
    k = 257
    v = 2**53 // k + 1
    bits = np.ones((2, k), bool)
    bits[1, 256] = False
    b = np.full((k, 1), v, np.int64)
    exact = bits.astype(object) @ b.astype(object)
    np.testing.assert_array_equal(np.asarray(pc.matrix(bits) @ pc.matrix(b)).astype(object), exact)
    rng = np.random.default_rng(5)
    for k in (300, 700):
        bits = rng.random((5, k)) < 0.5
        b = rng.integers(0, 2**53 // k + 5, (k, 3))
        got = np.asarray(pc.matrix(bits) @ pc.matrix(b)).astype(object)
        np.testing.assert_array_equal(got, bits.astype(object) @ b.astype(object))
