"""Products without widened copies (week plan workstream 3): an operand whose dtype is not the
product's is read in the product's type a block at a time, never written out whole in it, and
the values are NumPy's bits on the converted arrays (products stay bit-exact with NumPy)."""
from __future__ import annotations

import warnings

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import to_np


def _kernels(fn):
    pc._native._debug_kernel_log_start()
    try:
        r = fn()
    finally:
        k = pc._native._debug_kernel_log_stop()
    return r, k


def _values(dtype, shape, rng):
    if np.dtype(dtype).kind in "iu":
        return rng.integers(-100 if np.dtype(dtype).kind == "i" else 0, 100, shape).astype(dtype)
    a = rng.standard_normal(shape)
    if np.dtype(dtype).kind == "c":
        a = a + 1j * rng.standard_normal(shape)
    return a.astype(dtype)


# (matrix dtype, vector dtype, result dtype): dense storage of another dtype than the result's.
MIXED_MATVEC = [("int8", "float64", "float64"), ("int16", "float64", "float64"), ("int32", "float64", "float64"),
                ("uint8", "float64", "float64"), ("int8", "float32", "float32"), ("float16", "float32", "float32"),
                ("float64", "float32", "float32"), ("complex128", "complex64", "complex64")]


@pytest.mark.parametrize("n", [37, 300, 1001])  # 1001: OpenBLAS splits the rows over its threads
@pytest.mark.parametrize("md,vd,rd", MIXED_MATVEC)
def test_dense_matvec_of_another_dtype_reads_rows_and_gives_numpys_bits(md, vd, rd, n):
    rng = np.random.default_rng(n)
    a, v = _values(md, (n, n), rng), _values(vd, (n,), rng)
    M, x = pc.matrix(a), pc.vector(v)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # float64 with float32 gives float32 (documented)
        y, kernels = _kernels(lambda: M @ x)
    assert str(y.dtype).replace("complex_float64", "complex128").replace("complex_float32", "complex64") == rd
    # No whole-matrix conversion: the blocked row reader, in the result's type.
    assert "convert.map" not in kernels and not any(k.startswith("cpu.matmul") for k in kernels), kernels
    assert any(k.startswith("cpu.matvec.rows_") for k in kernels), kernels
    # The bits of one ?gemv over the converted matrix (the same-dtype product), which are NumPy's
    # where both use as many BLAS threads (OpenBLAS splits a gemv's rows by its thread count).
    np.testing.assert_array_equal(to_np(y), to_np(pc.matrix(a.astype(rd)) @ pc.vector(v.astype(rd))))
    rtol = 1e-5 if rd in ("float32", "complex64") else 1e-12
    want = a.astype(rd) @ v.astype(rd)
    np.testing.assert_allclose(to_np(y), want, rtol=rtol, atol=rtol * np.abs(want).max())


def test_dense_matvec_of_another_dtype_applies_the_view_factor():
    rng = np.random.default_rng(5)
    a, v = _values("int8", (200, 200), rng), _values("float64", (200,), rng)
    M, x = pc.matrix(a), pc.vector(v)
    np.testing.assert_allclose(to_np((2.5 * M) @ x), (2.5 * a.astype(float)) @ v, rtol=1e-13)
    np.testing.assert_allclose(to_np(M.T @ x), a.T.astype(float) @ v, rtol=1e-13)


def test_eigvalsh_of_int8_storage_is_float64_storages_without_a_conversion_per_product():
    rng = np.random.default_rng(7)
    n = 400
    a = rng.integers(-60, 60, (n, n)).astype(np.int8)
    a = (a // 2 + a.T // 2).astype(np.int8)
    M, M64 = pc.matrix(a), pc.matrix(a.astype(float))
    e, kernels = _kernels(lambda: pc.eigvalsh(M, k=4))
    assert "convert.map" not in kernels, kernels
    np.testing.assert_array_equal(np.sort(to_np(e)), np.sort(to_np(pc.eigvalsh(M64, k=4))))


@pytest.mark.parametrize("dtype,op,k", [("uint8", "mul", 0.5), ("uint16", "mul", 0.5), ("uint32", "mul", 1.5),
                                        ("uint64", "add", 1), ("uint16", "div", 3), ("uint8", "mul", 1j),
                                        ("uint32", "sub", 7)])
def test_unsigned_scalar_operations_read_the_operand_as_stored(dtype, op, k):
    # The storage tier: one pass from the stored values (the map family reads every dtype), not
    # the operand converted whole to its compute dtype first and the result converted back.
    a = np.random.default_rng(3).integers(0, 200, (40, 40)).astype(dtype)
    f = {"mul": lambda u: u * k, "add": lambda u: u + k, "div": lambda u: u / k, "sub": lambda u: u - k}[op]
    r, kernels = _kernels(lambda: f(pc.matrix(a)))
    assert "convert.map" not in kernels, kernels
    want = f(a.astype(np.int64)) if op == "sub" else f(a)  # (NumPy wraps uint32 - 7)
    np.testing.assert_array_equal(to_np(r), want.astype(to_np(r).dtype))


def _closures(n=300):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=1)
        iD, D = pc.pauli_jordan(c), 0.5 * (c.C - c.C.T)
    Cn = to_np(c.C).astype(float)
    return iD, to_np(iD), D, 0.5 * (Cn - Cn.T)


@pytest.mark.parametrize("which", ["iD", "D"])
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("cplx", [False, True])
def test_a_lazy_closure_times_a_thin_matrix_takes_its_bits_not_a_dense_copy(which, side, cplx):
    # catalog 275 / 331: iD @ X wrote the lazy operator out dense (n = 20,000, 4 columns: 9-25 s).
    iD, iDn, D, Dn = _closures()
    M, Mn = (iD, iDn) if which == "iD" else (D, Dn)
    if not pc._native._debug_is_closure(M):
        pytest.skip("lazy results are off (PYCAUSET_LAZY=0): no closure")
    rng = np.random.default_rng(1)
    X = rng.standard_normal((300, 5)) + (1j * rng.standard_normal((300, 5)) if cplx else 0)
    PX = pc.matrix(X)
    f = (lambda: M @ PX) if side == "left" else (lambda: PX.T @ M)
    r, kernels = _kernels(f)
    assert "cpu.matmul.closure_block" in kernels and "convert.map" not in kernels, kernels
    want = Mn @ X if side == "left" else X.T @ Mn
    np.testing.assert_allclose(to_np(r), want, rtol=0, atol=1e-13 * np.abs(want).max())
    # Exact sums: each column is the closure's matrix-vector product, bit for bit.
    if side == "left":
        np.testing.assert_array_equal(to_np(r)[:, 2], to_np(M @ pc.vector(X[:, 2])))


@pytest.mark.parametrize("view", ["C", "C.T", "rect"])
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("cplx", [False, True])
def test_bits_times_a_thin_matrix_take_the_bits_not_a_dense_copy(view, side, cplx):
    # catalog 485: C @ X wrote C out as float64 (n = 10,000: 0.8 GB, 30x C @ v); a grid's @ v too.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        C = pc.spacetime.MinkowskiDiamond(2).sprinkle(300, seed=2).C
    rng = np.random.default_rng(4)
    if view == "rect":
        Mn = rng.random((300, 170)) < 0.3
        M = pc.matrix(Mn)
        Mn = Mn.astype(float)
    else:
        M = C if view == "C" else C.T
        Mn = to_np(C).astype(float) if view == "C" else to_np(C).astype(float).T
    k = Mn.shape[1] if side == "left" else Mn.shape[0]
    X = rng.standard_normal((k, 5)) + (1j * rng.standard_normal((k, 5)) if cplx else 0)
    f = (lambda: M @ pc.matrix(X)) if side == "left" else (lambda: pc.matrix(X.T) @ M)
    r, kernels = _kernels(f)
    assert "cpu.matmul.closure_block" in kernels and "convert.map" not in kernels, kernels
    want = Mn @ X if side == "left" else X.T @ Mn
    np.testing.assert_allclose(to_np(r), want, rtol=0, atol=1e-13 * np.abs(want).max())
    if side == "left" and not cplx:  # exact sums: each column is M @ v, bit for bit
        np.testing.assert_array_equal(to_np(r)[:, 2], to_np(M @ pc.vector(X[:, 2])))


INT_PRODUCTS = [("int8", "int8", 1500), ("int16", "int16", 300), ("uint8", "uint8", 300), ("int32", "int8", 300),
                ("bool", "int8", 300), ("int8", "bool", 300), ("causal", "int16", 300), ("int64", "int64", 300)]


@pytest.mark.parametrize("da,db,k", INT_PRODUCTS)
def test_integer_products_are_exact_float_panels_without_widened_operands(da, db, k):
    # int8 @ int8 widened both operands to int32, then wrote three float64 buffers (n = 20,000:
    # ~14 GB), and past a RAM check ran a 128-bit loop (hours). Now: float GEMM panels whose
    # partial sums stay below 2^24 (k = 1500 of int8: two k-panels), read through the reader.
    rng = np.random.default_rng(k)

    def values(d, shape):
        if d in ("bool", "causal"):
            v = rng.random(shape) < 0.4
            return np.triu(v, 1) if d == "causal" else v
        lim = 2**20 if d == "int64" else (255 if d == "uint8" else 127)
        return rng.integers(0 if d == "uint8" else -lim, lim + 1, shape).astype(d)

    a, b = values(da, (120, k)), values(db, (k, 90))
    if da == "causal":
        a, b = values(da, (k, k)), values(db, (k, 90))
    A = pc.causal_matrix(a) if da == "causal" else pc.matrix(a)
    r, kernels = _kernels(lambda: A @ pc.matrix(b))
    assert "convert.map" not in kernels and any(x.startswith("cpu.matmul.int_panels") for x in kernels), kernels
    np.testing.assert_array_equal(to_np(r).astype(np.int64), a.astype(np.int64) @ b.astype(np.int64))


def test_integer_panels_read_views_and_windows():
    rng = np.random.default_rng(9)
    a = rng.integers(-127, 128, (200, 300)).astype(np.int8)
    A = pc.matrix(a)
    want = a[10:150, 5:250].astype(np.int64) @ (3 * a.T[5:250, :].astype(np.int64))
    r, kernels = _kernels(lambda: A[10:150, 5:250] @ (3 * A.T)[5:250, :])
    assert any(x.startswith("cpu.matmul.int_panels") for x in kernels), kernels
    np.testing.assert_array_equal(to_np(r).astype(np.int64), want)
