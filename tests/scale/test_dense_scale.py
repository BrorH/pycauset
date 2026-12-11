"""Ordinary matrix work at large sizes, against NumPy.

The atlas checks every operation on 16 x 16 operands with tidy values (integers 1..4, floats
in eighths). Here: thousands of rows, sizes that are no power of two, rectangular shapes,
values over the dtype's whole range, operands of different dtypes, views and chains, results
in files. Not in the default gate: `python -m pytest tests/scale -q -p no:cacheprovider`.
"""
from __future__ import annotations

import operator

import pycauset as pc  # before NumPy

import numpy as np
import pytest

from tests.conftest import to_np

N = 3001          # square side: odd, not a multiple of any tile or vector width
R, C_ = 2503, 3109  # rectangular
NP = {"complex_float32": np.complex64, "complex_float64": np.complex128}


def npdt(name):
    return NP.get(name, np.dtype(name).type if name not in NP else None)


def values(dtype, shape, seed, wide=True):
    """Untidy values: floats over many magnitudes, integers over the dtype's range (wide) or
    small enough that products stay exact (not wide)."""
    rng = np.random.default_rng(seed)
    t = np.dtype(npdt(dtype))
    if t.kind == "b":
        return rng.random(shape) < 0.3
    if t.kind in "iu":
        info = np.iinfo(t)
        lo, hi = (info.min // 2, info.max // 2) if wide else (-7 if t.kind == "i" else 0, 7)
        return rng.integers(lo, hi, size=shape, dtype=np.int64, endpoint=True).astype(t)
    x = rng.standard_normal(shape) * 10.0 ** rng.integers(-3, 4, size=shape)
    if t.kind == "c":
        x = x + 1j * rng.standard_normal(shape) * 10.0 ** rng.integers(-3, 4, size=shape)
    return x.astype(t)


def exact_ints(a):
    """A NumPy operand in a type that cannot overflow or round for the integer checks."""
    a = np.asarray(a)
    return a.astype(np.int64) if a.dtype.kind in "biu" else a


def check(got, ref, rtol=None):
    got = to_np(got)
    ref = np.asarray(ref)
    assert got.shape == ref.shape, (got.shape, ref.shape)
    if ref.dtype.kind in "biu" and got.dtype.kind in "biu":
        assert np.array_equal(got.astype(np.int64), ref.astype(np.int64))
        return
    if rtol is None:
        # The precision of the less precise side: PyCauset keeps the smaller float of two
        # operands (float32 with float64 is float32, with a warning; DType System).
        bits = min(np.finfo(x.dtype).bits for x in (got, ref) if x.dtype.kind in "fc")
        rtol = {16: 4e-3, 32: 2e-5}.get(bits, 1e-11)
        if bits == 16:
            with np.errstate(over="ignore"):
                ref = ref.astype(got.dtype)  # overflow to inf where float16 does
    scale = float(np.max(np.abs(ref[np.isfinite(ref)]))) if np.isfinite(ref).any() else 1.0
    assert np.allclose(got, ref, rtol=rtol, atol=rtol * scale, equal_nan=True), (
        f"max abs difference {np.nanmax(np.abs(got.astype(np.complex128) - ref.astype(np.complex128)))}, scale {scale}")


PAIRS = [("float64", "float64"), ("float64", "float32"), ("float32", "float32"), ("int32", "float64"),
         ("int8", "int16"), ("int16", "int16"), ("int64", "int32"), ("bool", "int64"), ("bool", "bool"),
         ("complex_float32", "float64"), ("complex_float64", "complex_float64"), ("complex_float32", "int8"),
         ("uint8", "int8"), ("uint16", "uint16"), ("uint32", "int32"), ("float16", "float32")]


@pytest.mark.parametrize("op", [operator.add, operator.sub, operator.mul], ids=["add", "sub", "mul"])
@pytest.mark.parametrize("pair", PAIRS, ids=lambda p: "x".join(p))
def test_elementwise_between_dtypes(op, pair):
    da, db = pair
    a, b = values(da, (R, C_), 1), values(db, (R, C_), 2)
    with np.errstate(all="ignore"):
        if np.dtype(npdt(da)).kind in "biu" and np.dtype(npdt(db)).kind in "biu":
            ref = op(exact_ints(a), exact_ints(b))  # PyCauset never wraps: the true integer result
        else:
            ref = op(a, b)
    both_int = a.dtype.kind in "iu" and b.dtype.kind in "iu"
    if both_int and op is operator.mul and max(a.dtype.itemsize, b.dtype.itemsize) == 8:
        # products of values over half the 64-bit range do not fit: PyCauset raises, never wraps
        with pytest.raises(OverflowError):
            pc.materialize(op(pc.matrix(a), pc.matrix(b)))
        return
    got = op(pc.matrix(a), pc.matrix(b))
    check(got, ref)
    if ref.dtype.kind in "fc" and a.dtype.kind in "fc" and b.dtype.kind in "fc":
        # the smaller float of the two, complex if either is (NumPy: the larger); half precision
        # with a wider float widens, as in NumPy (Differences from NumPy, "Result dtypes")
        bits = [np.finfo(x.dtype).bits for x in (a, b)]
        small = max(bits) if min(bits) == 16 else min(bits)
        want = {(16, "f"): np.float16, (32, "f"): np.float32, (64, "f"): np.float64, (32, "c"): np.complex64,
                (64, "c"): np.complex128}[(small, ref.dtype.kind)]
        assert to_np(got).dtype == want


@pytest.mark.parametrize("pair", [("float64", "float64"), ("float32", "float64"), ("int32", "int32"),
                                  ("complex_float64", "float64"), ("int8", "float32")], ids=lambda p: "x".join(p))
def test_division_with_zeros_infinities_and_nans(pair):
    da, db = pair
    a, b = values(da, (R, C_), 3), values(db, (R, C_), 4)
    b[::7, ::5] = 0
    a[::14, ::10] = 0
    if a.dtype.kind in "fc":
        a[5::97, 3::89] = np.nan
        a[6::97, 4::89] = np.inf
    with np.errstate(all="ignore"):
        ref = a / b
    check(pc.matrix(a) / pc.matrix(b), ref)


@pytest.mark.parametrize("dtype", ["float64", "float32", "int16", "int64", "complex_float64", "bool"])
def test_comparisons_and_reductions(dtype):
    a, b = values(dtype, (R, C_), 5, wide=False), values(dtype, (R, C_), 6, wide=False)
    b[::3] = a[::3]
    A, B = pc.matrix(a), pc.matrix(b)
    check(A == B, a == b)
    check(A != B, a != b)
    if a.dtype.kind != "c":
        check(A < B, a < b)
        check(A >= B, a >= b)
        assert to_np(pc.max(A)) == a.max() and to_np(pc.min(A)) == a.min()
    if a.dtype.kind in "biu":
        assert int(pc.sum(A)) == int(exact_ints(a).sum())
    else:
        check(np.asarray(pc.sum(A)), np.asarray(a.astype(np.complex128).sum()), rtol=1e-4 if "32" in dtype else 1e-9)
    check(np.asarray(pc.norm(A)), np.asarray(np.linalg.norm(a.astype(np.complex128))), rtol=1e-5)


@pytest.mark.parametrize("dtype", ["float64", "float32", "complex_float64", "complex_float32", "int32"])
def test_chains_of_views(dtype):
    a, b = values(dtype, (N, N), 7, wide=False), values(dtype, (N, N), 8, wide=False)
    A, B = pc.matrix(a), pc.matrix(b)
    check(2.5 * A.T + B, 2.5 * a.T + b)
    check((A - B.T).T * 3, (a - b.T).T * 3)
    check(-(A.T) - 2 * B, -(a.T) - 2 * b)
    if a.dtype.kind == "c":
        check(A.conj().T @ B[:, :40], a.conj().T @ b[:, :40])
        check((1j * A).conj() + B.T, (1j * a).conj() + b.T)
    v = values(dtype, (N,), 9, wide=False)
    check((2 * A.T) @ pc.vector(v), (2 * a.T) @ v)
    check(pc.vector(v) @ (A - B), v @ (a - b))


@pytest.mark.parametrize("pair", [("float64", "float64"), ("float32", "float32"), ("complex_float64", "float64"),
                                  ("complex_float32", "complex_float32"), ("int32", "int32"), ("int8", "int8"),
                                  ("bool", "bool"), ("float32", "int16")], ids=lambda p: "x".join(p))
def test_rectangular_products(pair):
    da, db = pair
    a, b = values(da, (1203, 2111), 10, wide=False), values(db, (2111, 907), 11, wide=False)
    if a.dtype.kind in "biu" and b.dtype.kind in "biu":
        ref = exact_ints(a) @ exact_ints(b)  # counts, never wrapped (bool @ bool counts too)
    else:
        ref = a @ b
    check(pc.matrix(a) @ pc.matrix(b), ref)
    check(pc.matrix(b).T @ pc.matrix(a).T, ref.T)


@pytest.mark.parametrize("dtype", ["float64", "float32", "complex_float64", "complex_float32"])
def test_linear_algebra_on_general_matrices(dtype):
    n = 1501
    a = values(dtype, (n, n), 12, wide=False)  # general: the LU exchanges rows
    A = pc.matrix(a)
    single = "32" in dtype
    tol = 2e-2 if single else 1e-8
    b = values(dtype, (n, 3), 13, wide=False)
    x = to_np(pc.solve(A, pc.matrix(b)))
    assert np.linalg.norm(a @ x - b) <= tol * np.linalg.norm(a) * np.linalg.norm(x)
    inv = to_np(pc.inv(A))
    assert np.linalg.norm(a @ inv - np.eye(n)) <= tol * np.linalg.cond(a.astype(np.complex128)) * 10
    sign, logdet = pc.slogdet(A)
    rsign, rlogdet = np.linalg.slogdet(a.astype(np.complex128))
    assert abs(complex(sign) - rsign) <= (1e-2 if single else 1e-8)
    assert abs(float(logdet) - rlogdet) <= (1e-2 if single else 1e-8) * max(1.0, abs(rlogdet))
    check(np.sort(to_np(pc.svdvals(A))), np.sort(np.linalg.svd(a, compute_uv=False)), rtol=5e-4 if single else 1e-9)
    q, r = pc.qr(A)
    check(to_np(q) @ to_np(r), a, rtol=5e-4 if single else 1e-9)
    herm = a + a.conj().T
    w = to_np(pc.eigvalsh(pc.matrix(herm)))
    check(np.sort(w), np.linalg.eigvalsh(herm), rtol=5e-4 if single else 1e-9)
    spd = herm @ herm.conj().T + n * np.eye(n, dtype=a.dtype)
    L = to_np(pc.cholesky(pc.matrix(spd)))
    check(L @ L.conj().T, spd, rtol=5e-4 if single else 1e-9)
    tall = values(dtype, (n, 400), 14, wide=False)
    sol = pc.lstsq(pc.matrix(tall), pc.matrix(b))
    sol = sol[0] if isinstance(sol, tuple) else sol
    check(sol, np.linalg.lstsq(tall, b, rcond=None)[0], rtol=5e-3 if single else 1e-8)


@pytest.mark.parametrize("dtype", ["float64", "float32", "int32", "complex_float64"])
def test_structured_classes(dtype):
    a = values(dtype, (N, N), 15, wide=False)
    sym, anti = a + a.T, a - a.T
    S, K = pc.symmetric(sym), pc.antisymmetric(anti)
    assert "Symmetric" in type(S).__name__ and "AntiSymmetric" in type(K).__name__
    d = values(dtype, (N, N), 16, wide=False)
    D = pc.matrix(d)
    ex = exact_ints if a.dtype.kind in "biu" else (lambda x: x)
    check(S + K, ex(sym) + ex(anti))
    check(S * K, ex(sym) * ex(anti))
    check(S + D, ex(sym) + ex(d))
    check(3 * K.T - S, 3 * ex(anti).T - ex(sym))
    v = values(dtype, (N,), 17, wide=False)
    check(S @ pc.vector(v), ex(sym) @ ex(v))
    check(K @ pc.vector(v), ex(anti) @ ex(v))
    check(S @ D[:, :64], ex(sym) @ ex(d[:, :64]))
    check(K @ S, ex(anti) @ ex(sym))
    if a.dtype.kind == "c":
        h = a + a.conj().T
        H = pc.hermitian(h)
        check(H @ pc.vector(v), h @ v)
        check(np.sort(to_np(pc.eigvalsh(H))[:50]), np.linalg.eigvalsh(h)[:50], rtol=1e-8)
    upper = np.triu(a)
    T = pc.TriangularMatrix(N, dtype=dtype, has_diagonal=True)
    T[:, :] = upper
    check(T, upper)
    check(T @ T, ex(upper) @ ex(upper))
    check(T + S, ex(upper) + ex(sym))


@pytest.mark.parametrize("dtype", ["float64", "int32", "complex_float32", "bool"])
def test_indexing_slicing_and_in_place(dtype):
    a = values(dtype, (R, C_), 18, wide=False)
    A = pc.matrix(a)
    check(A[100:2400:7, ::3], a[100:2400:7, ::3])
    check(A[::-1, 5:6], a[::-1, 5:6])
    check(A[1234], a[1234])
    check(A[:, 2222], a[:, 2222])
    assert to_np(A[R - 1, C_ - 1]) == a[R - 1, C_ - 1]
    block = values(dtype, (300, 400), 19, wide=False)
    A[1000:1300, 2000:2400] = block
    a[1000:1300, 2000:2400] = block
    check(A, a)
    if a.dtype.kind != "b":
        b = values(dtype, (R, C_), 20, wide=False)
        A += pc.matrix(b)
        ref = exact_ints(a) + exact_ints(b) if a.dtype.kind in "iu" else a + b
        check(A, ref)
        A *= 2
        check(A, ref * 2)
    check(pc.matrix(a), a)  # the source array was not touched by the in-place operations


@pytest.mark.parametrize("dtype", ["float64", "float32", "int16", "complex_float64", "bool"])
def test_results_in_files(dtype, tmp_path):
    """The same answers when every result is file-backed."""
    a, b = values(dtype, (N, N), 21, wide=False), values(dtype, (N, N), 22, wide=False)
    threshold = pc.get_memory_threshold()
    pc.set_memory_threshold(1 << 20)
    try:
        A, B = pc.matrix(a), pc.matrix(b)
        ex = exact_ints if a.dtype.kind in "biu" else (lambda x: x)
        total = A + B
        assert total.get_backing_file() not in ("", ":memory:")
        check(total, ex(a) + ex(b))
        check(pc.materialize(2 * A.T - B), 2 * ex(a).T - ex(b))
        check(A @ B[:, :200], ex(a) @ ex(b[:, :200]))
        check(A == B, a == b)
        path = tmp_path / "m.pycauset"
        pc.save(total, str(path))
        check(pc.load(str(path)), ex(a) + ex(b))
    finally:
        pc.set_memory_threshold(threshold)
