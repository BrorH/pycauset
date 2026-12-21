"""Regression tests of integer and bool arithmetic: exact results, overflow, wrapping, value bounds."""
from __future__ import annotations

import operator
import warnings

import pycauset as pc

import numpy as np
import pytest

from tests import value_bounds
from tests.conftest import requires_lazy, to_np


def _upper(values, dtype="int64"):
    n = len(values)
    t = pc.TriangularMatrix(n, dtype=dtype, has_diagonal=True)
    for i in range(n):
        for j in range(i, n):
            t[i, j] = int(values[i][j])
    return t


def _np_of(v):
    return np.asarray(v).ravel()


def _astype_sources():
    rng = np.random.default_rng(5)
    a = rng.standard_normal((5, 5)) + 1j * rng.standard_normal((5, 5))
    t = pc.TriangularMatrix(5, dtype="complex_float64", has_diagonal=True)
    for i in range(5):
        for j in range(i, 5):
            t[i, j] = a[i, j]
    s = pc.symmetric(np.round(4 * (a.real + a.real.T)))
    return {"T": t, "T.T": t.T, "3T": 3 * t, "D": pc.diag(pc.vector(a[0])), "S": s, "-S": -s,
            "Sc": pc.symmetric(a + a.T), "H": pc.hermitian(a + a.conj().T), "K": pc.antisymmetric(a.real - a.real.T),
            "Kc": pc.antisymmetric(a - a.T), "SH": pc.matrix(a - a.conj().T) * 1}


def test_triangular_matrix_is_the_native_structure_class():
    # F-041a, superseded by the structure classes (RESTRUCTURE 3.1 item 4): pc.TriangularMatrix
    # is the real native class for every dtype; a causal matrix is one of dtype "bool".
    c = pc.causal_matrix(5, populate=True)
    assert type(c) is pc.TriangularMatrix and c.dtype == "bool"
    t = pc.TriangularMatrix(4, dtype="int16")
    t[0, 3] = -7
    assert type(t) is pc.TriangularMatrix and t.dtype == "int16" and t[0, 3] == -7 and t[3, 0] == 0


# Structured results for every dtype the structure supports (F-032 follow-up).
@pytest.mark.parametrize("kind,dtype", [
    ("TriangularMatrix", "int16"), ("TriangularMatrix", "float32"), ("TriangularMatrix", "uint8"),
    ("SymmetricMatrix", "int8"), ("SymmetricMatrix", "float32"), ("AntiSymmetricMatrix", "int64"),
    ("DiagonalMatrix", "uint8"), ("DiagonalMatrix", "int64"),
])
def test_structured_results_keep_structure_for_every_dtype(kind, dtype):
    cls = getattr(pc, kind)
    a, b = cls(5, dtype=dtype), cls(5, dtype=dtype)
    a[0, 0 if kind == "DiagonalMatrix" else 3] = 2
    b[1, 1 if kind == "DiagonalMatrix" else 4] = 3
    for res, op in [(a + b, "+"), (a - b, "-")]:
        # The dtype by the value bounds (uint8 a - b needs a sign: int16).
        want_dt, exact = value_bounds.expected(op, dtype, to_np(a), to_np(b), dtype, dtype)
        assert type(res) is cls and res.dtype == want_dt
        np.testing.assert_array_equal(to_np(res).astype(object), exact)
    if kind == "TriangularMatrix":
        assert type(a * 3) is cls  # scaling keeps the structure
        if not dtype.startswith("float"):
            assert type(a + 0) is cls  # exact integer kernel: zero-preserving ops keep it too


def test_uint64_from_2_63_stays_exact_through_the_storage_tier():
    """The storage tier (documentation/dev/design/TIERS.md): uint64 computes in int64 below 2^63; values or
    results from 2^63 take the exact 64-bit loops, a result no 64-bit type holds raises."""
    big = 2**64 - 1
    x = pc.matrix(np.array([[big, 1], [2, 3]], dtype=np.uint64))
    xi = [[big, 1], [2, 3]]
    i = pc.IdentityMatrix(2, dtype="uint64")
    for r in (i @ x, x @ i, x * 1, x - 0):
        assert [[int(v) for v in row] for row in to_np(r).tolist()] == xi
    assert [[int(v) for v in row] for row in to_np(x - x).tolist()] == [[0, 0], [0, 0]]
    for f in (lambda: x + 1, lambda: x * 2, lambda: -x, lambda: x + x):
        with pytest.raises(OverflowError):
            f()
    assert int(to_np(x)[0, 0]) == big
    assert float(to_np(x * 0.5)[0, 0]) == float(np.uint64(big)) * 0.5
    np.testing.assert_array_equal(to_np(x == big), np.array([[True, False], [False, False]]))


def test_3_6_C13_bool_scalar_is_a_bool_operand():
    """Review 3.6 C-13: a Python bool / np.bool_ was an int, so B * True was int32 (NumPy bool)."""
    b = np.array([[True, False], [False, True]])
    B = pc.matrix(b)
    for s in (True, False, np.True_, np.False_):
        got = B * s
        assert got.dtype == "bool"
        assert np.array_equal(np.asarray(got), b * s)
        assert np.array_equal(np.asarray(s * B), b * s)
    assert np.array_equal(np.asarray(B.T * True), b.T)
    # Integer and float matrices keep their dtype, as in NumPy.
    i = pc.matrix(np.array([[1, 2]], np.int8))
    assert (i * True).dtype == "int8" and (i + np.True_).dtype == "int8"
    f = pc.matrix(np.array([[1.5]], np.float32))
    assert (f * True).dtype == "float32"


def test_3_8_C2_printing_shows_view_values_once():
    """Review 3.8 C-2: str() multiplied each value by the view factor again, as a complex."""
    a = np.array([[1.0, 2.0], [3.0, 4.0]])
    A = pc.matrix(a)
    for got, want in ((A * 2, a * 2), (-A, -a), (A / 2, a / 2), (A.T * 2, a.T * 2),
                      (pc.matrix(np.array([[1, 2]], np.int8)) * 3, np.array([[3, 6]], np.int8))):
        assert str(got) == str(want)  # NumPy's print of the view's values
    assert "j" not in str(A * 2)


def test_3_8_C4_structured_constructors_validate_in_the_engine():
    m = pc.matrix(np.array([[1.0, 2.0], [2.0 + 1e-6, 1.0]]))
    assert isinstance(pc.symmetric(m), pc.SymmetricMatrix)  # within NumPy's default tolerance
    with pytest.raises(ValueError, match="within tolerance"):
        pc.symmetric(m, rtol=0, atol=0)
    with pytest.raises(ValueError, match="exactly"):
        pc.symmetric(pc.matrix(np.array([[1, 2], [3, 1]], dtype=np.int16)))
    with pytest.raises(ValueError, match="non-zero diagonal"):
        pc.antisymmetric(np.array([[1, 2], [-2, 0]], dtype=np.int8))
    # -128 has no negative in int8: the class cannot hold it (NumPy's -A wraps to -128)
    with pytest.raises(OverflowError, match="negative of this value"):
        pc.antisymmetric(np.array([[0, -128], [-128, 0]], dtype=np.int8))
    for dt in (np.uint8, np.bool_):
        with pytest.raises(ValueError, match="signed dtype"):
            pc.antisymmetric(np.zeros((2, 2), dtype=dt))
    with pytest.raises(ValueError, match="not Hermitian"):
        pc.hermitian(np.array([[1.0, 2j], [2j, 1.0]]))
    with pytest.raises(ValueError, match="not symmetric"):
        pc.symmetric(np.array([[1.0, np.nan], [2.0, 1.0]]))  # NaN is close only to NaN
    np.testing.assert_array_equal(np.asarray(pc.symmetric(np.array([[1.0, np.inf], [np.inf, 1.0]]))),
                                  np.array([[1.0, np.inf], [np.inf, 1.0]]))
    # views: the transpose of a non-symmetric matrix, a scaled view
    t = pc.matrix(np.array([[1.0, 2.0], [2.0, 3.0]])) * 2
    np.testing.assert_array_equal(np.asarray(pc.symmetric(t)), [[2.0, 4.0], [4.0, 6.0]])
    with pytest.raises(ValueError, match="square"):
        pc.symmetric(pc.matrix(np.ones((2, 3))))


def test_3_6_C9_dot_is_the_1d_matmul():
    """Review 3.6 C-9: three dot implementations with a rule different from matmul's."""
    for a, b in (
        (np.array([1.0, 2.0]), np.array([3.0, 4.0])),
        (np.array([1 + 2j, 3]), np.array([2, 1j])),
        (np.array([True, True, False]), np.array([True, False, True])),
        (np.arange(4, dtype=np.int32), np.arange(4, dtype=np.int32)),
    ):
        A, B = pc.vector(a), pc.vector(b)
        want = pc.matmul(pc.matrix(a.reshape(1, -1)), pc.matrix(b.reshape(-1, 1)))[0, 0]
        assert pc.dot(A, B) == want and A @ B == want
    np.testing.assert_allclose(
        pc.dot(pc.vector([1 + 1j, 2]).conj(), pc.vector([1j, 1])), np.dot(np.conj([1 + 1j, 2]), [1j, 1])
    )


def test_3_7_C9_operand_coverage_as_numpy():
    """Bitwise operators took pycauset objects only; v + 2-D raised; float64 M + 2**64 raised."""
    import operator as o
    b = np.array([[True, False], [True, True]])
    i = np.array([[1, 2], [3, -4]], dtype=np.int32)
    u = np.array([[1, 200]], dtype=np.uint8)
    vb = np.array([True, False])
    operands = (True, 3, 300, -1, np.int8(3), np.array(5), b, i, 1.5, vb)

    def outcome(fn):
        try:
            r = np.asarray(fn())
        except (TypeError, ValueError, OverflowError) as e:
            return type(e).__name__
        return r.dtype, r.tolist()

    for P, N in ((pc.matrix(b), b), (pc.matrix(i), i), (pc.matrix(u), u), (pc.vector(vb), vb)):
        for op in (o.and_, o.or_, o.xor):
            for q in operands:
                assert outcome(lambda: op(P, q)) == outcome(lambda: op(N, q)), (N.dtype, op, q)
                assert outcome(lambda: op(q, P)) == outcome(lambda: op(q, N)), (N.dtype, op, q, "reflected")

    v, vn, a = pc.vector(np.arange(3.0)), np.arange(3.0), np.arange(6.0).reshape(2, 3)
    for got, ref in ((v + a, vn + a), (a - v, a - vn), (v * pc.matrix(a), vn * a)):
        assert got.shape == ref.shape
        np.testing.assert_array_equal(np.asarray(got), ref)

    F = pc.matrix(np.ones((2, 2)))
    np.testing.assert_array_equal(np.asarray(F + 2**64), np.ones((2, 2)) + 2**64)
    for m in (pc.matrix(i), pc.matrix(b)):
        with pytest.raises(OverflowError):
            m + 2**64


def test_3_8_C19_C20_constructors_and_len_as_numpy():
    """len(A) raised; NumPy integer sizes raised; matrix([]) / matrix([[]]) / [[1], 2] differed
    from NumPy; symmetric / diagonal of Python ints were int64; hermitian(float32) widened."""
    A = pc.matrix(np.eye(3))
    assert len(A) == 3 and [len(np.asarray(r)) for r in A] == [3, 3, 3]
    assert pc.zeros(np.int64(3)).shape == (3,) and pc.zeros((np.int64(2), 3)).shape == (2, 3)
    with pytest.raises(TypeError):
        pc.zeros(2.5)  # (2.0 is a size: whole-number floats are)
    I = pc.identity(np.int64(3), dtype="int8")
    assert I.shape == (3, 3) and I.dtype == "int8"
    assert pc.causal_matrix(np.int64(4)).shape == (4, 4)
    with pytest.raises(TypeError):
        pc.causal_matrix(4.5)
    e = pc.array([])
    assert e.shape == np.asarray([]).shape and e.dtype == "float64"
    assert pc.matrix([[]]).shape == np.zeros((1, 0)).shape
    with pytest.raises(ValueError):
        pc.matrix([[1], 2])
    with pytest.raises(ValueError):
        np.array([[1], 2])
    assert pc.symmetric([[1, 2], [2, 3]]).dtype == pc.diag([1, 2]).dtype == pc.matrix([[1]]).dtype == "int32"
    assert pc.symmetric(np.zeros((0, 0))).shape == pc.diag([]).shape == (0, 0)
    assert pc.hermitian(np.eye(2, dtype=np.float32)).dtype == "complex_float32"
    assert pc.hermitian(np.eye(2)).dtype == "complex_float64"


def test_6_5_triangular_integer_overflow_still_raises():
    """Values whose sums could leave int64 take the checked 128-bit path: an overflow of the
    result dtype raises, a sum that fits after cancellation is exact."""
    big = _upper(np.triu(np.full((4, 4), 2**40, dtype=object)))
    with pytest.raises(OverflowError):
        big @ big  # 2^80 per product
    mixed = np.array([[2**62, -(2**62), 5], [0, 1, 1], [0, 0, 1]], dtype=object)
    ones = np.triu(np.ones((3, 3), dtype=object))
    r = _upper(mixed) @ _upper(ones)
    assert pc._debug_last_kernel_trace() == "cpu.matmul.triangular"
    np.testing.assert_array_equal(np.asarray(r).astype(object), np.triu(mixed) @ ones)


def test_integer_division_to_float32_warns():
    """DType System section 9 promises a warning whenever a result is narrower than NumPy's;
    8 / 16-bit integer division (float32, NumPy float64) did not warn, for any operand kind."""
    for make in (lambda dt: pc.matrix(np.ones((2, 2)), dtype=dt), lambda dt: pc.vector(np.ones(2), dtype=dt)):
        for dt in ("int8", "uint8", "int16", "bool"):
            x = make(dt)
            # (Divided by a Python int it is float64, as NumPy's, with no notice: session 12,
            # option A; two arrays or a NumPy scalar of 8 / 16 bits keep float32.)
            fs = (lambda: x / x,) if dt == "bool" else (lambda: x / x, lambda: x / np.dtype(dt).type(3))
            for f in fs:
                with pytest.warns(pc.PyCausetDTypeWarning, match="division gives float32"):
                    r = f()
                assert r.dtype == "float32"
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                for g in (lambda: x / 3, lambda: 3 / x):
                    assert g().dtype == "float64"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            make("int32") / 3, make("float32") / 3  # float64 / float32: as NumPy, no notice


def test_negating_a_bool_matrix_is_a_type_error():
    """Shape sweep: -B of a bool matrix, vector or causal matrix raised ValueError;
    NumPy raises TypeError (as for +B, review 3.7 C-15)."""
    for x in (pc.vector(np.ones(2, dtype=bool)), pc.matrix(np.ones((2, 2), dtype=bool)), pc.causal_matrix(3)):
        with pytest.raises(TypeError, match="bitwise_not"):
            -x
    with pytest.raises(TypeError):
        -np.ones(2, dtype=bool)


def test_phase_4_1_engine_paths_the_cpp_coverage_run_found_unexecuted():
    # Reachable engine paths no test ran.
    native = pc._native
    # A Python int past int64 is a uint64 scalar (ScalarArg::from_uint64).
    m = pc.matrix(np.array([[1, 2], [3, 4]], dtype=np.uint64))
    r = m + 2**63
    assert r.dtype == "uint64"
    np.testing.assert_array_equal(to_np(r), np.array([[1, 2], [3, 4]], dtype=np.uint64) + np.uint64(2**63))
    assert m.is_temporary and pc.vector([1.0, 2.0]).is_temporary
    v = pc.vector([1.0, 2.0])
    v[0] = 5.0
    np.testing.assert_array_equal(to_np(v), [5.0, 2.0])
    np.testing.assert_array_equal(to_np(v.transpose()), [[5.0, 2.0]])
    d = pc.DiagonalMatrix(3)
    d[1, 1] = 7.0
    assert d[1, 1] == 7.0 and d[-1, -1] == 0.0
    assert native._physical_cores() >= 1
    # Integer structured matrix times a complex vector: row blocks through zgemv.
    t = pc.TriangularMatrix(3, dtype="int8")
    t[0, 1], t[1, 2], t[0, 2] = 2, -3, 4
    x = np.array([1, 2j, 3])
    tx = to_np(t @ pc.vector(x))
    assert native._debug_last_kernel_trace() == "cpu.matvec.rows_c128"
    np.testing.assert_allclose(tx, to_np(t) @ x)
    # lstsq in float32 and complex64 (?gelsd at the operands' precision).
    rng = np.random.default_rng(3)
    for dt in (np.float32, np.complex64):
        A = rng.standard_normal((5, 3)).astype(dt)
        B = rng.standard_normal((5, 2)).astype(dt)
        if dt is np.complex64:
            A = A + 1j * rng.standard_normal((5, 3)).astype(np.float32)
        got = pc.lstsq(pc.matrix(A), pc.matrix(B))
        assert native._debug_last_kernel_trace() == "cpu.lstsq.gelsd"
        np.testing.assert_allclose(to_np(got), np.linalg.lstsq(A, B, rcond=None)[0], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("dt", ["float16", "float32", "float64", "complex_float16", "complex64", "complex128", "int16",
                                "uint64"])
def test_long_vectors_in_parallel_spans(dt):
    # A vector is one long row, and the row-parallel
    # kernels (element-wise with a view, the row readers, comparisons, bool counts, the exact
    # 64-bit integer path) ran it on one thread; the readers also copied it whole first. Spans
    # of a row in parallel, values unchanged: checked here against NumPy past the span size,
    # n not a multiple of 64 (the bit words' tails).
    n = 600_001
    rng = np.random.default_rng(7)
    cplx = dt.startswith("complex")
    np_dt = {"complex_float16": np.complex64}.get(dt, dt)
    a = rng.integers(1, 9, n).astype(np_dt)
    b = rng.integers(1, 9, n).astype(np_dt)
    if cplx:
        a = (a + 1j * rng.integers(1, 9, n)).astype(np_dt)
        b = (b + 1j * rng.integers(1, 9, n)).astype(np_dt)
    X, Y = pc.vector(a, dtype=dt), pc.vector(b, dtype=dt)
    views = [(X, a, Y, b)]
    if dt not in ("int16", "uint64"):
        views += [(X * 2.0, a * 2, Y * 0.5, b * 0.5), (X.conj(), a.conj(), Y, b)]
    for XV, av, YV, bv in views:
        tol = 2e-3 if "16" in dt else 1e-12
        ea, eb = (av.astype(np.int64), bv.astype(np.int64)) if dt in ("int16", "uint64") else (av, bv)  # exact
        for got, want in ((XV + YV, ea + eb), (XV - YV, ea - eb), (XV * YV, ea * eb)):
            np.testing.assert_allclose(_np_of(got), want, rtol=tol)
        for got, want in ((XV == YV, av == bv), (XV == XV, np.ones(n, bool))):
            assert np.array_equal(_np_of(got), want)
        if not cplx:
            assert np.array_equal(_np_of(XV < YV), av < bv) and np.array_equal(_np_of(XV >= 3), av >= 3)
        if "16" not in dt:  # (a half-precision dot of 600,001 products overflows, as NumPy's)
            rt = 1e-5 if dt in ("float32", "complex64") else 1e-12
            np.testing.assert_allclose(complex(pc.dot(XV, YV)), np.dot(av.astype(np.complex128), bv), rtol=rt)
    if dt == "uint64":
        # Exact past NumPy's wrapping: the range fits int64, so no 128-bit path is needed.
        np.testing.assert_array_equal(_np_of(X - Y), a.astype(np.int64) - b.astype(np.int64))
        np.testing.assert_array_equal(_np_of(-X), -a.astype(np.int64))
        np.testing.assert_array_equal(_np_of(3 - X), 3 - a.astype(np.int64))
        big = pc.vector(np.full(3, 2**64 - 1, dtype=np.uint64))
        with pytest.raises(OverflowError):
            big - pc.vector(np.array([-1, 0, 1], dtype=np.int64))


def test_long_bool_vectors_count_and_divide_in_spans():
    n = 600_001
    rng = np.random.default_rng(8)
    a, b = rng.random(n) < 0.5, rng.random(n) < 0.5
    X, Y = pc.vector(a), pc.vector(b)
    assert int(pc.dot(X, Y)) == int(np.count_nonzero(a & b))
    np.testing.assert_array_equal(_np_of(X + Y), a.astype(np.int32) + b.astype(np.int32))
    np.testing.assert_array_equal(_np_of(X - Y), a.astype(np.int32) - b.astype(np.int32))
    assert np.array_equal(_np_of(X == Y), a == b) and np.array_equal(_np_of(X < Y), a < b)


@pytest.mark.parametrize("dt", ["uint8", "int8", "uint16", "int16", "uint32", "int32"])
def test_widened_scalar_ops_in_one_pass(dt):
    # An integer scalar op whose exact range needs a wider dtype (3 - x of uint8 is
    # int16) copied the operand into that dtype first (0.7 ms at 2^20, NumPy's wrapping 0.04);
    # now one pass from the operand, modulo 2^bits in the wider type (exact: the result fits).
    # Exact values, extreme operands, scalars beyond the operand's dtype.
    info = np.iinfo(dt)
    rng = np.random.default_rng(15)
    a = rng.integers(info.min, info.max, 5000, endpoint=True).astype(dt)
    a[:2] = [info.min, info.max]
    X = pc.vector(a)
    ea = a.astype(object)
    for got, want in ((3 - X, 3 - ea), (-X, -ea), (X + 300, ea + 300), (X * -7, ea * -7), (X - 200, ea - 200),
                      (X * 70000, ea * 70000), (100000 - X, 100000 - ea)):
        g = np.asarray(got)
        assert np.array_equal(g.astype(object), want) and g.min() == min(want) and g.max() == max(want)


@pytest.mark.parametrize("dt", ["int8", "uint8", "int16", "int32", "int64", "uint64"])
def test_integer_matvec_exact_in_float64(dt):
    # Integer matrix-vector products whose partial sums stay below 2^53 run as one
    # float64 gemv over the blocked row reader and convert to the product rule's dtype (they
    # widened the whole matrix: 1.0-2.2 ms at n = 1024, NumPy 0.5). Values exact, dtypes as the
    # general product (checked against the 2-D product of the same operands).
    rng = np.random.default_rng(24)
    n = 90
    info = np.iinfo(dt)
    hi = min(int(info.max), 100)
    lo = max(int(info.min), -100)
    a = rng.integers(lo, hi + 1, (n, n))
    x = rng.integers(lo, hi + 1, n)
    shapes = {"dense": a, "triangular": np.triu(a), "symmetric": np.triu(a) + np.triu(a, 1).T,
              "diagonal": np.diag(np.diag(a))}
    classes = {"triangular": lambda: pc.TriangularMatrix(n, dtype=dt, has_diagonal=True),
               "symmetric": lambda: pc.SymmetricMatrix(n, dtype=dt), "diagonal": lambda: pc.DiagonalMatrix(n, dtype=dt)}
    X = pc.vector(x.astype(dt))
    for name, ref in shapes.items():
        ref = np.clip(ref, lo, hi)
        if name in classes:
            M = classes[name]()
            pc._native._debug_fill(M, ref.astype(np.complex128))
        else:
            M = pc.matrix(ref.astype(dt))
        for V, r in ((M, ref), (M.T, ref.T), (M * 2, ref * 2)):
            got, back = V @ X, X @ V
            want = (V @ pc.matrix(x.astype(dt).reshape(n, 1)))  # the general 2-D product
            assert got.dtype == want.dtype, (name, got.dtype, want.dtype)
            np.testing.assert_array_equal(np.asarray(got).astype(object), (r.astype(object) @ x.astype(object)))
            np.testing.assert_array_equal(np.asarray(back).astype(object), (x.astype(object) @ r.astype(object)))
    # Non-square (the device's packed kernel assumed n x n and overran x for these).
    w = rng.integers(lo, hi + 1, (37, 53))
    W = pc.matrix(w.astype(dt))
    for got, want in ((W @ pc.vector(x[:53].astype(dt)), w.astype(object) @ x[:53].astype(object)),
                      (pc.vector(x[:37].astype(dt)) @ W, x[:37].astype(object) @ w.astype(object))):
        np.testing.assert_array_equal(np.asarray(got).astype(object), want)


def test_uint64_products_past_128_bits_raise():
    # uint64 dot / diagonal products of values near 2^64 reach 2^128, past int128: they were
    # computed unchecked (undefined, UBSan) and now raise OverflowError like any other overflow.
    big = np.array([2**64 - 1, 2**64 - 2], dtype=np.uint64)
    v = pc.vector(big)
    with pytest.raises(OverflowError):
        _ = v @ v
    D = pc.diag(big)
    with pytest.raises(OverflowError):
        _ = D @ D
    small = np.array([2**32 - 1, 3], dtype=np.uint64)
    assert int(pc.vector(small) @ pc.vector(small)) == int(small.astype(object) @ small.astype(object))


def test_bool_counts_in_int8_and_views_widen_lazily():
    # Bool +- bool counts in int8 (values in [-1, 2]); a Python int with a
    # bool matrix takes part as int8 and the value bounds widen as the value needs. Closures and
    # cast views over causal bits have int8 / int16 / int32 cells and stay lazy when they widen;
    # a Python int divisor gives float64 (as NumPy; the closures stay float64 views).
    import warnings as _w

    rng = np.random.default_rng(41)
    n = 70
    up = np.triu(rng.random((n, n)) < 0.3, 1)
    C = pc._native._pack_as(pc.matrix(up, dtype="bool"), "triangular", False)
    c = up.astype(np.int64)
    B = pc.matrix(rng.random((n, n + 3)) < 0.5)
    b = np.asarray(B).astype(np.int64)
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        cases = [
            (C + C.T, c + c.T, "int8", True), (C - C.T, c - c.T, "int8", True), (C.T - C, c.T - c, "int8", True),
            (C * 2, 2 * c, "int8", True), (C * 300, 300 * c, "int16", True), (C * 70000, 70000 * c, "int32", True),
            ((C + C.T) * 300, 300 * (c + c.T), "int16", True), ((C - C.T) * -200, -200 * (c - c.T), "int16", True),
            (C + 1, c + 1, "int8", False), (B + B, 2 * b, "int8", False), (B - B, 0 * b, "int8", False),
            (C / 3, c / 3, "float64", True), ((C - C.T) / 2, (c - c.T) / 2, "float64", True),
            ((C + C.T) / 3, (c + c.T) / 3, "float64", True),
            (-128 * C - (-128 * C).T, -128 * (c - c.T), "int16", False),
        ]
        for got, want, dt, lazy in cases:
            assert got.dtype == dt, (got.dtype, dt)
            if lazy and pc._native._get_lazy():  # (PYCAUSET_LAZY=0: every result eager)
                assert got.is_lazy, dt
            np.testing.assert_allclose(np.asarray(got).astype(np.float64), want.astype(np.float64), rtol=1e-15)
            # Reductions and extremes from the bits agree with the values.
            assert float(pc.sum(got)) == pytest.approx(float(want.sum()))
            assert float(pc.max(got)) == float(want.max()) and float(pc.min(got)) == float(want.min())
        X, Y = C + C.T, (C + C.T) * 3
        for got, want in ((X & Y, (c + c.T) & (3 * (c + c.T))), (~X, ~(c + c.T)), (X | Y, (c + c.T) | (3 * (c + c.T)))):
            assert got.dtype == "int8"
            np.testing.assert_array_equal(np.asarray(got), want)
        v = rng.standard_normal(n)
        np.testing.assert_allclose(np.asarray((C * 300) @ pc.vector(v)), (300 * c) @ v, rtol=1e-12)
        np.testing.assert_allclose(np.asarray(((C - C.T) * -200) @ pc.vector(v)), (-200 * (c - c.T)) @ v, rtol=1e-12)


def test_bool_vector_times_bit_matrix_counts_by_popcount():
    # A bool vector against a bit matrix counts with the vectors' bits (popcount of
    # row & x; bit-sliced column counters for x @ M), not through x as int64. Every orientation,
    # dense and triangular (causal) storage, sizes off the 64-bit grid.
    rng = np.random.default_rng(58)
    for n in (1, 63, 64, 65, 200, 1100, 4200):  # (4200: the parallel paths)
        b = rng.random((n, n)) < 0.4
        up = np.triu(rng.random((n, n)) < 0.4, 1)
        x = rng.random(n) < 0.5
        X = pc.vector(x, dtype="bool")
        B = pc.matrix(b, dtype="bool")
        C = pc._native._pack_as(pc.matrix(up, dtype="bool"), "triangular", False)
        bi, ci, xi = b.astype(np.int64), up.astype(np.int64), x.astype(np.int64)
        bs = b | b.T
        S = pc._native._pack_as(pc.matrix(bs, dtype="bool"), "symmetric", False)
        si = bs.astype(np.int64)
        for M, m in ((B, bi), (B.T, bi.T), (C, ci), (C.T, ci.T), (S, si), (S.T, si)):
            np.testing.assert_array_equal(np.asarray(M @ X), m @ xi)
            np.testing.assert_array_equal(np.asarray(X @ M), xi @ m)


def test_widening_scalar_ops_keep_packed_classes():
    # -T, k * T of a narrow integer triangle, S +- k / k * S of a symmetric one, -A /
    # k * A of an antisymmetric one and -D / k * D of a diagonal widen in one pass over the
    # packed rows into the same class of the bounds dtype (a widened copy, then the op, before).
    rng = np.random.default_rng(63)
    for n in (1, 13, 80):
        u = rng.integers(0, 250, (n, n)).astype(np.uint8)
        T = pc._native._pack_as(pc.matrix(np.triu(u)), "triangular", True)
        Ts = pc._native._pack_as(pc.matrix(np.triu(u, 1)), "triangular", False)
        s = np.triu(u) + np.triu(u, 1).T
        S = pc._native._pack_as(pc.matrix(s), "symmetric", False)
        i8 = rng.integers(-100, 100, (n, n)).astype(np.int8)
        an = (np.triu(i8, 1) - np.triu(i8, 1).T).astype(np.int8)
        A = pc._native._pack_as(pc.matrix(an), "antisymmetric", False)
        D = pc.diag(pc.vector(u[0]))
        w = lambda x: x.astype(np.int64)  # noqa: E731
        cases = [(-T, -w(np.triu(u))), (T * 300, 300 * w(np.triu(u))), (-Ts, -w(np.triu(u, 1))),
                 (-T.T, -w(np.triu(u)).T),
                 (3 - S, 3 - w(s)), (S + 300, w(s) + 300), (S * -2, -2 * w(s)), (-A, -w(an)), (A * 3, 3 * w(an)),
                 (-D, -w(np.diag(u[0]))), (D * 1000, 1000 * w(np.diag(u[0])))]
        for X, x in cases:
            np.testing.assert_array_equal(np.asarray(X).astype(np.int64), x)
        assert type(-T).__name__ == "TriangularMatrix" and type(3 - S).__name__ == "SymmetricMatrix"


def test_integer_closure_times_integer_vector_over_the_bits():
    # (C +- C^T) v and v (C +- C^T) for integer / bool v are k (C v +- C^T v) over C's
    # bits (the closure was written out as an n x n float64 matrix for a dgemm: 0.13x NumPy).
    rng = np.random.default_rng(64)
    for n in (1, 2, 67, 300):
        up = np.triu(rng.random((n, n)) < 0.4, 1)
        C = pc.causal_matrix(up)
        c = up.astype(np.int64)
        xb = rng.random(n) < 0.5
        xi = rng.integers(-50, 50, n).astype(np.int16)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cases = [(C + C.T, c + c.T), (C - C.T, c - c.T), ((C + C.T) * 3, 3 * (c + c.T)),
                     ((C - C.T) * -2, -2 * (c - c.T))]
        for X, x in cases:
            for v, vv in ((pc.vector(xb, dtype="bool"), xb.astype(np.int64)), (pc.vector(xi), xi.astype(np.int64))):
                np.testing.assert_array_equal(np.asarray(X @ v).astype(np.int64), x @ vv)
                np.testing.assert_array_equal(np.asarray(v @ X).astype(np.int64), vv @ x)


def test_closure_pair_into_a_dense_result():
    # Two closures whose result has no structure (a symmetric and an antisymmetric
    # one: X + Y, X / Y) read both from the bits (C^T's for the lower part) instead of the row
    # reader. Factors, transposes, int and float cells, sizes off the 64-bit grid.
    rng = np.random.default_rng(73)
    lazy = pc._native._get_lazy()
    for n in (1, 2, 63, 65, 130):
        c = np.triu(rng.random((n, n)) < 0.4, 1)
        d = np.triu(rng.random((n, n)) < 0.4, 1)
        C, D = pc.causal_matrix(c), pc.causal_matrix(d)
        ci, di = c.astype(np.int64), d.astype(np.int64)
        pairs = [(C + C.T, D - D.T, ci + ci.T, di - di.T), (C - C.T, D + D.T, ci - ci.T, di + di.T),
                 ((C - C.T).T, D + D.T, (ci - ci.T).T, di + di.T),
                 ((C + C.T) * 0.5, (D - D.T) * -2.5, 0.5 * (ci + ci.T), -2.5 * (di - di.T)),
                 ((C - C.T) * 3, D + D.T, 3 * (ci - ci.T), di + di.T)]
        for X, Y, x, y in pairs:
            xn = np.asarray(X)
            yn = np.asarray(Y)
            np.testing.assert_array_equal(xn, x)
            np.testing.assert_array_equal(yn, y)
            with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
                warnings.simplefilter("ignore")
                for f in (operator.add, operator.sub, operator.mul, operator.truediv):
                    got = f(X, Y)
                    if lazy:  # (PYCAUSET_LAZY=0: closures are materialized storage)
                        assert pc._debug_last_kernel_trace().startswith("zip."), (f, n)
                    got = np.asarray(got)
                    # (pc's dtype rule: 8 / 16-bit integer division is float32; DType System.md.)
                    assert got.dtype == np.asarray(f(pc.matrix(xn), pc.matrix(yn))).dtype, (f, n)
                    np.testing.assert_array_equal(got, f(xn, yn).astype(got.dtype))


def test_bool_operands_into_floats_pick_between_two_values_without_branches():
    # Plain bits into a float or complex result: element-wise (B / B, B / X, X * B, ...) a span of
    # up to 1024 columns unpacked at a time (whole rows were loaded as float64 first: B / B at
    # n = 1024 2.7 ms, NumPy 1.2), and a scalar op's two results op(0) and op(1) picked per element
    # by masks (the product of a bit and 2.5 became a branch per element on random bits: B * 2.5
    # 1.25 ms, NumPy 0.65). NumPy's values (PyCauset's dtype where its rule differs: bool / bool),
    # nan, infinities and signed zeros included, across the span and word boundaries.
    rng = np.random.default_rng(91)

    def same(got, want, what):
        got = to_np(got)
        if got.dtype != want.dtype:  # PyCauset's quotient dtype for bool / bool (float32)
            want = want.astype(got.dtype)
        np.testing.assert_array_equal(got, want, err_msg=what)
        for g, w in ((got.real, want.real), (got.imag, want.imag)) if np.iscomplexobj(got) else ((got, want),):
            num = ~np.isnan(w)  # a nan's sign is the hardware's
            assert np.array_equal(np.signbit(g[num]), np.signbit(w[num])), what

    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for shape in ((1, 1), (3, 70), (64, 64), (65, 1030), (1, 1025), (1, 70000)):
            ba, bb = rng.random(shape) < 0.5, rng.random(shape) < 0.5
            A, B = pc.matrix(ba), pc.matrix(bb)
            assert str(A.dtype) == "bool"
            same(A / B, ba / bb, f"{shape} B / B")
            if shape[0] == shape[1]:
                same(A.T / B.T, ba.T / bb.T, f"{shape} B.T / B.T")
            for s in (2.5, -2.5, 3, 1j, 1 - 2j):
                for got, want, what in ((A * s, ba * s, "*"), (A / s, ba / s, "/"), (s - A, s - ba, "r-"),
                                        (A + s, ba + s, "+"), (A.T * s, ba.T * s, ".T *")):
                    same(got, want, f"{shape} {what} {s}")
            for dtype in ("float32", "float64", "complex64"):
                x = (rng.standard_normal(shape) * 4).astype(dtype)
                x.flat[0] = 0  # a 0 / 0
                X = pc.matrix(x)
                for got, want, what in ((A / X, ba / x, "B / X"), (X / B, x / bb, "X / B"), (X * B, x * bb, "X * B"),
                                        (A * X, ba * x, "B * X"), (X - A, x - ba, "X - B"), (A + X, ba + x, "B + X")):
                    same(got, want, f"{shape} {dtype} {what}")
        for length in (1, 1000, 70000):
            va, vb = rng.random(length) < 0.5, rng.random(length) < 0.5
            same(pc.vector(va) / pc.vector(vb), va / vb, f"vector {length} /")
            same(pc.vector(va) * -2.5, va * -2.5, f"vector {length} * -2.5")


def test_value_ranges_stay_remembered_with_the_result_cache_off():
    # The speed gate computes every result (the derived-value cache is off) but keeps the
    # operands' value ranges remembered, as they are by default: the
    # integer dtype rule scans an operand once, not on every call (with the ranges dropped too,
    # ~40 int8 / int16 cells of the timing table paid the scan per call). With the cache off and
    # the ranges kept, a second integer addition reads the kept ranges and stores nothing new,
    # and no result is kept; with both off nothing is read or kept.
    native = pc._native
    a = pc.matrix(np.arange(12, dtype=np.int8).reshape(3, 4))
    b = pc.matrix(np.full((3, 4), 120, dtype=np.int8))
    try:
        native._set_derived_cache(False)
        native._keep_value_ranges(True)
        before = native._derived_cache_stats()
        first = to_np(a + b)
        scanned = native._derived_cache_stats()
        assert scanned[1] > before[1]  # the operands' ranges were measured and kept
        second = to_np(a + b)
        reread = native._derived_cache_stats()
        assert reread[1] == scanned[1] and reread[0] > scanned[0]  # read, not measured again
        assert pc.sum(a) == 66 and pc.sum(a) == 66
        assert native._derived_cache_stats()[1] == reread[1]  # a result is never kept
        native._keep_value_ranges(False)
        off = native._derived_cache_stats()
        third = to_np(a + b)
        assert native._derived_cache_stats() == off
    finally:
        native._set_derived_cache(True)
        native._keep_value_ranges(False)
    for got in (first, second, third):
        assert got.dtype == np.int16  # 131 does not fit int8: the ranges decided
        np.testing.assert_array_equal(got, np.arange(12).reshape(3, 4) + 120)


@pytest.mark.parametrize("other", [(3, 1), (1, 4), (3, 4), "vector", "triangular"])
def test_bool_times_bool_with_broadcasting(other):
    # bool * bool of different shapes raised "CpuSolver::mul: no element-wise kernel for bool"
    # (equal dense shapes take the AND of the packed words).
    rng = np.random.default_rng(2)
    a = rng.random((3, 4)) < 0.6
    A = pc.matrix(a)
    if other == "vector":
        b = rng.random(4) < 0.6
        B = pc.vector(b)
    elif other == "triangular":
        a = rng.random((4, 4)) < 0.6
        A = pc.matrix(a)
        b = np.triu(rng.random((4, 4)) < 0.6, 1)
        B = pc.causal_matrix(b)
    else:
        b = rng.random(other) < 0.6
        B = pc.matrix(b)
    got = A * B
    assert str(got.dtype) == "bool"
    assert np.array_equal(to_np(got), a & b)
    assert np.array_equal(to_np(B * A), a & b)


@pytest.mark.parametrize("dtype", ["int8", "int16", "uint8", "int32"])
@pytest.mark.parametrize("shape", [(2, 3), (70, 300), (5, 5)])
def test_bit_matrix_times_integer_vector_widens(dtype, shape):
    # ones((2, 3), bool) @ int8 [100, 100, 100] raised "Integer matmul overflow": the bit rule
    # computed in the vector's dtype (a (3, 1) matrix in the vector's place gave int16 300).
    rows, cols = shape
    a = np.ones(shape, bool)
    top = int(np.iinfo(dtype).max) - 3
    v = np.full(cols, top, dtype)
    got = pc.matrix(a) @ pc.vector(v)
    assert [int(x) for x in to_np(got)] == [cols * top] * rows
    if rows == cols:
        t = pc.causal_matrix(np.triu(a, 1))
        want = np.triu(a, 1).astype(object) @ v.astype(object)
        assert [int(x) for x in to_np(t @ pc.vector(v))] == [int(x) for x in want]


@pytest.mark.parametrize("dt, k, op, want", [
    (np.int16, -2147483649, operator.add, "int64"),
    (bool, -65536, operator.add, "int32"),
    (bool, 65536, operator.sub, "int32"),
    (bool, 256, lambda a, k: k + a, "int16"),
])
def test_an_empty_integer_operand_with_an_int_outside_its_dtype(dt, k, op, want):
    # The value bounds widen the result to the smallest dtype holding 0 op k (a Python int outside
    # the operand's dtype); for an empty operand the widening read its extremes, and the extremes
    # of nothing raised "zero-size array to reduction operation maximum which has no identity".
    for shape in ((0,), (0, 3)):
        e = op(pc.asarray(np.zeros(shape, dt)), k)
        assert to_np(e).shape == shape and str(e.dtype) == want
        assert str(op(pc.asarray(np.zeros((1,) + shape[1:], dt)), k).dtype) == want  # as one zero element


def test_unary_plus_of_a_vector():
    # Matrices had unary +, vectors raised TypeError ("bad operand type for unary +").
    x = np.array([1.0, 2.0, 3.0])
    assert to_np(+pc.vector(x)).tolist() == x.tolist()
    assert str((+pc.vector(np.array([1, 2], np.int8))).dtype) == "int8"
    with pytest.raises(TypeError):
        +pc.vector(np.array([True, False]))  # NumPy 2: no `positive` for bool


def test_numpy_integer_seeds_are_integers():
    # seed=np.int64(4) raised random.Random's "The only supported seed types are ...".
    st = pc.spacetime.MinkowskiDiamond(2)
    a, b = st.sprinkle(30, seed=np.int64(4)), st.sprinkle(30, seed=4)
    assert a.seed == 4 and np.array_equal(to_np(a.C), to_np(b.C))


def test_a_float_or_bool_seed_is_refused():
    # seed=1.0 went through random.Random(1.0) and gave another set than seed=1; seed=True was
    # kept as the seed (repr "seed=True").
    for bad in (1.0, True, np.True_, b"ab"):
        with pytest.raises(TypeError, match="seed must be an integer or a string"):
            pc.spacetime.MinkowskiDiamond(2).sprinkle(3, seed=bad)


def test_bool_arguments_are_bools():
    # Nan, 2.5 and 1+1j were taken as True; set_io_trace / last_io_trace took anything.
    for bad in (float("nan"), 2.5, 1 + 1j, "no", None):
        with pytest.raises(TypeError, match="has_diagonal must be a bool"):
            pc.TriangularMatrix(3, "float64", bad)
    assert pc.TriangularMatrix(3, "float64", np.True_).has_diagonal
    with pytest.raises(TypeError):
        pc.set_io_trace(2.5)
    with pytest.raises(TypeError):
        pc.last_io_trace(2.5)


@pytest.mark.parametrize("target", ["bool", "int8", "int16", "int64", "uint8", "float16", "float32", "float64",
                                    "complex_float16", "complex_float32", "complex_float64"])
def test_astype_keeps_the_class_where_the_target_dtype_has_it(target):
    """Astype dropped the class where the target dtype has it (complex triangle /
    diagonal / symmetric to a real dtype, symmetric to bool, a transposed triangle to bool or
    float16, scaled views to half precision: ~1,900 of 2,700 casts were dense)."""
    import warnings
    expected = {"T": "Triangular", "T.T": "Triangular", "3T": "Triangular", "D": "Diagonal", "S": "Symmetric",
                "-S": "Symmetric", "Sc": "Symmetric", "H": "Hermitian", "K": "AntiSymmetric", "Kc": "AntiSymmetric"}
    real = not target.startswith("complex")
    for name, m in _astype_sources().items():
        if name not in expected:
            continue
        cls = expected[name]
        if real and cls == "Hermitian":
            cls = "Symmetric"
        if cls == "AntiSymmetric" and target in ("int8", "int16", "int64", "uint8", "bool"):
            cls = None  # an integer cast can break a negated pair (-128); bool's pattern is symmetric
            if target == "bool":
                cls = "Symmetric"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = m.astype(target)
            ref = np.asarray(m).astype(np.complex128 if not real else np.float64)
            want = ref != 0 if target == "bool" else np.asarray(pc.matrix(ref).astype(target))
        if cls is not None:
            assert type(r).__name__ == cls + "Matrix", (name, target, type(r).__name__)
        assert str(r.dtype) == target
        np.testing.assert_array_equal(np.asarray(r), want, err_msg=f"{name} -> {target}")


def test_astype_uint64_keeps_values_from_two_to_the_63():
    """astype("uint64") of float and complex values in [2^63, 2^64) gave 2^63 (the
    integer kernels compute uint64 in int64, which saturates). Values in range only: NumPy's own
    out-of-range results differ between platforms."""
    # (2^64 - 2^41: below 2^64 in float32 too, whose spacing there is 2^40; 2^64 - 4096 rounded to
    # 2^64, out of range, where NumPy gives 0 on Linux and 2^63 on Windows.)
    v = np.array([1e19, 2.0**63 + 2048, 1.8e19, 2.0**63, 5.0, 0.0, 3.75, 2.0**64 - 2.0**41])
    a = np.zeros((4, 4))
    a[np.triu_indices(4)] = np.concatenate([v, v[:2]])
    want = a.astype(np.uint64)
    for m in (pc.matrix(a), pc.matrix(a.astype(np.float32)), pc.matrix(a + 0.5j)):
        np.testing.assert_array_equal(np.asarray(m.astype("uint64")), m_want := np.asarray(m).real.astype(np.uint64))
        assert m_want.max() >= 2**63
    np.testing.assert_array_equal(np.asarray(pc.vector(v).astype("uint64")), v.astype(np.uint64))
    t = pc.TriangularMatrix(4, has_diagonal=True)
    for i, j in zip(*np.triu_indices(4)):
        t[int(i), int(j)] = a[i, j]
    r = t.astype("uint64")
    assert type(r).__name__ == "TriangularMatrix"
    np.testing.assert_array_equal(np.asarray(r), want)


def test_a_false_entry_times_inf_or_nan_is_nan_in_a_dense_bool_product():
    # The bit kernel added the x_j of the set bits only; a dense bool matrix has no
    # structural zeros, so False * inf is nan (NumPy). A triangle's zeros stay skipped.
    rng = np.random.default_rng(169)
    for n in (2, 3, 17, 64, 65, 200):
        B = rng.random((n, n)) < 0.5
        for bad in (np.inf, -np.inf, np.nan):
            for dt in ("float64", "float32"):
                x = rng.random(n).astype(dt)
                x[rng.integers(n)] = bad
                with np.errstate(all="ignore"):
                    np.testing.assert_array_equal(np.asarray(pc.matrix(B) @ pc.vector(x)), B @ x)
                    np.testing.assert_array_equal(np.asarray(pc.vector(x) @ pc.matrix(B)), x @ B)
                    np.testing.assert_array_equal(np.asarray(pc.matrix(B) @ x), B @ x)
    S = np.array([[True, False], [False, True]])
    with np.errstate(all="ignore"):
        np.testing.assert_array_equal(np.asarray(pc.matrix(S) @ np.array([1.0, np.inf])), S @ np.array([1.0, np.inf]))
    for n, p in ((3, 4), (17, 5), (70, 70)):  # bool @ float matrices, either operand transposed
        B = rng.random((n, p)) < 0.5
        F = rng.random((p, n))
        F[rng.integers(p), rng.integers(n)] = np.inf
        F[rng.integers(p), rng.integers(n)] = np.nan
        for dt in ("float64", "float32"):
            Fd = F.astype(dt)
            with np.errstate(all="ignore"):
                want = B @ Fd
                pb, pf = pc.matrix(B), pc.matrix(Fd)
                for got in (pb @ pf, pc.matrix(B.T).T @ pf, pb @ pc.matrix(Fd.T).T):
                    np.testing.assert_allclose(np.asarray(got), want, rtol=1e-5)  # nan and inf where NumPy's are


def test_asarray_of_a_list_with_a_dtype_checks_the_values_as_numpy():
    # 300 into int8 wrapped to 44, nan into int32 and a complex into float64 were silent.
    with pytest.raises(OverflowError):
        pc.asarray([[300, -1]], dtype="int8")
    with pytest.raises(ValueError):
        pc.asarray([[np.nan, 1.0]], dtype="int32")
    with pytest.raises(TypeError):
        pc.asarray([[1 + 2j, 1.0]], dtype="float64")
    assert np.asarray(pc.asarray(np.array([300]), dtype="int8")).tolist() == [44]  # an array: astype's rule
    assert pc.asarray([[1, 2]], dtype="complex_float16").dtype == "complex_float16"


def test_buffers_keep_their_dtype():
    # Memoryview / array.array / bytearray were read as Python values (int8 -> int32,
    # float32 -> float64, uint64 overflowed).
    import array

    cases = ((memoryview(np.array([1, -2, 3], np.int8)), "int8"), (memoryview(np.array([1, 2], np.float32)), "float32"),
             (array.array("f", [1, 2]), "float32"), (bytearray(b"\x01\xff"), "uint8"),
             (memoryview(np.array([2**64 - 1], np.uint64)), "uint64"), (array.array("h", [1, 2]), "int16"))
    for src, dt in cases:
        v = pc.vector(src)
        assert v.dtype == dt and np.asarray(v).tolist() == np.asarray(src).tolist()
        assert pc.array(src).dtype == dt
    assert pc.matrix(memoryview(np.ones((2, 2), np.float32))).dtype == "float32"


def test_python_integer_lists_widen_when_a_value_needs_it():
    # Lists of Python ints were int32 and raised OverflowError from 2**31.
    assert pc.matrix([[1, 2]]).dtype == "int32" and pc.vector([1, 2]).dtype == "int32"
    for data, dt in (([2**40, 1], "int64"), ([-(2**63), 1], "int64"), ([2**63, 1], "uint64"), ([True, 2**33], "int64")):
        for X in (pc.matrix([data]), pc.vector(data), pc.diag(data)):
            assert X.dtype == dt
        assert np.asarray(pc.vector(data)).tolist() == [int(v) for v in data]
    with pytest.raises(OverflowError):
        pc.matrix([[2**64, 1]])


def test_a_written_into_closure_keeps_its_class_under_scalars():
    # A C + C.T / C - C.T closure after a write became DenseMatrix under S - 1, S / 7.0,
    # 2.5 * S, A / -1.0, A * 2.5, A / (1+1j) (the kernels read no closure class), where the eager
    # matrix of the same values keeps its class.
    c = np.triu(np.random.default_rng(196).random((6, 6)) < 0.5, 1)
    C = pc.causal_matrix(c)
    S, A = C + C.T, C - C.T
    S[0, 1] = 5
    A[0, 1] = 5
    ES, EA = pc.symmetric(np.asarray(S)), pc.antisymmetric(np.asarray(A))
    ops = [lambda X: X - 1, lambda X: X / 7.0, lambda X: 2.5 * X, lambda X: X / -1.0, lambda X: X * 2.5,
           lambda X: X / (1 + 1j), lambda X: X + 1, lambda X: X * 2]
    for X, E in ((S, ES), (A, EA)):
        for f in ops:
            got, want = f(X), f(E)
            assert type(got) is type(want) and got.dtype == want.dtype, (type(X), type(got), type(want))
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_round16b_overflowing_views_rectangular_identities_and_vector_none():
    # (2 * [[1e308]]) @ [inf] was nan (the scan trusted the stored magnitudes;
    # the view's value is inf). 235: a rectangular identity's zeros were stored ones in products
    # and element-wise (nan where inf met them). 236: pc.vector(None) "'NoneType' object is not
    # iterable".
    inf, nan = np.inf, np.nan
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.array_equal(np.asarray((2 * pc.matrix([[1e308]])) @ pc.vector([inf])), [inf])
        assert np.array_equal(np.asarray((2 * pc.vector([-inf])) @ pc.matrix([[inf]])), [-inf])
        X = pc.matrix(np.array([[1.0, inf, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]))
        np.testing.assert_array_equal(np.asarray(X @ pc.identity([3, 5]))[0], [1.0, inf, 2.0, 0.0, 0.0])
        np.testing.assert_array_equal(np.asarray(pc.identity([5, 3]) @ X)[:, 1], [inf, 4.0, 7.0, 0.0, 0.0])
        Y = pc.matrix(np.array([[1.0, nan, 2.0], [inf, 1.0, 1.0]]))
        np.testing.assert_array_equal(np.asarray(Y * pc.identity([2, 3])), [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        np.testing.assert_array_equal(np.asarray(pc.identity([2, 3]) * Y), [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        L = pc.TriangularMatrix(2, dtype="float64", has_diagonal=True)
        L[0, 0], L[0, 1], L[1, 1] = 1.0, 2.0, 3.0
        Z = pc.matrix(np.array([[inf, inf], [inf, inf]]))
        np.testing.assert_array_equal(np.asarray(L.T * Z), [[inf, 0.0], [inf, inf]])
    with pytest.raises(TypeError, match="got None"):
        pc.vector(None)


def test_a_float_bit_view_into_uint64_keeps_its_class():
    # (C * 0.5).astype("uint64") (and 0.5 * (C + C.T), a transposed view) was a
    # DenseMatrix while every other dtype kept the class: the float -> uint64 route (164) writes
    # dense, and the packing back skipped views over causal bits.
    C = pc.causal_matrix(9, seed=3)
    for M, cls in (((C * 0.5), pc.TriangularMatrix), ((C * 0.5).T, pc.TriangularMatrix),
                   (3.0 * C, pc.TriangularMatrix), (0.5 * (C + C.T), pc.SymmetricMatrix)):
        r = M.astype("uint64")
        assert isinstance(r, cls), type(r).__name__
        assert r.dtype == "uint64"
        np.testing.assert_array_equal(pc.to_numpy(r), pc.to_numpy(M).astype(np.uint64))


def test_uint64_with_a_signed_integer_in_vector_products_uses_the_value_bounds():
    # int8 matrix @ uint64 vector (and v @ M, dot) raised "no integer dtype holds both
    # int8 and uint64", though matrix @ matrix, + and * pick int64 / uint64 from the value bounds.
    a = np.array([[1, -2], [3, 4]], dtype=np.int8)
    u = np.array([5, 6], dtype=np.uint64)
    A, U = pc.matrix(a), pc.vector(u)
    exact = a.astype(object)
    for got, want in ((A @ U, exact @ u.astype(object)), (U @ A, u.astype(object) @ exact),
                      (pc.matrix(u.reshape(1, 2).repeat(2, 0)) @ pc.vector(np.array([1, -1], dtype=np.int8)),
                       np.array([[5, 6], [5, 6]], dtype=object) @ np.array([1, -1], dtype=object))):
        assert got.dtype in ("int64", "uint64")
        assert pc.to_numpy(got).tolist() == list(want)
    d = pc.dot(pc.vector(np.array([1, -2], dtype=np.int8)), U)
    assert int(np.asarray(d).ravel()[0]) == 5 - 12
    # Past both int64 and uint64: OverflowError, as the matrix product.
    big = pc.vector(np.array([2**63, 2**63], dtype=np.uint64))
    with pytest.raises(OverflowError):
        pc.matrix(np.array([[2, 2]], dtype=np.int8)) @ big


def test_a_non_negative_integer_result_past_int64_is_uint64():
    # Results between 2^63 and 2^64 of signed operands raised OverflowError (int64
    # [5, 7] + 2**63, an int64 dot / outer / product of 2^63) though Value Bounds says past 64
    # bits a result is int64 or uint64 and only an element that fits neither raises. A
    # non-negative range past int64 is uint64 now; a range that needs a sign stays int64.
    i64 = lambda *x: pc.vector(np.array(x, dtype=np.int64))  # noqa: E731
    for r, want in ((i64(5, 7) + 2**63, [2**63 + 5, 2**63 + 7]), (2**63 + i64(5, 7), [2**63 + 5, 2**63 + 7]),
                    (i64(2**62, 1) * 3, [3 * 2**62, 3]), (i64(5, 7) - (-(2**63)), [2**63 + 5, 2**63 + 7]),
                    (pc.outer(i64(2**32, 1), i64(2**31 + 5, 1))[0], [2**32 * (2**31 + 5), 2**32]),
                    (pc.matrix(np.array([[2**62, 2**62], [1, 1]], np.int64)) @ i64(1, 1), [2**63, 2])):
        assert r.dtype == "uint64" and pc.to_numpy(r).astype(object).tolist() == want
    assert pc.dot(i64(2**62, 2**62), i64(1, 1)) == 2**63
    assert pc.dot(i64(-(2**62), -(2**62)), i64(-1, -1)) == 2**63
    with pytest.raises(OverflowError):
        i64(2**62, 1) * -3  # [-3 * 2^62, ...]: int64, and -3 * 2^62 does not fit it
    with pytest.raises(OverflowError):
        i64(2**63 - 1) + 2**63 + 2**63  # past uint64


def test_an_integer_matmul_past_one_dgemms_exact_range_splits_its_operands_into_exact_dgemms():
    # Values from 2^22 at n = 1000 (k 2^44 past 2^53) took the 128-bit loop, 7.1 s;
    # int64 at n = 1537 52 s. Now balanced base-2^w digits, one exact dgemm per digit pair.
    rng = np.random.default_rng(7)

    def exact(a, b):
        return np.array(a.astype(object).dot(b.astype(object)).tolist(), dtype=object)

    cases = [
        ("int32", rng.integers(-2**25, 2**25, (40, 300)), rng.integers(-2**25, 2**25, (300, 30))),
        ("int64", rng.integers(-2**40, 2**40, (30, 200)), rng.integers(-2**12, 2**12, (200, 20))),
        ("int64", rng.integers(-2**60, 2**60, (8, 3)), rng.integers(-2, 3, (3, 9))),
        ("int64", np.array([[2**62, -2**62, 1]] * 4), np.array([[1], [1], [2**61]])),
        ("uint64", rng.integers(2**63, 2**64 - 1, (6, 4), dtype=np.uint64), np.eye(4, 5, dtype=np.uint64)),
    ]
    for dt, a, b in cases:
        a, b = a.astype(dt), b.astype(dt)
        want = exact(a, b)
        pc._native._debug_kernel_log_start()
        try:
            got = pc.to_numpy(pc.matrix(a) @ pc.matrix(b))
        finally:
            log = pc._native._debug_kernel_log_stop()
        assert "cpu.matmul.int_split_dgemm" in log, (dt, log)
        assert np.array_equal(np.array(got.tolist(), dtype=object), want), dt
    # A result past 64 bits raises, as the 128-bit loop does.
    big = np.full((3, 3), 2**62, dtype=np.int64)
    with pytest.raises(OverflowError):
        pc.to_numpy(pc.matrix(big) @ pc.matrix(big))


def test_an_integer_cast_reaching_the_most_negative_value_leaves_the_antisymmetric_class():
    # An integer cast keeps antisymmetry except where it reaches the dtype's most
    # negative value, which has no mirror: the result is dense with NumPy's values, and its
    # negation reads them (the class kept -128 on both sides and -r read the mirror as +2^31).
    cases = [
        (np.array([[0, -128, 3], [128, 0, -5], [-3, 5, 0]], dtype=np.int16), "int8"),
        (np.array([[0, 384], [-384, 0]], dtype=np.int16), "int8"),
        (np.array([[0, -2**31], [2**31, 0]], dtype=np.int64), "int32"),
        (np.array([[0, 128.0], [-128.0, 0]]), "int8"),
    ]
    for src, dt in cases:
        r = pc.antisymmetric(src).astype(dt)
        want = src.astype(dt)
        assert type(r).__name__ == "DenseMatrix", (src.dtype, dt)
        assert np.array_equal(np.asarray(r), want)
        assert np.array_equal(np.asarray(-r), -want.astype(np.int64))
    # A cast that stays clear of it keeps the class.
    kept = pc.antisymmetric(np.array([[0, 127], [-127, 0]], dtype=np.int16)).astype("int8")
    assert type(kept).__name__ == "AntiSymmetricMatrix"
    assert np.array_equal(np.asarray(kept), [[0, 127], [-127, 0]])


def test_an_integer_matmul_by_split_dgemms_is_exact_at_its_digit_bounds():
    # R1 9(c): one-line defects in the split (a digit wider than k 2^(2w - 2) < 2^53 allows, one
    # digit fewer than the balanced carry needs, the 128-bit sum unchecked) passed the suite;
    # these operands are where each one shows.
    rng = np.random.default_rng(3)

    def check(a, b):
        want = np.array(a.astype(object).dot(b.astype(object)).tolist(), dtype=object)
        pc._native._debug_kernel_log_start()
        try:
            got = pc.to_numpy(pc.matrix(a) @ pc.matrix(b))
        finally:
            log = pc._native._debug_kernel_log_stop()
        # (k-panels of exact float64 sums take the products whose digits fit one panel.)
        assert "cpu.matmul.int_split_dgemm" in log or "cpu.matmul.int_panels_f64" in log, (a.shape, log)
        assert np.array_equal(np.array(got.tolist(), dtype=object), want), a.shape

    # Digits at the edge of the exact range: k = 2^kb - 1 products of 2^j, one of them odd.
    for kb in (9, 10, 11, 12):
        k = (1 << kb) - 1
        for j in range(14, 32):
            if not 53 < 2 * j + kb < 63:
                continue
            a = np.full((1, k), -(1 << j), dtype=np.int64)
            a[0, 0] = (1 << j) - 1
            check(a, a.T.copy())
    # Magnitudes at every power of two: the top balanced digit carries into one more digit.
    for k in (1, 2, 3, 5, 8, 100, 1000):
        for j in range(30, 62):
            if k * (1 << j) * 3 < 2**53:
                continue
            a = np.zeros((4, k), dtype=np.int64)
            a[:, 0] = [1 << j, -(1 << j), (1 << j) - 1, 1 - (1 << j)]
            b = rng.integers(-1, 2, (k, 3)).astype(np.int64)
            b[0, :] = [1, -1, 3]
            check(a, b)
    # A sum past 2^128 whose every term fits 128 bits: unchecked, it wrapped to -12796434802968016.
    k, x, y, z = 524287, -26120877838748876, 24847541005821883, 272434
    a = np.full((1, k), x, dtype=np.int64)
    b = np.full((k, 1), y, dtype=np.int64)
    b[-1, 0] = z
    with pytest.raises(OverflowError):
        pc.to_numpy(pc.matrix(a) @ pc.matrix(b))


def test_an_integer_product_range_takes_the_product_of_two_negative_lows():
    # R1 9(c): the value-bounds product without lo * lo passed the suite (every case had a
    # non-negative or symmetric range). Both operands in [-3.5 2^30, -2^30]: the products reach
    # 1.53 2^63, so the result is uint64 (int64 would wrap or raise).
    a = np.array([[-3758096384, -1073741824]], dtype=np.int64)
    want = [int(x) ** 2 for x in a[0]]
    for got in (pc.matrix(a) * pc.matrix(a), pc.vector(a[0]) * pc.vector(a[0])):
        assert got.dtype == "uint64"
        assert [int(x) for x in np.asarray(got).ravel()] == want
    assert int(pc.dot(pc.vector(a[0]), pc.vector(a[0]))) == sum(want)


def test_python_integers_and_sizes_at_their_exact_edges():
    # R1 9(c): the int32 bound taking 2**31, a size of exactly 2**63 reaching the engine, and 0
    # with 2**63 refused as uint64 passed the suite (its values were far from the edges). The
    # dtypes are NumPy's for each list; a size of 2**63 is NumPy's ValueError.
    cases = [([2**31 - 1], "int32"), ([2**31], "int64"), ([-(2**31)], "int32"), ([-(2**31) - 1], "int64"),
             ([2**63 - 1], "int64"), ([0, 2**63], "uint64"), ([2**64 - 1], "uint64")]
    for values, dt in cases:
        for obj in (pc.vector(values), pc.matrix([values])):
            assert obj.dtype == dt, (values, obj.dtype)
            assert [int(x) for x in np.asarray(obj).ravel()] == values
    with pytest.raises(OverflowError):
        pc.vector([2**64])
    for f in (lambda: pc.zeros(2**63), lambda: pc.ones((2, 2**63)), lambda: pc.identity(2**63)):
        with pytest.raises(ValueError, match="Maximum allowed dimension"):
            f()


@requires_lazy  # (eager, 2 * C is a stored int8 triangle: catalog 294)
def test_a_scaled_causal_matrix_times_a_large_integer_vector_stays_on_the_bits():
    # (2 * C) @ x with int64 values near 2^40: k C x's bound passes 2^53, and the product went to
    # the general integer route, which wrote 2 * C out as a dense integer matrix: 818 MB at
    # n = 5,000 for a 40 KB result; at n = 200,000 it filled a 32 GB machine's memory and its disk
    # until Windows stopped responding. Now k (C x) over the bits, exact;
    # under a temporary-storage bound of its operands' size alone (no share of the free memory)
    # it still runs.
    n = 5000
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=1).C
    xa = np.random.default_rng(0).integers(2**40, 2**41, n).astype(np.int64)
    x = pc.vector(xa)
    base = [int(t) for t in to_np(C @ x)]
    base_t = [int(t) for t in to_np(C.T @ x)]
    old = pc.get_memory_limit()
    pc.set_memory_limit(1)  # no room: a call may create only the storage its plan declares
    try:
        for f, k, ref in ((lambda: (2 * C) @ x, 2, base), (lambda: (3 * C).T @ x, 3, base_t),
                          (lambda: x @ (2 * C), 2, base_t)):
            pc._native._debug_kernel_log_start()
            try:
                y = f()
            finally:
                log = pc._native._debug_kernel_log_stop()
            assert "cpu.matvec.bit_scaled_int" in log
            assert y.dtype == "int64"
            assert [int(t) for t in to_np(y)] == [k * r for r in ref]
    finally:
        pc.set_memory_limit(old)


def test_integer_matvec_past_2_53_is_exact_without_writing_the_matrix_out():
    # (C + I) @ x, an eager 2 * C and a stored int8 matrix with int64 values near 2^40
    # (sums past the float64 route's 2^53) went to the general product, which wrote the matrix out
    # as a dense integer matrix (200 MB at n = 5,000; past the free memory it was refused). Now an
    # exact kernel over the stored rows: no temporary of the matrix's size (with no share of the
    # free memory for temporaries it would be refused), every value exact.
    n = 3000
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=1).C
    Cn = to_np(C).astype(np.int64)
    xn = np.random.default_rng(0).integers(2**40, 2**41, n).astype(np.int64)
    x = pc.vector(xn)
    I8 = pc.identity(n, dtype="int8")
    cases = {
        "C + I": (C + I8, Cn + np.eye(n, dtype=np.int64)),
        "2 * C (eager)": (pc.materialize(2 * C) if hasattr(pc, "materialize") else 2 * C, 2 * Cn),
        "int8 dense": (pc.matrix((Cn * 3 - 1).astype(np.int8)), Cn * 3 - 1),
    }
    old = pc.get_memory_limit()
    pc.set_memory_limit(1)  # no room: a call may create only the storage its plan declares
    try:
        for name, (M, Mn) in cases.items():
            got = M @ x
            assert [int(t) for t in to_np(got)] == [int(t) for t in Mn @ xn], name  # no overflow: exact in int64
            assert str(got.dtype) in ("int64", "<class 'numpy.int64'>") or "int64" in str(got.dtype), name
    finally:
        pc.set_memory_limit(old)


def test_causal_times_vector_overflow_raises_without_a_dense_temporary():
    # C @ v whose sums overflow int64 built a dense temporary of 40-56 bytes per
    # element before raising OverflowError (n = 5,001: ~1 GB). With no share of the free memory
    # for temporaries the old route was refused with MemoryError; now OverflowError, found by the
    # exact 128-bit sums. Every orientation, and the sums that fit still exact.
    n = 5001
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=1).C
    big = pc.vector(np.full(n, 2**61, dtype=np.int64))
    old = pc.get_memory_limit()
    pc.set_memory_limit(1)  # no room: a call may create only the storage its plan declares
    try:
        for name, f in [("C @ v", lambda: C @ big), ("C.T @ v", lambda: C.T @ big), ("v @ C", lambda: big @ C)]:
            with pytest.raises(OverflowError):
                f()
        Cn = to_np(C).astype(object)
        xn = np.full(n, 2**50 + 3, dtype=np.int64)
        ok = pc.vector(xn)
        want = [int(t) for t in Cn @ xn.astype(object)]
        assert [int(t) for t in to_np(C @ ok)] == want
        want_t = [int(t) for t in Cn.T @ xn.astype(object)]
        assert [int(t) for t in to_np(C.T @ ok)] == want_t
    finally:
        pc.set_memory_limit(old)


def test_integer_products_from_negative_operands_reaching_2_63_give_uint64():
    # A product whose bound is [2^63, 2^64) from negative operands ([[-2^33]] @
    # [[-2^30]] = 2^63) raised "does not fit in output dtype": uint64 needs non-negative operands
    # to widen them, and int64 does not hold the result. Exact in 128 bits now, uint64 as the
    # element-wise product gives; past 2^64 it still raises.
    a = pc.matrix(np.array([[-(2**33)]], dtype=np.int64))
    b = pc.matrix(np.array([[-(2**30)]], dtype=np.int64))
    for got in (a @ b, pc.vector(np.array([-(2**33)], dtype=np.int64)) @ b,
                a @ pc.vector(np.array([-(2**30)], dtype=np.int64))):
        assert "uint64" in str(got.dtype)
        assert [int(t) for t in np.asarray(to_np(got)).ravel()] == [2**63]
    assert "uint64" in str((a * b).dtype)  # the element-wise product agrees
    m = pc.matrix(np.array([[-(2**33), -(2**33)], [-1, -1]], dtype=np.int64))
    n = pc.matrix(np.array([[-(2**30), -1], [-(2**30) + 1, -1]], dtype=np.int64))
    want = [[int(x) for x in row] for row in np.array(to_np(m), dtype=object) @ np.array(to_np(n), dtype=object)]
    assert want[0][0] == 2**64 - 2**33
    got = m @ n
    assert "uint64" in str(got.dtype)
    assert [[int(x) for x in row] for row in to_np(got)] == want
    with pytest.raises(OverflowError):
        pc.matrix(np.array([[-(2**33), -(2**33)]], dtype=np.int64)) @ pc.matrix(
            np.array([[-(2**31)], [-(2**31)]], dtype=np.int64))


def test_uint64_past_2_63_in_a_product_with_signed_integers_raises_overflow():
    # The dtype rule's ValueError "no integer dtype holds both"; R1's uint64 rule:
    # values of 2^63 or more with a signed operand raise OverflowError.
    u = np.array([2**63, 2], np.uint64)
    for f in (lambda: pc.vector(u) @ pc.matrix(np.array([[1], [-1]])),
              lambda: pc.vector(u) @ pc.vector(np.array([1, -1])),
              lambda: pc.matrix(u[None, :]) @ pc.matrix(np.array([[1], [-1]]))):
        with pytest.raises(OverflowError):
            f()
    r = pc.vector(np.array([3, 2], np.uint64)) @ pc.matrix(np.array([[1], [-1]]))
    assert np.asarray(r).tolist() == [1]


def test_an_antisymmetric_matrix_into_an_unsigned_dtype_is_dense_with_numpys_values():
    # The docs said it raises; it gives NumPy's values as a DenseMatrix.
    a = np.array([[0, 2.5], [-2.5, 0]])
    r = pc.antisymmetric(a).astype("uint8")
    assert isinstance(r, pc.DenseMatrix)
    with np.errstate(all="ignore"):
        assert to_np(r).tolist() == a.astype(np.int64).astype(np.uint8).tolist()


def test_bits_times_int64_halves_are_exact_and_raise_past_the_dtype():
    # The two-halves route against exact Python sums, signed and unsigned,
    # both sides, including -2**63 and results that need uint64.
    rng = np.random.default_rng(9)
    n = 150
    C = pc.causal_matrix(n, seed=10)
    c = to_np(C).astype(object)
    for x in (rng.integers(-(2**62), 2**62, n) // n, rng.integers(0, 2**63, n, dtype=np.uint64) // n,
              np.full(n, 2**62, np.int64) // n * 3, np.full(n, -(2**63), np.int64)):
        for left in (False, True):
            M = c.T if left else c
            ref = [sum(int(a) * int(b) for a, b in zip(row, x)) for row in M]
            fits = all(-(2**63) <= r < 2**63 for r in ref) or all(0 <= r < 2**64 for r in ref)
            v = pc.vector(x)
            if fits:
                assert [int(y) for y in to_np(v @ C if left else C @ v)] == ref
            else:
                with pytest.raises(OverflowError):
                    v @ C if left else C @ v


def test_a_vector_astype_to_uint8_or_uint16_gives_numpys_values_for_out_of_range_floats():
    # A vector's astype wrapped from int64 (3.8e12 into uint8 was 164), the matrix
    # path went through int32 as NumPy on x86 (0).
    x = np.array([3806875178404.0, -5.0, 300.7, -3e9, -70000.5])
    for dt in ("uint8", "uint16"):
        with np.errstate(all="ignore"):
            want = x.astype(dt)
        assert to_np(pc.vector(x).astype(dt)).tolist() == want.tolist()
        assert to_np(pc.matrix(x[None]).astype(dt)).tolist() == [want.tolist()]


def test_an_empty_vector_still_converts_the_value_written_into_it():
    """v[:] = nan / 1 + 2j / 300 into an empty int8 vector raised nothing (NumPy raises
    ValueError, TypeError, OverflowError; a non-empty vector's empty selection raised already)."""
    v = pc.zeros(0, dtype="int8")
    with pytest.raises(ValueError):
        v[:] = float("nan")
    with pytest.raises(TypeError):
        v[:] = 1 + 2j
    with pytest.raises(OverflowError):
        v[:] = 300
    v[:] = 5
    v[:] = []
    assert np.asarray(v).shape == (0,)


def test_uint64_products_with_a_signed_operand_of_zeros_are_computed_in_uint64():
    """uint64 [[2**63, 1], [0, 5]] @ an int64 zero matrix raised OverflowError ("no
    integer type holds both"): the bound [0, 0] chose int64, which does not hold 2**63, though
    uint64 holds both operands (with [[1, 0], [0, 0]] it was uint64 already). A negative signed
    value still raises."""
    u = pc.matrix(np.array([[2**63, 1], [0, 5]], np.uint64))
    z = pc.matrix(np.zeros((2, 2), np.int64))
    for got in (u @ z, z @ u, pc.dot(u, pc.matrix(np.zeros((2, 2), np.int8))), u @ pc.vector(np.zeros(2, np.int64))):
        assert got.dtype == "uint64"
        np.testing.assert_array_equal(np.asarray(got), 0)
    with pytest.raises(OverflowError, match="negative"):
        u @ pc.matrix(np.array([[-1, 0], [0, 0]], np.int64))


def test_a_negated_integer_symmetric_divisor_has_unsigned_zeros():
    """int16 S1 / -S2 of two symmetric matrices gave -inf where S2 stores 0 (NumPy
    +inf): the symmetric-rows kernel read the integer storage as float32 and then negated it, so
    a stored 0 became -0.0. int8, int16 and int32 (into float32 / float64), transposed too."""
    for dt in (np.int8, np.int16, np.int32, np.int64):
        s1 = pc.symmetric(np.array([[3, 1], [1, 3]], dtype=dt))
        s2 = pc.symmetric(np.array([[0, 1], [1, 0]], dtype=dt))
        with np.errstate(divide="ignore"):
            want = np.asarray(s1) / -np.asarray(s2)  # negated as integers: +inf
        for got in (s1 / -s2, s1 / (-s2).T):
            g = np.asarray(got).astype(np.float64)
            np.testing.assert_array_equal(g, want)
            assert not np.signbit(g[0, 0]), dt


@requires_lazy
def test_reads_of_a_lazy_integer_product_through_views_and_principal_windows_stay_lazy():
    """P[10:13, 10:13] of a lazy P = C @ C (a principal window, a triangle), P.T[i, j],
    and building -P or 2 * P computed the whole product (n = 6000: 730-790 ms, the read 0.6):
    the principal window took the structured-window path, a transposed product's operands have
    no row window, and -P / 2 * P read P's exact range for their dtype. Same values and dtypes."""
    c = pc.causal_matrix(300, seed=384)
    q = np.asarray(c @ c)
    cases = [
        (lambda p: p[10:13, 10:13], q[10:13, 10:13]),
        (lambda p: p.T[150, 3], q[3, 150]),
        (lambda p: p.T[20:23, 10:13], q.T[20:23, 10:13]),
        (lambda p: (-p)[3, 150], -q[3, 150]),
        (lambda p: (2 * p)[3, 150], 2 * q[3, 150]),
    ]
    for read, want in cases:
        p = c @ c
        assert p.is_lazy
        got = read(p)
        np.testing.assert_array_equal(np.asarray(got), want)
        assert p.is_lazy
    p = c @ c
    assert (-p).dtype == (-pc.matrix(q)).dtype and (2 * p).dtype == (2 * pc.matrix(q)).dtype
    assert isinstance(p[10:13, 10:13], pc.TriangularMatrix)


def test_signed_and_uint64_operands_keep_the_structure_rules():
    """D(int32) * X(uint64), U(int8) + U(uint64), S(int16) + S(uint64) were dense
    (with an int64 operand they keep their class): the exact uint64 / signed loop wrote a dense
    result. Operands and results within int64 now take the int64 rules."""
    n = 5
    rng = np.random.default_rng(387)
    x = rng.integers(0, 4, (n, n))
    d = pc.diag(pc.vector(np.arange(1, n + 1, dtype=np.int32)))
    u8 = pc._native._pack_as(pc.matrix(np.triu(x).astype(np.int8)), "triangular", True)
    u64 = pc._native._pack_as(pc.matrix(np.triu(x).astype(np.uint64)), "triangular", True)
    s16 = pc.symmetric((x + x.T).astype(np.int16))
    s64 = pc.symmetric((x + x.T).astype(np.uint64))
    cases = [
        (d * pc.matrix(x.astype(np.uint64)), pc.DiagonalMatrix),
        (u8 + u64, pc.TriangularMatrix),
        (u64 * u8, pc.TriangularMatrix),
        (s16 + s64, pc.SymmetricMatrix),
        (s64 * s16, pc.SymmetricMatrix),
    ]
    for got, cls in cases:
        assert isinstance(got, cls) and got.dtype == "int64", (type(got).__name__, got.dtype)
    np.testing.assert_array_equal(np.asarray(u8 + u64), 2 * np.triu(x))
    np.testing.assert_array_equal(np.asarray(s16 + s64), 2 * (x + x.T))


def test_astype_uint64_past_its_range_gives_this_platforms_numpy_values():
    """astype("uint64") of inf and of floats from 2^64 gave 0, NumPy's value with GCC
    (Linux); NumPy's Windows build (MSVC) gives 2^63 there."""
    v = np.array([np.inf, 1e30, 2.0**64, 2.0**63, 1.5 * 2.0**63, -np.inf, np.nan, -1.0, 3.7])
    for dt in (np.float64, np.float32, np.complex128, np.complex64):
        x = v.astype(dt)
        want = x.real.astype(np.uint64) if np.iscomplexobj(x) else x.astype(np.uint64)
        np.testing.assert_array_equal(np.asarray(pc.vector(x).astype("uint64")), want, err_msg=str(dt))
        np.testing.assert_array_equal(np.asarray(pc.matrix(x.reshape(3, 3)).astype("uint64")).reshape(-1), want)
        np.testing.assert_array_equal(np.diag(np.asarray(pc.diag(pc.vector(x)).astype("uint64"))), want)


def test_printing_shows_numpys_values_and_reads_only_what_it_shows():
    """print(w) of an eigvalsh result, and the (w, V) of
    eigh, showed only summaries. str is now NumPy's print of the values (summarised past the
    print threshold, reading only the shown elements); repr is NumPy's with the class. Printing a
    lazy float product does not compute it."""
    w = pc.eigvalsh(pc.matrix(np.diag([1.0, 2.0, 3.0])))
    assert str(w) == str(np.array([1.0, 2.0, 3.0])) and repr(w) == "DenseVector([1., 2., 3.], dtype=float64)"
    for x in (np.arange(5000.0), np.arange(40000.0).reshape(200, 200), np.arange(3000).reshape(1, 3000) % 7,
              np.eye(50, dtype=bool), (np.arange(2000) * (1 + 1j)).astype(np.complex64)):
        p = pc.vector(x) if x.ndim == 1 else pc.matrix(x)
        assert str(p) == str(x.astype(np.uint8) if x.dtype == bool else x), x.shape  # bools: 1 / 0
    with np.printoptions(precision=3, threshold=10, edgeitems=2):
        x = np.linspace(0, 1, 100).reshape(10, 10)
        assert str(pc.matrix(x)) == str(x)
    a = np.random.default_rng(0).random((600, 600))
    A = pc.matrix(a)
    P = A @ A
    s = str(P)
    from tests.conftest import LAZY

    assert P._pending or not LAZY  # not computed by printing (PYCAUSET_LAZY=0: computed when formed)
    want = a @ a
    with np.printoptions(precision=4):
        assert str(pc.matrix(want)).split()[:3] == str(want).split()[:3]
    assert s.split()[0] == str(want).split()[0]
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(3000, seed=4).C
    assert repr(C).startswith("TriangularMatrix([[0, 0,") and repr(C).endswith("dtype=bool)")


def test_booleans_print_as_one_and_zero():
    """The maintainer's choice (2026-12-11): a bool matrix or vector prints 1 / 0, not True / False
    (a causal matrix reads as a 0 / 1 matrix); the dtype stays bool."""
    import pycauset as pc

    import numpy as np

    C = pc.causal_matrix(np.triu(np.ones((3, 3), dtype=bool), 1))
    assert str(C) == "[[0 1 1]\n [0 0 1]\n [0 0 0]]"
    assert repr(C).endswith("dtype=bool)") and "True" not in repr(C)
    assert str(pc.vector(np.array([True, False]))) == "[1 0]"
    big = str(pc.matrix(np.eye(2000, dtype=bool)))  # summarised
    assert "..." in big and "True" not in big and "False" not in big


def test_bool_objects_print_as_blocks_when_asked():
    """pc.set_bool_print("blocks"): bool objects print as a grid of
    cells, a filled cell for 1 and a dot for 0, like a heat map in the terminal; custom cells;
    summarised with ellipsis cells; the previous setting returned and restorable."""
    import pycauset as pc

    import numpy as np
    import pytest

    C = pc.causal_matrix(np.triu(np.ones((3, 3), dtype=bool), 1))
    previous = pc.set_bool_print("blocks")
    try:
        assert previous == {"style": "digits", "one": "██", "zero": "· "}
        assert str(C) == "· ████\n· · ██\n· · ·"
        assert repr(C).startswith("TriangularMatrix(shape=(3, 3), dtype=bool)\n")
        c = pc.causet(C)
        assert str(c) == repr(c) + "\n" + str(C)
        pc.set_bool_print("blocks", one="#", zero=".")
        assert str(C) == ".##\n..#\n..." and str(pc.vector(np.array([True, False]))) == "#."
        big = str(pc.matrix(np.eye(3000, dtype=bool))).split("\n")
        assert len(big) == 7 and big[3] == ":::+:::" and big[0] == "#..~..."  # ASCII cells: ASCII marks
        assert str(pc.matrix(np.eye(2))) == str(np.eye(2))  # other dtypes as before
        with pytest.raises(ValueError, match="digits"):
            pc.set_bool_print("heat")
        with pytest.raises(TypeError, match="string"):
            pc.set_bool_print("blocks", one=1)
    finally:
        pc.set_bool_print(**previous)
    assert str(C) == "[[0 1 1]\n [0 0 1]\n [0 0 0]]" and pc.get_bool_print() == previous


def test_catalog_311_a_causal_power_has_the_dtype_of_the_product_chain():
    """matrix_power(C, k) and C @ C @ ... @ C give the same dtype (each from the value bounds of
    its result) and the same exact values."""
    rng = np.random.default_rng(0)
    n = 200
    C = pc.causal_matrix(np.triu(rng.random((n, n)) < 0.5, 1))
    for k in range(2, 10):
        P, chain = pc.matrix_power(C, k), C
        for _ in range(k - 1):
            chain = chain @ C
        assert P.dtype == chain.dtype, k
        assert np.array_equal(np.asarray(P), np.asarray(chain)), k


def _scans(f):
    pc._native._debug_kernel_log_start()
    try:
        out = f()
    finally:
        log = pc._native._debug_kernel_log_stop()
    return out, sum(k == "reduce.extremes" for k in log)


@pytest.mark.parametrize("case", ["A@iv", "A+A.T", "A-A.T", "A+B", "A.T*B", "A+1", "1-A", "abs(A)", "A**2"])
@pytest.mark.parametrize("dtype", ["int8", "int16", "int32", "uint8", "uint32"])
def test_an_integer_operation_measures_its_operands_extremes_on_its_own_read(case, dtype):
    # Catalog 557 / 558: the integer dtype rule read an operand's extremes (a scan of a file)
    # before the product or sum read it again; A + A.T scanned A and A.T apart. The result is
    # computed in NumPy's dtype while the extremes are measured on the same read, then the rule
    # applied: kept when it picks that dtype, computed again wider when the values need it.
    # Catalog 562: the same rule for the maps (A + 1, abs(A), A ** 2: one read, not two).
    rng = np.random.default_rng(7)
    info = np.iinfo(dtype)
    for values in ("small", "edge"):
        hi = 50 if values == "small" else int(info.max)
        lo = 0 if values == "small" or info.min == 0 else int(info.min)
        a = rng.integers(lo, hi, (65, 65), dtype=dtype, endpoint=True)
        b = rng.integers(lo, hi, (65, 65), dtype=dtype, endpoint=True)
        A, B = pc.matrix(a), pc.matrix(b)
        v = pc.vector(np.arange(65, dtype=np.int32) % 7)
        pc.max(v)  # (the vector's extremes: its own small scan)
        f, want = {"A@iv": (lambda: A @ v, a.astype(object) @ (np.arange(65) % 7)),
                   "A+A.T": (lambda: A + A.T, a.astype(object) + a.T.astype(object)),
                   "A-A.T": (lambda: A - A.T, a.astype(object) - a.T.astype(object)),
                   "A+B": (lambda: A + B, a.astype(object) + b.astype(object)),
                   "A.T*B": (lambda: A.T * B, a.T.astype(object) * b.astype(object)),
                   "A+1": (lambda: A + 1, a.astype(object) + 1),
                   "1-A": (lambda: 1 - A, 1 - a.astype(object)),
                   "abs(A)": (lambda: abs(A), abs(a.astype(object))),
                   "A**2": (lambda: A**2, a.astype(object) ** 2)}[case]
        got, scans = _scans(f)
        assert (to_np(got).astype(object) == want).all(), (case, dtype, values)
        if values == "small":
            assert scans == 0, (case, dtype)  # measured on the operation's read
        _, again = _scans(lambda: (pc.max(A), pc.min(A.T)) + ((pc.max(B),) if "B" in case else ()))
        # kept with the operands (abs of unsigned values is a copy: no range asked for)
        assert again == (case == "abs(A)" and info.min == 0), (case, dtype, values)
        assert pc.max(A) == a.max() and pc.min(A.T) == a.min()
        # The same operands with their extremes known first: the same dtype and values.
        A2, B2 = pc.matrix(a), pc.matrix(b)
        pc.max(A2), pc.max(B2)
        g = {"A@iv": lambda: A2 @ v, "A+A.T": lambda: A2 + A2.T, "A-A.T": lambda: A2 - A2.T,
             "A+B": lambda: A2 + B2, "A.T*B": lambda: A2.T * B2, "A+1": lambda: A2 + 1, "1-A": lambda: 1 - A2,
             "abs(A)": lambda: abs(A2), "A**2": lambda: A2**2}[case]()
        assert str(g.dtype) == str(got.dtype) and type(g) is type(got)


@pytest.mark.parametrize("kind", ["symmetric", "antisymmetric", "triu"])
@pytest.mark.parametrize("dtype", ["int8", "int16", "int32", "uint8", "uint16", "uint32"])
def test_a_packed_integer_matvec_measures_its_extremes_on_the_stored_rows(kind, dtype):
    # Catalog 587: an integer packed matrix times a vector was two passes, a scan for the value
    # bounds and then the packed kernel; the kernel now measures the stored rows' extremes as it
    # converts them (the logical ones: a triangle's zeros, an antisymmetric mirror's negation).
    if kind == "antisymmetric" and dtype.startswith("uint"):
        return
    rng = np.random.default_rng(11)
    info = np.iinfo(dtype)
    for values in ("small", "edge"):
        hi = 40 if values == "small" else int(info.max)
        lo = (0 if dtype.startswith("uint") else -40) if values == "small" else int(info.min) + 1
        b = rng.integers(lo, hi, (67, 67), dtype=dtype, endpoint=True)
        make, ref = {"symmetric": (pc.symmetric, np.triu(b) + np.triu(b, 1).T),
                     "antisymmetric": (pc.antisymmetric, np.triu(b, 1) - np.triu(b, 1).T),
                     "triu": (lambda a: pc.triu(pc.matrix(a)), np.triu(b))}[kind]
        S = make(pc.matrix(ref)) if kind != "triu" else make(ref)
        x = np.arange(67, dtype=np.int32) % 5 - (0 if dtype.startswith("uint") else 2)
        v = pc.vector(x.astype(np.int8 if not dtype.startswith("uint") else np.uint8))
        pc.max(v)
        want = ref.astype(object) @ x.astype(object)
        for left, f, w in ((False, lambda: S @ v, want), (True, lambda: v @ S, x.astype(object) @ ref.astype(object))):
            got, scans = _scans(f)
            assert [int(t) for t in to_np(got)] == [int(t) for t in w], (kind, dtype, values)
            if values == "small":
                assert scans == 0, (kind, dtype)  # measured on the product's read
            # Kept with the operand (an antisymmetric v @ S measures S.T = -S, kept with that view).
            _, again = _scans(lambda: (pc.max(S), pc.min(S)))
            assert again == 0 or (left and kind == "antisymmetric"), (kind, dtype, values)
            assert pc.max(S) == ref.max() and pc.min(S) == ref.min(), (kind, dtype, values)
            S = make(pc.matrix(ref)) if kind != "triu" else make(ref)  # (fresh: no kept extremes)


def test_an_integer_matvec_past_two_to_53_found_on_its_read_is_exact():
    # The float64 product's own read finds bounds past 2^53: the exact kernel recomputes it.
    a = np.full((40, 30), np.iinfo(np.int32).max, np.int32)
    a[3, 4] = -5
    x = np.full(30, 1 << 20, np.int32)
    got = pc.matrix(a) @ pc.vector(x)
    assert str(got.dtype) == "int64"
    assert [int(t) for t in to_np(got)] == [int(t) for t in a.astype(object) @ x.astype(object)]
