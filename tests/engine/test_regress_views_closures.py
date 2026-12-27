"""Regression tests of views (factors, transposes, conjugation), closures and lazy results."""
from __future__ import annotations

import operator
import re
import sys
import warnings

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import requires_lazy, to_np


def test_bulk_reader_windows_and_transposes_match_numpy():
    """Structured and transposed operands are written out through the bulk stored-value
    reader (math/RawRows.hpp): dense windows, transposed windows and transposes read the
    same elements as the per-element accessor did."""
    rng = np.random.default_rng(1)
    a = rng.integers(-50, 50, (40, 30)).astype(np.int32)
    m = pc.matrix(a)
    for got, want in [(m[3:20, 2:25], a[3:20, 2:25]), (m[3:20, 2:25].T, a[3:20, 2:25].T), (m.T, a.T)]:
        np.testing.assert_array_equal(np.asarray(~got), ~want)
        np.testing.assert_array_equal(np.asarray(got & got), want & want)
        np.testing.assert_array_equal(np.asarray(got * 3), want * 3)
        np.testing.assert_allclose(np.asarray(got / (got + 100)), want / (want + 100))
        np.testing.assert_allclose(np.asarray(got + 0.5), want + 0.5)


def test_bit_bulk_reader_matches_numpy():
    """Bit matrices (dense, causal, their transposes) are unpacked in bulk for whole-matrix
    kernels (math/RawRows.hpp): scalar ops, mixed-type element-wise ops and the norm read
    the same bits as the per-element accessor did."""
    rng = np.random.default_rng(3)
    ref = rng.random((37, 37)) < 0.4
    dense, causal = pc.matrix(ref), pc.causal_matrix(np.triu(ref, 1))
    for m in (dense, dense.T, causal, causal.T):
        a = np.asarray(m)
        np.testing.assert_array_equal(np.asarray(m + 3), a + 3)
        np.testing.assert_array_equal(np.asarray(m * 2.5), a * 2.5)
        np.testing.assert_allclose(np.asarray(m / (m + 1)), a / (a + 1.0))
        assert pc.norm(m) == pytest.approx(np.linalg.norm(a))


def test_3_6_C11_materialize_keeps_signed_zeros():
    """Review 3.6 C-11: materialize added 0, and -0.0 + 0 is +0.0."""
    a = np.array([[-0.0, 1.0], [0.0, -2.0]])
    got = np.asarray(pc.materialize(-pc.matrix(a)))
    assert np.array_equal(np.signbit(got), np.signbit(-a))


def test_3_4_C4_compute_k_views_and_singular_a():
    """Review 3.4 C-4: compute_k(C.T) returned K of C, and a = 0 gave inf / nan."""
    rng = np.random.default_rng(1)
    c = np.triu(rng.random((6, 6)) < 0.5, 1)
    C = pc.causal_matrix(c)
    for m, arr in ((C, c), (C.T, c.T)):
        want = arr @ np.linalg.inv(2.0 * np.eye(6) + arr)
        np.testing.assert_allclose(np.asarray(pc.compute_k(m, 2.0)), want, atol=1e-12)
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        pc.compute_k(C, 0.0)
    with pytest.raises(TypeError, match="causal matrix"):
        pc.compute_k(pc.matrix(np.eye(3)), 1.0)


def test_3_6_C16_closure_values_use_the_view_rule():
    """BitClosureMatrix had a private copy of the integer view rule (value())."""
    c = pc.causal_matrix(np.triu(np.ones((4, 4), dtype=bool), 1))
    k = c - c.T
    ref = np.triu(np.ones((4, 4), np.int32), 1)
    ref = ref - ref.T
    for got, want in ((k, ref), (-k, -ref), (k.T, ref.T), (c + c.T, np.abs(ref))):
        np.testing.assert_array_equal(np.asarray(got), want)
        assert got[0, 1] == want[0, 1] and got[1, 0] == want[1, 0]


def test_ndim_is_numpys():
    """Matrices and vectors had no `ndim` (NumPy's attribute; found writing the 3.7 C-1 test)."""
    assert pc.zeros((2, 3)).ndim == 2 and pc.zeros(4).ndim == pc.zeros(4).T.ndim == 1
    assert pc.causal_matrix(3).ndim == np.asarray(pc.causal_matrix(3)).ndim


def test_3_6_C8_vector_matrix_product_is_1d():
    """Review 3.6 C-8: v @ M was a (1, n) row; NumPy, ndarray @ M and pc.dot gave (n,)."""
    m = np.arange(6.0).reshape(3, 2)
    v = np.array([1.0, 2.0, 3.0])
    M, V = pc.matrix(m), pc.vector(v)
    for got in (V @ M, pc.matmul(V, M), pc.dot(V, M), v @ M):
        assert got.shape == (2,)
        np.testing.assert_allclose(np.asarray(got), v @ m)
    assert (V.T @ M).shape == (2,)  # V.T is V, as NumPy's
    S = pc.symmetric(np.eye(3) + 1)  # the structured rule
    assert (V @ S).shape == (3,)


def test_3_6_C7_broadcasting_gaps():
    """Review 3.6 C-7: empty axes, length-1 vectors, 0-d arrays and vector NumPy operands."""
    assert (pc.zeros((0, 3)) + pc.ones((1, 3))).shape == (0, 3)
    assert (pc.ones((1, 3)) + pc.zeros((0, 1))).shape == (0, 3)
    np.testing.assert_array_equal(np.asarray(pc.vector([1.0]) + pc.vector([1.0, 2.0, 3.0])), [2.0, 3.0, 4.0])
    with pytest.raises(ValueError):
        pc.vector([1.0, 2.0]) + pc.vector([1.0, 2.0, 3.0])
    np.testing.assert_array_equal(np.asarray(pc.ones((2, 2)) + np.array(3.0)), np.full((2, 2), 4.0))
    v = pc.vector([1.0, 2.0, 3.0])
    assert v @ np.ones(3) == 6.0 and np.ones(3) @ v == 6.0
    m = np.arange(6.0).reshape(3, 2)
    np.testing.assert_allclose(np.asarray(v @ m), np.array([1.0, 2.0, 3.0]) @ m)
    np.testing.assert_allclose(np.asarray(m.T @ v), m.T @ np.array([1.0, 2.0, 3.0]))


def test_3_7_C8_view_flags_are_read_only():
    """The view flags were public setters: set_scalar(0.5) on an int32 matrix gave five readers five answers."""
    m = pc.matrix(np.arange(4, dtype=np.int32).reshape(2, 2))
    v = pc.vector(np.arange(3, dtype=np.int32))
    for obj in (m, v):
        for name in ("set_scalar", "set_transposed", "set_conjugated", "set_temporary", "get_scalar"):
            assert not hasattr(obj, name)
        with pytest.raises(AttributeError):
            obj.scalar = 2
        assert obj.scalar == 1
        with pytest.raises(AttributeError):
            obj.seed = 5  # the seed is the generator's, set at construction
    np.testing.assert_array_equal(np.asarray(m * 3), np.arange(4).reshape(2, 2) * 3)


def test_3_6_C17_vector_times_closure_uses_the_bit_kernel():
    """v @ (C - C.T) wrote the closure out as an n x n float64 matrix (D @ v used the bit kernel)."""
    import warnings

    rng = np.random.default_rng(1)
    C = pc.causal_matrix(np.triu(rng.random((7, 7)) > 0.5, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for D in (C + C.T, C - C.T, (C - C.T) * 3, (C - C.T).T, (C + C.T) * -2):
            for v in (pc.vector(np.arange(7.0)), pc.vector(np.arange(7.0)).T, pc.vector(np.arange(7))):
                pc._debug_clear_kernel_trace()
                D @ pc.vector(np.arange(7.0))
                expected = pc._debug_last_kernel_trace()  # the bit kernel (or, PYCAUSET_LAZY=0, the stored matrix's)
                pc._debug_clear_kernel_trace()
                r = v @ D
                if v.dtype == "float64":
                    assert pc._debug_last_kernel_trace() == expected
                np.testing.assert_allclose(np.asarray(r).ravel(), np.asarray(v).ravel() @ np.asarray(D))


def test_3_2_C14_division_by_a_scalar_is_numpys():
    """A / s was the view A * (1/s): 49 / 49 was 0.9999999999999999, A / 3 an ulp off in a third of the elements."""
    a = np.random.default_rng(0).random((40, 40))
    for x in (a, a.astype(np.float32), a + 1j * a[::-1]):
        X = pc.matrix(x)
        for s in (3.0, 7.0, 0.1, 49.0, 2.0, 0.25, -4.0, 1 + 2j):
            if np.isrealobj(x) and isinstance(s, complex):
                continue
            np.testing.assert_array_equal(np.asarray(X / s), x / s)
    assert (pc.matrix(a) / 2.0).is_lazy and not (pc.matrix(a) / 3.0).is_lazy
    assert np.asarray(pc.matrix([[49.0, 10.0]]) / 49.0)[0, 0] == 1.0


def test_6_5_bit_matvec_views_take_the_general_path():
    """A window or a scaled bit matrix is not plain packed bits: the general product, correct."""
    rng = np.random.default_rng(3)
    ref = np.triu(rng.random((9, 9)) < 0.5, 1)
    C = pc.causal_matrix(ref)
    x = np.arange(9.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.testing.assert_allclose(np.asarray(C[1:6, 2:7] @ pc.vector(x[:5])), ref[1:6, 2:7] @ x[:5])
        np.testing.assert_allclose(np.asarray((C * 3) @ pc.vector(x)), (3 * ref) @ x)
        np.testing.assert_allclose(np.asarray(pc.vector(x) @ (C * -2)), x @ (-2 * ref))


@pytest.mark.parametrize("n", [3, 65, 300])
def test_6_5_path_counts_and_triangular_powers(n):
    """C @ C (the path-count kernel), (C @ C) @ C and matrix_power(C, 3) (the triangular kernel
    on int32, summed in int64 when no sum can leave it) equal NumPy's exact int64 products."""
    rng = np.random.default_rng(n)
    ref = np.triu(rng.random((n, n)) < 0.5, 1)
    C = pc.causal_matrix(ref)
    R = ref.astype(np.int64)
    lazy = pc._native._get_lazy()
    pc._native._set_lazy(False)  # the kernels run at the product (a lazy C @ C defers them, L3)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            P = C @ C
            assert pc._debug_last_kernel_trace() == "order.path_counts"
            np.testing.assert_array_equal(np.asarray(P), R @ R)
            P3 = P @ C
            assert pc._debug_last_kernel_trace() == "cpu.matmul.triangular"
            np.testing.assert_array_equal(np.asarray(P3), R @ R @ R)
            np.testing.assert_array_equal(np.asarray(pc.matrix_power(C, 3)), R @ R @ R)
    finally:
        pc._native._set_lazy(lazy)


def test_float_symmetric_divided_by_a_scalar_stays_packed():
    """A float64 / float32 symmetric or
    antisymmetric matrix divided by a scalar that is not a power of two came out dense (the
    packed path was tried for complex results only). Division by 0 and k / A of an
    antisymmetric matrix are not antisymmetric (nan / inf diagonal): dense, as before."""
    b = np.triu(np.arange(1.0, 26.0).reshape(5, 5), 1)
    for dt in ("float64", "float32"):
        s = pc._native._pack_as(pc.matrix(b + b.T + np.eye(5), dtype=dt), "symmetric")
        a = pc._native._pack_as(pc.matrix(b - b.T, dtype=dt), "antisymmetric")
        assert type(s / 3) is pc.SymmetricMatrix and type(a / 3) is pc.AntiSymmetricMatrix
        assert type(a.T / 3) is pc.AntiSymmetricMatrix
        np.testing.assert_array_equal(to_np(a / 3), (b - b.T).astype(dt) / np.asarray(3, dtype=dt))
        np.testing.assert_array_equal(to_np(a.T / 3), (b.T - b).astype(dt) / np.asarray(3, dtype=dt))
        with np.errstate(divide="ignore", invalid="ignore"):
            assert type(a / 0) is pc.DenseMatrix and type(2 / a) is pc.DenseMatrix
        assert not np.signbit(to_np(a.T)[0, 0])  # the antisymmetric diagonal is +0.0 (F-078)


@pytest.mark.parametrize("dtype", ["int32", "float64", "complex128"])
def test_lower_triangular_results_stay_lower_triangular(dtype):
    """A lower triangular matrix (a transposed upper one)
    plus a diagonal, the identity or another lower one, and times anything, came out dense; the
    structure rules only knew the upper triangle. A op B = (A^T op B^T)^T now."""
    u = np.triu(np.arange(1, 26).reshape(5, 5) % 4 + 1)
    t = pc._native._pack_as(pc.matrix(u, dtype=dtype), "triangular", True)
    low, lt = t.T, u.T
    d = pc.diag(pc.diagonal(pc.matrix(np.diag([1, 2, 3, 4, 5]), dtype=dtype)))
    dense = pc.matrix(np.arange(25).reshape(5, 5) % 3 + 1, dtype=dtype)
    cases = {
        "L + D": (lambda: low + d, lt + np.diag([1, 2, 3, 4, 5])),
        "D - L": (lambda: d - low, np.diag([1, 2, 3, 4, 5]) - lt),
        "L + I": (lambda: low + pc.IdentityMatrix(5, dtype=dtype), lt + np.eye(5)),
        "L + L": (lambda: low + low, 2 * lt),
        "L * dense": (lambda: low * dense, lt * (np.arange(25).reshape(5, 5) % 3 + 1)),
        "dense * L": (lambda: dense * low, lt * (np.arange(25).reshape(5, 5) % 3 + 1)),
    }
    for name, (f, ref) in cases.items():
        r = f()
        assert type(r) is pc.TriangularMatrix and r.is_transposed(), (name, type(r))
        np.testing.assert_array_equal(to_np(r), ref.astype(to_np(r).dtype), err_msg=name)
    assert type(low + dense) is pc.DenseMatrix  # lower + full is full
    other = pc._native._pack_as(pc.matrix(u + np.triu(np.ones((5, 5))), dtype=dtype), "triangular", True)
    assert type(low + other) is pc.DenseMatrix  # lower + upper is full (T.T + T is symmetric)


def test_3_6_materialize_keeps_a_float_symmetric_view_packed():
    """Area 3.6: `pc.materialize` of a float symmetric / antisymmetric
    scale or transpose view was a DenseMatrix (run_for_result kept the class for integer
    symmetric input only). Fixed by the float symmetric packed path."""
    b = np.triu(np.arange(1, 10).reshape(3, 3)).astype(float)
    for dt in ("float64", "float32"):
        s = pc._native._pack_as(pc.matrix(b + b.T, dtype=dt), "symmetric")
        a = pc._native._pack_as(pc.matrix(b - b.T, dtype=dt), "antisymmetric")
        for view, cls in ((s * 2.5, pc.SymmetricMatrix), (a * 2.5, pc.AntiSymmetricMatrix),
                          (a.T, pc.AntiSymmetricMatrix), ((s * 2.5).T, pc.SymmetricMatrix)):
            m = pc.materialize(view)
            assert type(m) is cls and not m.is_lazy and m.dtype == dt
            np.testing.assert_array_equal(to_np(m), to_np(view))


def test_pickling_a_lower_triangular_matrix_keeps_its_values():
    """A transposed (lower) TriangularMatrix pickled its
    logical values with the structure "triangular", which unpickling packed as upper: every value
    was lost (T.T, C.T * 2). It is pickled as the upper storage and transposed back."""
    import copy
    import pickle

    t = pc._native._pack_as(pc.matrix(np.triu(np.arange(1.0, 10.0).reshape(3, 3))), "triangular", True)
    c = pc.causal_matrix(5, seed=2)
    for m in (t.T, t.T * 2, c.T, c.T * 2, (0.5 * c).T):
        for f in (lambda x: pickle.loads(pickle.dumps(x)), copy.deepcopy, copy.copy):
            r = f(m)
            assert type(r) is type(m) and r.dtype == m.dtype and r.is_transposed()
            np.testing.assert_array_equal(to_np(r), to_np(m))


@pytest.mark.parametrize("dt", [np.float32, np.float64, np.complex64, np.complex128])
def test_dense_matvec_is_one_gemv_with_the_view_folded_in(dt):
    # Dense float / complex matvec went through the general product with an n x 1
    # right-hand side (complex64 0.29 ms vs NumPy 0.04 at n = 1024) and wrote a conjugated view
    # out first (5 ms). Now one ?gemv whatever the view; values as NumPy's (float tolerance).
    rng = np.random.default_rng(4)
    n, m = 37, 23
    a = rng.standard_normal((n, m)).astype(dt)
    if np.iscomplexobj(a):
        a = (a + 1j * rng.standard_normal((n, m))).astype(dt)
    A = pc.matrix(a)
    tol = dict(rtol=2e-5, atol=2e-5) if dt in (np.float32, np.complex64) else dict(rtol=1e-12, atol=1e-12)
    views = {"plain": (A, a), "T": (A.T, a.T), "conj": (A.conj(), a.conj()), "H": (A.conj().T, a.conj().T),
             "scaled": (A * 3, a * 3), "scaled_conj": ((A * 2).conj().T, (a * 2).conj().T)}
    for name, (M, ref) in views.items():
        # (A single-precision view under a factor: its values are rounded products, read a panel
        # of them at a time, then the same ?gemv: catalog 577.)
        rounded = name.startswith("scaled") and dt in (np.float32, np.complex64)
        kernel = "cpu.matvec.rows_panels" if rounded else "cpu.matvec.gemv"
        x = rng.standard_normal(ref.shape[1]).astype(dt)
        y = M @ pc.vector(x)
        assert pc._debug_last_kernel_trace() == kernel, name
        np.testing.assert_allclose(to_np(y), ref @ x, err_msg=name, **tol)
        w = rng.standard_normal(ref.shape[0]).astype(dt)
        z = pc.vector(w) @ M
        assert pc._debug_last_kernel_trace() == kernel, name
        np.testing.assert_allclose(to_np(z), w @ ref, err_msg=name, **tol)
        s = pc.vector(x) * 2  # a scaled vector: its factor folds into alpha too
        np.testing.assert_allclose(to_np(M @ s), ref @ (2 * x), err_msg=name, **tol)


@pytest.mark.filterwarnings("ignore::pycauset.PyCausetDTypeWarning")
def test_bit_closure_written_out_in_parallel():
    # C + C.T (a closure over C's bits) was written out one row at a time.
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(300, seed=6).C
    c = to_np(C).astype(np.int64)
    for X, want in ((C + C.T, c + c.T), (C - C.T, c - c.T), (2 * (C + C.T), 2 * (c + c.T))):
        np.testing.assert_array_equal(to_np(pc.materialize(X)), want)


@pytest.mark.filterwarnings("ignore::pycauset.PyCausetDTypeWarning")
@pytest.mark.parametrize("dtype", ["int32", "int64", "float64"])
def test_symmetric_family_and_transposed_operands_take_bulk_paths(dtype):
    # K.T + K.T, K.T * K of an antisymmetric K (K.T is K with factor -1),
    # S + S / S == S of a bool symmetric S, A == A.T and B / B for bools ran per element or through
    # 64-bit copies (5-16 ms at n = 1024, NumPy 0.1-1). The values are NumPy's.
    n = 150
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=4).C
    c = to_np(C).astype(np.int64)
    k = (c - c.T).astype(dtype)
    K = pc._native._pack_as(pc.matrix(k), "antisymmetric", False)
    sym = (c + c.T + np.eye(n, dtype=np.int64)).astype(dtype)
    S2 = pc._native._pack_as(pc.matrix(sym), "symmetric", False)
    # References from the exported operands: K.T is K with factor -1, so a float zero reads -0.0.
    import operator as o
    for X, Y, f in ((K.T, K.T, o.add), (K.T, K, o.mul), (K, K.T, o.sub), (K.T, S2, o.sub), (S2, K.T, o.mul),
                    (-S2, K, o.add)):
        got, want = to_np(f(X, Y)), f(to_np(X), to_np(Y))
        np.testing.assert_array_equal(got, want)
        if dtype == "float64":
            np.testing.assert_array_equal(np.signbit(got), np.signbit(want))
    S = pc.materialize(C | C.T)
    s = to_np(S).astype(bool)
    np.testing.assert_array_equal(to_np(S + S), 2 * s.astype(np.int64))
    np.testing.assert_array_equal(to_np(S == S.T), np.ones((n, n), bool))
    B = pc.matrix(np.random.default_rng(1).random((n, n)) < 0.5)
    b = to_np(B).astype(bool)
    np.testing.assert_array_equal(to_np(S < B), s < b)
    np.testing.assert_allclose(to_np(B / (B | True)), b / np.ones((n, n)))
    a = (np.random.default_rng(2).random((n, n)) * 50).astype(dtype)
    A = pc.matrix(a)
    np.testing.assert_array_equal(to_np(A == A.T), a == a.T)
    np.testing.assert_array_equal(to_np(A.T < A), a.T < a)


def test_bounded_widening_reads_operands_in_place_and_real_conj_is_plain():
    # An integer + - * whose exact range needs a wider dtype (uint8 - uint8 is int16)
    # copied both operands into it first (two passes, two allocations: 10x NumPy's time); the
    # kernels now read the narrow operands while computing in the wide dtype. Structured,
    # transposed and broadcast operands as well. And conj() of real values sets no flag (it sent
    # every kernel down its view path).
    rng = np.random.default_rng(9)
    a = rng.integers(0, 255, (70, 70)).astype(np.uint8)
    b = rng.integers(0, 255, (70, 70)).astype(np.uint8)
    A, B = pc.matrix(a), pc.matrix(b)
    ea, eb = a.astype(np.int64), b.astype(np.int64)
    for got, want in ((A - B, ea - eb), (A + B, ea + eb), (A * B, ea * eb), (A.T - B, ea.T - eb),
                      (A - pc.matrix(b[:1]), ea - eb[:1])):
        assert np.array_equal(np.asarray(got), want) and np.asarray(got).dtype.itemsize >= 2
    t = np.triu(rng.integers(-128, 127, (40, 40))).astype(np.int8)
    T2 = pc.TriangularMatrix(40, dtype="int8", has_diagonal=True)
    for i, j in zip(*np.nonzero(t)):
        T2[i, j] = int(t[i, j])
    for got, want in ((T2 * T2, t.astype(np.int64) ** 2), (T2 + T2.T, t.astype(np.int64) + t.T)):
        assert np.array_equal(np.asarray(got), want)
    v = pc.vector(rng.integers(0, 255, 600_001).astype(np.uint8))
    w = pc.vector(rng.integers(0, 255, 600_001).astype(np.uint8))
    assert np.array_equal(np.asarray(v - w), np.asarray(v).astype(np.int64) - np.asarray(w).astype(np.int64))
    # Real conj: the same values, no flag; complex conj still conjugates.
    x = rng.random(1000) < 0.5
    X = pc.vector(x)
    assert np.array_equal(np.asarray(X.conj()), x)
    R = pc.matrix(rng.random((5, 5)))
    assert np.array_equal(np.asarray(R.H), np.asarray(R).T) and np.array_equal(np.asarray(R.conj()), np.asarray(R))
    C = pc.matrix(rng.random((5, 5)) + 1j * rng.random((5, 5)))
    assert np.array_equal(np.asarray(C.conj()), np.asarray(C).conj())
    assert np.array_equal(np.asarray(C.H), np.asarray(C).conj().T)


def test_cast_view_scalar_ops_read_the_bits():
    # + / - on a cast view k * C (BitScaledMatrix) materialized the int32 triangle
    # first ((C * 2) + 1 took 24 ms at n = 4000, C + 1 8); the typed kernel reads the view from the
    # bits. Values against NumPy for the cast views and their diagonal shifts.
    rng = np.random.default_rng(11)
    n = 150
    c = np.triu(rng.random((n, n)) < 0.3, 1)
    C = pc.causal_matrix(c)
    ci = c.astype(np.int64)
    eye = np.eye(n, dtype=np.int64)
    cases = (
        (lambda: (C * 2) + 1, ci * 2 + 1), (lambda: (C * 2) - 3, ci * 2 - 3), (lambda: 5 - (C * 2), 5 - ci * 2),
        (lambda: (C * 0.5) + 1, c * 0.5 + 1), (lambda: (C * -3) + 7, ci * -3 + 7),
        (lambda: ((C + pc.identity(n, dtype="int32")) * 2) + 1, (ci + eye) * 2 + 1),
        (lambda: (C.T * 2) + 1, ci.T * 2 + 1),
    )
    for f, want in cases:
        assert np.array_equal(np.asarray(f()), want)


@pytest.mark.parametrize("dt", ["float32", "float64", "complex64", "complex128", "int32"])
def test_packed_matvec_one_fused_pass_for_every_layout(dt):
    # The packed matrix-vector kernel has one pass for every stored layout (the
    # symmetric family gathers and scatters, an upper triangle gathers, a transposed one scatters
    # with its diagonal), four rows at a time with an AVX2 copy of the inner loop. Triangles took
    # a BLAS dot per row and a separate scatter (complex M.T @ v 0.14x NumPy at n = 1024). Sizes
    # at and off the four-row groups, strict and non-strict triangles, against NumPy.
    from tests.atlas import atlas as A

    old = A.N
    try:
        for n in (3, 4, 9, 66):
            A.N = n
            for st in ("triangular", "strict_triangular", "symmetric", "antisymmetric", "hermitian"):
                try:
                    X = A.build(st, dt, A.reference(st, dt, 3), 3)
                except A.Unavailable:  # (hermitian: complex dtypes only)
                    continue
                x = np.asarray(X).astype(np.complex128)
                v = np.random.default_rng(n).integers(-3, 4, n).astype(np.asarray(X).dtype)
                V = pc.vector(v)
                vv = v.astype(np.complex128)
                tol = 1e-5 if dt in ("float32", "complex64") else 1e-12
                scale = max(np.max(np.abs(x)) * np.max(np.abs(vv)) * n, 1.0)
                for got, want in ((X @ V, x @ vv), (V @ X, vv @ x), (X.T @ V, x.T @ vv)):
                    assert np.max(np.abs(np.asarray(got) - want)) <= tol * scale, (st, n)
    finally:
        A.N = old


@pytest.mark.parametrize("dt", [np.complex64, np.complex128])
def test_conjugated_dense_operands_go_to_gemm(dt):
    # A conjugated dense complex operand of a product was written out first (conj(A)
    # @ conj(B) at n = 384 took 2.5x NumPy's time); zgemm / cgemm now take BLAS's conj op
    # (ConjNoTrans, ConjTrans) and the result carries conj(factor). Shapes, transposes, factors,
    # matrix-vector shapes, against NumPy.
    rng = np.random.default_rng(16)
    tol = 1e-4 if dt == np.complex64 else 1e-10
    for (m, k, n) in ((40, 30, 20), (5, 7, 3), (7, 1, 9), (1, 50, 1), (50, 50, 1)):
        a = (rng.random((m, k)) + 1j * rng.random((m, k))).astype(dt)
        b = (rng.random((k, n)) + 1j * rng.random((k, n))).astype(dt)
        A, B = pc.matrix(a), pc.matrix(b)
        At, Bt = pc.matrix(a.T.copy()).T, pc.matrix(b.T.copy()).T
        cases = ((A.conj(), B, a.conj(), b), (A, B.conj(), a, b.conj()),
                 (A.conj(), B.conj(), a.conj(), b.conj()), (At.conj(), B, a.conj(), b),
                 (A.conj() * (2 - 1j), Bt.conj() * 3, a.conj() * (2 - 1j), b.conj() * 3),
                 (pc.matrix(a.conj().T.copy()).H, B, a, b))
        for X, Y, x, y in cases:
            want = x.astype(np.complex128) @ y.astype(np.complex128)
            np.testing.assert_allclose(np.asarray(X @ Y), want, rtol=tol, atol=tol * k)


@pytest.mark.parametrize("dt", ["uint8", "int8", "uint16", "uint32"])
def test_widened_scalar_ops_of_a_transposed_operand(dt):
    # A.T op k (and -A.T) widening to a larger integer dtype is (A op k).T, computed
    # over the storage in order and returned transposed (it took the widened copy: -A.T of uint8
    # at n = 1024 2.6 ms, NumPy 0.05). Values and dtypes against the exact integers.
    rng = np.random.default_rng(20)
    info = np.iinfo(dt)
    a = rng.integers(info.min, int(info.max) + 1, (37, 23), dtype=np.int64)
    A = pc.matrix(a.astype(dt))
    at = a.T
    for got, want in ((-A.T, -at), (3 - A.T, 3 - at), (A.T + 300, at + 300), (A.T - 300, at - 300),
                      (A.T * 1000, at * 1000)):
        g = np.asarray(got)
        assert g.shape == want.shape
        np.testing.assert_array_equal(g.astype(np.int64), want)
        lo, hi = np.iinfo(g.dtype).min, np.iinfo(g.dtype).max
        assert lo <= want.min() and want.max() <= hi  # no wrapping


@pytest.mark.parametrize("n", [70, 1100, 2051])
def test_bit_matvec_byte_tables(n):
    # Bit matrices (causal triangles, dense bool) times a vector and vector times
    # them use byte tables above ~5% set bits (a 256-entry subset-sum table per 8 columns for
    # C @ v; per-byte buckets per 64-column chunk for v @ C): C @ v and v @ C at n = 8000 about
    # 1.8x NumPy's float32 gemv. Exact for integer vectors, every layout, sizes not multiples of 8.
    rng = np.random.default_rng(26)
    for dens in (0.02, 0.2, 0.7):
        c = rng.random((n, n)) < dens
        xi = rng.integers(-50, 50, n)
        xf = rng.standard_normal(n)
        for strict in (True, False):
            t = np.triu(c, 1 if strict else 0)
            C = pc._native._pack_as(pc.matrix(t, dtype="bool"), "triangular", not strict)
            for M, m in ((C, t), (C.T, t.T), (pc.matrix(c, dtype="bool"), c)):
                mi = m.astype(np.int64)
                np.testing.assert_array_equal(np.asarray(M @ pc.vector(xi)), mi @ xi)
                np.testing.assert_array_equal(np.asarray(pc.vector(xi) @ M), xi @ mi)
                np.testing.assert_allclose(np.asarray(M @ pc.vector(xf)), m.astype(float) @ xf, rtol=1e-12, atol=1e-9)
                np.testing.assert_allclose(np.asarray(pc.vector(xf) @ M), xf @ m.astype(float), rtol=1e-12, atol=1e-9)


@pytest.mark.parametrize("n", [1, 63, 64, 65, 130, 517])
def test_bit_gram_products_and_word_ranges(n):
    # M @ M.T and M.T @ M of one stored bit matrix compute the symmetric half over one
    # set of packed rows (C @ C.T at n = 4000 95 -> 37 ms), and every bit x bit product reads only
    # the overlap of the two rows' set-word ranges. Exact against NumPy, square and not.
    rng = np.random.default_rng(28)
    c = rng.random((n, n)) < 0.3
    for strict in (True, False):
        t = np.triu(c, 1 if strict else 0)
        C = pc._native._pack_as(pc.matrix(t, dtype="bool"), "triangular", not strict)
        ti = t.astype(np.int64)
        np.testing.assert_array_equal(np.asarray(C.T @ C), ti.T @ ti)
        np.testing.assert_array_equal(np.asarray(C @ C.T), ti @ ti.T)
    for shape in ((n, n + 37), (n + 70, max(n - 1, 1))):
        r = rng.random(shape) < 0.4
        R = pc.matrix(r, dtype="bool")
        ri = r.astype(np.int64)
        np.testing.assert_array_equal(np.asarray(R @ R.T), ri @ ri.T)
        np.testing.assert_array_equal(np.asarray(R.T @ R), ri.T @ ri)
        S = pc.matrix(rng.random(shape[::-1]) < 0.4, dtype="bool")
        np.testing.assert_array_equal(np.asarray(R @ S), ri @ np.asarray(S).astype(np.int64))


@pytest.mark.parametrize("dt", ["float32", "float64"])
def test_scaled_symmetric_product_operands(dt):
    # A symmetric-family product operand with a real factor is written out from its
    # stored values with the factor kept for the kernel to fold (as a dense operand's); one
    # operand used twice is written out once ((2.5 S) @ (2.5 S) float32 at n = 384 1.1 ms).
    rng = np.random.default_rng(38)
    n = 120
    a = rng.standard_normal((n, n))
    s = np.triu(a) + np.triu(a, 1).T
    k = np.triu(a, 1) - np.triu(a, 1).T
    S = pc.SymmetricMatrix(n, dtype=dt)
    pc._native._debug_fill(S, s.astype(np.complex128))
    K = pc.AntiSymmetricMatrix(n, dtype=dt)
    pc._native._debug_fill(K, k.astype(np.complex128))
    M = pc.matrix(a.astype(dt))
    tol = 1e-4 if dt == "float32" else 1e-10
    for X, x in ((S * 2.5, s * 2.5), (K * -1.5, k * -1.5), (K.T * 3, k.T * 3)):
        for P, Q, p, q in ((X, X, x, x), (X, M, x, a), (M, X, a, x)):
            got = P @ Q
            np.testing.assert_allclose(np.asarray(got), p @ q, rtol=tol, atol=tol * n)
            assert got.dtype == dt
    want = np.linalg.matrix_power(s * 2.5, 3)
    got = np.asarray(pc.matrix_power(S * 2.5, 3))
    np.testing.assert_allclose(got, want, rtol=tol * 10, atol=tol * 10 * np.abs(want).max())


def test_structural_zeros_are_zero_under_infinite_and_nan_views():
    # Maintainer decision: 0 times anything is 0 for a structural zero (an unstored
    # element). Export, M[i, j], comparisons, the row reader, sums and diagonals agreed only for
    # finite factors (export / M[i, j] / compare gave nan for 0 * inf, the row reader 0).
    n = 4
    D = pc.DiagonalMatrix(n, dtype="float64")
    for i in range(n):
        D[i, i] = i + 1.0
    T = pc.TriangularMatrix(n, dtype="float64", has_diagonal=True)
    S = pc.TriangularMatrix(n, dtype="float64", has_diagonal=False)
    for i in range(n):
        for j in range(i, n):
            T[i, j] = 1.0
            if j > i:
                S[i, j] = -2.0
    I = pc.IdentityMatrix(n, dtype="float64")
    lower = np.tril(np.ones((n, n), bool), -1)
    off = ~np.eye(n, dtype=bool)
    not_strict_upper = ~np.triu(np.ones((n, n), bool), 1)
    cases = ((D, off), (I, off), (T, lower), (S, not_strict_upper), (T.T, lower.T), (S.T, not_strict_upper.T))
    for M, structural in cases:
        stored = np.asarray(M)
        for f in (np.inf, -np.inf, np.nan):
            X = M * f
            exp = np.asarray(X)
            with np.errstate(invalid="ignore"):
                want = np.where(structural, 0.0, stored * f)
            np.testing.assert_array_equal(exp, want)
            np.testing.assert_array_equal([X[1, 0], X[0, 1]], [want[1, 0], want[0, 1]])
            np.testing.assert_array_equal(np.asarray(X == 0), want == 0)
            np.testing.assert_array_equal(np.asarray(X + 0), want)
            np.testing.assert_array_equal(np.asarray(pc.diagonal(X, 1)), np.diagonal(want, 1))
            np.testing.assert_array_equal(np.asarray(pc.diagonal(X, -1)), np.diagonal(want, -1))
            s, ws = float(pc.sum(X)), float(np.sum(want))
            assert s == ws or (np.isnan(s) and np.isnan(ws))
    # A negative finite factor: +0.0 too (a structural zero is +0.0 under every view).
    X = D * -2.5
    assert not np.signbit(np.asarray(X)[0, 1])


def test_closure_against_a_scalar_by_bit_words():
    # C +- C^T (any cells, a real factor) compared with a scalar is computed from C's
    # and C^T's bit words (each value is one of `one`, `zero`, their mirrors, the diagonal).
    rng = np.random.default_rng(65)
    for n in (1, 2, 63, 64, 65, 130):
        up = np.triu(rng.random((n, n)) < 0.4, 1)
        C = pc.causal_matrix(up)
        c = up.astype(np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cases = [(C + C.T, c + c.T), (C - C.T, c - c.T), ((C + C.T) * 2.5, 2.5 * (c + c.T)),
                     ((C - C.T) * -0.5, -0.5 * (c - c.T)), ((C + C.T) * 3, 3 * (c + c.T))]
        for X, x in cases:
            for k in (-1, 0, 0.5, 1, 2.5, 3):
                for got, want in ((X >= k, x >= k), (X > k, x > k), (X == k, x == k), (X != k, x != k),
                                  (X < k, x < k), (X <= k, x <= k)):
                    np.testing.assert_array_equal(np.asarray(got), want)


def test_cast_views_over_causal_bits_pair_by_table():
    # K * C op m * D (and with a bit triangle) picks each stored cell from a
    # four-value table by the two bits (both were packed to float64 triangles first).
    rng = np.random.default_rng(66)
    for n in (1, 5, 70, 200):
        a = np.triu(rng.random((n, n)) < 0.4, 1)
        b = np.triu(rng.random((n, n)) < 0.4, 1)
        C, D = pc.causal_matrix(a), pc.causal_matrix(b)
        ca, cb = a.astype(np.float64), b.astype(np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cases = [((C * 2.5) + (D * 2.5), 2.5 * ca + 2.5 * cb), ((C * 0.1) - (D * 0.3), 0.1 * ca - 0.3 * cb),
                     ((C * 2.5) * (D * -1.5), (2.5 * ca) * (-1.5 * cb)), ((C * 0.5) + D, 0.5 * ca + cb),
                     ((C * 3) + (D * 5), 3 * ca + 5 * cb)]
            for X, x in cases:
                np.testing.assert_array_equal(np.asarray(X), x)


def test_symmetric_division_stays_symmetric():
    # S / S' is symmetric, nan where both are zero included (it was computed dense);
    # closures C + C^T over bits too. K / K' of antisymmetric matrices stays dense: (-a) / 0 is
    # -(a / 0) where the zero has no sign.
    rng = np.random.default_rng(68)
    n = 50
    a = rng.integers(-5, 6, (n, n)).astype(np.int8)
    b = rng.integers(-5, 6, (n, n)).astype(np.int8)
    s1, s2 = np.triu(a) + np.triu(a, 1).T, np.triu(b) + np.triu(b, 1).T
    k1, k2 = np.triu(a, 1) - np.triu(a, 1).T, np.triu(b, 1) - np.triu(b, 1).T
    S1, S2 = (pc._native._pack_as(pc.matrix(x), "symmetric", False) for x in (s1, s2))
    K1, K2 = (pc._native._pack_as(pc.matrix(x), "antisymmetric", False) for x in (k1, k2))
    up = np.triu(rng.random((n, n)) < 0.5, 1)
    C = pc.causal_matrix(up)
    c = up.astype(np.int8)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        np.testing.assert_allclose(np.asarray(K1 / K2), (k1 / k2).astype(np.float32), rtol=1e-6, equal_nan=True)
        for X, x in ((S1 / S2, s1 / s2), ((C + C.T) / (C + C.T), (c + c.T) / (c + c.T)),
                     (S1.astype("float64") / S2.astype("float64"), s1.astype(np.float64) / s2)):
            assert type(X).__name__ == "SymmetricMatrix"
            np.testing.assert_allclose(np.asarray(X), x.astype(np.asarray(X).dtype), rtol=1e-6, equal_nan=True)
        assert type(S1 / K2).__name__ == "DenseMatrix"  # s / 0 on the diagonal: not antisymmetric


def test_closure_written_out_dense_from_the_bits():
    # A closure C +- C^T converted to a dense float result reads C's and C^T's bits
    # (the map family along its bit runs; the generic element reader before). Integer and float
    # cells, factors, both signs, sizes off the 64-bit grid.
    rng = np.random.default_rng(70)
    for n in (1, 2, 63, 65, 130):
        up = np.triu(rng.random((n, n)) < 0.4, 1)
        C = pc.causal_matrix(up)
        c = up.astype(np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cases = [(C + C.T, c + c.T), (C - C.T, c - c.T), ((C - C.T) * 0.5, 0.5 * (c - c.T)),
                     ((C + C.T) * -2.5, -2.5 * (c + c.T)), ((C - C.T) * 3, 3 * (c - c.T))]
        for X, x in cases:
            for dt in ("float64", "float32"):
                np.testing.assert_array_equal(np.asarray(pc._native._cast(X, dt)), x.astype(dt))


@requires_lazy
def test_materialize_computes_a_pending_product():
    # pc.materialize returned a deferred product (C @ C, A @ B) still pending: its docstring
    # promises a stored result, and a benchmark that forced C @ C with it timed nothing.
    C = pc.causal_matrix(300, seed=3)
    P = C @ C
    assert P._pending
    M = pc.materialize(P)
    assert not M._pending and not M.is_lazy
    Cn = to_np(C).astype(np.int64)
    np.testing.assert_array_equal(to_np(M), Cn @ Cn)
    A = pc.matrix(np.arange(300 * 300, dtype=np.float64).reshape(300, 300) / 1e4)
    Q = pc.materialize(A @ A)
    assert not Q._pending
    np.testing.assert_allclose(to_np(Q), to_np(A) @ to_np(A))


@pytest.mark.parametrize("dtype", ["int32", "float32", "float64", "complex64", "complex128"])
def test_astype_of_a_bit_view_keeps_the_structure(dtype):
    # (C - C.T).astype("complex64") came back dense: the complex64 Pauli-Jordan matrix took
    # twice the memory of the complex128 one built as 0.5j * (C - C.T).
    C = pc.causal_matrix(200, seed=4)
    for view, cls in ((C - C.T, pc.AntiSymmetricMatrix), (C + C.T, pc.SymmetricMatrix),
                      (0.5 * (C - C.T), pc.AntiSymmetricMatrix), (2 * C, pc.TriangularMatrix)):
        out = view.astype(dtype)
        assert isinstance(out, cls) and str(out.dtype) == dtype
        np.testing.assert_array_equal(to_np(out), to_np(view).astype(to_np(out).dtype))


@pytest.mark.parametrize("n", [1, 2, 31, 32, 33, 65, 130, 400])
@pytest.mark.parametrize("cls", ["triangular", "strict", "symmetric", "antisymmetric", "hermitian", "skew_hermitian"])
def test_packed_matrices_written_out_dense_by_tiles(cls, n):
    # A packed class written out dense (export, write_out, a structured matmul operand) went
    # through the scalar kernel's row reader, which gathered each mirrored element from its own
    # packed row (a 384 float32 symmetric 85 us, NumPy's copy 14); it is now copied by rows and
    # 32 x 32 tiles, in parallel from 2 MiB (n = 400 complex128). Every class, orientation and
    # tile edge; the mirror's signed zeros (IEEE negation).
    rng = np.random.default_rng(n)
    dtypes = ("int8", "int64", "float32", "float64", "complex64", "complex128", "float16")
    for dtype in dtypes if n < 400 else ("float64", "complex128"):
        np_dt = to_np(pc.vector([0], dtype=dtype)).dtype
        cplx = np_dt.kind == "c"
        if cls in ("hermitian", "skew_hermitian") and not cplx:
            continue
        a = rng.integers(-4, 5, (n, n)).astype(np_dt)
        if cplx:
            a = a + 1j * rng.integers(-4, 5, (n, n)).astype(np_dt)
        a[rng.random((n, n)) < 0.2] = 0
        if cls in ("triangular", "strict"):
            ref = np.triu(a, 0 if cls == "triangular" else 1)
            m = pc.TriangularMatrix(n, dtype=dtype, has_diagonal=cls == "triangular")
        else:
            d = np.diag(a)
            u = np.triu(a, 1)
            if cls == "symmetric":
                d, mirror = d, lambda x: x
            elif cls == "antisymmetric":
                d, mirror = np.zeros_like(d), np.negative
            elif cls == "hermitian":
                d, mirror = d.real.astype(np_dt), np.conj
            else:
                d, mirror = (1j * d.imag).astype(np_dt), lambda x: np.negative(np.conj(x))
            ref = mirror(u.T).astype(np_dt)  # the stored mirrored by placement: -0 below a stored 0
            ref[np.triu_indices(n, 1)] = u[np.triu_indices(n, 1)]
            ref[np.diag_indices(n)] = d
            m = {"symmetric": pc.SymmetricMatrix, "antisymmetric": pc.AntiSymmetricMatrix,
                 "hermitian": pc.HermitianMatrix, "skew_hermitian": pc.SkewHermitianMatrix}[cls](n, dtype=dtype)
        if n < 400:
            for i in range(n):
                for j in range(i + (cls in ("strict", "antisymmetric")), n):
                    if ref[i, j]:
                        m[i, j] = ref[i, j].item()
        else:
            pc._native._debug_fill(m, ref.astype(np.complex128))
        for view, want in ((m, ref), (m.T, ref.T)):
            got = to_np(view)
            np.testing.assert_array_equal(got, want.astype(got.dtype))
            if np_dt.kind == "f":
                assert np.array_equal(np.signbit(got), np.signbit(want.astype(got.dtype))), (dtype, cls)


@pytest.mark.parametrize("cls", ["triangular", "strict", "symmetric", "antisymmetric", "hermitian", "skew_hermitian"])
def test_matmul_of_scaled_and_conjugated_packed_operands(cls):
    # A packed matmul operand with a factor or conjugated is written out from its stored values
    # and keeps the factor and the conjugation as the dense operand's (the kernel folds them);
    # they were applied element by element (complex64 conj(T) @ conj(T) at n = 384 2.1 ms,
    # NumPy 1.0). Real and complex factors, conjugation, transposition, against NumPy.
    n = 70
    rng = np.random.default_rng(len(cls))
    for dtype in ("float32", "float64", "complex64", "complex128"):
        cplx = dtype.startswith("complex")
        if cls in ("hermitian", "skew_hermitian") and not cplx:
            continue
        mats = []
        for seed in (0, 1):
            m = {"triangular": lambda: pc.TriangularMatrix(n, dtype=dtype, has_diagonal=True),
                 "strict": lambda: pc.TriangularMatrix(n, dtype=dtype, has_diagonal=False),
                 "symmetric": lambda: pc.SymmetricMatrix(n, dtype=dtype),
                 "antisymmetric": lambda: pc.AntiSymmetricMatrix(n, dtype=dtype),
                 "hermitian": lambda: pc.HermitianMatrix(n, dtype=dtype),
                 "skew_hermitian": lambda: pc.SkewHermitianMatrix(n, dtype=dtype)}[cls]()
            a = np.asarray(rng.integers(-3, 4, (n, n)) + (1j * rng.integers(-3, 4, (n, n)) if cplx else 0),
                           dtype=np.complex128)
            if cls == "hermitian":
                a[np.diag_indices(n)] = a.diagonal().real
            elif cls == "skew_hermitian":
                a[np.diag_indices(n)] = 1j * a.diagonal().imag
            pc._native._debug_fill(m, a)
            mats.append(m)
        x, y = mats
        factors = (2.5, -0.5) + (((2 - 1j), 1j) if cplx else ())
        views = [(x * factors[0], y * factors[1]), (x.T * factors[1], y), (x, y.T * factors[0])]
        if cplx:
            views += [(x.conj(), y.conj()), (x.conj() * factors[2], y * factors[3]),
                      (x.T.conj() * factors[3], y.conj().T)]
        for p, q in views:
            got = to_np(p @ q)
            want = to_np(p) @ to_np(q)
            tol = 1e-4 if dtype in ("float32", "complex64") else 1e-12
            np.testing.assert_allclose(got, want, rtol=tol, atol=tol * np.abs(want).max(), err_msg=f"{dtype} {cls}")


def test_division_of_transposed_triangles_is_the_transposed_quotient():
    # A.T / B.T of two triangles (or a triangle and a dense matrix) is (A / B).T: computed in the
    # storage's orientation and viewed transposed, as for dense pairs (it read the column-stored
    # triangles row by row: float32 at n = 1024 1.35 ms, A / B 0.32). The quotient is dense
    # (0 / 0 is nan in the empty part), with NumPy's values, nan and signed zeros included (integer
    # operands: the dense route's, whose float dtype is PyCauset's).
    rng = np.random.default_rng(73)
    n = 70
    for dtype in ("float32", "float64", "int16"):
        np_dt = to_np(pc.vector([0], dtype=dtype)).dtype
        for da, db in ((True, True), (False, True), (True, False)):
            a = np.triu(rng.integers(-4, 5, (n, n)), 0 if da else 1).astype(np_dt)
            b = np.triu(rng.integers(-4, 5, (n, n)), 0 if db else 1).astype(np_dt)
            A = pc.TriangularMatrix(n, dtype=dtype, has_diagonal=da)
            B = pc.TriangularMatrix(n, dtype=dtype, has_diagonal=db)
            pc._native._debug_fill(A, a.astype(np.complex128))
            pc._native._debug_fill(B, b.astype(np.complex128))
            D = pc.matrix(b)
            for x, y, wx, wy in ((A.T, B.T, a.T, b.T), (A.T * 2.5, B.T, a.T * 2.5, b.T), (A.T, D.T, a.T, b.T),
                                 (D.T, A.T, b.T, a.T)):
                with np.errstate(all="ignore"):
                    want = wx / wy
                if dtype == "int16":  # PyCauset's integer quotient dtype: the dense route's
                    want = to_np(pc.matrix(np.ascontiguousarray(wx)) / pc.matrix(np.ascontiguousarray(wy)))
                got = to_np(x / y)
                assert got.dtype == want.dtype, (dtype, got.dtype, want.dtype)
                np.testing.assert_array_equal(got, want, err_msg=f"{dtype} {da} {db}")
                assert np.array_equal(np.signbit(got), np.signbit(want)), (dtype, da, db)


def test_scalar_ops_of_real_symmetric_family_views_run_over_spans():
    # A scalar op of a real or integer symmetric / antisymmetric matrix under a view (a factor,
    # `.T` of an antisymmetric one) runs over the stored rows through the span loop, which applies
    # the factor as the typed reader does (an op switch per element did not vectorize: int8 -K.T
    # at n = 1024 0.24 ms, -K 0.05). Values and dtype equal the dense route's (the view's values
    # written out, then the op); the structure is kept.
    n = 75
    rng = np.random.default_rng(23)
    # (Factors of powers of two: a factor times a float view composes the two factors, one rounding,
    # where the dense route rounds twice.)
    ops = (operator.neg, lambda v: v + 3, lambda v: 2 - v, lambda v: v * 2, lambda v: v * -4, lambda v: v / 4)
    for dtype in ("int8", "int16", "int32", "float32", "float64"):
        for cls in (pc.SymmetricMatrix, pc.AntiSymmetricMatrix):
            a = rng.integers(-100, 100, (n, n)).astype(np.float64)
            if dtype.startswith("float"):
                a = a + rng.standard_normal((n, n))
            m = cls(n, dtype=dtype)
            pc._native._debug_fill(m, a.astype(np.complex128))
            views = (m.T, m * 3, m * -1, m.T * 2) if dtype.startswith("int") else (m.T, m * 2.5, m * -1, m.T * -0.5)
            for v in views:
                x = to_np(v)
                d = pc.matrix(x)
                for k, op in enumerate(ops):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        r, w = op(v), op(d)
                    got, want = to_np(r), to_np(w)
                    assert got.dtype == want.dtype, (dtype, cls.__name__, k, got.dtype, want.dtype)
                    np.testing.assert_array_equal(got, want, err_msg=f"{dtype} {cls.__name__} op {k}")
                    if k != 5 and not (cls is pc.AntiSymmetricMatrix and k in (1, 2)):  # + / - k: not antisymmetric
                        assert type(r).__name__ == cls.__name__, (dtype, cls.__name__, k, type(r).__name__)


@pytest.mark.parametrize("dtype", ["int8", "int16", "int32", "int64"])
def test_antisymmetric_refuses_the_value_without_a_negative(dtype):
    # The most negative integer has no negative in its dtype. An antisymmetric matrix stored
    # it, and the mirrored element was -128 in an export, +128 in A - 1 and absent from max().
    low = int(np.iinfo(dtype).min)
    a = pc.AntiSymmetricMatrix(3, dtype=dtype)
    with pytest.raises(OverflowError):
        a[0, 1] = low
    with pytest.raises(OverflowError):
        a[2, 0] = low
    a[0, 1] = low + 1
    assert to_np(a)[1, 0] == -(low + 1) and to_np(a)[0, 1] == low + 1


@pytest.mark.parametrize("dtype", ["int8", "int16", "int32", "int64"])
def test_antisymmetric_constructor_refuses_the_value_without_a_negative(dtype):
    # pc.antisymmetric(array) stored the dtype's most negative value (NumPy's wrapping -A finds
    # [[0, -128], [-128, 0]] antisymmetric in int8), which an element write refuses: the
    # mirrored element read -128 in an export and +128 in A - 1.
    low = np.iinfo(dtype).min
    a = np.array([[0, 1, low], [-1, 0, 2], [low, -2, 0]], dtype=dtype)
    for x in (a, pc.matrix(a)):
        with pytest.raises(OverflowError):
            pc.antisymmetric(x)
    b = a.copy()
    b[0, 2], b[2, 0] = low + 1, -(low + 1)
    np.testing.assert_array_equal(to_np(pc.antisymmetric(b)), b)


@pytest.mark.parametrize("dt", ["float16", "complex64", "complex128"])
def test_copy_and_astype_of_a_view_of_a_packed_class_keep_the_class(dt):
    # convert(Keep::Structure), behind copy(), materialize() and astype(), wrote the complex and
    # half-precision views of the packed classes out dense (2 * D of a complex diagonal, T.T of a
    # float16 triangle, every view of a Hermitian matrix).
    D = pc.diag(pc.vector(np.array([1, 2, 3]))).astype(dt)
    T = pc.TriangularMatrix(3, dtype=dt)
    T[0, 1], T[1, 2] = 1, 3
    S = pc.SymmetricMatrix(3, dtype=dt)
    S[0, 1] = 1
    A = pc.AntiSymmetricMatrix(3, dtype=dt)
    A[0, 1] = 1
    mats = [D, T, S, A]
    if dt.startswith("complex"):
        H = pc.HermitianMatrix(3, dtype=dt)
        H[0, 1] = 1 + 1j
        mats.append(H)
    for X in mats:
        for Y in (2 * X, X.T, X.conj(), -X):
            for c in (Y.copy(), pc.materialize(Y), Y.astype(dt)):
                assert type(c) is type(Y) and str(c.dtype) == dt
                assert to_np(c).tolist() == to_np(Y).tolist()
    if dt.startswith("complex"):
        Y = 2 * D
        for other in ("complex64", "complex128"):
            c = Y.astype(other)
            assert type(c) is type(Y) and str(c.dtype) == other


def test_materialize_of_a_vector():
    # pc.materialize's page takes a matrix or a vector; a vector raised pybind's "incompatible
    # function arguments".
    x = np.array([1.0, 2.0, 3.0])
    v = pc.vector(x)
    w = pc.materialize(2 * v)
    assert type(w) is type(v) and w.scalar == 1 and to_np(w).tolist() == (2 * x).tolist()
    assert to_np(pc.materialize((2 * v).T)).tolist() == (2 * x).tolist()
    assert pc.materialize(v) is v


@pytest.mark.parametrize("dt", ["float16", "float32", "complex64"])
@pytest.mark.parametrize("s", [1.3, -0.7, 1.3 + 0.4j])
def test_a_scaled_single_precision_view_has_one_value_by_every_route(dt, s):
    # The value of a lazily scaled
    # float16 / float32 / complex64 matrix is the product rounded to the matrix's precision, as
    # export and the eager result give it. Element reads, rows, max / min, comparisons and a cast
    # to a wider dtype used the unrounded double product.
    rng = np.random.default_rng(38)
    a = (rng.random((5, 5)) * 4 - 2).astype(dt)
    if dt == "complex64":
        a = (a + 1j * (rng.random((5, 5)) * 4 - 2)).astype(dt)
    want = a.astype(np.complex128) * s
    single = np.complex64 if (np.iscomplexobj(a) or isinstance(s, complex)) else np.dtype(dt)
    if dt in ("float16", "float32") and isinstance(s, complex):
        # A complex product of float16 / float32 data: NumPy's own value, in complex64 (catalog 305).
        want = (a * s).astype(np.complex128)
    elif not isinstance(s, complex) and dt != "complex64":
        want = (a.astype(np.float64) * s).astype(dt).astype(np.float64)  # the real product, rounded
    else:
        want = want.astype(single).astype(np.complex128)
    M = pc.matrix(a) * s
    np.testing.assert_array_equal(to_np(M).astype(want.dtype), want)  # export (already rounded)
    for i in range(5):
        np.testing.assert_array_equal(np.asarray(to_np(M[i])).astype(want.dtype), want[i])
        for j in range(5):
            assert complex(M[i, j]) == complex(want[i, j])
    np.testing.assert_array_equal(to_np(M.astype("complex128" if np.iscomplexobj(want) else "float64")), want)
    if not np.iscomplexobj(want):
        assert float(M.max()) == want.max() and float(M.min()) == want.min()
        t = float(want[2, 3])
        np.testing.assert_array_equal(to_np(M >= t), want >= t)
        np.testing.assert_array_equal(to_np(M < t), want < t)


def test_read_only_properties_name_themselves():
    """Assigning to A.T, A.shape or A.dtype said "property '' of ... has no setter"."""
    A = pc.matrix([[1.0]])
    for name in ("T", "H", "shape", "dtype"):
        with pytest.raises(AttributeError) as e:
            setattr(A, name, 1)
        if sys.version_info >= (3, 13):
            assert f"'{name}'" in str(e.value)


def test_transpose_takes_numpys_axes():
    # M.transpose(1, 0), np.moveaxis and np.rollaxis gave a raw signature dump.
    A = np.arange(6.0).reshape(2, 3)
    M = pc.matrix(A)
    for f in (lambda X: X.transpose(), lambda X: X.transpose(1, 0), lambda X: X.transpose((1, 0)),
              lambda X: X.transpose(0, 1), lambda X: X.transpose(None), lambda X: X.transpose(-1, 0),
              lambda X: np.moveaxis(X, 0, 1), lambda X: np.rollaxis(X, 1), lambda X: np.transpose(X)):
        np.testing.assert_array_equal(np.asarray(f(M)), f(A))
    with pytest.raises(np.exceptions.AxisError):
        M.transpose(2, 0)
    with pytest.raises(ValueError):
        M.transpose(0, 0)
    with pytest.raises(ValueError):
        M.transpose(1)
    with pytest.raises(TypeError):
        M.transpose(1.0, 0)


def test_a_matrix_product_with_inf_or_nan_skips_structural_zeros_on_every_route():
    # catalog 192 (matrix-matrix products; R1.md §8: a structural zero times anything is 0, a stored
    # value follows NumPy): D @ X and X @ D with X dense, the bit kernels against a dense float
    # operand, triangular / antisymmetric @ dense and T @ T from n = 128 (the BLAS route) read the
    # structural zeros as stored 0 (0 * inf = nan); D @ v kept the rule.
    rng = np.random.default_rng(192)

    def filled(cls, n, dt, values, mask, **kw):
        M = cls(n, dtype=dt, **kw)
        for i, j in zip(*np.nonzero(~mask)):
            if cls is not pc.AntiSymmetricMatrix or i < j:
                M[int(i), int(j)] = values[i, j]
        return M

    def with_nonfinite(E, keep, count):
        E = E.copy()
        cells = np.argwhere(keep)
        for i, j in cells[rng.choice(len(cells), min(count, len(cells)), replace=False)]:
            E[i, j] = rng.choice([np.inf, -np.inf, np.nan])
        return E

    def expected(EA, SA, EB, SB):
        terms = EA[:, :, None] * EB[None, :, :]
        return np.where(SA[:, :, None] | SB[None, :, :], 0.0, terms).sum(axis=1)

    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for n in (5, 33, 130):
            upper = np.triu(np.ones((n, n), bool), 1)
            St, Sd, Sa = ~upper, ~np.eye(n, dtype=bool), np.eye(n, dtype=bool)
            ints = rng.integers(-2, 3, (n, n)).astype(float)
            C = pc.causal_matrix(np.triu(rng.random((n, n)) < 0.5, 1))
            for dt in ("float64", "float32", "float16"):
                T = filled(pc.TriangularMatrix, n, dt, with_nonfinite(ints, upper, 3), St)
                D = pc.diag(pc.vector(with_nonfinite(ints, np.eye(n, dtype=bool), 2).diagonal().astype(dt)))
                A = filled(pc.AntiSymmetricMatrix, n, dt, with_nonfinite(ints - ints.T, upper, 2), Sa)
                X = pc.matrix(with_nonfinite(ints, np.ones((n, n), bool), 4).astype(dt))
                Y = pc.matrix(ints.astype(dt))
                none = np.zeros((n, n), bool)
                cases = [(C, St, X, none), (X, none, C, St), (C.T, St.T, X, none),
                         (T, St, T, St), (T, St, X, none), (X, none, T, St), (T, St, Y, none),
                         (D, Sd, X, none), (X, none, D, Sd), (D, Sd, Y, none), (D, Sd, T, St),
                         (A, Sa, X, none), (X, none, A, Sa), (A, Sa, Y, none), (T.T, St.T, X, none)]
                # A non-finite value against the other's stored values only (catalog 596: not
                # scanned for): a dense float, a thin one (the packed kernel), a dense bool (whose
                # False entries the bit kernels skip: scanned).
                S = filled(pc.SymmetricMatrix, n, dt, with_nonfinite(ints + ints.T, upper, 2), St)
                B = pc.matrix(ints > 0)
                Y8 = pc.matrix(ints[:, :8].astype(dt)) if n >= 8 else Y
                cases += [(T, St, Y8, none[:, :Y8.shape[1]]), (T.T, St.T, Y8, none[:, :Y8.shape[1]]),
                          (S, none, Y8, none[:, :Y8.shape[1]]), (T, St, B, none), (D, Sd, B, none),
                          (A, Sa, B, none), (B, none, T, St)]
                for ci, (P, SP, Q, SQ) in enumerate(cases):
                    EP, EQ = np.asarray(P).astype(float), np.asarray(Q).astype(float)
                    np.testing.assert_allclose(np.asarray(P @ Q).astype(float), expected(EP, SP, EQ, SQ),
                                               rtol=1e-3, atol=1e-3, err_msg=f"{ci} {n} {dt} {type(P)} {type(Q)}")
                # NumPy's order: T @ (T @ T) (with inf the grouping matters), T @ T's zeros
                # structural where its class has them (float16 products are dense).
                ET = np.asarray(T).astype(float)
                T2 = expected(ET, St, ET, St)
                S2 = St if isinstance(T @ T, pc.TriangularMatrix) else none
                np.testing.assert_allclose(np.asarray(pc.matrix_power(T, 3)).astype(float), expected(ET, St, T2, S2),
                                           rtol=1e-3, atol=1e-3, err_msg=f"{n} {dt} matrix_power")


def test_a_complex_matrix_product_with_inf_or_nan_skips_structural_zeros_on_every_route():
    # R1.md §8 for complex results too: a structural zero times anything is 0 + 0j, a stored value
    # follows NumPy (its product of the two values, then the sum). Every complex route read the
    # structural zeros as stored 0 + 0j, so (0 + 0j) * inf made nan.
    rng = np.random.default_rng(228)

    def filled(cls, n, dt, values, mask):
        M = cls(n, dtype=dt)
        for i, j in zip(*np.nonzero(~mask)):
            if cls is not pc.AntiSymmetricMatrix or i < j:
                M[int(i), int(j)] = values[i, j]
        return M

    def with_nonfinite(E, keep, count):
        E = E.copy()
        cells = np.argwhere(keep)
        picks = [complex(np.inf, 0), complex(-np.inf, 1), complex(np.nan, 0), complex(2, np.inf), complex(1, np.nan)]
        for i, j in cells[rng.choice(len(cells), min(count, len(cells)), replace=False)]:
            E[i, j] = picks[rng.integers(len(picks))]
        return E

    def expected(EA, SA, EB, SB):
        terms = EA[:, :, None] * EB[None, :, :]
        return np.where(SA[:, :, None] | SB[None, :, :], 0.0, terms).sum(axis=1)

    def same(got, want, what):
        got, want = np.asarray(got).astype(complex), np.asarray(want).astype(complex)
        for part in (np.real, np.imag):
            g, w = part(got), part(want)
            assert np.array_equal(np.isnan(g), np.isnan(w)), what
            np.testing.assert_allclose(np.where(np.isnan(g), 0, g), np.where(np.isnan(w), 0, w), rtol=1e-3,
                                       atol=1e-3, err_msg=what)

    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for n in (5, 33, 130):
            upper = np.triu(np.ones((n, n), bool), 1)
            St, Sd, Sa = ~upper, ~np.eye(n, dtype=bool), np.eye(n, dtype=bool)
            ints = rng.integers(-2, 3, (n, n)) + 1j * rng.integers(-2, 3, (n, n))
            C = pc.causal_matrix(np.triu(rng.random((n, n)) < 0.5, 1))
            none = np.zeros((n, n), bool)
            for dt in ("complex128", "complex64"):
                T = filled(pc.TriangularMatrix, n, dt, with_nonfinite(ints, upper, 3), St)
                D = pc.diag(pc.vector(with_nonfinite(ints, np.eye(n, dtype=bool), 2).diagonal().astype(dt)))
                A = filled(pc.AntiSymmetricMatrix, n, dt, with_nonfinite(ints - ints.T, upper, 2), Sa)
                X = pc.matrix(with_nonfinite(ints, np.ones((n, n), bool), 4).astype(dt))
                Y = pc.matrix(ints.astype(dt))
                R = pc.matrix(np.where(rng.random((n, n)) < 0.1, np.inf, ints.real))  # a real operand
                Tr = filled(pc.TriangularMatrix, n, "float64", ints.real, St)
                cases = [(C, St, X, none), (X, none, C, St), (C.T, St.T, X, none), (T, St, T, St),
                         (T, St, X, none), (X, none, T, St), (T, St, Y, none), (D, Sd, X, none),
                         (X, none, D, Sd), (D, Sd, T, St), (A, Sa, X, none), (X, none, A, Sa),
                         (T.T, St.T, X, none), (T, St, R, none), (Tr, St, X, none)]
                for ci, (P, SP, Q, SQ) in enumerate(cases):
                    EP, EQ = np.asarray(P).astype(complex), np.asarray(Q).astype(complex)
                    same(P @ Q, expected(EP, SP, EQ, SQ), f"{n} {dt} {type(P).__name__} @ {type(Q).__name__}")


@pytest.mark.filterwarnings("ignore::pycauset.PyCausetDTypeWarning")
def test_structured_classes_cast_an_array_right_hand_side_as_dense_does():
    # The structured classes converted an array right-hand side element by
    # element (a complex array into a real class raised TypeError, uint8 from an int64 array
    # raised OverflowError); dense casts it as NumPy's astype (the real part with ComplexWarning,
    # wrapping). Python lists keep the element rules in both.
    import warnings

    def targets(dtype):
        return {
            "dense": pc.matrix(np.zeros((3, 3), dtype=dtype)),
            "symmetric": pc.SymmetricMatrix(3, dtype=dtype),
            "triangular": pc.TriangularMatrix(3, dtype=dtype, has_diagonal=True),
        }

    for name, M in targets("float64").items():
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            M[0, :] = np.array([1 + 2j, 2, 3])
        assert pc.to_numpy(M)[0].tolist() == [1.0, 2.0, 3.0], name
        assert any(issubclass(x.category, np.exceptions.ComplexWarning) for x in w), name
        with pytest.raises(TypeError):
            M[0, :] = [1 + 2j, 2, 3]
    for name, M in targets("uint8").items():
        M[0, :] = np.array([-1, 256, 7])
        assert pc.to_numpy(M)[0].tolist() == [255, 0, 7], name
        with pytest.raises(OverflowError):
            M[0, :] = [-1, 256, 7]
    D = pc.DiagonalMatrix(3)
    D[[0, 1], [0, 1]] = np.array([1 + 1j, 2 - 1j])
    assert pc.to_numpy(D).diagonal().tolist() == [1.0, 2.0, 0.0]


def test_a_dot_of_scaled_vectors_multiplies_each_viewed_value():
    # R1 9(c): defects in a scaled branch of the dense dot passed the suite: the branch was
    # unreachable (scaled vectors go through dot_views; removed). The views' dot multiplies the
    # viewed values (fa x)(fb y): integer values make every length exact (any order), one element
    # pins the product's rounding.
    rng = np.random.default_rng(0)
    for n in range(1, 14):
        x = rng.integers(-9, 10, n).astype(float)
        y = rng.integers(-9, 10, n).astype(float)
        assert pc.dot(2.0 * pc.vector(x), 3.0 * pc.vector(y)) == np.dot(2 * x, 3 * y), n
    for _ in range(200):
        x, y = rng.standard_normal(1), rng.standard_normal(1)
        assert pc.dot(0.1 * pc.vector(x), (1 / 3) * pc.vector(y)) == np.dot(0.1 * x, (1 / 3) * y)


def test_every_bit_result_keeps_its_padding_clear():
    # R1 9(c): two routes (a broadcast bit column, B == False) left the last word's padding set,
    # which every element reader masks and bits @ bits counts. Every route that makes a bool
    # matrix 70 wide: its values, its count, and its product with its transpose.
    rng = np.random.default_rng(5)
    n, m = 6, 70
    b = rng.random((n, m)) < 0.4
    c = rng.random((n, m)) < 0.4
    x = rng.standard_normal((n, m))
    i8 = rng.integers(-3, 4, (n, m)).astype(np.int8)
    B, Cm, X, I8 = pc.matrix(b), pc.matrix(c), pc.matrix(x), pc.matrix(i8)
    col = rng.random((n, 1)) < 0.5
    row = rng.random((1, m)) < 0.5
    cases = {
        "~B": (lambda: ~B, ~b),
        "B&C": (lambda: B & Cm, b & c),
        "B|C": (lambda: B | Cm, b | c),
        "B^C": (lambda: B ^ Cm, b ^ c),
        "B==C": (lambda: B == Cm, b == c),
        "B!=C": (lambda: B != Cm, b != c),
        "B<=C": (lambda: B <= Cm, b <= c),
        "B==F": (lambda: B == False, b == False),  # noqa: E712
        "B!=T": (lambda: B != True, b != True),  # noqa: E712
        "B<1": (lambda: B < 1, b < 1),
        "B>=0": (lambda: B >= 0, b >= 0),
        "B>-1": (lambda: B > -1, b > -1),
        "B<=2": (lambda: B <= 2, b <= 2),
        "X>0": (lambda: X > 0, x > 0),
        "X<=0": (lambda: X <= 0, x <= 0),
        "X==X": (lambda: X == X, x == x),
        "X!=0.5": (lambda: X != 0.5, x != 0.5),
        "I8>=-3": (lambda: I8 >= -3, i8 >= -3),
        "I8<9": (lambda: I8 < 9, i8 < 9),
        "-X<1e9": (lambda: -X < 1e9, -x < 1e9),
        "2*X>-1e9": (lambda: 2 * X > -1e9, 2 * x > -1e9),
        "B|col": (lambda: B | pc.matrix(col), b | col),
        "B^row": (lambda: B ^ pc.matrix(row), b ^ row),
        "B&~row": (lambda: B & ~pc.matrix(row), b & ~row),
        "col==B": (lambda: pc.matrix(col) == B, col == b),
        "X>col": (lambda: X > pc.matrix(col.astype(float)), x > col),
        "B|True": (lambda: B | True, b | True),
        "B^True": (lambda: B ^ True, b ^ True),
        "~B.T.T": (lambda: (~B).T.T, ~b),
        "astype": (lambda: X.astype("bool"), x.astype(bool)),
        "I8 astype": (lambda: (I8 * 0 + 1).astype("bool"), np.ones((n, m), bool)),
        "copy": (lambda: (~B).copy(), ~b),
        "slice": (lambda: (~pc.matrix(np.ones((n, m + 5), bool)))[:, :m] | True, np.ones((n, m), bool)),
        "ones": (lambda: pc.ones((n, m), dtype="bool"), np.ones((n, m), bool)),
        "full": (lambda: pc.matrix(np.ones((n, m), bool)) | B, np.ones((n, m), bool)),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, (f, want) in cases.items():
            got = f()
            assert got.dtype == "bool", name
            assert np.array_equal(np.asarray(got), want), name
            assert int(got.sum()) == int(want.sum()), name
            gram = np.asarray(got @ got.T)
            assert np.array_equal(gram, want.astype(np.int64) @ want.T.astype(np.int64)), name


def test_astype_of_a_plain_real_matrix_or_vector_is_one_typed_cast_loop():
    # Every real -> real / complex cast but integer -> integer read each element as a
    # complex double (int16 -> float32 at 90,000 elements 0.49 ms, NumPy 0.008; float16 -> float16
    # and a float16 vector's copy 0.8 ms, NumPy 0.005 tester A). One typed loop now,
    # with the general path's values.
    x = np.array([3806875178404.0, -5.0, 300.7, -3e9, -70000.5, np.nan, np.inf, -np.inf, 0.1, 1e19])
    with np.errstate(all="ignore"):
        for src in ("int16", "int64", "float16", "float32", "float64"):
            xs = x.astype(src)
            for dt in ("int8", "int16", "int32", "int64", "uint8", "uint16", "float16", "float32",
                       "float64", "complex64", "complex128"):
                for a in (pc.vector(xs), pc.matrix(xs[None])):
                    pc._native._debug_clear_kernel_trace()
                    got = np.asarray(a.astype(dt)).ravel()
                    assert pc._native._debug_last_kernel_trace() == "convert.map", (src, dt)
                    assert got.dtype == np.dtype(dt)
                    np.testing.assert_array_equal(got, xs.astype(dt), err_msg=f"{src} -> {dt}")
    pc._native._debug_clear_kernel_trace()
    pc.vector(np.array([0.5, -2.0], dtype=np.float16)).copy()
    assert pc._native._debug_last_kernel_trace() == "convert.map"


def test_broadcast_errors_name_a_vector_by_its_own_shape():
    """vector(6) + vector(5) said shapes (1,6) and (1,5), the 1 x n row the engine
    computes on; NumPy says (6,) (5,)."""
    a, b, m = pc.vector(np.ones(6)), pc.vector(np.ones(5)), pc.matrix(np.ones((3, 6)))
    for f, shapes in ((lambda: a + b, "(6,) (5,)"), (lambda: a < b, "(6,) (5,)"), (lambda: m + b, "(3,6) (5,)"),
                      (lambda: b + m, "(5,) (3,6)"), (lambda: np.ones(5) + a, "(5,) (6,)")):
        with pytest.raises(ValueError, match=re.escape(shapes)):
            f()
    bb = pc.vector(np.ones(6, bool))
    with pytest.raises(ValueError, match=re.escape("(6,) (5,)")):
        bb & pc.vector(np.ones(5, bool))


def test_a_transposed_window_of_bits_materializes_and_copies():
    """materialize / copy of a window or transpose of bits stays bool. (convert sent a structured
    bool window kept in its class to the scalar kernel, which has no bool result and raised; bool
    windows are copies today, so that branch is gone and such a window is written out as bits.)"""
    c = pc.causal_matrix(12, populate=True, seed=5)
    C = to_np(c).astype(bool)
    d = pc.matrix(np.diag(np.arange(6) % 2).astype(bool))
    D = to_np(d).astype(bool)
    for m, ref in [(c[0:3, 0:3].T, C[0:3, 0:3].T), (c[2:9, 1:5], C[2:9, 1:5]), (c[1:6, 1:6].T, C[1:6, 1:6].T),
                   (c.T, C.T), (d[1:4, 0:5].T, D[1:4, 0:5].T)]:
        for got in (pc.materialize(m), m.copy()):
            assert str(got.dtype) == "bool"
            assert np.array_equal(to_np(got).astype(bool), ref)


def _structural_mask(name, n):
    if name in ("diag", "identity"):
        return ~np.eye(n, dtype=bool)
    return np.tril(np.ones((n, n), dtype=bool), -1 if name == "tri" else 0)


@pytest.mark.parametrize("name", ["tri", "diag", "identity", "causal"])
@pytest.mark.parametrize("view", ["neg", "neg_scale", "conj_neg", "inf_neg"])
def test_structural_zeros_are_plus_zero_under_every_view(name, view, tmp_path):
    # catalog 94 / 118 / 132 / 179 / 284: a structural zero is +0.0 whatever the view, through
    # every route (export, M[i, j], windows, copies, save / load).
    n = 4
    if name == "tri":
        M = pc.TriangularMatrix(n, dtype="complex128" if view == "conj_neg" else "float64", has_diagonal=True)
        for i in range(n):
            for j in range(i, n):
                M[i, j] = 1.0 + i + j
    elif name == "diag":
        M = pc.diag(np.arange(1.0, n + 1) * (1 + 1j if view == "conj_neg" else 1))
    elif name == "identity":
        M = pc.identity(n, "complex128" if view == "conj_neg" else "float64")
    else:
        M = pc.causal_matrix(np.triu(np.ones((n, n), dtype=bool), 1)) * 0.5
    V = {"neg": lambda: -M, "neg_scale": lambda: M * -2.5, "conj_neg": lambda: -M.conj(),
         "inf_neg": lambda: M * -np.inf}[view]()
    mask = _structural_mask(name, n)
    pc.save(V, tmp_path / "v.pyc")
    routes = {
        "export": to_np(V),
        "items": np.array([[V[i, j] for j in range(n)] for i in range(n)]),
        "window": to_np(V[1:, 1:]),
        "copy": to_np(V.copy()),
        "load": to_np(pc.load(tmp_path / "v.pyc")),
    }
    for route, got in routes.items():
        zeros = got[mask[1:, 1:] if route == "window" else mask]
        assert np.all(zeros == 0), (route, zeros)
        assert not np.any(np.signbit(np.real(zeros))), (route, zeros)
        assert not np.any(np.signbit(np.imag(zeros))), (route, zeros)
    with np.errstate(divide="ignore"):
        if view != "conj_neg":  # (a complex 1 / 0 is inf + nan j, as NumPy)
            assert np.all(to_np(1.0 / V)[mask] == np.inf)  # 284 / 179: 1 / +0.0


_BIT_BASES = {"C + C.T": lambda C: C + C.T, "C - C.T": lambda C: C - C.T, "C * 2": lambda C: C * 2,
              "C.T * 1": lambda C: C.T * 1}
_PAIR_VIEWS = {"T": lambda S: S.T, "H": lambda S: S.H, "conj": lambda S: S.conj()}
_PAIR_USES = {"S @ V": operator.matmul, "V @ S": lambda s, v: v @ s, "S + V": operator.add, "S - V": operator.sub,
              "V - S": lambda s, v: v - s, "S * V": operator.mul}


@requires_lazy
@pytest.mark.parametrize("n", [8, 65, 120])
@pytest.mark.parametrize("base", _BIT_BASES)
@pytest.mark.parametrize("view", _PAIR_VIEWS)
def test_a_view_of_a_bit_view_taken_before_a_write_keeps_the_old_values_everywhere(base, view, n):
    """Catalog 664 (hunt 17): S = C * 2 (a view over C's bits; C + C.T, C - C.T alike), V = S.T
    taken before S[i, j] = x (or a write through V: V[j, i] = x, hunt 19). The other keeps the old
    values (Lazy Evaluation.md), but the write
    materialized S without changing the storage it answered, C's bits, so the transpose pair and
    one-storage rules took V for S.T of the new values: S + V read the write at its mirror, S @ V
    was wrong in up to 302 entries, while V exported the old values. Every use agrees with the
    operands as exported; a view taken after the write is the written matrix's transpose."""
    g = np.random.default_rng(n)
    u = np.triu(g.random((n, n)) < 0.5, 1)
    i, j = n // 5, n // 2 + 1
    u[i, j] = True
    if base == "C.T * 1":  # (a lower triangle: written below its diagonal)
        i, j = j, i
    for when in ("before", "after", "through"):
        S = _BIT_BASES[base](pc.causal_matrix(u))
        if when != "after":
            V = _PAIR_VIEWS[view](S)
        if when == "through":
            if view == "conj":
                V[i, j] = -2
            else:
                V[j, i] = -2
        else:
            S[i, j] = -2
        if when == "after":
            V = _PAIR_VIEWS[view](S)
        after = when
        s, v = to_np(S).astype(np.int64), to_np(V).astype(np.int64)
        for name, f in _PAIR_USES.items():
            np.testing.assert_array_equal(to_np(f(S, V)).astype(np.int64), f(s, v), err_msg=f"{name}, after={after}")
        assert int(pc.sum(S @ V)) == int((s @ v).sum())
        # tensordot is a route into the product too (hunt 19, PR 357: repro_tensordot_view_before_write.py).
        np.testing.assert_array_equal(to_np(pc.tensordot(S, V, axes=1)).astype(np.int64), np.tensordot(s, v, axes=1),
                                      err_msg=f"tensordot, after={after}")


@requires_lazy
@pytest.mark.parametrize("base", ["C * 2", "C + C.T", "C - C.T"])
def test_a_write_through_the_transpose_of_a_bit_view_is_read_by_both(base):
    """Catalog 664 (hunt 19, repro_write_through_T.py): V = S.T of a bit-view result, V[1, 0] = 0,
    then V - S read V's old values (the write materialized S's view, which still answered C's bits)."""
    C = pc.causal_matrix(np.array([[0, 1], [0, 0]], bool))
    S = _BIT_BASES[base](C)
    V = S.T
    V[1, 0] = 0
    s, v = to_np(S), to_np(V)
    np.testing.assert_array_equal(to_np(V - S), v - s)
    np.testing.assert_array_equal(to_np(V @ S), v @ s)


def _written(name, c):
    """The view of the causal bits c and its NumPy values after view[0, n - 1] = 7."""
    make, mirror = _WRITTEN_VIEWS[name]
    view, a = make(pc.causal_matrix(c), c.astype(int))
    view[0, -1] = a[0, -1] = 7
    a[-1, 0] = mirror * 7
    return view, a


_WRITTEN_VIEWS = {
    "2.5 * C": (lambda C, c: (2.5 * C, 2.5 * c), 0),
    "C + I": (lambda C, c: (C + pc.identity(len(c), dtype="int8"), c + np.eye(len(c), dtype=int)), 0),
    "C - C.T": (lambda C, c: (C - C.T, c - c.T), -1),
    "C + C.T": (lambda C, c: (C + C.T, c + c.T), 1),
    "1j * (C - C.T)": (lambda C, c: (1j * (C - C.T), 1j * (c - c.T)), -1),
}  # (the view, and its mirror's sign)


@pytest.mark.parametrize("n", [3, 65, 200])
@pytest.mark.parametrize("name", list(_WRITTEN_VIEWS))
def test_a_written_view_over_bits_is_read_in_bulk(name, n):
    """A view over causal bits that was written holds a packed copy: the bulk reader (raw_rows)
    reads that copy, transposed and scaled too, as it reads any packed storage."""
    rng = np.random.default_rng(n)
    c = np.triu(rng.random((n, n)) < 0.4, 1)
    x, a = _written(name, c)
    f = rng.random((n, n))
    F = pc.matrix(f)
    for got, want in [(x, a), (x.T, a.T), (2.5 * x, 2.5 * a), (2.5 * x.T, 2.5 * a.T)]:
        np.testing.assert_allclose(to_np(got + F), want + f, rtol=1e-14)
        np.testing.assert_array_equal(to_np(got == F), want == f)
        np.testing.assert_allclose(to_np(pc.cumsum(got, axis=1)), np.cumsum(want, axis=1), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("n", [3, 65, 200])
def test_axis_reductions_of_a_scaled_written_closure(n):
    """Catalog 872: the diagonal of a complex closure that was written and has a factor was read,
    a whole row at a time, into a buffer of one value."""
    c = np.triu(np.random.default_rng(n).random((n, n)) < 0.4, 1)
    x, a = _written("1j * (C - C.T)", c)
    for axis in (0, 1):
        np.testing.assert_allclose(to_np((-2 * x).sum(axis=axis)), (-2 * a).sum(axis=axis), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(to_np((-2 * x).mean(axis=axis)), (-2 * a).mean(axis=axis), rtol=1e-12, atol=1e-12)
