"""Lazy sums (LAZY.md L3.4; memory plan step 10, "producers").

`A + B` and `A - B` of two whole dense matrices or two triangles (float / complex, or integer and
causal by their value bounds) return the eager result's class with pending storage. A
matrix-vector product reads the terms (`(A + B) x = A x + B x`), an axis sum through it, and the
sum itself is never formed; any other read computes it by the eager path, once. A grid's product
reads its leaves in their own class, and a causal matrix's axis sums and extremes come from its
relation without building the bits.
"""
from __future__ import annotations

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import eager, requires_lazy, to_np

native = pc._native
N = 300


def _mats(dt, seed=3):
    rng = np.random.default_rng(seed)
    a, b = rng.standard_normal((N, N)), rng.standard_normal((N, N))
    if dt.startswith("complex"):
        a, b = a + 1j * rng.standard_normal((N, N)), b - 1j * rng.standard_normal((N, N))
    return pc.matrix(a, dtype=dt), pc.matrix(b, dtype=dt)


@requires_lazy
@pytest.mark.parametrize("dt", ["float64", "float32", "complex_float64"])
@pytest.mark.parametrize("sub", [False, True])
def test_sum_is_lazy_with_the_eager_class_and_values(dt, sub):
    A, B = _mats(dt)
    S = A - B if sub else A + B
    assert S.is_lazy and native._debug_last_kernel_trace() == "lazy.sum"
    with eager():
        E = A - B if sub else A + B
    assert not E.is_lazy and type(E) is type(S) and E.dtype == S.dtype == dt
    np.testing.assert_array_equal(to_np(S), to_np(E))  # computed by the eager path: same bits
    assert not S.is_lazy


@requires_lazy
@pytest.mark.parametrize("dt", ["float64", "complex_float64"])
def test_products_with_a_vector_read_the_terms(dt):
    A, B = _mats(dt)
    a, b = to_np(A), to_np(B)
    rng = np.random.default_rng(4)
    x = rng.standard_normal(N)
    v = pc.vector(x, dtype=dt)
    S = A - B
    for f, want, kernel in (
        (lambda: S @ v, (a - b) @ x, "cpu.matvec.rows_panels"),  # (stored terms: one pass)
        (lambda: v @ S, x @ (a - b), "cpu.matvec.rows_panels"),
        (lambda: (2.5 * S) @ v, 2.5 * (a - b) @ x, "lazy.sum.matvec"),  # (a factor: term by term)
        (lambda: v @ (2.5 * S), 2.5 * x @ (a - b), "lazy.sum.vecmat"),
        (lambda: S.T @ v, (a - b).T @ x, "cpu.matvec.rows_panels"),
    ):
        got = f()
        assert native._debug_last_kernel_trace() == kernel
        np.testing.assert_allclose(to_np(got), want, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(to_np(pc.sum(S, axis=0)), (a - b).sum(0), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(to_np(pc.sum(S, axis=1)), (a - b).sum(1), rtol=1e-10, atol=1e-10)
    assert S.is_lazy  # never formed


@requires_lazy
def test_nested_sums_and_products_stay_lazy():
    A, B = _mats("float64")
    a, b = to_np(A), to_np(B)
    x = np.random.default_rng(5).standard_normal(N)
    S = (A + B) + A @ B - A
    assert S.is_lazy
    np.testing.assert_allclose(to_np(S @ pc.vector(x)), ((a + b) + a @ b - a) @ x, rtol=1e-9, atol=1e-9)
    assert S.is_lazy


@requires_lazy
def test_operands_are_kept_by_value():
    A, B = _mats("float64")
    a, b = to_np(A), to_np(B)
    S = A + B
    A[0, 0] = 1e6  # after the sum: not in it
    np.testing.assert_array_equal(to_np(S), a + b)


@requires_lazy
def test_in_place_operators_write_now():
    A, B = _mats("float64")
    want = to_np(A) + to_np(B)
    A += B
    assert not A.is_lazy
    np.testing.assert_array_equal(to_np(A), want)


@requires_lazy
def test_causal_combination_times_a_vector_builds_no_bits():
    n = 2000
    c = pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=1)
    C = c.C
    x = np.random.default_rng(6).random(n)
    native._debug_kernel_log_start()
    S = C + 2 * C
    w = S @ pc.vector(x)
    s1, s0 = pc.sum(C, axis=1), pc.sum(C, axis=0)
    hi = pc.max(C)
    log = native._debug_kernel_log_stop()
    assert S.is_lazy and S.dtype == "int8" and type(S) is pc.TriangularMatrix
    assert not any(k.startswith("order.build") for k in log), log
    cn = to_np(C).astype(np.int64)  # (builds the bits)
    np.testing.assert_allclose(to_np(w), 3 * cn @ x, rtol=1e-12)
    assert s1.dtype == s0.dtype == "int64"
    np.testing.assert_array_equal(to_np(s1), cn.sum(1))
    np.testing.assert_array_equal(to_np(s0), cn.sum(0))
    assert hi is True and pc.min(2 * C) == 0
    np.testing.assert_array_equal(to_np(S), 3 * cn)


def test_grid_of_causal_leaves_times_a_vector_reads_the_bits():
    n = 600
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=2).C
    Z = pc.matrix(np.zeros((n, n), dtype=np.int8))
    G = pc.BlockMatrix([[C, Z], [Z, C]])
    x = np.random.default_rng(7).random(2 * n)
    native._debug_kernel_log_start()
    y = G @ pc.vector(x)
    log = native._debug_kernel_log_stop()
    # Each leaf's matrix-vector product: the causal leaves' bits, the int8 leaves by rows; no
    # leaf converted for a matrix product.
    assert "cpu.matvec.bit" in log and not any(k.startswith("cpu.matmul") for k in log), log
    np.testing.assert_allclose(to_np(y), to_np(G).astype(float) @ x, rtol=1e-12)


@requires_lazy
@pytest.mark.parametrize("dt", ["float64", "float32", "complex_float64"])
@pytest.mark.parametrize("sub", [False, True])
def test_stored_terms_take_one_pass_and_the_eager_bits(dt, sub):
    # Two dense terms of the sum's dtype: the sum's row panels from one read of both, so the
    # product with a vector is the eager sum's, bit for bit, either side and transposed.
    A, B = _mats(dt, seed=9)
    rng = np.random.default_rng(10)
    x = rng.standard_normal(N)
    if dt.startswith("complex"):
        x = x + 1j * rng.standard_normal(N)
    v = pc.vector(x, dtype=dt)
    S = A - B if sub else A + B
    with eager():
        E = A - B if sub else A + B
    for f in (lambda M: M @ v, lambda M: v @ M, lambda M: M.T @ v):
        got = f(S)
        assert native._debug_last_kernel_trace() == "cpu.matvec.rows_panels"
        np.testing.assert_array_equal(to_np(got), to_np(f(E)))
    assert S.is_lazy


@requires_lazy
@pytest.mark.parametrize("dt", ["float64", "complex_float64"])
def test_a_sum_with_a_transposed_term_is_lazy_and_its_product_reads_the_terms(dt):
    # (A - A.T) @ v of a file past the memory wrote the n x n sum first (bug catalog 552): a
    # transposed term is a term (two passes, A v - A.T v; nothing n x n formed).
    A, B = _mats(dt)
    a, b = to_np(A), to_np(B)
    x = np.random.default_rng(6).standard_normal(N)
    v = pc.vector(x, dtype=dt)
    for make, s in ((lambda: A - A.T, a - a.T), (lambda: A + B.T, a + b.T), (lambda: A.T - B.T, a.T - b.T)):
        S = make()
        assert S._pending and native._debug_last_kernel_trace() == "lazy.sum"
        np.testing.assert_allclose(to_np(S @ v), s @ x, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(to_np(v @ S), x @ s, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(to_np(pc.sum(S, axis=0)), s.sum(0), rtol=1e-10, atol=1e-10)
        assert S._pending
        np.testing.assert_array_equal(to_np(S), s)  # the eager sum, computed once
        assert not S._pending
    with eager():
        E = A - A.T
    assert not E.is_lazy and type(E) is type(A - A.T)


@requires_lazy
def test_triangles_of_opposite_sides_sum_to_the_eager_class():
    rng = np.random.default_rng(8)
    t = np.tril(rng.standard_normal((N, N)))
    L = pc.matrix(t)
    S = L + L.T
    with eager():
        E = L + L.T
    assert type(S) is type(E)
    np.testing.assert_array_equal(to_np(S), t + t.T)


def _cast_source(dt, structure, seed=5):
    """A matrix of dt and structure with the cast's edge values (extremes, nan, inf, -0.0)."""
    rng = np.random.default_rng(seed)
    if dt.startswith(("int", "uint")):
        info = np.iinfo(dt)
        a = rng.integers(max(info.min, -2**62), min(info.max, 2**62), (N, N)).astype(dt)
        a.flat[:5] = [info.min, info.max, 0, info.max - 1, min(info.max, 2**53 + 1)]
    elif dt.startswith("complex"):
        a = (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))).astype(dt)
        a.flat[:4] = [np.inf, np.nan, complex(-0.0, np.nan), complex(np.inf, -0.0)]
    else:
        a = (rng.standard_normal((N, N)) * 1e3).astype(dt)
        a.flat[:5] = [np.inf, -np.inf, np.nan, -0.0, 1 + 2**-30]
    if structure == "symmetric":
        a = np.triu(a) + np.triu(a, 1).T
    elif structure == "hermitian":
        a = np.triu(a) + np.triu(a, 1).conj().T
        np.fill_diagonal(a, a.diagonal().real)
    elif structure == "triangular":
        a = np.triu(a)
    m = pc.matrix(a)
    return m if structure == "dense" else native._pack_as(m, structure, True)


@requires_lazy
@pytest.mark.parametrize("structure,src,dst", [
    ("dense", "int64", "float32"), ("dense", "float64", "float32"), ("dense", "float32", "complex_float64"),
    ("symmetric", "int8", "float64"), ("symmetric", "uint64", "float32"), ("symmetric", "float16", "float32"),
    ("symmetric", "float32", "float64"), ("symmetric", "float64", "complex_float32"),
    ("triangular", "int32", "float64"), ("triangular", "float16", "complex_float64"),
    ("hermitian", "complex64", "complex_float64"), ("hermitian", "complex128", "complex_float32"),
])
def test_a_cast_is_read_from_the_operands_rows(structure, src, dst):
    """A.astype(dt) (catalog 576): the eager class over pending storage; its products and sums read
    the cast from A's rows (no converted copy), the eager values bit for bit."""
    A = _cast_source(src, structure)
    C = A.astype(dst)
    assert C.is_lazy and native._debug_last_kernel_trace() == "lazy.cast"
    with eager():
        E = A.astype(dst)
    assert not E.is_lazy and type(E) is type(C) and E.dtype == C.dtype == dst
    v = pc.vector(np.random.default_rng(1).standard_normal(N), dtype=dst)
    for f in (lambda M: M @ v, lambda M: v @ M, lambda M: pc.sum(M)):
        got = f(C)
        assert C.is_lazy
        np.testing.assert_array_equal(np.asarray(got), np.asarray(f(E)))
    assert to_np(C).tobytes() == to_np(E).tobytes()
