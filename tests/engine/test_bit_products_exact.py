"""Exact sums in the stored bit products (src/compute/cpu/BitProducts.cpp; issue #8).

A bit matrix (dense or causal) times a real vector, either orientation, the lazy closures C +- C^T
and the eigensolver's block product: every output is the exact sum of the selected values,
rounded once to the result dtype. So the values are pinned against exact references (math.fsum
and Fraction, both correctly rounded), and they do not depend on the route (a serial loop for
small matrices, byte tables for dense ones, the row pass for sparse or wide ones), the thread
count or the block width.
"""
from __future__ import annotations

import math
from fractions import Fraction

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import LAZY, requires_lazy, to_np

# (n, density): the serial route (under 2^20 bits), the byte tables (dense), the row pass (sparse).
ROUTES = [(300, 0.3), (1500, 0.3), (1500, 0.01)]


def _vector(rng, n, kind):
    if kind == "normal":
        return rng.standard_normal(n)
    if kind == "spread":  # magnitudes over 2^-30 .. 2^30: double sums in any order differ
        return rng.standard_normal(n) * 2.0 ** rng.integers(-30, 30, n)
    # cancellation: large values of both signs that nearly cancel, and small ones
    x = rng.standard_normal(n)
    x[::3] = 2.0**40 * np.sign(x[::3])
    x[1::3] = -x[::3][: len(x[1::3])]
    return x


def _operand(bits, causal):
    return pc.causal_matrix(bits) if causal else pc.matrix(bits)


def _fsum_rows(A, x):
    return np.array([math.fsum(x[A[i]]) for i in range(A.shape[0])])


@pytest.mark.parametrize("n,density", ROUTES)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("kind", ["normal", "spread", "cancel"])
def test_float64_products_are_correctly_rounded(n, density, causal, kind):
    rng = np.random.default_rng(n + int(density * 100))
    bits = rng.random((n, n)) < density
    if causal:
        bits = np.triu(bits, 1)
    M = _operand(bits, causal)
    x = _vector(rng, n, kind)
    v = pc.vector(x)
    np.testing.assert_array_equal(to_np(M @ v), _fsum_rows(bits, x))
    assert pc._native._debug_last_kernel_trace() == "cpu.matvec.bit"
    np.testing.assert_array_equal(to_np(v @ M), _fsum_rows(bits.T, x))
    np.testing.assert_array_equal(to_np(M.T @ v), _fsum_rows(bits.T, x))


def _round_f32(fr: Fraction) -> np.float32:
    """fr rounded once to float32 (half to even): the nearest of np.float32(float(fr)) and its two
    neighbours (float(fr) rounds to double first, so it can miss by one float32 step)."""
    a = np.float32(float(fr))
    cands = [np.nextafter(a, np.float32(-np.inf)), a, np.nextafter(a, np.float32(np.inf))]
    return min(cands, key=lambda c: (abs(Fraction(float(c)) - fr), int(np.float32(c).view(np.uint32)) & 1))


@pytest.mark.parametrize("n,density", ROUTES[:2])
def test_float32_products_round_once(n, density):
    rng = np.random.default_rng(32)
    bits = rng.random((n, n)) < density
    x = (rng.standard_normal(n) * 2.0 ** rng.integers(-20, 20, n)).astype(np.float32)
    y = to_np(pc.matrix(bits) @ pc.vector(x))
    assert y.dtype == np.float32
    want = np.array([_round_f32(sum((Fraction(float(t)) for t in x[bits[i]]), Fraction(0))) for i in range(n)],
                    dtype=np.float32)
    np.testing.assert_array_equal(y, want)


@pytest.mark.parametrize("n,density", ROUTES)
def test_integer_products_are_exact(n, density):
    rng = np.random.default_rng(64)
    bits = rng.random((n, n)) < density
    M = pc.matrix(bits)
    x = rng.integers(-(2**40), 2**40, n)
    want = np.array([sum(int(t) for t in x[bits[i]]) for i in range(n)])
    np.testing.assert_array_equal(to_np(M @ pc.vector(x)), want)
    # int8 values: a narrow result dtype, exact
    x8 = rng.integers(-128, 128, n).astype(np.int8)
    want8 = np.array([sum(int(t) for t in x8[bits[i]]) for i in range(n)])
    np.testing.assert_array_equal(to_np(M @ pc.vector(x8)), want8)


def test_integer_overflow_raises():
    bits = np.ones((300, 300), dtype=bool)
    x = np.full(300, 2**62, dtype=np.int64)
    x[0] = -1  # signed: the result stays int64, and the sums leave it
    with pytest.raises(OverflowError):
        pc.matrix(bits) @ pc.vector(x)


@pytest.mark.parametrize("n,density", ROUTES)
def test_special_values_keep_numpys_result(n, density):
    # The entry's non-finite rule (LinearAlgebra.cpp) hands the kernel finite values and adds
    # NumPy's terms for the others (0 * inf is nan), as before.
    rng = np.random.default_rng(7)
    bits = rng.random((n, n)) < density
    x = rng.standard_normal(n)
    x[[3, 10]] = [np.inf, -np.inf]
    with np.errstate(invalid="ignore"):
        want = bits.astype(float) @ x
    np.testing.assert_array_equal(to_np(pc.matrix(bits) @ pc.vector(x)), want)


@requires_lazy  # the lazy closure's kernel
@pytest.mark.parametrize("n,density", ROUTES)
@pytest.mark.parametrize("sign", [1, -1])
def test_closures_are_correctly_rounded(n, density, sign):
    rng = np.random.default_rng(11)
    bits = np.triu(rng.random((n, n)) < density, 1)
    C = pc.causal_matrix(bits)
    P = C + C.T if sign > 0 else C - C.T
    x = _vector(rng, n, "spread")
    want = np.array([math.fsum(np.concatenate([x[bits[i]], sign * x[bits[:, i]]])) for i in range(n)])
    np.testing.assert_array_equal(to_np(P @ pc.vector(x)), want)
    assert pc._native._debug_last_kernel_trace() == "cpu.matvec.bit_closure"


@pytest.fixture(scope="module")
def wide_causet():
    """A causal matrix past the row pass's 32,768 columns (the eigensolver's block product too)."""
    return pc.causet(n=33000, spacetime=pc.spacetime.MinkowskiDiamond(2), seed=5).C


def test_wide_products_match_exact_sums_and_every_thread_count(wide_causet):
    C = wide_causet
    n = C.shape[0]
    rng = np.random.default_rng(13)
    x = rng.standard_normal(n) * 2.0 ** rng.integers(-30, 30, n)
    v = pc.vector(x)
    P = C - C.T
    old = pc.get_num_threads()
    try:
        runs = []
        for t in (1, 3, old):
            pc.set_num_threads(t)
            runs.append((to_np(C @ v), to_np(v @ C), to_np(P @ v)))
    finally:
        pc.set_num_threads(old)
    for r in runs[1:]:
        for a, b in zip(runs[0], r):
            np.testing.assert_array_equal(a, b)
    up, down, closure = runs[0]
    rows = rng.choice(n, 60, replace=False)
    R = to_np(C[int(rows.min()):int(rows.max()) + 1])  # a band of rows holding the sample
    K = to_np(C[:, int(rows.min()):int(rows.max()) + 1])
    for i in rows:
        r, k = R[i - rows.min()], K[:, i - rows.min()]
        assert up[i] == math.fsum(x[r])
        assert down[i] == math.fsum(x[k])
        if LAZY:  # the lazy closure's kernel (PYCAUSET_LAZY=0 writes C - C^T out)
            assert closure[i] == math.fsum(np.concatenate([x[r], -x[k]]))


@requires_lazy
def test_block_product_columns_match_single_products(wide_causet):
    P = wide_causet - wide_causet.T
    n = P.shape[0]
    rng = np.random.default_rng(17)
    for w in (4, 8, 16):
        X = rng.standard_normal((n, w)) * 2.0 ** rng.integers(-20, 20, (n, w))
        Y = pc._native._matrix_block_multiply(P, X)
        assert pc._native._debug_last_kernel_trace() == "cpu.matvec.bit_closure_block"
        for c in (0, w - 1):
            np.testing.assert_array_equal(Y[:, c], to_np(P @ pc.vector(np.ascontiguousarray(X[:, c]))))
