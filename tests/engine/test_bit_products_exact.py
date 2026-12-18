"""Exact sums in the stored bit products (src/order/families/Products.cpp; issue #8).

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
    return pc.spacetime.MinkowskiDiamond(2).sprinkle(33000, seed=5).C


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


def _one_digit(X, max_terms):
    """Each column of X rounded as the one-digit sums round it (math/ExactSum.hpp): to the
    nearest multiple of 2^low, ties to even, low one bit above (62 - bit_length(max_terms)) bits
    below the column's largest magnitude; a column that already fits is left alone."""
    bits = 62 - int(max_terms).bit_length()
    out = X.copy()
    for c in range(X.shape[1]):
        v = X[:, c][X[:, c] != 0]
        if v.size == 0:
            continue
        m, e = np.frexp(np.abs(v))
        hi = int(e.max())
        lo = min(int(ee) - 53 + (int(np.ldexp(mm, 53)) & -int(np.ldexp(mm, 53))).bit_length() - 1
                 for mm, ee in zip(m, e))
        if hi - lo <= bits:
            continue
        low = hi + 1 - bits
        out[:, c] = np.ldexp(np.rint(np.ldexp(X[:, c], -low)), low)
    return out


@requires_lazy
@pytest.mark.parametrize("n", [1500, 33000])
def test_block_products_exact_and_one_digit(n, wide_causet):
    # The eigensolver's block product (matrix_block_multiply): exact=True, each column bit for bit
    # the single product; exact=False (the Krylov products), each value first rounded to one digit
    # of its column, then summed exactly: the single products of the rounded columns.
    if n == 33000:
        P = wide_causet - wide_causet.T
    else:
        bits = np.triu(np.random.default_rng(5).random((n, n)) < 0.2, 1)
        C = pc.causal_matrix(bits)
        P = C - C.T
    rng = np.random.default_rng(17)
    for w in (1, 4, 16):
        X = rng.standard_normal((n, w)) * 2.0 ** rng.integers(-20, 20, (n, w))
        Y = pc._native._matrix_block_multiply(P, X, exact=True)
        assert pc._native._debug_last_kernel_trace() == "cpu.matvec.bit_closure_block"
        F = pc._native._matrix_block_multiply(P, X, exact=False)
        R = _one_digit(X, 2 * n)
        assert not np.array_equal(R, X)  # these columns need more than one digit
        for c in sorted({0, w - 1}):
            single = to_np(P @ pc.vector(np.ascontiguousarray(X[:, c])))
            np.testing.assert_array_equal(Y[:, c], single)
            np.testing.assert_array_equal(F[:, c], to_np(P @ pc.vector(np.ascontiguousarray(R[:, c]))))
            # one digit: ~13 significant digits of the column's largest value at these sizes
            assert np.max(np.abs(F[:, c] - single)) <= 1e-11 * np.abs(X[:, c]).max() * np.sqrt(n)


@requires_lazy
def test_eigenvalues_with_one_digit_products_match_dense_lapack():
    c = pc.spacetime.MinkowskiDiamond(2).sprinkle(3000, seed=9)
    PJ = c.pauli_jordan()
    w = np.sort(to_np(pc.eigvalsh(PJ, k=20)).real)
    dense = np.linalg.eigvalsh(to_np(PJ))
    want = np.sort(dense[np.argsort(-np.abs(dense))[:20]])
    np.testing.assert_allclose(w, want, rtol=0, atol=1e-12 * np.abs(dense).max())


@pytest.mark.parametrize("w", [4, 8, 16, 32])
@pytest.mark.parametrize("d", [2, 4])
def test_every_lane_width_sums_exactly(w, d):
    # The row tile at every padded width (AVX2 copy from 4 lanes, AVX-512 from 8; perf.md P4):
    # small integers, so every product is an exact integer NumPy computes too.
    n = 3000
    C = pc.spacetime.MinkowskiDiamond(d).sprinkle(n, seed=w + d).C.copy()
    D = np.asarray(C).astype(np.int64)
    X = np.random.default_rng(w).integers(-1000, 1000, (n, w)).astype(np.float64)
    Y = pc._native._matrix_block_multiply(C - C.T, X, exact=True)
    np.testing.assert_array_equal(Y, (D - D.T) @ X.astype(np.int64))
    Z = pc._native._matrix_block_multiply(C, X, exact=True)
    np.testing.assert_array_equal(Z, D @ X.astype(np.int64))
