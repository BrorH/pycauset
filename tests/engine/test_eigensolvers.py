"""Iterative eigensolvers needed for R1: eigvals_arnoldi, eigvals_skew, eig_skew (F-030).

Reference: NumPy's dense eigensolver. Complex spectra are compared as multisets via
(|lambda|, Im lambda) ordering, because real parts of +-i*lambda pairs are only zero up
to rounding noise and would scramble a lexicographic complex sort.
"""
from __future__ import annotations

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import requires_lazy, to_np


def _top_k(vals, k):
    vals = np.asarray(vals)
    return vals[np.argsort(-np.abs(vals), kind="stable")][:k]


def _canon(vals):
    vals = np.asarray(vals, dtype=np.complex128)
    order = np.lexsort((np.round(vals.imag, 8), np.round(np.abs(vals), 8)))
    return vals[order]


def _assert_same_spectrum(got, ref, rtol=1e-9):
    got, ref = _canon(got), _canon(ref)
    scale = np.abs(ref).max()
    np.testing.assert_allclose(got, ref, rtol=0, atol=rtol * scale)


def _causal_dense(n, seed=1):
    return to_np(pc.causal_matrix(n, populate=True, seed=seed)).astype(np.float64)


# ------------------------------------------------------------------ eigvals_arnoldi
@pytest.mark.parametrize("n,k,m", [(60, 4, 20), (300, 6, 40)])
def test_arnoldi_symmetric_matches_numpy_and_is_real(n, k, m, rng):
    a = rng.standard_normal((n, n))
    a = a + a.T
    w = to_np(pc.eigvals_arnoldi(pc.matrix(a), k, m, 1e-10))
    assert w.dtype == np.float64
    _assert_same_spectrum(w, _top_k(np.linalg.eigvalsh(a), k))


def test_arnoldi_nonsymmetric_matches_numpy(rng):
    a = rng.standard_normal((200, 200))
    w = to_np(pc.eigvals_arnoldi(pc.matrix(a), 6, 40, 1e-10))
    assert w.dtype == np.complex128
    _assert_same_spectrum(w, _top_k(np.linalg.eigvals(a), 6))

@pytest.mark.parametrize("where", ["first", "last", "diagonal"])
def test_a_matrix_one_element_off_symmetric_or_antisymmetric_takes_the_general_solver(where, rng):
    # The solver is chosen by an exact element check: a matrix that is (anti)symmetric except at
    # one place next to the diagonal, or on the diagonal itself, is general (complex values,
    # NumPy's eigvals), never one of the symmetric or skew solvers' answers.
    n = 120
    b = rng.standard_normal((n, n))
    for a in (b + b.T, b - b.T):
        a = a.copy()
        if where == "diagonal":
            if np.array_equal(a, a.T):
                continue  # (a symmetric matrix's diagonal is free)
            a[n // 2, n // 2] = 1.0
        else:
            i = 0 if where == "first" else n - 2
            a[i, i + 1] += 1.0
        w = to_np(pc.eigvals_arnoldi(pc.matrix(a), 6, 40, 1e-10))
        assert w.dtype == np.complex128
        _assert_same_spectrum(w, _top_k(np.linalg.eigvals(a), 6))


@pytest.mark.parametrize("kind", ["C+C.T", "C-C.T"])
def test_arnoldi_on_causal_matrices(kind):
    c = _causal_dense(200)
    a = c + c.T if kind == "C+C.T" else c - c.T
    w = to_np(pc.eigvals_arnoldi(pc.matrix(a), 6, 40, 1e-10))
    _assert_same_spectrum(w, _top_k(np.linalg.eigvals(a), 6))


def test_arnoldi_disk_backed(force_disk, rng):
    a = rng.standard_normal((150, 150))
    a = a + a.T
    m = pc.matrix(a)
    assert m.get_backing_file() != ":memory:"
    _assert_same_spectrum(to_np(pc.eigvals_arnoldi(m, 5, 30, 1e-10)), _top_k(np.linalg.eigvalsh(a), 5))


def test_arnoldi_is_deterministic(rng):
    a = rng.standard_normal((120, 120))
    m = pc.matrix(a)
    first = to_np(pc.eigvals_arnoldi(m, 5, 30, 1e-10))
    second = to_np(pc.eigvals_arnoldi(m, 5, 30, 1e-10))
    np.testing.assert_array_equal(first, second)


@pytest.mark.filterwarnings("ignore:pycauset subtract")  # documented: C - C.T counts its bits
def test_arnoldi_default_subspace_on_the_pauli_jordan_closure():
    # The default subspace, max(2k + 1, 30) (measured by product counts, benchmarks/arnoldi_subspace.py),
    # on the closure 0.5 (C - C^T) of a 4D sprinkle, a view over C's bits: the dense solver's
    # top 10 to the tolerance, as with m = 2k + 1. The eigenvalues are +-i mu pairs, compared as
    # sorted imaginary parts (the order within a pair rests on real parts that are rounding noise).
    cs = pc.causet(n=1500, spacetime=pc.spacetime.MinkowskiDiamond(4), seed=5)
    D = 0.5 * (cs.C - cs.C.T)
    c = to_np(cs.C).astype(np.float64)
    mu = np.linalg.eigvalsh(0.5j * (c - c.T))  # iD is Hermitian; D's eigenvalues are -i mu
    ref = np.sort(_top_k(mu, 10))
    scale = np.abs(ref).max()
    default = to_np(pc.eigvals_arnoldi(D, 10))
    np.testing.assert_array_equal(default, to_np(pc.eigvals_arnoldi(D, 10, 30)))
    for w in (default, to_np(pc.eigvals_arnoldi(D, 10, 21))):
        assert np.abs(w.real).max() <= 1e-6 * scale
        np.testing.assert_allclose(np.sort(w.imag), ref, rtol=0, atol=1e-6 * scale)
    # Small k: the default is 30, not 2k + 1.
    np.testing.assert_array_equal(to_np(pc.eigvals_arnoldi(D, 4)), to_np(pc.eigvals_arnoldi(D, 4, 30)))


def test_arnoldi_small_problem_uses_exact_fallback(rng):
    a = rng.standard_normal((5, 5))
    _assert_same_spectrum(to_np(pc.eigvals_arnoldi(pc.matrix(a), 4, 20, 1e-10)), _top_k(np.linalg.eigvals(a), 4))


def test_arnoldi_clustered_spectrum_is_accurate(rng):
    # Top eigenvalues 10, 10 - 1e-6, 10 - 2e-6: the unrestarted solver this replaced
    # returned values off by ~1e-3 on far easier inputs (F-030).
    q, _ = np.linalg.qr(rng.standard_normal((150, 150)))
    lam = np.concatenate([[10.0, 10.0 - 1e-6, 10.0 - 2e-6], rng.uniform(-5, 5, 147)])
    a = (q * lam) @ q.T
    a = (a + a.T) / 2
    w = to_np(pc.eigvals_arnoldi(pc.matrix(a), 3, 40, 1e-12))
    np.testing.assert_allclose(np.sort(w), np.sort(lam[:3]), rtol=0, atol=1e-9)


# ------------------------------------------------------------------ block Krylov-Schur
# Symmetric and antisymmetric input take the block Krylov-Schur solver (CpuIterative.cpp,
# review/features/BLOCK_EIGENSOLVER.md): 8 vectors a pass for a lazy closure k (C +- C^T) from
# 32,768 rows (one pass over the bits), one at a time elsewhere; every returned value is checked
# by a fresh product.
_BLOCK_N = 33_000  # the closure's row pass (and so its block product) starts at 32,768 rows


@pytest.fixture(scope="module")
def big_causet():
    return pc.causet(n=_BLOCK_N, spacetime=pc.spacetime.MinkowskiDiamond(4), seed=7)


def _closures(cs):
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore")
        c = cs.C
        return {
            "0.5 (C - C.T)": 0.5 * (c - c.T),
            "C - C.T (int8)": c - c.T,
            "C + C.T (int8)": c + c.T,
            "-2 (C + C.T)": -2.0 * (c + c.T),
        }


def _single_products(a, x):
    return np.column_stack([to_np(a @ pc.vector(np.ascontiguousarray(x[:, j]))) for j in range(x.shape[1])])


@requires_lazy  # the lazy closure (eager: a dense packed matrix, single products)
@pytest.mark.parametrize("w", [4, 8, 16])
def test_block_product_of_a_closure_is_its_single_products_bit_for_bit(big_causet, w):
    native = pc._native
    rng = np.random.default_rng(w)
    x = rng.standard_normal((_BLOCK_N, w))
    x[:, 1] = 0.0  # zero entries take another branch of the single pass
    x[::7, 2] = 0.0
    for name, a in _closures(big_causet).items():
        native._debug_kernel_log_start()
        try:
            got = native._matrix_block_multiply(a, x)
        finally:
            log = native._debug_kernel_log_stop()
        assert log.count("cpu.matvec.bit_closure_block") == 1, (name, log)
        np.testing.assert_array_equal(got, _single_products(a, x), err_msg=name)


@requires_lazy  # the lazy closure (eager: a dense packed matrix, single products)
def test_block_product_does_not_depend_on_the_thread_count(big_causet):
    a = _closures(big_causet)["0.5 (C - C.T)"]
    x = np.random.default_rng(1).standard_normal((_BLOCK_N, 8))
    previous = pc.get_num_threads()
    try:
        pc.set_num_threads(1)
        one = pc._native._matrix_block_multiply(a, x)
        pc.set_num_threads(max(previous, 4))
        many = pc._native._matrix_block_multiply(a, x)
    finally:
        pc.set_num_threads(previous)
    np.testing.assert_array_equal(one, many)


def test_block_product_of_other_classes_is_single_products(rng):
    a = rng.standard_normal((50, 50))
    m = pc.matrix(a + a.T)
    x = rng.standard_normal((50, 8))
    np.testing.assert_array_equal(pc._native._matrix_block_multiply(m, x), _single_products(m, x))


@requires_lazy  # the lazy closure (eager: a dense packed matrix, single products)
def test_pauli_jordan_top_k_with_block_products(big_causet):
    # The top 10 of D = 0.5 (C - C^T) at n = 33,000 by 4-wide passes (the default): exact +-i mu
    # pairs (+i first, real parts 0), the same values for another m, another thread count and
    # 8-wide passes, and far fewer passes than the 31 single products of the Arnoldi solver this
    # replaced.
    D = _closures(big_causet)["0.5 (C - C.T)"]
    native = pc._native
    native._debug_kernel_log_start()
    try:
        w = to_np(pc.eigvals_arnoldi(D, 10))
    finally:
        log = native._debug_kernel_log_stop()
    passes = log.count("cpu.matvec.bit_closure_block")
    assert passes <= 22 and "cpu.matvec.bit_closure" not in log, passes
    previous = native._set_eigen_block_width(8)
    try:
        native._debug_kernel_log_start()
        try:
            w8 = to_np(pc.eigvals_arnoldi(D, 10))
        finally:
            passes8 = native._debug_kernel_log_stop().count("cpu.matvec.bit_closure_block")
    finally:
        native._set_eigen_block_width(previous)
    assert passes8 <= 16, passes8
    np.testing.assert_allclose(w8, w, rtol=0, atol=1e-9 * abs(w[0]))
    assert w.dtype == np.complex128 and np.all(w.real == 0.0)
    np.testing.assert_array_equal(w.imag[0::2], -w.imag[1::2])
    assert np.all(w.imag[0::2] > 0) and np.all(np.diff(w.imag[0::2]) <= 0)
    other = to_np(pc.eigvals_arnoldi(D, 10, 96))
    np.testing.assert_allclose(other, w, rtol=0, atol=1e-9 * abs(w[0]))
    previous = pc.get_num_threads()
    try:
        pc.set_num_threads(1)
        np.testing.assert_array_equal(to_np(pc.eigvals_arnoldi(D, 10)), w)
    finally:
        pc.set_num_threads(previous)
    # The symmetric closure: real values, the largest positive (Perron), both signs below it.
    s = to_np(pc.eigvals_arnoldi(_closures(big_causet)["C + C.T (int8)"], 6))
    assert s.dtype == np.float64 and s[0] > 0 and np.all(np.diff(np.abs(s)) <= 0)
    np.testing.assert_allclose(to_np(pc.eigvals_arnoldi(_closures(big_causet)["-2 (C + C.T)"], 6)), -2 * s,
                               rtol=1e-9)


@pytest.mark.filterwarnings("ignore:pycauset subtract")
def test_antisymmetric_input_gives_exact_pairs(rng):
    # The Pauli-Jordan closure below the block size and a dense antisymmetric matrix: one vector
    # a pass, the dense solver's values, real parts exactly 0, +i mu before -i mu.
    cs = pc.causet(n=1200, spacetime=pc.spacetime.MinkowskiDiamond(4), seed=3)
    c = to_np(cs.C).astype(np.float64)
    a = rng.standard_normal((300, 300))
    for m, dense in ((0.5 * (cs.C - cs.C.T), 0.5 * (c - c.T)), (pc.matrix(a - a.T), a - a.T)):
        w = to_np(pc.eigvals_arnoldi(m, 7))
        mu = np.sort(np.linalg.eigvalsh(-1j * dense))[::-1]
        assert np.all(w.real == 0.0)
        np.testing.assert_allclose(w.imag, [mu[0], -mu[0], mu[1], -mu[1], mu[2], -mu[2], mu[3]],
                                   rtol=0, atol=1e-6 * mu[0])


def test_values_below_the_rank_are_zeros_not_an_error():
    # k above the rank (a sparse causal set: four relations): the zero eigenvalues pass the
    # residual check at the rounding level of the products (a fresh product of a null vector is
    # not exactly 0), the nonzero ones match NumPy.
    n = 400
    c = np.zeros((n, n))
    for i, j in ((0, 5), (1, 9), (2, 3), (10, 300)):
        c[i, j] = 1.0
    for a in (c - c.T, c + c.T):
        w = to_np(pc.eigvals_arnoldi(pc.matrix(a), 12))
        ref = _top_k(np.linalg.eigvals(a), 12)
        np.testing.assert_allclose(np.sort(np.abs(w)), np.sort(np.abs(ref)), rtol=0, atol=1e-12)


# ------------------------------------------------------------------ skew solvers
@pytest.mark.parametrize("source", ["random", "causal"])
@pytest.mark.parametrize("n,k", [(40, 6), (121, 10)])
def test_eigvals_skew_matches_numpy(source, n, k, rng):
    if source == "causal":
        c = _causal_dense(n)
        a = c - c.T
    else:
        r = rng.standard_normal((n, n))
        a = r - r.T
    w = to_np(pc.eigvals_skew(pc.matrix(a), k))
    _assert_same_spectrum(w, _top_k(np.linalg.eigvals(a), k), rtol=1e-8)


def test_eig_skew_vectors_satisfy_the_eigen_equation(rng):
    r = rng.standard_normal((50, 50))
    a = r - r.T
    w, v = pc.eig_skew(pc.matrix(a), 8)
    w, v = to_np(w), to_np(v)
    for j in range(8):
        resid = np.linalg.norm(a @ v[:, j] - w[j] * v[:, j])
        assert resid <= 1e-8 * np.abs(w).max()


@pytest.mark.parametrize("scale", [1e-150, 1e-16, 1e150])
def test_block_solver_accuracy_does_not_depend_on_the_matrix_scale(scale):
    # The relative test's floor was Spectra's absolute eps^(2/3): every Ritz value of a matrix of
    # norm 1e-16 (rounding noise) or 1e-150 passed at once, wrong by up to 60% (fuzz against
    # NumPy). It is relative to the largest Ritz value now.
    for seed in range(3):
        g = np.random.default_rng(seed).standard_normal((40, 40))
        for a, ref in (((g + g.T) * scale, None), ((g - g.T) * scale, "skew")):
            w = np.sort(np.abs(to_np(pc.eigvals_arnoldi(pc.matrix(a), 4))))[::-1]
            ev = np.linalg.eigvalsh(a) if ref is None else np.linalg.eigvalsh(-1j * a)
            want = np.sort(np.abs(ev))[::-1][:4]
            np.testing.assert_allclose(w, want, rtol=1e-5)
