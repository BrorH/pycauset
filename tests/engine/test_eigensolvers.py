"""Iterative eigensolvers needed for R1: eigvals_arnoldi, eigvals_skew, eig_skew (F-030).

Reference: NumPy's dense eigensolver. Complex spectra are compared as multisets via
(|lambda|, Im lambda) ordering, because real parts of +-i*lambda pairs are only zero up
to rounding noise and would scramble a lexicographic complex sort.
"""
from __future__ import annotations

import time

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
    assert m.backing_file != ":memory:"
    _assert_same_spectrum(to_np(pc.eigvals_arnoldi(m, 5, 30, 1e-10)), _top_k(np.linalg.eigvalsh(a), 5))


def test_arnoldi_is_deterministic(rng):
    a = rng.standard_normal((120, 120))
    m = pc.matrix(a)
    first = to_np(pc.eigvals_arnoldi(m, 5, 30, 1e-10))
    second = to_np(pc.eigvals_arnoldi(m, 5, 30, 1e-10))
    np.testing.assert_array_equal(first, second)


@pytest.mark.filterwarnings("ignore:pycauset subtract")  # documented: C - C.T counts its bits
def test_arnoldi_default_subspace_on_the_pauli_jordan_closure():
    # The default subspace, max(16 w, 2k + 4w) with blocks of w = 4 on every operator, on the
    # closure 0.5 (C - C^T) of a 4D sprinkle (lazy: a view over C's bits; eager: a stored
    # antisymmetric matrix): the dense solver's top 10 to the tolerance, also with the smallest
    # subspace 2k + 2w. The eigenvalues are +-i mu pairs, compared as sorted imaginary parts (the
    # order within a pair rests on real parts that are rounding noise).
    cs = pc.spacetime.MinkowskiDiamond(4).sprinkle(1500, seed=5)
    D = 0.5 * (cs.C - cs.C.T)
    c = to_np(cs.C).astype(np.float64)
    mu = np.linalg.eigvalsh(0.5j * (c - c.T))  # iD is Hermitian; D's eigenvalues are -i mu
    ref = np.sort(_top_k(mu, 10))
    scale = np.abs(ref).max()
    default = to_np(pc.eigvals_arnoldi(D, 10))
    np.testing.assert_array_equal(default, to_np(pc.eigvals_arnoldi(D, 10, 64)))
    for w in (default, to_np(pc.eigvals_arnoldi(D, 10, 28))):
        assert np.abs(w.real).max() <= 1e-6 * scale
        np.testing.assert_allclose(np.sort(w.imag), ref, rtol=0, atol=1e-6 * scale)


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
# documentation/dev/design/BLOCK_EIGENSOLVER.md): 8 vectors a pass for a lazy closure k (C +- C^T) from
# 32,768 rows (one pass over the bits), one at a time elsewhere; every returned value is checked
# by a fresh product.
_BLOCK_N = 33_000  # the closure's row pass (and so its block product) starts at 32,768 rows


@pytest.fixture(scope="module")
def big_causet():
    return pc.spacetime.MinkowskiDiamond(4).sprinkle(_BLOCK_N, seed=7)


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
            got = native._matrix_block_multiply(a, x, exact=True)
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


def test_block_product_of_a_stored_class_reads_it_once(rng):
    # Memory plan step 4 (528): a stored float64 class multiplies the w vectors in one read of its
    # storage (?gemm / the packed kernel), to rounding; the exact sums are its single products.
    a = rng.standard_normal((50, 50))
    m = pc.matrix(a + a.T)
    x = rng.standard_normal((50, 8))
    np.testing.assert_allclose(pc._native._matrix_block_multiply(m, x), _single_products(m, x), rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(pc._native._matrix_block_multiply(m, x, exact=True), _single_products(m, x))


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
    assert passes8 <= 17, passes8  # (17 at eigvals_arnoldi's default tol 1e-10, 16 at 1e-6)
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
    cs = pc.spacetime.MinkowskiDiamond(4).sprinkle(1200, seed=3)
    c = to_np(cs.C).astype(np.float64)
    a = rng.standard_normal((300, 300))
    for m, dense in ((0.5 * (cs.C - cs.C.T), 0.5 * (c - c.T)), (pc.matrix(a - a.T), a - a.T)):
        w = to_np(pc.eigvals_arnoldi(m, 7))
        mu = np.sort(np.linalg.eigvalsh(-1j * dense))[::-1]
        assert np.all(w.real == 0.0)
        np.testing.assert_allclose(w.imag, [mu[0], -mu[0], mu[1], -mu[1], mu[2], -mu[2], mu[3]],
                                   rtol=0, atol=1e-6 * mu[0])



@pytest.mark.filterwarnings("ignore:pycauset subtract")
@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_closures_and_arnoldi_at_extreme_scales(scale):
    # The Pauli-Jordan closures scaled far (the block solver: see the test above) and a
    # non-symmetric matrix (Arnoldi: Spectra's norms underflowed, "a matrix-vector product is not
    # finite", or overflowed, "Schur decomposition failed"): the unscaled matrix's values times the
    # scale.
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(400, seed=1).C
    c = to_np(C).astype(np.float64)
    sym, skew = scale * (C + C.T), scale * (C - C.T)
    _assert_same_spectrum(to_np(pc.eigvals_arnoldi(sym, 3)) / scale, _top_k(np.linalg.eigvalsh(c + c.T), 3), 1e-8)
    mu = np.linalg.eigvalsh(-1j * (c - c.T))
    _assert_same_spectrum(to_np(pc.eigvals_arnoldi(skew, 4)) / scale, _top_k(1j * mu, 4), 1e-8)
    rng = np.random.default_rng(0)
    S = np.eye(30) + 0.1 * rng.standard_normal((30, 30))
    d = np.r_[10.0, -8.0, 6.0, 4.0, rng.uniform(-1, 1, 26)]
    g = S @ np.diag(d) @ np.linalg.inv(S)
    w = to_np(pc.eigvals_arnoldi(pc.matrix(g * scale), 4)) / scale
    np.testing.assert_allclose(w, d[:4], rtol=1e-8, atol=1e-8)


@pytest.mark.filterwarnings("ignore:pycauset subtract")
def test_low_rank_matrices_and_k_near_n_do_not_run_out_of_directions():
    # A matrix whose Krylov space closes early (rank 2 or 4) grows its basis by random directions.
    # Spectra's generator gave seeds 0 and 1 the same vector and nearby seeds near-dependent ones:
    # k = n - 1 of a rank-2 matrix of order 10 raised "no direction left to expand the basis"
    # (k = n - 2 and n did not), as did 14 small 4D causal sets' closures.
    for n, k in ((10, 9), (10, 8), (11, 9), (100, 40), (100, 99)):
        a = np.zeros((n, n))
        a[0, 1] = a[1, 0] = 1.0
        a[2, 5] = a[5, 2] = 2.0
        sk = np.zeros((n, n))
        sk[0, 1], sk[1, 0] = 3.0, -3.0
        w = to_np(pc.eigvals_arnoldi(pc.matrix(a), k))  # (+-2 and +-1: either sign first)
        np.testing.assert_allclose(np.sort(w[:4]), [-2, -1, 1, 2], atol=1e-12)
        np.testing.assert_allclose(w[4:], 0, atol=1e-12)
        ws = to_np(pc.eigvals_arnoldi(pc.matrix(sk), k))
        np.testing.assert_allclose(ws[:2], [3j, -3j], atol=1e-12)
        np.testing.assert_allclose(ws[2:], 0, atol=1e-12)
    for seed in (81, 5, 12):
        C = pc.spacetime.MinkowskiDiamond(4).sprinkle(11, seed=seed).C
        c = to_np(C).astype(np.float64)
        for M, dense in ((C + C.T, c + c.T), (0.5 * (C - C.T), 0.5 * (c - c.T))):
            w = to_np(pc.eigvals_arnoldi(M, 9))
            want = np.linalg.eigvals(dense)
            np.testing.assert_allclose(np.sort(np.abs(w)), np.sort(np.abs(_top_k(want, 9))), atol=1e-12)


def test_antisymmetric_pairs_are_exact_and_ordered_for_k_near_n():
    # k near n takes the dense solver, whose mu are +- pairs only to rounding (4.358898943540673
    # and -4.358898943540672: sorted by magnitude, -i mu came first). Exact pairs, +i mu first,
    # as from the block solver; real parts exactly 0.
    t = np.array([[0, 1, 2, 0], [-1, 0, 3, 1], [-2, -3, 0, 2], [0, -1, -2, 0.0]])
    rng = np.random.default_rng(0)
    for a in [t] + [(lambda g: g - g.T)(rng.standard_normal((n, n))) for n in (5, 6, 7, 40)]:
        n = a.shape[0]
        for k in range(1, n + 1):
            w = to_np(pc.eigvals_arnoldi(pc.matrix(a), k))
            assert np.all(w.real == 0.0)
            for j in range(0, k - 1, 2):
                if w.imag[j] != 0.0:
                    assert w.imag[j] > 0 and w.imag[j + 1] == -w.imag[j], (n, k, w.imag)


@pytest.mark.timed
def test_k_about_half_of_n_takes_the_dense_solver():
    # The block solver's basis reaching n spans the whole space: n = 600, k = 300 took 67 s (one
    # product a pass, a projected problem of up to 600 solved after each), the dense solver 0.1 s.
    q = np.random.default_rng(4).standard_normal((600, 600))
    for a, skew in ((q + q.T, False), (q - q.T, True)):
        t0 = time.perf_counter()
        w = to_np(pc.eigvals_arnoldi(pc.matrix(a), 300))
        assert time.perf_counter() - t0 < 5.0
        ref = 1j * np.linalg.eigvalsh(-1j * a) if skew else np.linalg.eigvalsh(a)
        _assert_same_spectrum(w, _top_k(ref, 300))
    # The hand-off itself is LAPACK's (eigvalsh / eigvals_skew): Eigen's solvers there took 6-15x
    # their time (n = 2000, k = 1000: 19-23 s against 1.3-3.4).
    q = np.random.default_rng(5).standard_normal((1500, 1500))
    for a in (q + q.T, q - q.T):
        t0 = time.perf_counter()
        pc.eigvals_arnoldi(pc.matrix(a), 750)
        assert time.perf_counter() - t0 < 4.0



@pytest.mark.timed
def test_k_a_sizeable_part_of_n_stays_fast():
    # Below the dense hand-off (k about n / 2), the Ritz values were taken after every product: a
    # projected problem of up to 2k + 2 solved per pass (n = 600, k = 120: 11.5 s; n = 1000,
    # k = 300: 118 s; the links' Pauli-Jordan matrix of a 4D set of 400, k = 120: 2.4 s). Where
    # that costs more than a pass they are taken less often (0.4 s, 4.3 s, 0.25 s).
    q = np.random.default_rng(600).standard_normal((600, 600))
    a = q + q.T
    t0 = time.perf_counter()
    w = to_np(pc.eigvals_arnoldi(pc.matrix(a), 120))
    assert time.perf_counter() - t0 < 4.0
    _assert_same_spectrum(w, _top_k(np.linalg.eigvalsh(a), 120))


@requires_lazy  # (eager: a packed antisymmetric matrix)
@pytest.mark.filterwarnings("ignore:pycauset subtract")
def test_the_real_closure_times_a_complex_vector_reads_the_bits():
    # D = 0.5 (C - C.T) times a complex vector read D's rows as complex values (the dense
    # route: n = 10,000 2-4 s and 3.2 GB): now its products with the real and the
    # imaginary part, each over C's bits, joined; v @ D too.
    cs = pc.spacetime.MinkowskiDiamond(2).sprinkle(2000, seed=3)
    D = 0.5 * (cs.C - cs.C.T)
    c = to_np(cs.C).astype(np.float64)
    d = 0.5 * (c - c.T)
    rng = np.random.default_rng(0)
    v = rng.standard_normal(2000) + 1j * rng.standard_normal(2000)
    pc._native._debug_kernel_log_start()
    try:
        y = to_np(D @ pc.vector(v))
    finally:
        log = pc._native._debug_kernel_log_stop()
    assert "matvec.bit_split" in log
    np.testing.assert_array_equal(y, to_np(D @ pc.vector(v.real)) + 1j * to_np(D @ pc.vector(v.imag)))
    np.testing.assert_allclose(y, d @ v, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(to_np(pc.vector(v) @ D), v @ d, rtol=1e-12, atol=1e-12)

def test_float32_input_refuses_a_tol_below_single_precision():
    # Its products are rounded to float32: tol = 1e-10 ran every restart (minutes at m = 150)
    # before "did not converge"; now a ValueError at once. The default tol converges.
    s = np.random.default_rng(3).standard_normal((200, 200))
    s = (s + s.T).astype(np.float32)
    with pytest.raises(ValueError, match="below float32"):
        pc.eigvals_arnoldi(pc.matrix(s), 8, m=150, tol=1e-10)
    w = to_np(pc.eigvals_arnoldi(pc.matrix(s), 2))
    np.testing.assert_allclose(w, _top_k(np.linalg.eigvalsh(s.astype(np.float64)), 2), rtol=1e-5)


def test_argument_errors_name_the_arguments_given():
    m = pc.matrix(np.eye(3))
    with pytest.raises(ValueError, match=r"k must be positive, got 0"):
        pc.eigvals_arnoldi(m, 0)
    with pytest.raises(ValueError, match=r"k \(2147483648\) exceeds"):  # (the binding's int clamps it)
        pc.eigvals_arnoldi(m, 2**31)
    with pytest.raises(ValueError, match=r"m must be positive, got 0"):
        pc.eigvals_arnoldi(m, 2, m=0)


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


@pytest.mark.parametrize("scale", [1e-200, 1e-150, 1e-16, 1e150, 1e200, 1e300])
def test_block_solver_accuracy_does_not_depend_on_the_matrix_scale(scale):
    # The relative test's floor was Spectra's absolute eps^(2/3): every Ritz value of a matrix of
    # norm 1e-16 (rounding noise) or 1e-150 passed at once, wrong by up to 60% (fuzz against
    # NumPy). It is relative to the largest Ritz value now. Beyond about 1e+-155 the sums of
    # squares (the Gram matrices that orthonormalize the basis, the check's residual norms)
    # underflowed or overflowed: at 1e-200 wrong values passed their check (4.73, 3.0 came back as
    # 3.16, 1.89), at 1e200 "no direction left to expand the basis". (Near 1e-300 the products
    # themselves are subnormal, with fewer digits: no convergence, documented.)
    for seed in range(3):
        g = np.random.default_rng(seed).standard_normal((40, 40))
        for a, ref in (((g + g.T) * scale, None), ((g - g.T) * scale, "skew")):
            w = np.sort(np.abs(to_np(pc.eigvals_arnoldi(pc.matrix(a), 4))))[::-1]
            ev = np.linalg.eigvalsh(a) if ref is None else np.linalg.eigvalsh(-1j * a)
            want = np.sort(np.abs(ev))[::-1][:4]
            np.testing.assert_allclose(w, want, rtol=1e-5)


# ------------------------------------------------------------------ float32 block product
@pytest.mark.parametrize("cls", ["dense", "symmetric"])
def test_float32_top_k_takes_the_float32_block_product(cls, rng):
    # A block of 4 vectors on float32 storage is one ?sgemm a panel (packed: one pass of the
    # float32 kernel), in single precision as float32's matrix-vector product: past the memory 40
    # passes became 10 (EIGEN_PAST_RAM.md). Values as NumPy's in float64 to float32 rounding.
    n = 600
    x = rng.standard_normal((n, n))
    x = (x + x.T) / np.sqrt(2 * n)
    x[:4, :4] += np.diag([30.0, 25.0, 20.0, 15.0])
    a = pc.matrix(x.astype(np.float32))
    if cls == "symmetric":
        a = pc.symmetric(a)
    pc._native._debug_clear_kernel_trace()
    w = np.sort(to_np(pc.eigvalsh(a, k=4)))
    assert pc._native._debug_last_kernel_trace() in ("cpu.block.sgemm", "cpu.block.packed")
    want = np.sort(np.linalg.eigvalsh(x.astype(np.float32).astype(np.float64)))[-4:]
    np.testing.assert_allclose(w, want, rtol=2e-6)


def test_float32_top_k_residual_floor_is_float32s(rng):
    # The solver's block products (?sgemm) and the check's fresh ones round apart by about
    # eps32 sqrt(n) of the largest value, the size of the default tol 1e-6: with float64's floor
    # eigh(float32, k=7) at n = 900 raised "failed its residual check" on 15 of 20 seeds (PR 590's
    # review). The floor is 4 eps32 sqrt(n) |w_1| for float32 storage.
    n, k = 900, 7
    for _ in range(6):
        x = rng.standard_normal((n, n))
        x = (x + x.T) / np.sqrt(2 * n)
        x[:k, :k] += np.diag(rng.uniform(5, 30, size=k))
        w, v = pc.eigh(pc.matrix(x.astype(np.float32)), k=k)
        want = np.sort(np.linalg.eigvalsh(x.astype(np.float32).astype(np.float64)))[-k:]
        np.testing.assert_allclose(np.sort(to_np(w)), want, rtol=1e-5)


# ------------------------------------------------------------------ general input on the block solver
# A general (not exactly symmetric or antisymmetric) matrix takes the block Krylov-Schur solver
# too (EIGEN_PAST_RAM.md §3a): blocks of vectors a pass, real Ritz values and conjugate pairs from
# the projection's real Schur form, every returned pair checked by a fresh product. It does so
# where the plan reads the matrix past the memory (below, Arnoldi is faster in memory); these
# tests ask for it by name to reach it at small n.
@pytest.fixture
def general_block():
    old = pc._native._set_eigen_general_route(2)
    yield
    pc._native._set_eigen_general_route(old)


@pytest.mark.parametrize("n,k", [(400, 20), (400, 50), (900, 30)])
def test_general_topk_finds_the_largest_set_of_a_random_matrix(n, k, rng, general_block):
    # The values of a random matrix fill a disc: the k largest are barely apart from the rest. A
    # basis of about 2k returned a wrong set at k = 20-50 (the default is at least 4k + 20).
    a = rng.standard_normal((n, n))
    w = to_np(pc.eigvals(pc.matrix(a), k=k))
    ref = np.linalg.eigvals(a)
    cut = np.sort(np.abs(ref))[::-1]
    if cut[k - 1] - cut[k] <= 1e-6 * cut[0]:
        pytest.skip("the k-th and (k+1)-th magnitudes tie")
    _assert_same_spectrum(w, _top_k(ref, k), rtol=1e-6)


def test_general_topk_conjugate_pairs_and_real_values(rng, general_block):
    # Planted: 3 +- 4i (|5|), a real 4.5, 2 +- 2i (|2.83|) over a spectrum within |z| < 1.
    n = 300
    blocks = np.zeros((n, n))
    blocks[0:2, 0:2] = [[3.0, 4.0], [-4.0, 3.0]]
    blocks[2, 2] = 4.5
    blocks[3:5, 3:5] = [[2.0, 2.0], [-2.0, 2.0]]
    blocks[5:, 5:] = np.diag(rng.uniform(-0.9, 0.9, n - 5))
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    a = q @ blocks @ q.T
    for k in (1, 2, 3, 5):
        w = to_np(pc.eigvals(pc.matrix(a), k=k))
        want = _top_k(np.linalg.eigvals(a), k)
        assert len(w) == k
        np.testing.assert_allclose(np.sort(np.abs(w)), np.sort(np.abs(want)), rtol=1e-8)
    w, v = pc.eig(pc.matrix(a), k=5)
    w, v = to_np(w), to_np(v)
    for j in range(5):
        x = v[:, j]
        assert abs(np.linalg.norm(x) - 1.0) < 1e-10
        assert np.linalg.norm(a @ x - w[j] * x) <= 1e-8 * abs(w[j])
    # Both members of each pair, the positive imaginary part first (topk_order).
    np.testing.assert_allclose(w[:2], [3 + 4j, 3 - 4j], rtol=1e-8)


def test_general_topk_file_backed_and_deterministic(force_disk, rng, general_block):
    a = rng.standard_normal((250, 250)) + np.diag(np.linspace(30, 40, 250))
    m = pc.matrix(a)
    assert m.backing_file != ":memory:"
    # (tol 1e-10: the default 1e-6 for values alone bounds the residual, and this non-normal
    # matrix's values move by about 4e-7 of the largest at that residual.)
    first = to_np(pc.eigvals(m, k=6, tol=1e-10))
    np.testing.assert_array_equal(first, to_np(pc.eigvals(m, k=6, tol=1e-10)))
    _assert_same_spectrum(first, _top_k(np.linalg.eigvals(a), 6), rtol=1e-8)


def test_general_input_gives_the_same_values_on_arnoldi_and_the_block_solver(force_disk, rng):
    # The route is the plan's: Arnoldi while the file stays in memory, the block solver past it;
    # both return the same top-k. A window of the file is planned by its own bytes.
    a = rng.standard_normal((300, 300)) + np.diag(np.linspace(20, 30, 300))
    m = pc.matrix(a)
    assert m.backing_file != ":memory:"
    arnoldi = to_np(pc.eigvals(m, k=6, tol=1e-10))
    old = pc.get_memory_limit()
    pc.set_memory_limit(1)
    try:
        block = to_np(pc.eigvals(m, k=6, tol=1e-10))
    finally:
        pc.set_memory_limit(old)
    # (Moduli: the 6th value may be either member of a conjugate pair.)
    want = np.sort(np.abs(_top_k(np.linalg.eigvals(a), 6)))
    np.testing.assert_allclose(np.sort(np.abs(arnoldi)), want, rtol=1e-8)
    np.testing.assert_allclose(np.sort(np.abs(block)), want, rtol=1e-8)


@pytest.mark.parametrize("route", [1, 2])
@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_a_conjugate_pair_cut_by_k_returns_its_positive_member_on_both_routes(k, route):
    # The order's tie rule: the larger real part, then the larger imaginary part. Arnoldi returned
    # 1.55 - 20.58i for k = 1 of this matrix (catalog 721); the block solver +20.58i.
    a = np.random.default_rng(3).standard_normal((400, 400))
    ref = np.linalg.eigvals(a)
    top = ref[np.argsort(-np.abs(ref), kind="stable")]
    want = []
    for z in top:  # each pair +i first, as the documented order
        p = complex(z.real, abs(z.imag))
        if p not in want:
            want += [p] if z.imag == 0 else [p, p.conjugate()]
    want = np.asarray(want[:k])
    old = pc._native._set_eigen_general_route(route)  # 1 Arnoldi, 2 the block solver
    try:
        got = to_np(pc.eigvals(pc.matrix(a), k=k))
    finally:
        pc._native._set_eigen_general_route(old)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6 * abs(want[0]))
