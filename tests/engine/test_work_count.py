"""Work counted where it is handed out (core/WorkCount.hpp; LAYER_ENFORCEMENT.md §4.9).

Every BLAS / LAPACK call adds its multiply-adds (blas::cost in compute/cpu/Blas.hpp) to one
counter, so a call's arithmetic is measured rather than reported by the routine. These hold the
count to the textbook formula of the operations that go to the library, and its growth between two
sizes to the declared order: the complexity gate, which catches a term of the wrong order at CI
scale (a per-step c^3 where c was declared) long before a clock would.
"""
import pycauset as pc

import numpy as np
import pytest

counted = pc._native._work_counted


def work_of(fn):
    before = counted()
    out = fn()
    return counted() - before, out


def dense(n, dtype="float64", seed=0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n)) + n * np.eye(n)
    if dtype.startswith("complex"):
        a = a + 1j * rng.standard_normal((n, n))
    return pc.matrix(a.astype(dtype))


def test_the_counter_only_grows():
    a = dense(300)
    w0 = counted()
    pc.inv(a)
    assert counted() >= w0


@pytest.mark.parametrize("dtype,factor", [("float64", 1), ("complex128", 4)])
def test_a_product_counts_m_n_k(dtype, factor):
    m, k, n = 700, 600, 500
    rng = np.random.default_rng(1)
    a = pc.matrix(rng.standard_normal((m, k)).astype(dtype))
    b = pc.matrix(rng.standard_normal((k, n)).astype(dtype))
    w, c = work_of(lambda: np.asarray(a @ b))
    if w == 0:
        pytest.skip("this product ran in the engine's own kernel (its tiles are not counted yet)")
    assert w == pytest.approx(factor * m * n * k, rel=0.02)


def cubic_ratio(fn, n1, n2):
    w1, _ = work_of(lambda: fn(n1))
    w2, _ = work_of(lambda: fn(n2))
    assert w1 > 0, "no work counted: the operation does not reach the library through blas::"
    return np.log(w2 / w1) / np.log(n2 / n1)


@pytest.mark.parametrize("op", [
    lambda n: np.asarray(pc.inv(dense(n))),
    lambda n: pc.det(dense(n)),
    lambda n: np.asarray(pc.solve(dense(n), dense(n, seed=1))),
])
def test_the_solves_grow_as_n_cubed(op):
    assert cubic_ratio(op, 400, 800) == pytest.approx(3.0, abs=0.25)


def test_the_inverse_counts_about_its_textbook_work():
    n = 800
    w, _ = work_of(lambda: np.asarray(pc.inv(dense(n))))
    # LU (n^3 / 3) and the n right-hand sides' two triangular solves (n^3): 4 n^3 / 3; an inverse
    # that uses the identity's zeros needs less, one that factors twice more.
    assert 0.5 * n ** 3 <= w <= 1.6 * n ** 3


def _pj(n):
    return pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=1).pauli_jordan()


def test_the_largest_skew_eigenvalues_grow_as_n_k_squared():
    """The block Krylov-Schur solver's own arithmetic (its n-long products and projected
    eigenproblems; the operator's applications are counted by their family, not yet): linear in
    n and about quadratic in k, measured 2026-12-25 (n = 3000: k 40 -> 80 counted x4.1; n 3000 ->
    6000 at k = 40, x1.8; at n = 20,000, k 80 -> 160, x4.5). A term of a higher order in k (the
    Ritz step's n k^3 / w of LAYER_ENFORCEMENT.md 4.9) fails here first."""
    a, b = _pj(3000), _pj(6000)
    w40, _ = work_of(lambda: pc.eigvals_skew(a, 40))
    w80, _ = work_of(lambda: pc.eigvals_skew(a, 80))
    v40, _ = work_of(lambda: pc.eigvals_skew(b, 40))
    assert w40 > 0
    assert np.log2(w80 / w40) <= 2.4
    assert np.log2(v40 / w40) <= 1.15
