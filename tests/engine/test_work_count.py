"""Work counted where it is handed out (core/WorkCount.hpp; LAYER_ENFORCEMENT.md §4.9).

Every BLAS / LAPACK call adds its multiply-adds (blas::cost in compute/cpu/Blas.hpp) to the
counter's `library` kind, and the engine's own loops add theirs to its `kernels` kind (a family's
elements; an operator application that reaches no library: the order layer's products, the packed
and half-precision matrix-vector kernels), so a call's arithmetic is measured rather than reported
by the routine. These hold the
count to the textbook formula of the operations that go to the library, and its growth between two
sizes to the declared order: the complexity gate, which catches a term of the wrong order at CI
scale (a per-step c^3 where c was declared) long before a clock would.
"""
import pycauset as pc

import numpy as np
import pytest

from tests.conftest import LAZY

counted = pc._native._work_counted


def work_of(fn, kind=""):
    before = counted(kind)
    out = fn()
    return round(counted(kind) - before, 3), out  # (a running sum of doubles: 2249999.99999997)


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
    eigenproblems, the library kind; the operator's applications are the kernels kind, below):
    linear in n and about quadratic in k, measured 2026-12-25 (n = 3000: k 40 -> 80 counted x4.1;
    n 3000 -> 6000 at k = 40, x1.8; at n = 20,000, k 80 -> 160, x4.5). A term of a higher order in
    k (the Ritz step's n k^3 / w of LAYER_ENFORCEMENT.md 4.9) fails here first."""
    a, b = _pj(3000), _pj(6000)
    w40, _ = work_of(lambda: pc.eigvals_skew(a, 40), "library")
    w80, _ = work_of(lambda: pc.eigvals_skew(a, 80), "library")
    v40, _ = work_of(lambda: pc.eigvals_skew(b, 40), "library")
    assert w40 > 0
    assert np.log2(w80 / w40) <= 2.4
    assert np.log2(v40 / w40) <= 1.15


# ---- the engine's own kernels -------------------------------------------------------------------


def _pairs(n):
    return n * (n - 1) / 2  # a causal matrix's strict upper triangle


def _stored(n):
    """The bits a causal matrix stores: its strict upper triangle, or the triangle with its
    diagonal (a triangle of the class that stores one)."""
    return (n * (n - 1) / 2, n * (n + 1) / 2)


def _causal(n, seed=1):
    """A stored causal matrix of n elements (its bits, no points behind them)."""
    rng = np.random.default_rng(seed)
    return pc.matrix(np.triu(rng.random((n, n)) < 0.3, 1))


def test_an_operator_application_counts_its_stored_pairs():
    """The eigensolvers' block product of a closure C - C^T over stored bits: one pass over the
    bits for the w vectors, gathering and scattering: 2 lanes of each stored pair."""
    n, w = 2000, 4
    c = _causal(n)
    k = c - c.T
    x = np.random.default_rng(2).standard_normal((n, w))
    units, _ = work_of(lambda: pc._native._matrix_block_multiply(k, x), "kernels")
    assert units in [2 * w * s for s in _stored(n)]


def test_a_bit_matvec_counts_its_stored_pairs():
    """A bit matrix times a float64 vector: the exact sums lift each value onto a few digits (the
    lanes, padded to a power of two), and each lane takes each stored pair once."""
    n = 3000
    c = _causal(n)
    x = pc.vector(np.random.default_rng(3).standard_normal(n))
    units, _ = work_of(lambda: np.asarray(c @ x), "kernels")
    assert units in [lanes * s for lanes in (1, 2, 4, 8) for s in (*_stored(n), n * n)]  # (a dense bit class: n^2)


def test_a_packed_matvec_counts_its_stored_values():
    n = 2000
    rng = np.random.default_rng(4)
    t = pc.matrix(np.triu(rng.standard_normal((n, n))))
    if t.structure != "triangular" if hasattr(t, "structure") else False:
        pytest.skip("no triangular class from an upper triangle here")
    x = pc.vector(rng.standard_normal(n))
    units, y = work_of(lambda: np.asarray(t @ x), "kernels")
    lib, _ = work_of(lambda: np.asarray(t @ x), "library")
    assert units + lib >= n * (n + 1) / 2 * 0.99


def test_the_skew_eigenvalues_count_their_operator_applications():
    """eigvals_skew of a Pauli-Jordan operator: its applications go to the order layer's product
    (never a library), so the kernels kind holds them. Each is at least the n w work of reading
    its block and at most the bits' 2 w n^2 / 2; their number is the solver's passes, which a
    larger k only raises about linearly (a basis of c ~ k takes c / w expansions). Measured
    2026-12-25, n = 3000: k 40 -> 80, x1.57 in units (14.7 M -> 23.0 M), against the library
    kind's 491 M -> 1,764 M: the solver's own arithmetic, not its operator, is the cost."""
    a = _pj(3000)
    if not LAZY:
        # P is written out, and a stored matrix of this size goes to LAPACK whole: no operator, no
        # application. (Until PR 1203 the count here was n^2: a converted copy of P.)
        assert work_of(lambda: pc.eigvals_skew(a, 40), "library")[0] > 0
        return
    b = _pj(6000)
    k40, _ = work_of(lambda: pc.eigvals_skew(a, 40), "kernels")
    k80, _ = work_of(lambda: pc.eigvals_skew(a, 80), "kernels")
    v40, _ = work_of(lambda: pc.eigvals_skew(b, 40), "kernels")
    assert k40 > 0, "the operator's applications are not counted"
    assert np.log2(k80 / k40) <= 1.5
    # A 2D sprinkling's relation has a dominance chart: an application is its sweeps, n log n
    # (measured 2026-12-25: n 3000 -> 6000 at k = 40, x2.12), never the n^2 of its bits.
    assert np.log2(v40 / k40) <= 1.3


@pytest.mark.parametrize("make,expect", [
    (lambda a: a + a, lambda n: n * n),
    (lambda a: pc.sqrt(pc.abs(a)) if hasattr(pc, "sqrt") else a + a, lambda n: n * n),
])
def test_an_element_wise_family_counts_its_elements(make, expect):
    n = 1500
    a = pc.matrix(np.random.default_rng(5).standard_normal((n, n)))
    units, out = work_of(lambda: np.asarray(make(a)), "kernels")
    assert units >= expect(n)
    assert units <= 4 * expect(n)  # (a call of two families: abs, then sqrt; the export's own)


def test_a_reduction_counts_its_operand():
    n = 1500
    a = pc.matrix(np.random.default_rng(6).standard_normal((n, n)))
    units, _ = work_of(lambda: pc.sum(a), "kernels")
    assert units == pytest.approx(n * n, rel=1e-9)


def test_a_family_grows_with_its_elements():
    """The complexity gate on a family: twice the side, four times the counted elements."""
    def add(n):
        a = pc.matrix(np.ones((n, n)))
        return work_of(lambda: np.asarray(a + a), "kernels")[0]
    assert np.log2(add(1600) / add(800)) == pytest.approx(2.0, abs=0.05)


# ---- the engine's own products ------------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["int64", "int32", "float64", "complex128"])
def test_every_product_counts_at_least_m_n_k(dtype):
    """Every dense product is counted, whichever kernel takes it (BLAS, exact float64 panels of
    integers, the 128-bit integer loop): never less than its m n k terms, and within the few
    digit products an exact integer product takes."""
    m, k, n = 300, 250, 200
    rng = np.random.default_rng(7)
    def values(shape):
        return rng.integers(-50, 50, shape) if dtype.startswith("int") else rng.standard_normal(shape)
    a = pc.matrix(values((m, k)).astype(dtype))
    b = pc.matrix(values((k, n)).astype(dtype))
    w, _ = work_of(lambda: np.asarray(a @ b))
    factor = 4 if dtype.startswith("complex") else 1
    assert factor * m * n * k <= w <= 12 * factor * m * n * k


def test_the_path_counts_count_their_terms():
    """C @ C of a causal matrix (the order layer's path counts): the n (n - 1) (n - 2) / 6 terms
    i < k < j."""
    n = 1200
    c = pc.causal_matrix(np.triu(np.random.default_rng(8).random((n, n)) < 0.2, 1))
    w, _ = work_of(lambda: np.asarray(c @ c), "kernels")
    assert w >= n * (n - 1) * (n - 2) / 6
