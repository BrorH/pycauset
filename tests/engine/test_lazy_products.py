"""Lazy products (LAZY.md L3.1, "deferred storage").

`A @ B` for float / complex dense operands, and the causal path count `C @ C`, return the eager
result's class with pending storage: the first read of the elements computes them (the eager
path, once). Matrix-vector products, sum and trace read the recipe instead and never compute
the product. Each test compares with NumPy and checks, through `is_lazy` and the kernel trace,
what work happened (asymptotic tests, not timings).
"""
from __future__ import annotations

import threading

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import eager, requires_lazy, to_np

native = pc._native
N = 300


@pytest.fixture(scope="module")
def mats():
    rng = np.random.default_rng(11)
    a = rng.standard_normal((N, N))
    b = rng.standard_normal((N, N))
    return a, b, pc.matrix(a), pc.matrix(b)


@requires_lazy
def test_product_is_lazy_with_the_eager_class_and_values(mats):
    a, b, A, B = mats
    P = A @ B
    assert P.is_lazy and type(P) is pc.DenseMatrix and P.dtype == "float64" and P.shape == (N, N)
    assert native._debug_last_kernel_trace() == "lazy.matmul"
    with eager():
        E = A @ B
    assert not E.is_lazy and type(E) is type(P) and E.dtype == P.dtype
    np.testing.assert_array_equal(to_np(P), to_np(E))  # computed by the eager path: same bits
    assert not P.is_lazy  # the read computed it
    np.testing.assert_allclose(to_np(P), a @ b, rtol=1e-12, atol=1e-10)


@requires_lazy
@pytest.mark.parametrize("dt", ["float32", "complex_float64"])
def test_product_dtypes(dt):
    rng = np.random.default_rng(2)
    a = rng.standard_normal((N, 40)).astype(np.float64)
    b = rng.standard_normal((40, N)).astype(np.float64)
    if dt.startswith("complex"):
        a = a + 1j * rng.standard_normal(a.shape)
    A, B = pc.matrix(a, dtype=dt), pc.matrix(b, dtype=dt)
    P = A @ B
    assert P.is_lazy and P.dtype == dt
    np.testing.assert_allclose(to_np(P), to_np(A) @ to_np(B), rtol=1e-5, atol=1e-4)


@requires_lazy
def test_matvec_of_a_product_is_two_matvecs(mats):
    a, b, A, B = mats
    x = np.linspace(-1, 1, N)
    P = A @ B
    y = P @ pc.vector(x)
    assert native._debug_last_kernel_trace() == "lazy.matvec" and P.is_lazy  # A @ B never formed
    np.testing.assert_allclose(to_np(y), a @ (b @ x), rtol=1e-10, atol=1e-9)
    z = pc.vector(x) @ P
    assert native._debug_last_kernel_trace() == "lazy.vecmat" and P.is_lazy
    np.testing.assert_allclose(to_np(z), (x @ a) @ b, rtol=1e-10, atol=1e-9)


@requires_lazy
def test_chain_is_reordered_for_a_narrow_right_hand_side(mats):
    a, b, A, B = mats
    x = np.arange(N * 3, dtype=np.float64).reshape(N, 3) / N
    P = A @ B
    Y = P @ pc.matrix(x)
    assert native._debug_last_kernel_trace() == "lazy.matmul.reordered" and P.is_lazy
    np.testing.assert_allclose(to_np(Y), a @ (b @ x), rtol=1e-10, atol=1e-8)
    Q = (A @ B) @ A  # a square third factor: nested, still lazy (depth 2)
    assert Q.is_lazy
    v = np.ones(N)
    np.testing.assert_allclose(to_np(Q @ pc.vector(v)), a @ (b @ (a @ v)), rtol=1e-9, atol=1e-7)
    assert Q.is_lazy
    np.testing.assert_allclose(to_np(Q), a @ b @ a, rtol=1e-9, atol=1e-7)


@requires_lazy
def test_sum_and_trace_of_a_product_do_not_compute_it(mats):
    a, b, A, B = mats
    P = A @ B
    assert pc.sum(P) == pytest.approx(float((a @ b).sum()), rel=1e-9, abs=1e-6)
    assert native._debug_last_kernel_trace() == "lazy.sum" and P.is_lazy
    assert pc.trace(P) == pytest.approx(float(np.trace(a @ b)), rel=1e-9, abs=1e-6)
    assert P.is_lazy


@requires_lazy
def test_causal_path_count_is_lazy_and_exact():
    n = 400
    C = pc.causal_matrix(n)
    c = to_np(C).astype(np.int64)
    P = C @ C
    assert P.is_lazy and type(P) is pc.TriangularMatrix and P.dtype == "int16"  # n - 2 = 398
    assert pc.sum(P) == int((c @ c).sum())  # the number of 2-chains: (1^T C)(C 1), exact
    assert P.is_lazy and pc.trace(P) == 0 and P.is_lazy
    x = np.linspace(0, 1, n)
    np.testing.assert_allclose(to_np(P @ pc.vector(x)), c @ (c @ x), rtol=1e-12, atol=1e-9)
    assert P.is_lazy
    np.testing.assert_array_equal(to_np(P), c @ c)
    assert not P.is_lazy


@requires_lazy
def test_value_semantics_and_writes(mats):
    a, b, _, _ = mats
    A, B = pc.matrix(a), pc.matrix(b)
    P = A @ B
    A[0, 0] = 1e6  # after the product: P is the product of the old A
    np.testing.assert_allclose(to_np(P), a @ b, rtol=1e-12, atol=1e-10)
    Q = A @ B
    Q[1, 2] = 7.0  # a write computes the elements first
    expected = to_np(A) @ b
    expected[1, 2] = 7.0
    np.testing.assert_allclose(to_np(Q), expected, rtol=1e-12, atol=1e-8)


@requires_lazy
def test_views_of_a_product_read_its_elements(mats):
    a, b, A, B = mats
    P = A @ B
    np.testing.assert_allclose(to_np(2 * P.T), 2 * (a @ b).T, rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(to_np(P[3:7, 10:12]), (a @ b)[3:7, 10:12], rtol=1e-12, atol=1e-10)
    assert pc.max(P) == pytest.approx((a @ b).max())


def test_small_products_and_named_results_are_eager():
    A = pc.matrix(np.ones((10, 10)))
    assert not (A @ A).is_lazy
    with eager():
        big = pc.matrix(np.ones((N, N)))
        assert not (big @ big).is_lazy


def test_shape_errors_raise_at_creation(mats):
    _, _, A, _ = mats
    with pytest.raises(ValueError):
        A @ pc.matrix(np.ones((N + 1, 4)))


@requires_lazy
def test_concurrent_first_reads_compute_once(mats):
    a, b, A, B = mats
    P = A @ B
    results, errors = [], []

    def read():
        try:
            results.append(to_np(P))
        except Exception as e:  # pragma: no cover - reported below
            errors.append(e)

    threads = [threading.Thread(target=read) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and len(results) == 6
    for r in results[1:]:
        np.testing.assert_array_equal(r, results[0])


@requires_lazy
def test_save_and_load_a_pending_product(mats, tmp_path):
    a, b, A, B = mats
    P = A @ B
    path = tmp_path / "p.pycauset"
    pc.save(P, path)
    np.testing.assert_allclose(to_np(pc.load(path)), a @ b, rtol=1e-12, atol=1e-10)


@requires_lazy
def test_views_of_products_are_read_through_the_recipe_at_any_depth(mats):
    # A factor and a transpose on a pending product (or nested in a chain) are applied by the
    # consumers: s (A B) x = A (B (s x)), (A B)^T x = B^T (A^T x). Nothing per expression.
    a, b, A, B = mats
    x = np.linspace(-1, 1, N)
    X = np.arange(N * 2, dtype=np.float64).reshape(N, 2) / N
    cases = {
        "2*(A@B)": (lambda: 2 * (A @ B), 2 * (a @ b)),
        "(A@B).T": (lambda: (A @ B).T, (a @ b).T),
        "-0.5*(A@B).T": (lambda: -0.5 * (A @ B).T, -0.5 * (a @ b).T),
        "((2*(A@B)).T)@A": (lambda: (2 * (A @ B)).T @ A, (2 * (a @ b)).T @ a),
        "A@(3*(B@A))": (lambda: A @ (3 * (B @ A)), a @ (3 * (b @ a))),
    }
    for name, (build, ref) in cases.items():
        P = build()
        y = P @ pc.vector(x)
        assert native._debug_last_kernel_trace() == "lazy.matvec", name
        np.testing.assert_allclose(to_np(y), ref @ x, rtol=1e-9, atol=1e-6, err_msg=name)
        z = pc.vector(x) @ P
        assert native._debug_last_kernel_trace() == "lazy.vecmat", name
        np.testing.assert_allclose(to_np(z), x @ ref, rtol=1e-9, atol=1e-6, err_msg=name)
        Y = P @ pc.matrix(X)
        assert native._debug_last_kernel_trace() == "lazy.matmul.reordered", name
        np.testing.assert_allclose(to_np(Y), ref @ X, rtol=1e-9, atol=1e-6, err_msg=name)
        assert pc.sum(P) == pytest.approx(float(ref.sum()), rel=1e-9, abs=1e-6), name
        assert native._debug_last_kernel_trace() == "lazy.sum", name
        assert pc.trace(P) == pytest.approx(float(np.trace(ref)), rel=1e-9, abs=1e-6), name
        assert P.is_lazy and P._pending, name  # nothing above computed the product
        np.testing.assert_allclose(to_np(P), ref, rtol=1e-9, atol=1e-6, err_msg=name)


@requires_lazy
def test_views_of_path_counts_stay_exact():
    n = 300
    C = pc.causal_matrix(n)
    c = to_np(C).astype(np.int64)
    P = C @ C
    assert pc.sum(P.T) == int((c @ c).sum()) and P._pending
    x = np.linspace(0, 1, n)
    np.testing.assert_allclose(to_np(P.T @ pc.vector(x)), (c @ c).T @ x, rtol=1e-12, atol=1e-9)
    assert native._debug_last_kernel_trace() == "lazy.matvec" and P._pending
    # (An integer factor, 3 * P, needs P's exact extremes for its dtype (value bounds): computed.)
    assert pc.sum(3 * P) == 3 * int((c @ c).sum())


@requires_lazy
def test_float_matrix_power_times_a_vector_is_k_matvecs(mats):
    # matrix_power is binary exponentiation through @, so a float power is a tree of pending
    # products and A^k x is k matrix-vector products (LAZY.md L3.3).
    a, _, A, _ = mats
    x = np.linspace(-1, 1, N)
    P = pc.matrix_power(A / N, 6)
    assert P._pending
    y = P @ pc.vector(x)
    assert native._debug_last_kernel_trace() == "lazy.matvec" and P._pending
    np.testing.assert_allclose(to_np(y), np.linalg.matrix_power(a / N, 6) @ x, rtol=1e-9, atol=1e-12)


# Catalog 492: parts of a pending float product from its operands, the product left pending.
# Windows and elements are bit for bit the whole product's values: the blocks of its grid they
# touch, each the same BLAS call. Small panels give these small products the grid of large ones.
@pytest.fixture
def small_grid():
    previous = native._set_gemm_panel_flops(1e7)
    yield
    native._set_gemm_panel_flops(previous)


def _grid_operands(dt, transposed_left=False):
    rng = np.random.default_rng(7)
    m, k, n = 1100, 40, 4300  # 4 row panels by 3 column blocks (the last 204 wide)
    a = rng.standard_normal((k, m) if transposed_left else (m, k))
    b = rng.standard_normal((k, n))
    if dt.startswith("complex"):
        a = a + 1j * rng.standard_normal(a.shape)
        b = b + 1j * rng.standard_normal(b.shape)
    A, B = pc.matrix(a, dtype=dt), pc.matrix(b, dtype=dt)
    return (A.T if transposed_left else A), B


@requires_lazy
@pytest.mark.filterwarnings("ignore:pycauset matmul")  # f32@f64 is float32 (the case's point)
@pytest.mark.parametrize("case", ["float64", "float32", "complex_float64", "A.T@B", "A.H@B", "2*P", "P.T", "f32@f64"])
def test_windows_of_a_float_product_are_its_values_bit_for_bit(small_grid, case):
    dt = case if case in ("float32", "complex_float64") else "float64"
    A, B = _grid_operands("complex_float64" if case == "A.H@B" else dt, transposed_left=case in ("A.T@B", "A.H@B"))
    if case == "A.H@B":
        A = A.conj()
    if case == "f32@f64":
        A = A.astype("float32")
    view = {"2*P": lambda q: 2 * q, "P.T": lambda q: q.T}.get(case, lambda q: q)

    def make():  # the part's matrix and the pending product it reads (a factor view is always "lazy")
        q = A @ B
        return view(q), q

    whole = to_np(make()[0])  # computed whole: the oracle, bit for bit
    keys = [(0, 0), (300, 2100), (1099, 4299), (slice(10, 20), slice(2040, 2060)), (slice(270, 280), slice(5, 9)),
            (slice(0, 4), slice(None))]
    if case == "P.T":
        keys = [(j, i) for i, j in keys[:5]] + [(slice(None), slice(0, 4))]
    for key in keys:
        P, Q = make()
        got = P[key]
        np.testing.assert_array_equal(got if np.isscalar(got) else to_np(got), whole[key])
        assert Q.is_lazy, key  # only the blocks the part touches were computed
    # Element reads: the first quarter of the blocks' count, then the product is computed once.
    P, Q = make()
    vals = [P[i, 17] for i in range(0, 1100, 100)]
    assert vals == list(whole[0:1100:100, 17]) and not Q.is_lazy


@requires_lazy
def test_parts_of_a_product_of_one_call_compute_it():
    rng = np.random.default_rng(3)
    a, b = rng.standard_normal((200, 30)), rng.standard_normal((30, 200))
    P = pc.matrix(a) @ pc.matrix(b)
    assert P[2:5, 7:9].shape == (3, 2) and not P.is_lazy  # one BLAS call: a window is the whole call


@requires_lazy
@pytest.mark.parametrize("dt", ["float64", "float32", "complex_float64"])
@pytest.mark.parametrize("offset", [0, 5, -7])
def test_diagonal_of_a_product_does_not_compute_it(dt, offset):
    rng = np.random.default_rng(4)
    a, b = rng.standard_normal((310, 90)), rng.standard_normal((90, 280))
    if dt.startswith("complex"):
        a, b = a + 1j * rng.standard_normal(a.shape), b + 1j * rng.standard_normal(b.shape)
    A, B = pc.matrix(a, dtype=dt), pc.matrix(b, dtype=dt)
    tol = dict(rtol=1e-4, atol=1e-4) if dt == "float32" else dict(rtol=1e-12, atol=1e-10)
    for view, want in ((lambda q: q, a @ b), (lambda q: q.T, (a @ b).T), (lambda q: 3 * q, 3 * (a @ b)),
                       (lambda q: q.H, (a @ b).conj().T)):
        Q = A @ B
        P = view(Q)
        d = pc.diagonal(P, offset)
        # (A conjugated complex view of a product reads its elements.)
        assert d.dtype == dt and Q.is_lazy == (not (P.is_conjugated() and dt.startswith("complex")))
        np.testing.assert_allclose(np.asarray(d), np.diagonal(want, offset), **tol)
    assert pc.diagonal(A @ B, 400).shape == (0,)
