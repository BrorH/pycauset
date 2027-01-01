"""A BLAS or LAPACK routine works in memory: what it reads is there or was read once into the call's memory, and what it
writes into a file goes through the shared writer (MEMORY_PLAN.md §3.9; the C++ half: tests/test_in_memory.cpp).

The I/O check of every test (tests/conftest.py) names a byte of a file written past the writer."""
import pycauset as pc

import numpy as np
import pytest

from tests.conftest import eager, pinned_room, to_np

nat = pc._native
N = 1300  # a float64 result is 13 MB: a file under a limit of 1 MiB


@pytest.fixture
def checked():
    checking = nat._io_ledger_checking()
    nat._io_ledger_set_checking(True)
    nat._io_ledger_breaches()
    yield
    got = nat._io_ledger_breaches()
    nat._io_ledger_set_checking(checking)
    assert not got, got


@pytest.mark.parametrize("lazy", [True, False])
@pytest.mark.parametrize("call", ["power", "square", "mixed", "column", "gram"])
def test_a_product_into_a_file_reports_what_it_writes(checked, call, lazy):
    """BLAS writes the result's file mapping, and the writer's budget and the check knew nothing of it (found with piece
    F2b, 31 December 2026)."""
    a = np.random.default_rng(1).standard_normal((N, N))
    D, E = pc.matrix(a), pc.matrix(a.astype(np.float32))
    f = {
        "power": (lambda: pc.matrix_power(D, 3), lambda: a @ a @ a),
        "square": (lambda: D @ D, lambda: a @ a),
        "mixed": (lambda: E @ D, lambda: a.astype(np.float32) @ a),
        "column": (lambda: D[:, :1] @ D[:1, :], lambda: a[:, :1] @ a[:1, :]),
        "gram": (lambda: D.T @ D, lambda: a.T @ a),
    }[call]
    limit = pc.get_memory_limit()
    pc.set_memory_limit(1 << 20)
    try:
        if lazy:
            r = pc.materialize(f[0]())
        else:
            with eager():
                r = f[0]()
        file = r.backing_file != ":memory:"
    finally:
        pc.set_memory_limit(limit)
    assert file
    np.testing.assert_allclose(to_np(r), f[1](), rtol=1e-9, atol=1e-3 if r.dtype == "float32" else 1e-6)


CALLS = {
    "eigh": lambda m, b: pc.eigh(pc.symmetric(m + m.T)),
    "eigvalsh": lambda m, b: pc.eigvalsh(pc.symmetric(m + m.T)),
    "eig": lambda m, b: pc.eig(m),
    "eigvals": lambda m, b: pc.eigvals(m),
    "svd": lambda m, b: pc.svd(m),
    "qr": lambda m, b: pc.qr(m),
    "lu": lambda m, b: pc.lu(m),
    "inv": lambda m, b: pc.inv(m),
    "inv of a triangle": lambda m, b: pc.inv(pc.triu(m)),
    "inv of a symmetric matrix": lambda m, b: pc.inv(pc.symmetric(m + m.T)),
    "pinv": lambda m, b: pc.pinv(m),
    "solve": lambda m, b: pc.solve(m, b),
    "lstsq": lambda m, b: pc.lstsq(m, b),
    "cholesky": lambda m, b: pc.cholesky(m @ m.conj().T),
    "cho_solve": lambda m, b: pc.cho_solve((pc.cholesky(m @ m.conj().T), True), b),
    "expm": lambda m, b: pc.expm(m),
    "logm": lambda m, b: pc.logm(m @ m.T),
    "sqrtm": lambda m, b: pc.sqrtm(m @ m.T),
}


def _flat(r):
    return [to_np(x) for x in r if x is not None and not np.isscalar(x)] if isinstance(r, tuple) else [to_np(r)]


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex128", "int32"])
@pytest.mark.parametrize("call", CALLS)
def test_files_and_memory_give_the_same_bits(checked, call, dtype):
    """Operands and results in files against the same in memory: one routine on the same values."""
    rng = np.random.default_rng(2)
    a = rng.integers(-9, 9, (40, 40)) + 20 * np.eye(40)
    a = (a + 1j * rng.integers(-3, 3, (40, 40)) if dtype == "complex128" else a).astype(dtype)
    b = rng.integers(-9, 9, (40, 3)).astype(dtype)
    want = _flat(CALLS[call](pc.matrix(a), pc.matrix(b)))
    placed = nat._set_thread_placement(1024)
    try:
        got = _flat(CALLS[call](pc.matrix(a), pc.matrix(b)))
    finally:
        nat._set_thread_placement(placed)
    for x, y in zip(got, want, strict=True):
        assert x.dtype == y.dtype
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex128", "int32"])
@pytest.mark.parametrize("width", [1, 64, 65, 200])
@pytest.mark.parametrize("lower", [True, False])
def test_a_triangle_solves_a_right_hand_side_of_any_width(dtype, width, lower):
    """Past 64 columns the right-hand side is solved where it was written out, and the triangle is loaded (a plan that
    took a triangle for dense storage handed it on as one)."""
    rng = np.random.default_rng(3)
    a = rng.integers(-3, 3, (90, 90)) + 30 * np.eye(90)
    a = (np.tril(a) if lower else np.triu(a)).astype(dtype)
    b = rng.integers(-9, 9, (90, width)).astype(dtype)
    T = pc.tril(pc.matrix(a)) if lower else pc.triu(pc.matrix(a))
    x = to_np(pc.solve(T, pc.matrix(b)))
    want = np.linalg.solve(a, b)
    assert x.dtype == want.dtype
    rtol, atol = (1e-4, 1e-6) if dtype == "float32" else (1e-11, 1e-12)
    np.testing.assert_allclose(x, want, rtol=rtol, atol=atol)


def test_the_row_order_of_a_tall_matrix_has_no_bound():
    """One int64 per row of A, 272 MB here: more than a line in memory may hold (core::Line), and not one of those. lu
    raised a RuntimeError after its factorization (the fresh reading of PR 1203)."""
    m = 34_000_000
    a = np.zeros((m, 1), np.float32)
    a[m - 3] = 2
    a[5] = 1
    p, l, u = pc.lu(pc.matrix(a))
    order = to_np(p)
    assert order.shape == (m,) and order[m - 3] == 0 and order[0] == m - 3
    assert np.array_equal(np.delete(order, [0, m - 3]), np.delete(np.arange(m), [0, m - 3]))
    low = to_np(l)
    assert to_np(u)[0, 0] == 2 and low[0, 0] == 1 and low[5, 0] == 0.5 and np.count_nonzero(low) == 2


@pytest.mark.parametrize("shape", [(900, 900), (1500, 40), (40, 1500)])
def test_the_row_order_is_the_factors_interchanges_undone(shape):
    a = np.random.default_rng(3).standard_normal(shape)
    p, l, u = (to_np(x) for x in pc.lu(pc.matrix(a)))
    np.testing.assert_allclose(l[p] @ u, a, atol=1e-10)


def test_the_row_order_in_a_file_is_in_the_plan():
    """It was held beside the plan where its vector is a file."""
    m = 4_000_000
    a = pc.matrix(np.random.default_rng(4).random((m, 1), np.float32))
    with pinned_room(40 << 20):
        nat._plan_scratch(True)
        p, _, _ = pc.lu(a)
        plan = nat._plan_scratch(False)
        file = p.backing_file != ":memory:"
    assert file
    assert plan["over"] == 0 and plan["peak"] >= 8 * m, plan
    assert np.array_equal(np.sort(to_np(p)), np.arange(m))


@pytest.mark.parametrize("f", ["expm", "sqrtm", "logm"])
@pytest.mark.parametrize("make", [lambda m: m, lambda m: m.T, pc.triu], ids=["plain", "transposed", "triangle"])
@pytest.mark.parametrize("dtype", ["int32", "float64"])
def test_a_matrix_function_reads_its_operand_into_one_copy(f, make, dtype):
    """It was written out dense in the LAPACK dtype first, and that matrix copied: a square more than its plan claimed
    (805 MB held for an expm of 3,000; found on the PC with PR 1203)."""
    a = make(pc.matrix((np.eye(60) * 9 + np.arange(3600).reshape(60, 60) % 2).astype(dtype)))
    nat._debug_kernel_log_start()
    getattr(pc, f)(a)
    log = nat._debug_kernel_log_stop()
    assert any(k.startswith(f"cpu.{f}") for k in log) and "convert.map" not in log
