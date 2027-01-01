"""A BLAS or LAPACK routine works in memory: what it reads is there or was read once into the call's memory, and what it
writes into a file goes through the shared writer (MEMORY_PLAN.md §3.9; the C++ half: tests/test_in_memory.cpp).

The I/O check of every test (tests/conftest.py) names a byte of a file written past the writer."""
import pycauset as pc

import numpy as np
import pytest

from tests.conftest import eager, to_np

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
