"""The tiled GEMM (documentation/dev/design/MEMORY_PLAN.md §3.4.4, memory plan step 5, 522).

`A @ B` of float or complex operands that do not fit the memory beside their result holds a
strip of one operand while the other one's strips stream past it, C's blocks (the same BLAS calls
as the RAM route's) computed over the full K. The plan names the route (`ooc.tiled_gemm`), and
the values are the RAM route's bit for bit (bits, not tolerances) for every transpose, a Gram
product (`A @ A.T`, `A.T @ A`: ?syrk on the diagonal blocks) and a conjugated complex operand.
The block calls make this hold whatever OpenBLAS kernel runs (checked with OPENBLAS_CORETYPE
Haswell, Zen, SkylakeX and Sandybridge: the AVX2 kernels' bits depend on a call's shape).
"""
from __future__ import annotations

import time

import pycauset as pc  # before NumPy

import numpy as np
import pytest

native = pc._native

# The plan takes the tiled route where it reads the files fewer times than the RAM route, whose
# row panels of C read B once each: two panels from twice a panel's flops (2 x 10^9 here, the
# small_panels fixture; a Gram product's flops are half). C of 6,000 x 6,000 (288 MB) from an
# inner dimension of 600, and a complex one of 3,000 from 300: the room given below holds the
# tiled route's strips by a wide margin, but not the operands and the result.
M, K, M_COMPLEX, K_COMPLEX = 6000, 600, 3000, 300
MB = 1 << 20

def _placed(request, make):
    previous = native._set_thread_placement(request)
    try:
        return make()
    finally:
        native._set_thread_placement(previous)


def _in_file(make):
    return _placed(1, make)  # every new matrix is file-backed


def _in_ram(make):
    # Every new matrix in RAM whatever the room (MemoryBudget.hpp kInRam): placed by the room, the
    # "RAM" operands went to files on CI's sanitizer runner, and the RAM case took the tiled route.
    return _placed(-2, make)


def _limit_for_room(room):
    """A memory limit that leaves about `room` bytes beside the process's private memory."""
    time.sleep(0.06)  # a fresh reading of the memory (the governor keeps one for 50 ms)
    # The limit's room is the limit less the private memory and the claimed bytes (budget's
    # free_less), both read here. Read back from room() under a 2 GiB probe instead, it was
    # wrong whenever the free memory less the reserve was the smaller figure (CI's sanitizer
    # runner): the limit came out too large and the tiled case took the RAM route.
    private = native._memory_pressure()["process_private"] + native._memory_budget()[1]
    pc.set_memory_limit(private + room)


def _product(x, y, limit=None):
    """x @ y (computed under the memory limit given), its plan's route (from the kernel log), and
    its values."""
    old = pc.get_memory_limit()
    native._debug_kernel_log_start()
    try:
        if limit is not None:
            limit()
        out = pc.matmul(x, y)
        out[0, 0]  # realized here (a lazy product)
    finally:
        log = list(native._debug_kernel_log_stop())
        pc.set_memory_limit(old)
    # (The plan carries the call's name: the element read realizing the lazy product.)
    plans = [k for k in log if k.startswith("plan: ") and "gemm;" in k]
    _product.plans = plans
    return np.asarray(out), [k.split("route ")[1].split(";")[0] for k in plans]


@pytest.fixture(scope="module", autouse=True)
def small_panels():
    # The grid of these small products as at a hundred times their size: a panel per 2 x 10^9
    # flops (the default is 2 x 10^11), so they run as row panels and the tiled route applies.
    previous = native._set_gemm_panel_flops(2e9)
    yield
    native._set_gemm_panel_flops(previous)


@pytest.fixture(scope="module")
def operands():
    rng = np.random.default_rng(5)
    p = rng.standard_normal((M, K))  # tall
    q = rng.standard_normal((K, M))  # wide
    zp = rng.standard_normal((M_COMPLEX, K_COMPLEX)) + 1j * rng.standard_normal((M_COMPLEX, K_COMPLEX))
    zq = rng.standard_normal((K_COMPLEX, M_COMPLEX)) + 1j * rng.standard_normal((K_COMPLEX, M_COMPLEX))
    named = {"p": p, "q": q, "pt": np.ascontiguousarray(p.T), "qt": np.ascontiguousarray(q.T), "zp": zp, "zq": zq,
             "zpt": np.ascontiguousarray(zp.T)}
    return {
        name: (_in_ram(lambda x=x: pc.matrix(x)), _in_file(lambda x=x: pc.matrix(x)))
        for name, x in named.items()
    }


# The operands (stored as named: "pt" holds P^T, so pt.T is P read transposed), and the room.
CASES = {
    "A @ B": (lambda o: (o["p"], o["q"]), 120 * MB),
    "A.T @ B": (lambda o: (o["pt"].T, o["q"]), 120 * MB),
    "A @ B.T": (lambda o: (o["p"], o["qt"].T), 120 * MB),
    "A.T @ B.T": (lambda o: (o["pt"].T, o["qt"].T), 120 * MB),
    "2.5 A @ B.T": (lambda o: (2.5 * o["p"], o["qt"].T), 120 * MB),
    "Z @ W": (lambda o: (o["zp"], o["zq"]), 80 * MB),
    "Z.H @ W": (lambda o: (o["zpt"].conj().T, o["zq"]), 80 * MB),
    "A @ A.T": (lambda o: (o["p"], o["p"].T), 120 * MB),
    "A.T @ A": (lambda o: (o["pt"].T, o["pt"]), 120 * MB),
}


@pytest.mark.parametrize("case", list(CASES))
def test_the_tiled_product_has_the_ram_routes_bits(operands, case):
    pick, room = CASES[case]
    ram = {k: v[0] for k, v in operands.items()}
    file = {k: v[1] for k, v in operands.items()}
    x, y = pick(ram)
    want, routes = _product(x, y)
    assert routes == ["ram.gemm"]
    xf, yf = pick(file)
    got, routes = _product(xf, yf, lambda: _limit_for_room(room))
    assert routes == ["ooc.tiled_gemm"], _product.plans
    assert np.array_equal(want, got)


def test_a_small_room_still_runs_the_ram_route(operands):
    # Below the tiled route's minimum (a 256-row strip and two panels) the BLAS product runs on
    # the mapped files, as before the tiled route.
    xf, yf = operands["p"][1], operands["q"][1]
    got, routes = _product(xf, yf, lambda: pc.set_memory_limit(1))
    assert routes == ["ram.gemm"]
    want, _ = _product(operands["p"][0], operands["q"][0])
    assert np.array_equal(want, got)


@pytest.mark.parametrize("w", [1, 4, 64])
@pytest.mark.parametrize("transposed", [False, True])
def test_a_thin_product_reads_a_by_panels_with_the_same_bits_in_ram_and_in_a_file(w, transposed):
    # 496: A @ X for X of at most 64 columns is the panel product on every route (A's stored rows
    # 64 MB at a time, one read of A), so a file-backed A past the memory is read once, not about
    # 40 times by one ?gemm over the whole mapping (n = 46,000 on 5 GB free). A of 3,000 x 3,000
    # is 72 MB: two panels. The values are the RAM route's bit for bit and NumPy's to rounding.
    rng = np.random.default_rng(7)
    a = rng.standard_normal((3000, 3000))
    x = rng.standard_normal((3000, w))
    ram, file = _in_ram(lambda: pc.matrix(a)), _in_file(lambda: pc.matrix(a))
    if transposed:
        ram, file = ram.T, file.T
    X = pc.matrix(x)
    want, routes = _product(ram, X)
    assert routes == ["ram.gemm"]
    got, _ = _product(file, X, lambda: pc.set_memory_limit(1))
    assert np.array_equal(want, got)
    np.testing.assert_allclose(want, (a.T if transposed else a) @ x, rtol=1e-12, atol=1e-9)


def test_a_thin_gram_product_in_a_file_is_numpys_and_exactly_symmetric():
    # Catalog 554: the lower triangle is copied tile by tile, a band of rows at a time (the file's
    # runs asked for first); 2,000 rows of C from an inner dimension of 8, as panels (the fixture).
    x = np.random.default_rng(554).standard_normal((8, 2000))
    out = _in_file(lambda: pc.matmul(pc.matrix(x).T, pc.matrix(x)))
    got = np.asarray(out)
    np.testing.assert_allclose(got, x.T @ x, rtol=1e-12, atol=1e-12)
    assert np.array_equal(got, got.T)


@pytest.mark.parametrize("route", ["ram", "tiled"])
def test_a_gram_product_is_written_packed_with_the_dense_products_values(operands, route):
    # Catalog 554 (A10): a product whose algebra makes it symmetric is computed into its packed
    # upper triangle, row tiles from the diagonal (no dense C, no lower triangle), on both routes,
    # the values those of the same product computed dense (np.matmul of the arrays: tolerance).
    o = {k: v[0 if route == "ram" else 1] for k, v in operands.items()}
    p = np.asarray(operands["p"][0])
    out, routes = _product(o["p"], o["p"].T, None if route == "ram" else lambda: _limit_for_room(120 * MB))
    assert routes == ["ram.gemm" if route == "ram" else "ooc.tiled_gemm"], _product.plans
    np.testing.assert_allclose(out, p @ p.T, rtol=1e-12, atol=1e-9)
    assert type(pc.matmul(o["p"], o["p"].T)) is pc.SymmetricMatrix


def test_a_hermitian_product_is_packed_with_a_real_diagonal(operands):
    z = operands["zp"][0]
    out = pc.matmul(z, z.conj().T)
    assert type(out) is pc.HermitianMatrix
    want = np.asarray(operands["zp"][0]) @ np.asarray(operands["zp"][0]).conj().T
    got = np.asarray(out)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-9)
    assert np.all(np.diagonal(got).imag == 0)


@pytest.mark.parametrize("k", [0, 1, 3])
@pytest.mark.parametrize("n", [5, 70, 300])
def test_a_packed_product_of_every_shape_is_numpys(k, n):
    # The shapes the block grid does not run (an inner dimension of 0 or 1, a few columns) are the
    # dense product's rows a tile at a time.
    x = np.random.default_rng(k * 1000 + n).standard_normal((k, n))
    m = pc.matrix(x)
    out = pc.matmul(m.T, m)
    assert k == 0 or type(out) is pc.SymmetricMatrix
    np.testing.assert_allclose(np.asarray(out), x.T @ x, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dtype", [np.int32, np.int16, np.float32])
@pytest.mark.parametrize("view", ["plain", "window", "scaled"])
def test_a_thin_product_of_another_dtype_reads_a_by_panels(dtype, view):
    # Catalog 556 (A11): A not stored in the product's dtype is read a block of rows at a time in
    # it (no whole copy of A), B converted; NumPy's values.
    rng = np.random.default_rng(556)
    a = (rng.random((700, 600)) * 100).astype(dtype)
    x = rng.random((600 if view != "window" else 300, 4))
    A = pc.matrix(a)
    if view == "window":
        A, a = A[:, 100:400], a[:, 100:400]
    elif view == "scaled":
        A, a = 3 * A, 3 * a.astype(np.float64)
    native._debug_kernel_log_start()
    try:
        out = np.asarray(pc.matmul(A, pc.matrix(x)))
    finally:
        log = list(native._debug_kernel_log_stop())
    if dtype != np.float32:  # (float32 storage is the product's dtype: its own kernels)
        assert "cpu.matmul.panels" in log, log
    want = a.astype(np.float64) @ x
    np.testing.assert_allclose(out, want, rtol=1e-5 if dtype == np.float32 else 1e-12)
