"""The tiled GEMM (documentation/dev/design/MEMORY_PLAN.md §3.4.4, memory plan step 5, 522).

`A @ B` of float or complex operands that do not fit the memory beside their result holds a
strip of one operand while the other one's strips stream past it, each C tile one BLAS call over
the full K. The plan names the route (`ooc.tiled_gemm`), and the values are the RAM route's bit for
bit (bits, not tolerances) for every transpose, a Gram product (`A @ A.T`, `A.T @ A`: ?syrk on
the RAM route's diagonal blocks) and a conjugated complex operand.
"""
from __future__ import annotations

import pycauset as pc  # before NumPy

import time

import numpy as np
import pytest

native = pc._native

# The plan takes the tiled route where it reads the files fewer times than the RAM route, whose
# row panels of C read B once each: three panels from 6 x 10^10 flops. Real 3,200 (panels of
# 1,067 rows) and complex 2,000 (667) are held in two strips at the rooms below; a Gram product
# of 4,000 (?syrk blocks of 1,334 rows, the strips' unit) too.
N, N_COMPLEX, N_GRAM = 3200, 2000, 4000

def _in_file(make):
    previous = native._set_thread_placement(1)  # every new matrix is file-backed
    try:
        return make()
    finally:
        native._set_thread_placement(previous)


def _limit_for_room(room):
    """A memory limit that leaves about `room` bytes beside the process's private memory."""
    time.sleep(0.06)  # a fresh reading of the memory (the governor keeps one for 50 ms)
    probe = 2 << 30
    pc.set_memory_limit(probe)
    private = probe - native._memory_budget()[0]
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


@pytest.fixture(scope="module")
def operands():
    rng = np.random.default_rng(5)
    a = rng.standard_normal((N, N))
    b = rng.standard_normal((N, N))
    z = rng.standard_normal((N_COMPLEX, N_COMPLEX)) + 1j * rng.standard_normal((N_COMPLEX, N_COMPLEX))
    g = rng.standard_normal((N_GRAM, N_GRAM))
    return {
        name: (pc.matrix(x), _in_file(lambda x=x: pc.matrix(x)))
        for name, x in {"a": a, "b": b, "z": z, "g": g}.items()
    }


# The operands, and the room in rows of the inner dimension's elements.
CASES = {
    "A @ B": (lambda o: (o["a"], o["b"]), 4400),
    "A.T @ B": (lambda o: (o["a"].T, o["b"]), 4400),
    "A @ B.T": (lambda o: (o["a"], o["b"].T), 4400),
    "A.T @ B.T": (lambda o: (o["a"].T, o["b"].T), 4400),
    "2.5 A @ B.T": (lambda o: (2.5 * o["a"], o["b"].T), 4400),
    "Z @ Z": (lambda o: (o["z"], o["z"]), 2700),
    "Z.H @ Z": (lambda o: (o["z"].conj().T, o["z"]), 2700),
    "G @ G.T": (lambda o: (o["g"], o["g"].T), 6000),
    "G.T @ G": (lambda o: (o["g"].T, o["g"]), 6000),
}


@pytest.mark.parametrize("case", list(CASES))
def test_the_tiled_product_has_the_ram_routes_bits(operands, case):
    pick, rows = CASES[case]
    ram = {k: v[0] for k, v in operands.items()}
    file = {k: v[1] for k, v in operands.items()}
    x, y = pick(ram)
    want, routes = _product(x, y)
    assert routes == ["ram.gemm"]
    xf, yf = pick(file)
    # Room for a few strips, not for the operands and the result: several held strips.
    room = rows * x.cols() * (16 if case.startswith("Z") else 8)
    got, routes = _product(xf, yf, lambda: _limit_for_room(room))
    assert routes == ["ooc.tiled_gemm"], _product.plans
    assert np.array_equal(want, got)


def test_a_small_room_still_runs_the_ram_route(operands):
    # Below the tiled route's minimum (a 256-row strip and two panels) the BLAS product runs on
    # the mapped files, as before the tiled route.
    xf, yf = operands["a"][1], operands["b"][1]
    got, routes = _product(xf, yf, lambda: pc.set_memory_limit(1))
    assert routes == ["ram.gemm"]
    want, _ = _product(operands["a"][0], operands["b"][0])
    assert np.array_equal(want, got)
