"""The read check of the multi-pass routines: what an operation reads of its operands' storage,
measured by the read gate (core/ReadGate.hpp: as if only a window of it fitted in memory), is at
most the passes its plan declared (core::Plan: the route it picked, at the work it granted;
Route::passes / passes_at), recorded by the gate as `declared`.

A routine whose reads exceed its declaration decides its passes itself, outside the plan: the
inverse's blocks of X's columns, sized from the shape, read its 23 GB factor about 95 times
(catalog 852); trace(A @ A) declared nothing (851). The machine's memory is set small
(_set_available_override) so that the plans plan past it, as the gate measures."""
import pycauset as pc

import numpy as np
import pytest

nat = pc._native
pytestmark = pytest.mark.skipif(not nat._debug_read_gate_supported(), reason="Linux and Windows only")

N = 1448  # float64: 16 MB an operand
SLACK = 1.25  # a pass's partial pages at its blocks' edges, the window's own re-reads


@pytest.fixture
def small_machine():
    """Slabs of 2 MB (several blocks of X's columns) and a machine of 40 MB: the plans plan past it."""
    slab = nat._set_slab_bytes(2 << 20)
    nat._set_available_override(40 << 20)
    yield
    nat._set_available_override(0)
    nat._set_slab_bytes(slab)


def _gated(objs, f):
    nat._debug_read_gate_start(objs, 1 / 8, 64)
    try:
        r = f()
        if isinstance(r, (nat.MatrixBase, nat.VectorBase)):
            nat.materialize(r)
    finally:
        g = nat._debug_read_gate_stop()
    return g, r


def _check(g):
    reads = g["faults"] / g["stored_pages"]
    assert g["declared"] > 0, "no plan declared its passes"
    assert not g["capped"]
    assert reads <= SLACK * max(g["declared"], 1.0), (reads, g["declared"])
    return reads


def _a(seed=1):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((N, N)) + N * np.eye(N)


def test_lu_solve_reads_its_factor_once_a_group(small_machine):
    """X's blocks a group at a time (ooc::solve_group), the group from the plan's grant: the factor
    read once a group, as the plan declared (it was once a block, whatever the memory)."""
    a = _a()
    f = pc.lu_factor(pc.matrix(a))
    b = pc.matrix(np.random.default_rng(2).standard_normal((N, N)))
    g, x = _gated([f[0]], lambda: pc.lu_solve(f, b))
    reads = _check(g)
    assert reads < 4  # (blocks of 160 columns: 10 a block at a time)
    assert np.allclose(np.asarray(x), np.linalg.solve(a, np.asarray(b)))


def _spd(seed=3):
    g = np.random.default_rng(seed).standard_normal((N, N))
    return g @ g.T / N + np.eye(N)


def _sym(seed=4):
    g = np.random.default_rng(seed).standard_normal((N, N))
    return g + g.T


# Every multi-pass routine of the engine (solvers, decompositions, products, matrix functions, the
# Krylov eigensolvers, a mixed-dtype pair): name -> (operands' NumPy arrays, the call on them).
CASES = {
    "matmul": ([_a], lambda m: m @ m),
    "matmul_T": ([_a], lambda m: m @ m.T),
    "matmul_mixed": ([_a, lambda: _a(5).astype(np.float32)], lambda m, w: m @ w),
    "kron": ([lambda: _a()[:40, :40], _a], lambda s, m: pc.kron(s, m)),
    "trace_product": ([_a], lambda m: pc.trace(m @ m)),
    "det": ([_a], pc.det),
    "slogdet": ([_a], pc.slogdet),
    "lu_factor": ([_a], pc.lu_factor),
    "inv": ([_a], pc.inv),
    "solve": ([_a, lambda: _a(6)[:, :200]], lambda m, b: pc.solve(m, b)),
    "cholesky": ([_spd], pc.cholesky),
    "qr": ([_a], pc.qr),
    "svd": ([_a], pc.svd),
    "eigvalsh": ([_sym], pc.eigvalsh),
    "eigvalsh_k": ([_sym], lambda m: pc.eigvalsh(m, 6)),
    "eigvals_k": ([_a], lambda m: pc.eigvals(m, 6)),
    "expm": ([lambda: _a() / (4 * N)], pc.expm),
    "sqrtm": ([_spd], pc.sqrtm),
    "logm": ([_spd], pc.logm),
}


@pytest.mark.parametrize("name", list(CASES))
def test_reads_within_the_declared_passes(name, small_machine):
    """Each routine's reads of its gated operands within the passes its plans declared."""
    makes, call = CASES[name]
    ops = [pc.matrix(np.ascontiguousarray(make())) for make in makes]
    g, _ = _gated(ops, lambda: call(*ops))
    _check(g)
