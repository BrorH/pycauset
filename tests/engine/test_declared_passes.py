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


def test_matmul_reads_as_declared(small_machine):
    m = pc.matrix(_a())
    g, _ = _gated([m], lambda: m @ m)
    _check(g)


def test_trace_of_a_product_reads_as_declared(small_machine):
    a = _a()
    m = pc.matrix(a)
    g, t = _gated([m], lambda: pc.trace(m @ m))
    _check(g)
    assert float(t) == pytest.approx(np.trace(a @ a))


def test_det_reads_as_declared(small_machine):
    m = pc.matrix(_a())
    g, _ = _gated([m], lambda: pc.det(m))
    _check(g)
