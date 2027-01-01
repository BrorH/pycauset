"""The read check of the multi-pass routines: what an operation reads of its operands' storage,
measured by the read gate (core/ReadGate.hpp: as if only a window of it fitted in memory), is at
most the passes its plan declared (core::Plan: the route it picked, at the work it granted;
Route::passes / passes_at), recorded by the gate as `declared`.

A routine whose reads exceed its declaration decides its passes itself, outside the plan: the
inverse's blocks of X's columns, sized from the shape, read its 23 GB factor about 95 times
(catalog 852); trace(A @ A) declared nothing (851). The machine's memory is set small
(pc.set_memory_limit) so that the plans plan past it, as the gate measures."""
import os

import pycauset as pc

import numpy as np
import pytest

nat = pc._native
pytestmark = [pytest.mark.skipif(not nat._debug_read_gate_supported() or not os.path.exists("/proc/self/statm"),
                                 reason="Linux (the process's resident pages from /proc)"),
              pytest.mark.usefixtures("roomy")]  # (the gate takes RAM storage only)

N = 1448  # float64: 16 MB an operand
SLACK = 1.6  # a pass's partial pages at its blocks' edges at these sizes (rows of 3 pages), the
# solves' two half passes meeting on the diagonal chunks


ROOM = 40 << 20  # the memory left to the call past what the process holds: the plans plan past it


@pytest.fixture
def small_machine():
    """Slabs of 2 MB (several blocks of X's columns)."""
    slab = nat._set_slab_bytes(2 << 20)
    try:
        yield
    finally:
        nat._set_slab_bytes(slab)


def _resident():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * 4096


def _gated(objs, f):
    """f() under the gate, with ROOM left beside what the process holds (the operands, made before,
    in RAM: the limit counts the whole process)."""
    limit = pc.get_memory_limit()
    nat._debug_read_gate_start(objs, 1 / 8, 64)
    pc.set_memory_limit(_resident() + ROOM)
    try:
        r = f()
        if isinstance(r, (nat.MatrixBase, nat.VectorBase)):
            nat.materialize(r)
    finally:
        g = nat._debug_read_gate_stop()
        pc.set_memory_limit(limit)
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
    """X's blocks a group at a time (ooc::solve_group), the group from the plan's grant: a factor in a file is
    read once a group (it was once a block, whatever the memory); one in memory a block at a time, as declared
    (its groups once came from the result's own bytes, which the plan counted as working memory)."""
    a = _a()
    f = pc.lu_factor(pc.matrix(a))
    b = pc.matrix(np.random.default_rng(2).standard_normal((N, N)))
    g, x = _gated([f[0]], lambda: pc.lu_solve(f, b))
    _check(g)
    assert np.allclose(np.asarray(x), np.linalg.solve(a, np.asarray(b)))
    filed = pc.matrix(np.asarray(f[0]), storage="disk"), f[1]
    part = nat._plan_preview(lambda: pc.lu_solve(filed, b), 30 << 20)["parts"][0]
    assert part["route"] == "ooc.slab_solve" and part["passes"] <= 2, part  # (blocks of 160 columns: 10 a block at a time)
    limit = pc.get_memory_limit()
    pc.set_memory_limit(_resident() + (30 << 20))
    try:
        y = pc.materialize(pc.lu_solve(filed, b))
    finally:
        pc.set_memory_limit(limit)
    np.testing.assert_array_equal(np.asarray(y), np.asarray(x))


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
    "kron": ([lambda: _a()[:4, :4], lambda: _a()[:724, :724]], lambda s, m: pc.kron(s, m)),
    "trace_product": ([_a], lambda m: pc.trace(m @ m)),
    "det": ([_a], pc.det),
    "slogdet": ([_a], pc.slogdet),
    "lu_factor": ([_a], pc.lu_factor),
    "inv": ([_a], pc.inv),
    "solve": ([_a, lambda: _a(6)[:, :200]], lambda m, b: pc.solve(m, b)),
    "cholesky": ([_spd], pc.cholesky),
    "qr": ([_a], pc.qr),

    "eigvalsh": ([_sym], pc.eigvalsh),
    "eigvalsh_k": ([_sym], lambda m: pc.eigvalsh(m, k=6)),
    "eigvals_k": ([_a], lambda m: pc.eigvals(m, k=6)),
}

# Measured past their declaration (reads / declared on 1 thread, r2 + PR 775), each with the reason.
# Strict: a fix that brings one within its declaration fails here until its line is deleted.
# svd, expm, sqrtm and logm are LAPACK's whole matrix in memory (refused past it, no passes to
# check); their copy of A is the qr / eigvalsh line's.
KNOWN = {
    "matmul": "6.2 vs 1: the RAM route counts a RAM operand's reads as none (matmul_cost asks "
              "is_file_backed, not the plan's residency), so B's reads per strip are undeclared",
    "matmul_T": "4.8 vs 1: the same (the packed X @ X.T)",
    "trace_product": "5.3 vs 1: catalog 851's 5x reproduced in RAM: the mirrored blocks read R^T's "
                     "block down its stored columns, more pages than the window holds",
    "qr": "9.0 vs 1: A copied into LAPACK's column-major buffer down its stored columns (convert)",
    "eigvalsh": "9.0 vs 1: the same copy (qr's line)",
    "eigvalsh_k": "64 (the cap) vs 16: the restarts' products past the first basis, undeclared "
                  "(their count is not known before); each product one pass",
    "eigvals_k": "64 (the cap) vs 16: the block solver's (eigvalsh_k's line)",
}


def _param(name):
    return pytest.param(name, marks=pytest.mark.xfail(reason=KNOWN[name], strict=True)) if name in KNOWN else name


@pytest.mark.parametrize("name", [_param(n) for n in CASES])
def test_reads_within_the_declared_passes(name, small_machine):
    """Each routine's reads of its gated operands within the passes its plans declared."""
    makes, call = CASES[name]
    ops = [pc.matrix(np.ascontiguousarray(make())) for make in makes]
    g, _ = _gated(ops, lambda: call(*ops))
    _check(g)
