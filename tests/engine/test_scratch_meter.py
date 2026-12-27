"""Scratch held against the plan's claim (LAYER_ENFORCEMENT.md §2.3; core/MemoryPlan.hpp,
Plan::last_scratch).

Every pool scratch buffer (core::PoolScratch) is charged to the governing plan of the thread that
takes it, workers included, and held against the claims made while the call runs (its own and its
steps'). A kernel whose scratch is not in its call's claim can push a machine into paging past RAM
(the structure check's per-thread scratch was 40 GB on 20 threads), and no test of values sees
it. Here every case runs past the memory (72 MB matrices, 400 MB of room beside what the process holds, 2 MB slabs) and
its scratch must stay within what its plan claimed, and none may be taken with no plan (beyond a
few small tiles: SLACK).

KNOWN lists the cases that do not yet, with the reason. It only shrinks: a case that comes within
its claim fails (strict) until it leaves the list.
"""
import pycauset as pc

import numpy as np
import pytest

nat = pc._native
MB = 1 << 20
N = 3000
# A kernel's few tiles of small buffers (the pool's own blocks are from 128 KiB): what no claim is
# asked for. Past it a kernel's scratch scales with the sizes or the threads, and must be claimed.
SLACK = 1 * MB


@pytest.fixture(scope="module")
def operands():
    slab = nat._set_slab_bytes(2 << 20)
    limit = pc.get_memory_limit()
    rng = np.random.default_rng(0)
    a_ = rng.standard_normal((N, N)) + N * np.eye(N)
    s_ = a_ @ a_.T / N + np.eye(N)
    ops = {
        "a": pc.matrix(a_, storage="disk"),
        "s": pc.matrix(s_, storage="disk"),
        "b": pc.matrix(rng.standard_normal((N, N // 4)), storage="disk"),
        "v": pc.vector(rng.standard_normal(N)),
    }
    ops["sym"] = pc.symmetric(ops["s"])  # (packed: the mirrored line kernel)
    ops["tri"] = pc.triu(ops["a"])
    ops["bits"] = pc.matrix(rng.random((N, N)) < 0.5)
    ops["causal"] = pc.causal_matrix(np.triu(rng.random((N, N)) < 0.01, 1))
    # (the limit counts the whole process: the room is what the process holds plus 400 MB, the
    # same in any test process)
    psutil = pytest.importorskip("psutil")
    pc.set_memory_limit(psutil.Process().memory_info().rss + 400 * MB)
    try:
        yield ops
    finally:
        pc.set_memory_limit(limit)
        nat._set_slab_bytes(slab)


CASES = {
    "inverse": lambda o: pc.inv(o["a"]),
    "linear solve": lambda o: pc.solve(o["a"], o["b"]),
    "LU": lambda o: pc.lu_factor(o["a"]),
    "Cholesky": lambda o: pc.cholesky(o["s"]),
    "determinant": lambda o: pc.det(o["a"]),
    "eigvalsh": lambda o: pc.eigvalsh(o["s"]),  # (LAPACK in memory: the whole matrix and its workspace claimed)
    "matrix product": lambda o: pc.materialize(o["a"] @ o["a"]),
    "matrix-vector": lambda o: np.asarray(o["a"] @ o["v"]),
    "add": lambda o: pc.materialize(o["a"] + o["a"]),
    "astype": lambda o: pc.materialize(o["a"].astype("float32")),
    "gather": lambda o: pc.materialize(o["a"][np.arange(0, N, 3)]),
    "strided slice": lambda o: pc.materialize(o["a"][::2, ::3] + 0),
    "symmetric": lambda o: pc.symmetric(o["s"]),
    "comparison": lambda o: pc.materialize(o["a"] < o["s"]),
    "sum": lambda o: pc.sum(o["a"]),
    "norm": lambda o: pc.norm(o["a"]),
    "sum, axis 0": lambda o: np.asarray(pc.sum(o["a"], axis=0)),
    "max, axis 0": lambda o: np.asarray(pc.max(o["a"], axis=0)),
    "max, axis 1": lambda o: np.asarray(pc.max(o["a"], axis=1)),
    "argmax, axis 0": lambda o: np.asarray(pc.argmax(o["a"], axis=0)),
    "var, axis 0": lambda o: np.asarray(pc.var(o["a"], axis=0)),
    "sum of a symmetric matrix, axis 0": lambda o: np.asarray(pc.sum(o["sym"], axis=0)),
    "transpose + 0": lambda o: pc.materialize(o["a"].T + 0),
    "cumsum, axis 1": lambda o: pc.materialize(pc.cumsum(o["a"], axis=1)),
    "triangle product": lambda o: pc.materialize(o["tri"] @ o["tri"]),  # (two dense copies and a row block)
    "bit product": lambda o: pc.materialize(o["bits"] @ o["bits"]),  # (the transposed bits)
    "bit product with its transpose": lambda o: pc.materialize(o["bits"].T @ o["bits"]),
    "compute_k": lambda o: pc.compute_k(o["causal"], 0.5),  # (one dense copy)
}

KNOWN = {}


@pytest.mark.parametrize("name", list(CASES))
def test_scratch_stays_in_the_claim(operands, name, request):
    if name in KNOWN:
        request.applymarker(pytest.mark.xfail(reason=KNOWN[name], strict=True))
    nat._plan_scratch(True)
    CASES[name](operands)
    r = nat._plan_scratch(False)
    assert r["unplanned"] <= SLACK, f"{name}: {r['unplanned'] / MB:.1f} MB of scratch taken with no plan"
    assert r["over"] <= SLACK, (f"{name} ({r['op']}): scratch {r['over'] / MB:.1f} MB past its claims "
                            f"(peak {r['peak'] / MB:.1f} MB, claimed {r['claimed'] / MB:.1f} MB)")


def test_the_meter_sees_scratch_under_a_plan(operands):
    """(The meter itself: a slab solve's buffers are pool scratch, charged to its plan.)"""
    nat._plan_scratch(True)
    pc.solve(operands["a"], operands["b"])
    r = nat._plan_scratch(False)
    assert r["op"] == "linear solve" and r["peak"] > MB and r["claimed"] >= r["peak"]


def test_compute_k_without_room_for_its_dense_copy(operands):
    """(Its dense copy in RAM only where that takes at most half the room; else back substitution.)"""
    c = operands["causal"]
    with_room = np.asarray(pc.compute_k(c, 2.0))
    limit = pc.get_memory_limit()
    pc.set_memory_limit(limit - (nat._memory_budget()[0] - 100 * MB))  # (room for K's 36 MB, not for 72 more)
    try:
        nat._plan_scratch(True)
        k = pc.compute_k(c, 2.0)
        assert nat._plan_scratch(False)["peak"] <= SLACK
    finally:
        pc.set_memory_limit(limit)
    np.testing.assert_allclose(np.asarray(k), with_room, rtol=1e-9, atol=1e-12)
