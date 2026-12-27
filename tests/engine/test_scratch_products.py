"""The working memory of the triangle and bit products and of compute_k is pool scratch their plans
claim (core::PoolScratch; the meter is tests/engine/test_scratch_meter.py's), not matrices that the
planner may put on a file."""
import pycauset as pc

import numpy as np
import pytest

nat = pc._native
MB = 1 << 20
N = 3000


@pytest.fixture(scope="module")
def operands():
    rng = np.random.default_rng(0)
    return {
        "triangle": pc.triu(pc.matrix(rng.standard_normal((N, N)))),
        "bits": pc.matrix(rng.random((N, N)) < 0.5),
        "causal": pc.causal_matrix(np.triu(rng.random((N, N)) < 0.01, 1)),
    }


# (the call, the least scratch it takes: two dense copies; the transposed bits; one dense copy)
CASES = {
    "triangle product": (lambda o: pc.materialize(o["triangle"] @ o["triangle"]), 2 * 8 * N * N),
    "bit product": (lambda o: pc.materialize(o["bits"] @ o["bits"]), N * N // 8),
    "compute_k": (lambda o: pc.compute_k(o["causal"], 0.5), 8 * N * N),
}


@pytest.mark.parametrize("name", list(CASES))
def test_the_plan_claims_the_scratch(operands, name):
    call, least = CASES[name]
    nat._plan_scratch(True)
    call(operands)
    r = nat._plan_scratch(False)
    assert r["peak"] >= least, r
    assert r["over"] == 0 and r["unplanned"] <= MB, r


def test_compute_k_without_room_for_its_dense_copy(operands):
    """(Its dense copy in RAM only where that takes at most half the room; else back substitution.)"""
    c = operands["causal"]
    with_room = np.asarray(pc.compute_k(c, 2.0))
    limit = pc.get_memory_limit()
    psutil = pytest.importorskip("psutil")
    try:
        # (room for K's 36 MB, not for 72 more)
        pc.set_memory_limit(psutil.Process().memory_info().rss + 400 * MB)
        pc.set_memory_limit(pc.get_memory_limit() - (nat._memory_budget()[0] - 100 * MB))
        nat._plan_scratch(True)
        k = pc.compute_k(c, 2.0)
        assert nat._plan_scratch(False)["peak"] <= MB
    finally:
        pc.set_memory_limit(limit)
    np.testing.assert_allclose(np.asarray(k), with_room, rtol=1e-9, atol=1e-12)
