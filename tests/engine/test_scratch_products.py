"""The working memory of the triangle and bit products is pool scratch their plans claim
(core::PoolScratch; the meter is tests/engine/test_scratch_meter.py's), not matrices that the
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
    }


# (the call, the least scratch it takes: two dense copies; the transposed bits)
CASES = {
    "triangle product": (lambda o: pc.materialize(o["triangle"] @ o["triangle"]), 2 * 8 * N * N),
    "bit product": (lambda o: pc.materialize(o["bits"] @ o["bits"]), N * N // 8),
}


@pytest.mark.parametrize("name", list(CASES))
def test_the_plan_claims_the_scratch(operands, name):
    call, least = CASES[name]
    nat._plan_scratch(True)
    call(operands)
    r = nat._plan_scratch(False)
    assert r["peak"] >= least, r
    assert r["over"] == 0 and r["unplanned"] <= MB, r
