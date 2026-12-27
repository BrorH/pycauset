"""The working memory of a triangle product is pool scratch its plan claims (core::PoolScratch; the
meter is tests/engine/test_scratch_meter.py's), not matrices that the planner may put on a file."""
import pycauset as pc

import numpy as np

nat = pc._native
MB = 1 << 20
N = 3000


def test_the_triangle_products_plan_claims_its_scratch():
    t = pc.triu(pc.matrix(np.random.default_rng(0).standard_normal((N, N))))
    nat._plan_scratch(True)
    pc.materialize(t @ t)
    r = nat._plan_scratch(False)
    assert r["peak"] >= 2 * 8 * N * N, r  # (two dense copies, and a row block)
    assert r["over"] == 0 and r["unplanned"] <= MB, r
