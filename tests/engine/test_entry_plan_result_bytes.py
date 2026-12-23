"""The entry plan's result bytes are the result class's own storage size (EntryPlan.cpp's
result_bytes_of: ObjectFactory::storage_bytes), its rows' padding included.

Counted without the padding (a bool row's 64 bytes, a packed row's 64 bits), the plan's claim did not
cover the result's placement (Plan::place), and ~A of a 20,000 bool, or T + T of an int8 triangle,
went to a temporary file whenever the room was between one and about two results (PR 533's plan).
"""

import re

import pycauset as pc

import numpy as np
import pytest

nat = pc._native


def _planned_result(fn):
    nat._debug_kernel_log_start()
    try:
        out = pc.materialize(fn())
    finally:
        log = nat._debug_kernel_log_stop()
    sizes = [int(m.group(1)) for line in log if (m := re.search(r"^plan: .*; result (\d+);", line))]
    return out, sizes


@pytest.mark.parametrize("dt", ["bool", "int8", "int16", "float32", "float64", "complex128"])
@pytest.mark.parametrize("n", [3001, 4100])
@pytest.mark.parametrize("kind", ["dense", "triangle", "strict"])
def test_the_plan_counts_the_result_classs_storage(dt, n, kind):
    rng = np.random.default_rng(n)
    A = pc.matrix(rng.integers(0, 2, (n, n)).astype(dt))
    X = A if kind == "dense" else pc.triu(A, 0 if kind == "triangle" else 1)
    fn = (lambda: ~X) if dt == "bool" else (lambda: X + X)
    out, planned = _planned_result(fn)
    stored = len(nat._storage_buffer(out))
    assert planned, "no entry plan above budget::kSmallBytes"
    got = planned[-1]
    # A strict triangle's result keeps no diagonal: the plan counts it with one (a row more at most).
    assert stored <= got <= stored + (n * 16 + 64 if kind == "strict" else 0)



@pytest.mark.parametrize("band", ["rows", "columns"])
def test_a_band_of_a_wide_causal_matrix_is_planned_as_its_shape(band):
    """A gather's plan is its result's shape, not its count as one column (Gather.cpp, gathered):
    N bits as N rows of one, each padded to 64 bytes, were planned 512 times their size, so a band
    of rows of a 33,000 causal matrix was refused at 68 GB of files (a regression of PR 639)."""
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(33000, seed=5).C
    B = C[1000:9000] if band == "rows" else C[:, 1000:9000]
    out, planned = _planned_result(lambda: B)
    stored = len(nat._storage_buffer(out))
    assert out.shape == ((8000, 33000) if band == "rows" else (33000, 8000))
    assert all(p <= 2 * stored for p in planned), (planned, stored)
