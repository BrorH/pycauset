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
