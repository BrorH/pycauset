"""The dense LAPACK entries' plans claim what the routine holds (CpuLinalg.cpp, lapack_cost;
catalog 810): a call past the room refuses before anything is written, never runs into an OOM kill."""

import re

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import pinned_room

nat = pc._native


def _claims(fn):
    nat._debug_kernel_log_start()
    try:
        fn()
    finally:
        log = nat._debug_kernel_log_stop()
    return [int(m.group(1)) for line in log if (m := re.search(r"^plan: .*; claim (\d+);", line))]


@pytest.mark.parametrize("full", [True, False])
def test_a_tall_svd_claims_its_factors_shapes(full):
    # svd(full_matrices=True) of a tall matrix makes U m x m (?gesdd job 'A'): at 12,000 x 300
    # float64, 1.15 GB, while the plan counted m x k (29 MB) and the call was OOM-killed in a
    # 900 MB container (review of #689).
    m, n = 12000, 300
    A = pc.matrix(np.random.default_rng(0).standard_normal((m, n)))
    # 900 MB of room, whatever the process holds already (pinned_room: under ASan its shadow and
    # quarantine held 1.1 GB, past a 900 MB limit, and the reduced call was refused, 2026-12-24).
    with pinned_room(900 << 20):
        if full:
            with pytest.raises(MemoryError):
                pc.svd(A, full_matrices=True)
        else:
            claims = _claims(lambda: pc.svd(A, full_matrices=False))
            assert claims and max(claims) < 200 << 20  # the reduced factors: m x k, k x n
    if full:
        # with room, its claim covers U's m x m (and V^H's n x n)
        claims = _claims(lambda: pc.svd(A, full_matrices=True))
        assert max(claims) >= (m * m + n * n) * 8
