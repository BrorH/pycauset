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


def test_a_tall_complete_qr_claims_its_q():
    # qr(mode="complete") of a tall matrix makes Q m x m: the plan counted m x k, as svd's
    # full_matrices did. With room, its claim covers Q's m x m and R's m x n.
    m, n = 6000, 200
    A = pc.matrix(np.random.default_rng(0).standard_normal((m, n)))
    claims = _claims(lambda: pc.qr(A, mode="complete"))
    assert max(claims) >= (m * m + m * n) * 8
    assert max(_claims(lambda: pc.qr(A))) < 3 * m * n * 8 + (64 << 20)  # reduced: m x k, k x n


@pytest.mark.parametrize("op", ["eig", "eigvals", "eigh", "eigvalsh", "qr"])
def test_the_claim_covers_the_routine_and_its_queried_workspace(op):
    # The claim is the kernel's buffers, LAPACK's own workspace query and the outputs: ?syevd's
    # work array with vectors is 2 n^2 (it was read as 0 when the query's result was copied
    # before the query ran), eig holds the copy and the vectors and makes complex vectors, qr a packed R.
    n = 600
    x = np.random.default_rng(1).standard_normal((n, n))
    A = pc.matrix(x + x.T if op.startswith("eigh") or op == "eigvalsh" else x)
    claims = _claims(lambda: getattr(pc, op)(A))
    copy = n * n * 8
    copies = {"eig": 4, "eigh": 4, "qr": 2.5, "eigvals": 1, "eigvalsh": 1}[op]
    assert claims and max(claims) >= copies * copy


def test_a_result_spilled_to_files_counts_the_writers_stripes():
    # qr of 3,000 float64 claims its buffer, workspace and OpenBLAS's buffers (about 106 MB); with
    # Q and R past the room they go to files, and the writer's stripes (RangeWriter::least_held)
    # are held beside the buffer: OOM-killed in a 225 MB container without them (review of #737).
    A = pc.matrix(np.random.default_rng(0).standard_normal((3000, 3000)))
    with pinned_room(130 << 20):
        with pytest.raises(MemoryError):
            pc.qr(A)
    with pinned_room(200 << 20):
        q, r = pc.qr(A)
    assert q.shape == (3000, 3000)
