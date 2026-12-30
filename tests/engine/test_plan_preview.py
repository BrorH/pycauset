"""The plan's decision by predicted device bytes (core/MemoryPlan.hpp; MEMORY_PLAN.md, "The plan
decides by predicted device bytes"), previewed: `_plan_preview(fn, room)` runs the call to its
governing plan, which decides at `room` bytes and unwinds the call before any work.

The regime the inverse at n = 54,000 ran in (catalog 852): A, its factor F and the inverse X of
one size each, room for about two of them beside the work. F is read once a group of X's blocks:
F stays in memory (the run before kept X and read F from a file 7 times). Sizes here are small
(slabs of 2 MB), the ratios those of the real run."""
import pycauset as pc

import numpy as np
import pytest

nat = pc._native
N = 1448  # float64: 16 MB a matrix
MB = 1 << 20


@pytest.fixture
def small_slabs():
    slab = nat._set_slab_bytes(2 << 20)
    try:
        yield
    finally:
        nat._set_slab_bytes(slab)


@pytest.fixture
def a_file(small_slabs):
    rng = np.random.default_rng(7)
    return pc.matrix(rng.standard_normal((N, N)) + N * np.eye(N), storage="disk")


def _store(d, kind):
    return [s for s in d["storages"] if s["kind"] == kind]


def test_preview_unwinds_before_work(a_file):
    d = nat._plan_preview(lambda: pc.inv(a_file), 40 * MB)
    assert d is not None and not d["refused"]
    assert [p["op"] for p in d["parts"]] == ["lu_factor", "inv"]
    # (the arithmetic beside the bytes, in multiply-adds: the LU's n^3 / 3, the backward solve's
    # n^3 / 2 and the forward one's on each block of 192 columns from c0, rows [c0, n) only: about n^3 / 6)
    forward = sum((N - c0) ** 2 * min(192, N - c0) / 2 for c0 in range(0, N, 192))
    assert d["arithmetic"] == pytest.approx(N**3 * (1 / 3 + 1 / 2) + forward, rel=1e-6)
    # (nothing was computed: the same call runs afterwards)
    assert np.allclose(np.asarray(pc.inv(a_file)) @ np.asarray(a_file), np.eye(N), atol=1e-8)


def test_inverse_keeps_the_factor_before_anything_else(a_file):
    """Room for two of A, F and X: F (swept once a group of X's blocks) stays; of A (read once,
    each stored row whole) and X (written once) the plan keeps the one whose traffic costs more."""
    bytes_ = N * N * 8
    d = nat._plan_preview(lambda: pc.inv(a_file), 2 * bytes_ + 8 * MB)
    (f,) = _store(d, "temp")
    assert f["name"] == "factor" and f["kept"], d["text"]
    assert d["peak"] <= 2 * bytes_ + 8 * MB
    # The factor is never read from the device.
    assert f["read"] == 0 and f["write"] == 0
    # Against the decision that ran at n = 54,000 (X kept, F written and read from a file 7 times):
    # about one matrix's traffic (rows of 11 KB here: a page each side of a row's run).
    assert d["read"] + d["write"] <= 2 * bytes_, d["text"]


def test_inverse_in_memory_when_everything_fits(a_file):
    d = nat._plan_preview(lambda: pc.inv(a_file), 1 << 34)
    assert all(s["kept"] for s in d["storages"]), d["text"]
    assert [p["route"] for p in d["parts"]] == ["ram.slab_lu", "ram.slab_solve"]
    # Only A's one load.
    assert d["write"] == 0 and d["read"] <= N * N * 8 * 1.01


def test_inverse_with_room_for_neither_streams_the_factor_by_groups(a_file):
    d = nat._plan_preview(lambda: pc.inv(a_file), 12 * MB)
    (f,) = _store(d, "temp")
    assert not f["kept"], d["text"]
    assert [p["route"] for p in d["parts"]] == ["ooc.slab_lu", "ooc.slab_solve"], d["text"]


def test_more_room_never_predicts_more_bytes(a_file):
    """The decision is a minimum over its candidates: a larger room only adds candidates."""
    last = None
    for room in (12, 20, 28, 36, 44, 52, 60, 1 << 14):
        d = nat._plan_preview(lambda: pc.inv(a_file), room * MB)
        total = d["read"] + d["write"]
        if last is not None:
            assert total <= last + MB, (room, d["text"])
        last = total


def test_no_plan_previews_none():
    assert nat._plan_preview(lambda: None, 1 << 30) is None


def test_solve_past_one_slab_declares_both_operands(a_file):
    """solve past one slab factors [A | B]: A and B are both its operands, each read once past
    the memory (a slab's columns at a time), not undeclared reads beside a result-only plan."""
    b = pc.matrix(np.random.default_rng(8).standard_normal((N, 200)), storage="disk")
    d = nat._plan_preview(lambda: pc.solve(a_file, b), 12 * MB)
    ops = _store(d, "operand")
    assert [o["bytes"] for o in ops] == [N * N * 8, N * 200 * 8], d["text"]
    for o in ops:
        assert o["read"] >= o["bytes"] and o["write"] == 0, d["text"]


@pytest.fixture
def sparse_files():
    before = nat._set_sparse_files(True)
    try:
        yield
    finally:
        nat._set_sparse_files(before)


def test_inverse_at_full_size_previewed(sparse_files):
    """The run of catalog 852 itself: n = 54,000 (A, F and X 23.3 GB each) at the room a 32 GB
    machine really has (about 20 GB: 21.9 GB free on Bror's PC, less the reserve), previewed on a
    sparse A (never read: the preview unwinds before any work). Less than one matrix fits, so A,
    F and X are all streamed: A read once, F written once and read by the LU's second group and
    twice by the solve (two groups of X's columns), X written once. (A room of two matrices, as
    this test had, no 32 GB machine can give: it predicted 1 matrix of traffic while the PC read
    224 GB and wrote 97 GB.)"""
    n = 54_000
    a = pc.empty((n, n), storage="disk")
    bytes_ = n * n * 8
    d = nat._plan_preview(lambda: pc.inv(a), 20 * 10**9)
    assert d is not None and not d["refused"], d
    assert d["peak"] <= 20 * 10**9, d["text"]
    # No fix-up pass over L (lu_factor_u's order; the solve applies each slab's interchanges):
    # F written once. The LU's groups take the room: the earlier slabs read about 0.16 of F.
    (f,) = _store(d, "temp")
    assert f["write"] <= 1.01 * bytes_ and f["read"] <= 2.3 * bytes_, d["text"]
    # About 5.2 matrices of traffic (3.2 read, 2.0 written; 9.6 before: the fix-up, groups of half
    # the slabs and A's columns counted a slab's width at a time).
    assert d["read"] <= 3.3 * bytes_ and d["write"] <= 2.05 * bytes_, d["text"]


def test_the_writers_stripes_are_in_the_peak(sparse_files):
    """An addition of two 23.3 GB files whose result goes to a file holds the file writer's stripes (8 MB each: one
    open per worker, a queue of 32 and 4 being written) beside its reads: planned at 0.27 GB, two 16.2 GB files grew
    the process by 0.65 GB on Bror's PC. A result in memory has no writer, and the peak never passes the room."""
    n, stripe = 54_000, 8 << 20
    a, b = pc.empty((n, n), storage="disk"), pc.empty((n, n), storage="disk")
    d = nat._plan_preview(lambda: nat.materialize(a + b), 4 * 10**9)
    (out,) = _store(d, "result")
    assert not out["kept"] and all(not s["kept"] for s in _store(d, "operand")), d["text"]
    assert d["work"] + 37 * stripe <= d["peak"] <= d["work"] + (36 + 1024) * stripe, d["text"]
    assert "the file writer's" in d["text"]
    tight = nat._plan_preview(lambda: nat.materialize(a + b), 400 * MB)
    assert tight["peak"] <= 400 * MB, tight["text"]
    roomy = nat._plan_preview(lambda: nat.materialize(a + b), 10**11)
    assert roomy["peak"] == roomy["work"] + sum(s["bytes"] for s in roomy["storages"] if s["kept"]), roomy["text"]
