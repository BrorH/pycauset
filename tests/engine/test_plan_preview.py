"""The plan's decision by predicted device bytes (core/MemoryPlan.hpp; MEMORY_PLAN.md, "The plan
decides by predicted device bytes"), previewed: `_plan_preview(fn, room)` runs the call to its
governing plan, which decides at `room` bytes and unwinds the call before any work.

The regime the inverse at n = 54,000 ran in (catalog 852): A, its factor F and the inverse X of
one size each, room for about one of them beside the work. F is read once a group of X's blocks,
X written once: F stays in memory and X goes to its file (the run before kept X and read F from
a file 7 times). Sizes here are small (slabs of 2 MB), the ratios those of the real run."""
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
    # (the arithmetic beside the bytes, in multiply-adds: the LU's n^3 / 3 and the solves' n^3)
    assert d["arithmetic"] == pytest.approx(N**3 * (1 / 3 + 1), rel=1e-6)
    # (nothing was computed: the same call runs afterwards)
    assert np.allclose(np.asarray(pc.inv(a_file)) @ np.asarray(a_file), np.eye(N), atol=1e-8)


def test_inverse_keeps_the_factor_and_streams_its_result(a_file):
    bytes_ = N * N * 8
    d = nat._plan_preview(lambda: pc.inv(a_file), 2 * bytes_ + 8 * MB)
    (f,) = _store(d, "temp")
    (x,) = _store(d, "result")
    assert f["name"] == "factor" and f["kept"], d["text"]
    assert not x["kept"], d["text"]
    assert d["peak"] <= 2 * bytes_ + 8 * MB
    # The factor is never read from the device; X written once, a group of its columns at a time
    # (rows of 11 KB here: each row's run of a group starts and ends inside a page).
    assert f["read"] == 0 and f["write"] == 0
    assert x["write"] <= 2 * bytes_, d["text"]
    # Against the decision that ran at n = 54,000 (X kept, F written and read from a file 7 times).
    assert d["read"] + d["write"] <= 3 * bytes_, d["text"]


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
