"""A plan granted less memory than its decision needs decides again within the grant
(core/MemoryPlan.cpp, the claim in Plan's constructor).

The plan reads the room, decides, then claims; the machine's free memory can fall in between. The
decision grows its working memory to fill the room, so any fall leaves the claim short. The short
claim used to come off the storage the decision kept in memory: it went to a file, while its route
was still the one for memory, with that route's few MB of work. An inverse at n = 54,000 was
granted 136 KB less than 24.44 GB and read its 23.3 GB factor from the disk 39 times.

Here the room falls between the two on purpose: with the pressure level "rising" a claim is given
half the room, and the decision does not know it."""
import sys

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import pinned_room

nat = pc._native
N = 1448  # float64: 16 MB a matrix
MB = 1 << 20


@pytest.fixture
def a_file():
    slab = nat._set_slab_bytes(2 << 20)
    checking = nat._io_ledger_checking()
    trace = pc.set_io_trace(True)
    nat._io_ledger_set_checking(True)
    nat._io_ledger_breaches()
    try:
        rng = np.random.default_rng(7)
        yield pc.matrix(rng.standard_normal((N, N)) + N * np.eye(N), storage="disk")
    finally:
        pc.set_io_trace(trace)
        nat._io_ledger_breaches()
        nat._io_ledger_set_checking(checking)
        nat._set_slab_bytes(slab)


@pytest.mark.parametrize("room_mb", [24, 28, 32])
def test_a_short_claim_is_decided_again(a_file, room_mb):
    values = np.asarray(a_file)
    with pinned_room(room_mb * MB):
        whole = nat._plan_preview(lambda: pc.inv(a_file), room_mb * MB)
        half = nat._plan_preview(lambda: pc.inv(a_file), room_mb * MB // 2)
        nat._set_pressure_override(1)
        x = pc.inv(a_file)
        trace = pc.last_io_trace("inv")
        ran = trace["plan"]
        breaches = nat._io_ledger_breaches()
    # The premise: the factor stays in memory at the room read, and not in half of it.
    kept = {s["name"]: s["kept"] for s in whole["storages"]}, {s["name"]: s["kept"] for s in half["storages"]}
    assert kept[0]["factor"] and not kept[1]["factor"]
    # The call ran the decision for what it was granted, and read the factor no more than that
    # decision says (the I/O check).
    assert ran["route"] == half["parts"][0]["route"], ran
    assert ran["route"] in trace["kernels"], trace["kernels"]
    assert ran["claim"] <= room_mb * MB // 2 + MB, ran
    assert not [b for b in breaches if " times (" in b], breaches
    assert np.allclose(np.asarray(x) @ values, np.eye(N), atol=1e-8)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows: the pages count against its working set")
def test_a_streamed_operand_gives_its_pages_back(tmp_path):
    """MEMORY_PLAN.md §10.3.4: an operand the plan streams does not stay in the working set after the
    shared reader has copied its rows. (On Linux its pages stay in the system's cache, the first to
    be reclaimed: the next test.)"""
    n = 3000  # 69 MB
    pc.save(pc.matrix(np.random.default_rng(1).standard_normal((n, n)) + n * np.eye(n)), tmp_path / "a.pycauset")
    slab = nat._set_slab_bytes(2 << 20)
    try:
        a = pc.load(tmp_path / "a.pycauset")
        with pinned_room(150 * MB):
            d = nat._plan_preview(lambda: pc.inv(a), 150 * MB)
            assert [s["kept"] for s in d["storages"] if s["kind"] == "operand"] == [False]
            x = pc.inv(a)
            left = nat._io_resident_bytes(a)
    finally:
        nat._set_slab_bytes(slab)
    assert x.shape == (n, n)
    assert left < 0.8 * n * n * 8


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux: /proc/self/io")
def test_a_streamed_file_is_not_evicted_while_the_machine_has_memory():
    """A plan with no room streams its operand. Its pages were paged out after every product, so a
    solver read a 72 MB file from the disk at each of its products: tests/scale's arnoldi case took
    over an hour of CI, some runs, instead of 10 s. They are only the first to reclaim now."""

    def device_read():
        with open("/proc/self/io") as f:
            return int(next(x for x in f if x.startswith("read_bytes")).split()[1])

    n = 3000  # 69 MB: more than one piece of the walk
    placement = nat._set_thread_placement(0)
    nat._set_explicit_writes(0)  # (written through the mapping: its pages are in memory)
    try:
        a = pc.matrix(np.random.default_rng(2).standard_normal((n, n)))
        x = pc.matrix(np.ones((n, 16)))
        before = device_read()
        # (Not a huge reserve: the write-behind's timer then takes the machine as short, and rightly
        # pages the file out.)
        with pinned_room(1 * MB):
            for _ in range(6):
                nat.materialize(a @ x)
        read = device_read() - before
    finally:
        nat._set_explicit_writes(1)
        nat._set_thread_placement(placement)
    assert read < 2 * n * n * 8, read
