"""A call's scratch comes out of what its plans granted (MEMORY_PLAN.md §3.8; core/BufferPool.hpp, `Grant`).

A buffer past the grant is claimed before it is allocated, and the call is marked ("late: ..." in the I/O check, `over` in
_plan_scratch): its declaration did not cover it. Here no operation of the table has one on 20 threads, whatever the room.
"""
import psutil
import pycauset as pc

import numpy as np
import pytest

from tests.conftest import eager
from tests.engine import test_operation_routes as table

nat = pc._native
MB = 1 << 20
N = 3000


@pytest.fixture(scope="module")
def symmetric():
    a = np.random.default_rng(0).standard_normal((N, N))
    return pc.symmetric(pc.matrix(a + a.T, storage="disk"))


@pytest.fixture(scope="module")
def table_operands():
    """The operation table's operands, large enough that an undeclared buffer shows (past budget::kSmallBytes)."""
    side, table.N = table.N, 700
    cached = nat._set_derived_cache(False)
    try:
        yield table._operands()
    finally:
        table.N = side
        nat._set_derived_cache(cached)


@pytest.fixture
def many_threads():
    threads = pc.get_num_threads()
    pc.set_num_threads(20)
    try:
        yield
    finally:
        pc.set_num_threads(threads)


@pytest.mark.parametrize("room", [None, 8 * MB], ids=["room for all", "8 MB of room"])
@pytest.mark.parametrize("part", range(4))
def test_no_operation_takes_a_buffer_its_plan_did_not_grant(table_operands, many_threads, tmp_path, part, room):
    """Every row of core/Operators.inc on 20 threads: none claims scratch late (Plan::take_late), with memory free and
    with little of it (a loop then runs as many parts side by side as its grant holds: Plan::side_by_side)."""
    limit, late = pc.get_memory_limit(), {}
    try:
        if room:
            pc.set_memory_limit(psutil.Process().memory_info().rss + room)
        for label in sorted(k for k, fn in table.CASES.items() if fn is not table._drawn)[part::4]:
            nat._plan_scratch(True)
            with eager():
                table.CASES[label](table_operands, tmp_path)
            if past := nat._plan_scratch(False)["over"]:
                late[label] = past
    finally:
        pc.set_memory_limit(limit)
    nat._io_ledger_breaches()  # (the same ones, by name: reported here)
    assert not late


def test_a_buffer_no_plan_was_asked_for_is_a_breach():
    """(The check itself, on a planted buffer of 4 MB.)"""
    nat._io_ledger_breaches()
    nat._debug_io_plant("late", pc.matrix(np.ones((2, 2))))
    assert ["late" in b for b in nat._io_ledger_breaches()] == [True]


@pytest.mark.parametrize("call", ["sum", "nanmean"])
def test_row_buffers_of_many_threads_follow_a_short_grant(symmetric, many_threads, call):
    """The lines of a packed symmetric matrix on 20 threads with 2 MB of room: as many threads as the grant holds, the
    same values (the threads' row buffers were outside the claim: 20 of them beside a claim for none)."""
    want = np.asarray(getattr(pc, call)(symmetric, axis=0))
    limit = pc.get_memory_limit()
    pc.set_memory_limit(psutil.Process().memory_info().rss + 2 * MB)
    nat._plan_scratch(True)
    try:
        got = np.asarray(getattr(pc, call)(symmetric, axis=0))
    finally:
        pc.set_memory_limit(limit)
    r = nat._plan_scratch(False)
    np.testing.assert_array_equal(got, want)
    assert r["over"] == 0 and r["peak"] <= r["claimed"] + MB, r
