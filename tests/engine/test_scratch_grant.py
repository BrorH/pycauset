"""A call's scratch comes out of what its plans granted (MEMORY_PLAN.md §3.8; core/BufferPool.hpp, `Grant`).

A buffer past the grant is claimed before it is allocated, and the call is marked ("late: ..." in the I/O check,
`over` in _plan_scratch): its declaration did not cover it. Here no operation of the table has one, whatever the
threads and the room.
"""
import contextlib
from concurrent.futures import ThreadPoolExecutor

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import eager, pinned_room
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


@contextlib.contextmanager
def _threads(count):
    before = pc.get_num_threads()
    pc.set_num_threads(count)
    try:
        yield
    finally:
        pc.set_num_threads(before)


@pytest.fixture
def many_threads():
    with _threads(20):
        yield


@pytest.mark.parametrize("room", [None, 8 * MB], ids=["room for all", "8 MB of room"])
@pytest.mark.parametrize("threads", [1, 2, 3, None, 20], ids=lambda t: f"{t or 'all'} threads")
@pytest.mark.parametrize("part", range(4))
def test_no_operation_takes_a_buffer_its_plan_did_not_grant(table_operands, tmp_path, part, threads, room):
    """Every row of core/Operators.inc on 1, 2, 3, the machine's and 20 threads: none claims scratch late
    (Plan::take_late), with memory free and with little of it (a loop then runs as many parts side by side as its grant
    holds: Plan::side_by_side). On few threads a step's buffers are each too small for a claim of their own."""
    late = {}
    with _threads(threads or pc.get_num_threads()), pinned_room(room) if room else contextlib.nullcontext():
        for label in sorted(k for k, fn in table.CASES.items() if fn is not table._drawn)[part::4]:
            nat._plan_scratch(True)
            with eager(), contextlib.suppress(MemoryError if room else ()):  # (LAPACK's own: refused up front)
                table.CASES[label](table_operands, tmp_path)
            if past := nat._plan_scratch(False)["over"]:
                late[label] = past
    nat._io_ledger_breaches()  # (the same ones, by name: reported here)
    assert not late


LONG = 3_000_000
LONG_ROWS = {
    "flatten": lambda v, m: (2.5 * v).flatten(),
    "reshape": lambda v, m: (2.5 * v).reshape(1000, -1),
    "flatten of one row": lambda v, m: (2.5 * m).flatten(),
    "flatten, complex": lambda v, m: (2.5j * v).flatten(),
    "flatten of a column": lambda v, m: (2.5 * m).T.flatten(),
    "reversed": lambda v, m: (2.5 * v)[::-1],
    "picked columns": lambda v, m: (2.5 * m)[:, ::3],
    "nonzero": lambda v, m: pc.nonzero(2.5 * v),
    "cumsum": lambda v, m: pc.cumsum(2.5 * v),
    "sum": lambda v, m: pc.sum(2.5 * m, axis=0),
    "add": lambda v, m: 2.5 * v + 1.0,
    "astype": lambda v, m: (2.5 * v).astype("float32"),
}


@pytest.fixture(scope="module")
def long_rows():
    x = np.arange(float(LONG))
    return pc.vector(x), pc.matrix(x[None])


@pytest.mark.parametrize("threads", [12, 20])
@pytest.mark.parametrize("call", LONG_ROWS)
def test_a_long_pending_row_takes_what_its_plan_granted(long_rows, call, threads):
    """A scaled row of 3M values, few enough to a thread that each took its whole part at once: a buffer of 300 to 500
    KB a thread where the plan counted parts of 4096 values (the PC found it on 12 to 20 threads, 1 January 2027)."""
    with _threads(threads), eager():
        nat._plan_scratch(True)
        LONG_ROWS[call](*long_rows)
        r = nat._plan_scratch(False)
    nat._io_ledger_breaches()  # (the same ones, by name: reported here)
    assert r["over"] == 0, r


def test_a_buffer_no_plan_was_asked_for_is_a_breach():
    """(The check itself, on a planted buffer of 4 MB.)"""
    nat._io_ledger_breaches()
    nat._debug_io_plant("late", pc.matrix(np.ones((2, 2))))
    assert ["late" in b for b in nat._io_ledger_breaches()] == [True]


@pytest.mark.parametrize("threads", [1, 3])
def test_buffers_small_alone_are_granted_together(threads):
    """Points of a transposed matrix hold 980 KB of points and a read buffer of 256 KB a thread: on fewer than 4 threads
    each declaration is under 1 MiB, and the two together are past it (the batch run of 1 January 2027 found it)."""
    rng = np.random.default_rng(2)
    a, (i, j) = rng.random((700, 700)), rng.integers(0, 700, (2, 122_500))
    m = pc.matrix(a)
    with _threads(threads):
        nat._plan_scratch(True)
        got = np.asarray(m.T[i, j])
        assert nat._plan_scratch(False)["over"] == 0
    np.testing.assert_array_equal(got, a.T[i, j])


@pytest.mark.parametrize("call", ["sum", "nanmean"])
def test_row_buffers_of_many_threads_follow_a_short_grant(symmetric, many_threads, call):
    """The lines of a packed symmetric matrix on 20 threads with 2 MB of room: as many threads as the grant holds, the
    same values (the threads' row buffers were outside the claim: 20 of them beside a claim for none)."""
    want = np.asarray(getattr(pc, call)(symmetric, axis=0))
    with pinned_room(2 * MB):
        nat._plan_scratch(True)
        got = np.asarray(getattr(pc, call)(symmetric, axis=0))
    r = nat._plan_scratch(False)
    np.testing.assert_array_equal(got, want)
    assert r["over"] == 0 and r["peak"] <= r["claimed"] + MB, r


def test_small_calls_of_many_python_threads_do_not_refuse_each_other():
    """A grant is one call's: small calls make no plan, and 16 threads of them shared one slack of 1 MiB."""
    rng = np.random.default_rng(1)
    a_, v_ = rng.random((360, 360)), rng.random(360)
    a, v = pc.matrix(a_), pc.vector(v_)
    calls = [(lambda: pc.cumsum(a.T, axis=0), np.cumsum(a_.T, axis=0)), (lambda: a @ v, a_ @ v_),
             (lambda: a + a.T, a_ + a_.T), (lambda: pc.sum(a, axis=0), a_.sum(0))]

    def work(k):
        for i in range(40):
            fn, want = calls[(k + i) % len(calls)]
            np.testing.assert_allclose(np.asarray(fn()), want)

    with pinned_room(0), ThreadPoolExecutor(16) as pool:
        nat._plan_scratch(True)
        list(pool.map(work, range(16)))
        assert nat._plan_scratch(False)["over"] == 0
