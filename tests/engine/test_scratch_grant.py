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


LINES = 700_000


def many_lines() -> dict:
    """label -> a call (no argument) on a matrix of many short rows, or of few long ones: what is small for one line of
    it is not for all of them. (The operation table's operands are square, and its reductions take no axis.)"""
    rng = np.random.default_rng(3)
    x = rng.random((LINES, 2)).astype("float32")
    i = rng.integers(-9, 9, (LINES, 2), dtype="int32")
    at = rng.permutation(LINES)
    cases = {}
    for shape, t in {"tall": lambda z: z, "wide": lambda z: z.T}.items():
        m, k, b, z = (pc.matrix(np.ascontiguousarray(t(y))) for y in (x, i, x < 0.5, x * 1j))
        by = {"tall": (slice(None), 0), "wide": (0, slice(None))}[shape]
        two, lines = pc.matrix(np.eye(2, dtype="float32")), pc.vector(np.ones(LINES, "float32"))
        whole = pc.vector(np.ones(LINES, "int32"))
        calls = {
            "lazy sum": lambda axis, m=m: pc.sum(m + m, axis=axis),
            "int sum": lambda axis, k=k: pc.sum(k, axis=axis), "int prod": lambda axis, k=k: pc.prod(k, axis=axis),
            "complex sum": lambda axis, z=z: pc.sum(z, axis=axis),
            "complex max": lambda axis, z=z: pc.max(z, axis=axis),
            "any": lambda axis, b=b: b.any(axis=axis), "all": lambda axis, b=b: b.all(axis=axis),
            "bool sum": lambda axis, b=b: pc.sum(b, axis=axis),
            **{f"norm {p}": lambda axis, p=p, m=m: pc.norm(m, p, axis=axis) for p in (0, 1, 2, 3, np.inf)},
            **{n: lambda axis, n=n, m=m: getattr(pc, n)(m, axis=axis) for n in (
                "sum", "nansum", "prod", "mean", "nanmean", "var", "std", "min", "max", "nanmin", "nanmax", "ptp",
                "argmin", "argmax", "count_nonzero", "cumsum", "cumprod", "diff", "flip")},
        }
        cases |= {f"{n}, {shape}, axis {axis}": lambda f=f, axis=axis: f(axis)
                  for n, f in calls.items() for axis in (0, 1)}
        cases |= {f"{n}, {shape}": f for n, f in {
            "norm inf": lambda m=m: pc.norm(m, np.inf), "norm 1": lambda m=m: pc.norm(m, 1),
            "one line": lambda m=m, by=by: m[by], "copy of the transpose": lambda m=m: m.T.copy(),
            "flatten": lambda m=m: m.flatten(), "astype": lambda k=k: k.astype("float64"), "add": lambda m=m: m + 1,
            "comparison": lambda m=m: m < 0.5, "where": lambda b=b, m=m: pc.where(b, m, 0.0),
            "nonzero": lambda b=b: pc.nonzero(b), "masked": lambda b=b, m=m: m[b],
            "by two": lambda m=m, s=shape, two=two: m @ two if s == "tall" else two @ m,
            "by a vector": lambda m=m, s=shape, u=lines: u @ m if s == "tall" else m @ u,
            "bool by a vector": lambda b=b, s=shape, u=lines: u @ b if s == "tall" else b @ u,
            "int by ints": lambda k=k, s=shape, u=whole: u @ k if s == "tall" else k @ u,
            "dot": lambda u=whole: pc.dot(u, u), "complex dot": lambda u=lines: pc.dot(u * 1j, u),
            "gram": lambda m=m, s=shape: m.T @ m if s == "tall" else m @ m.T,
            "picked": lambda m=m, s=shape: m[at] if s == "tall" else m[:, at],
        }.items()}
    return cases


@pytest.fixture(scope="module")
def line_calls():
    return many_lines()


@pytest.mark.parametrize("room", [None, 8 * MB], ids=["room for all", "8 MB of room"])
@pytest.mark.parametrize("threads", [1, None, 20], ids=lambda t: f"{t or 'all'} threads")
def test_many_lines_take_what_their_plan_granted(line_calls, threads, room):
    late = {}
    with _threads(threads or pc.get_num_threads()), pinned_room(room) if room else contextlib.nullcontext():
        for label, call in line_calls.items():
            nat._plan_scratch(True)
            with eager(), contextlib.suppress(MemoryError if room else ()):
                call()
            if past := nat._plan_scratch(False)["over"]:
                late[label] = past
    nat._io_ledger_breaches()  # (the same ones, by name: reported here)
    assert not late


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


@pytest.mark.parametrize("threads", [4, 16])
@pytest.mark.parametrize("room", [2 * MB, 20 * MB], ids=["2 MB of room", "20 MB of room"])
def test_rows_made_on_demand_are_granted_ahead_of_the_plan(threads, room):
    """A causal matrix held as its points, its rows made a piece a thread: the pass declares those buffers before its
    family's plan is made, and they stay granted under it
    (with little room the call was refused, or took them past its grant: the batch run of 1 January 2027 found it)."""
    c = pc.spacetime.MinkowskiDiamond(4).sprinkle(33_000, seed=7).causal_matrix
    k, v = 0.5 * (c - c.T), pc.vector(np.ones(33_000))
    with _threads(threads):
        full = np.asarray(k @ v)
        with pinned_room(room):
            nat._plan_scratch(True)
            y = k @ v
            r = nat._plan_scratch(False)
        nat._io_ledger_breaches()  # (the same ones, by name: reported here)
        assert r["over"] == 0, r
        np.testing.assert_array_equal(np.asarray(y), full)
