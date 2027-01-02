"""Shared fixtures for the new test suite.

Tests import pycauset from the source tree: pyproject sets `pythonpath = ["python"]`,
and the compiled extension must sit next to the sources. No sys.path manipulation in
tests.
"""
from __future__ import annotations

import contextlib
import gc
import os
import signal
import threading

import pycauset as pc  # before NumPy: one quiet BLAS thread policy (F-096)

import numpy as np
import pytest

# PYCAUSET_LAZY=0 runs the whole suite with lazy results (views, closures) disabled: the
# eager paths must be correct on their own (LAZY.md section 10, the lazy == eager oracle).
LAZY = os.environ.get("PYCAUSET_LAZY", "1") != "0"
pc._native._set_lazy(LAZY)
requires_lazy = pytest.mark.skipif(not LAZY, reason="asserts a lazy result; PYCAUSET_LAZY=0")


def pytest_configure(config):
    # The Ctrl-C tests press it with _thread.interrupt_main, which does nothing while SIGINT is
    # ignored: a shell without job control starts a command run with `&` so (the shards run in
    # the background), and Python then installs no handler. Every Ctrl-C test then failed with
    # "DID NOT RAISE KeyboardInterrupt" there and passed in the foreground. Python's own handler,
    # as an interactive session has it.
    if signal.getsignal(signal.SIGINT) is signal.SIG_IGN:
        signal.signal(signal.SIGINT, signal.default_int_handler)
    # A test that asserts a wall-clock bound (an interrupt arriving in time, a call that must not
    # go element by element through Python). tools/pytest_shards.py runs these after the parallel
    # groups, with the machine to themselves.
    config.addinivalue_line("markers", "timed: asserts a wall-clock bound; run without other load")


def pytest_addoption(parser):
    parser.addoption("--shard", default=None, metavar="I/N",
                     help="run every N-th collected test, starting at the I-th (0-based); tools/pytest_shards.py")


def pytest_collection_modifyitems(config, items):
    # Under the sanitizers (CI's ASan + UBSan job preloads libasan) a wall-clock bound says nothing:
    # the instrumented engine runs several times slower, NumPy does not (the bool count measured
    # 30 ms against 10, the 1 / inf norms 77 against 14). The timed tests skip there; the local
    # gates judge them.
    if "libasan" in os.environ.get("LD_PRELOAD", ""):
        skip = pytest.mark.skip(reason="a wall-clock bound: meaningless in the sanitizer build")
        for item in items:
            if "timed" in item.keywords:
                item.add_marker(skip)
    # One of N processes running the suite side by side takes every N-th test in collection
    # order, so each process gets the same mix of files and of slow tests.
    shard = config.getoption("--shard")
    if shard:
        i, n = (int(x) for x in shard.split("/"))
        dropped = [item for k, item in enumerate(items) if k % n != i]
        items[:] = items[i::n]
        config.hook.pytest_deselected(items=dropped)


@pytest.fixture(autouse=True)
def _derived_cache_per_suite(request):
    """The derived cache is on, as for users, except in tests/atlas, whose calls must reach the
    kernels (tests/atlas/atlas.py turns it off on import; in one `pytest tests` run that left
    it off for every later cache test)."""
    pc._native._set_derived_cache("atlas" not in request.node.path.parts)
    yield


# The I/O check (core/IoLedger.hpp; documentation/dev/design/IO_LEDGER.md) is on for every test
# suite: every public call is held at its boundary to one read per operand (or its plan's declared
# passes) and one write per file through the shared writer, and every placement of 1 MiB or more
# needs a plan. PYCAUSET_IO_CHECK=0 turns it off (a local run measuring speed).
IO_CHECK = os.environ.get("PYCAUSET_IO_CHECK", "1") != "0"
pc._native._io_ledger_set_checking(IO_CHECK)


# Breaches the suites still cause, by kind (tests/atlas/io_column.py, KNOWN): this list may only shrink.
# PYCAUSET_IO_COLLECT=PATH appends every breach's kind to PATH instead of failing (to rebuild it).
from tests.atlas.io_column import KNOWN as IO_KNOWN  # noqa: E402
from tests.atlas.io_column import kind as io_kind  # noqa: E402

IO_COLLECT = os.environ.get("PYCAUSET_IO_COLLECT", "")


@pytest.fixture(autouse=True)
def _new_storage_filled(request):
    """With the I/O check, new storage that a call says it writes whole (core::How::Once) comes filled with a
    pattern instead of whatever the memory held, so a value or a padding byte it left out shows in every suite.
    Not in a timed test, which would time the filling."""
    pc._native._fill_new_storage(IO_CHECK and "timed" not in request.keywords)


@pytest.fixture(autouse=True)
def _io_check():
    """A test whose calls broke the I/O contract fails, naming the breach, unless its kind is
    known (tests that plant one on purpose take the breaches themselves: tests/engine/test_io_gate.py)."""
    pc._native._io_ledger_breaches()
    yield
    got = pc._native._io_ledger_breaches() if IO_CHECK else []
    if IO_COLLECT:
        with open(IO_COLLECT, "a") as f:
            f.writelines(io_kind(b) + "\n" for b in got)
        return
    new = [b for b in got if io_kind(b) not in IO_KNOWN]
    assert not new, "I/O check: " + "; ".join(new[:5]) + (f" (+{len(new) - 5} more)" if len(new) > 5 else "")


@pytest.fixture(autouse=True)
def _no_ctrl_c_timer_left_running():
    """A test that sends itself Ctrl-C (a threading.Timer calling _thread.interrupt_main) must not
    leave the timer running: it fired in a later test (CI's sanitizer job stopped with a bare
    KeyboardInterrupt and no failed test). The test that leaves one fails, by name."""
    yield
    left = [t for t in threading.enumerate() if isinstance(t, threading.Timer) and t.is_alive()]
    for t in left:
        t.cancel()
    assert not left, "the test left a threading.Timer running: its Ctrl-C would land in a later test"


@pytest.fixture(autouse=True)
def _lazy_setting_left_as_found():
    """A test that changes lazy evaluation puts it back: one left it on, and every later test of the PYCAUSET_LAZY=0
    round ran with lazy results. The test that leaves it changed fails, by name."""
    native = pc._native
    before = native._get_lazy()
    yield
    after = native._get_lazy()
    native._set_lazy(before)
    assert after == before, f"the test left lazy evaluation {'on' if after else 'off'}"


@contextlib.contextmanager
def lazy_results(on=True):
    """Inside: lazy evaluation on (or off), whatever PYCAUSET_LAZY says."""
    native = pc._native
    previous = native._get_lazy()
    native._set_lazy(on)
    try:
        yield
    finally:
        native._set_lazy(previous)


def eager():
    """Inside: lazy evaluation off, so an expression is computed eagerly (the oracle for lazy results)."""
    return lazy_results(False)


@contextlib.contextmanager
def pinned_room(room):
    """Inside: PyCauset's room for memory is `room` bytes (the available figure pinned at the
    reserve plus `room`, no memory limit, the pressure level "fine"), whatever the machine and the
    process hold. A room derived from either moved under the tests that need one: four ASan shards
    on one runner, each with a 128 MB quarantine in its private memory, against a 120 MB room."""
    native = pc._native
    limit = pc.get_memory_limit()
    pc.set_memory_limit(None)
    gc.collect()  # (closing temporaries)
    # Unwritten file data of earlier work goes out first: counted at the pin and written after it,
    # it made the room larger by its size (15 MB pinned became 362 MB half a second later).
    native._write_behind_flush_now()
    # The room is the available figure less the reserve and what the budget still keeps back from
    # it: claims and held file pages not yet in memory (the write-behind; on Windows those of
    # earlier tests' files stay held), so the room is `room` on top of them.
    # What it keeps back is at most everything the budget counts (claimed: claims and every hold),
    # so pinned at the reserve plus `room` plus that, the room is at least `room` (never clamped at
    # 0), and the excess is taken off again.
    # The room pinned is the one a plan decides by: room_giving_back_held (room() with what the
    # write-behind holds by choice given back; room() itself is that less those holds).
    base = native._get_ram_safety_margin() + room + native._memory_budget()[1]
    native._set_available_override(max(1, base))  # (0: no override)
    held_back = native._budget_figures()["room_giving_back_held"]
    native._set_available_override(max(1, base - max(0, held_back - room)))
    native._set_pressure_override(0)
    try:
        yield
    finally:
        native._set_pressure_override(-1)
        native._set_available_override(0)
        pc.set_memory_limit(limit)


@pytest.fixture
def roomy():
    """The test runs as on a machine with 4 GiB of room. For a test of what a call does when the
    memory is there (its operands in RAM, bits built as planned): next to the other processes of a
    full run the machine's own room ran out, the operands went to files and another route was tested."""
    with pinned_room(4 << 30):
        yield


def to_np(x):
    """Export any pycauset object (or scalar) to NumPy, bypassing the size guard."""
    if isinstance(x, (bool, int, float, complex, np.generic, np.ndarray)):
        return np.asarray(x)
    return pc.to_numpy(x, allow_huge=True)


@pytest.fixture
def force_disk():
    """Make every new matrix file-backed for the duration of a test."""
    previous = pc._native._set_thread_placement(1024)
    yield
    pc._native._set_thread_placement(previous)


@pytest.fixture
def rng():
    return np.random.default_rng(12345)
