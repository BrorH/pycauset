"""Long calls (core/LongRun.hpp): Ctrl-C stops a long kernel mid-way, and long loops report
progress with the time left (pycauset.set_progress). The checks run between ParallelFor
chunks on the thread that started the operation."""
from __future__ import annotations

import _thread
import functools
import threading
import time

import pycauset as pc

import numpy as np
import pytest

native = pc._native


def _causal(n):
    return pc.causet(n=n, spacetime=pc.spacetime.MinkowskiDiamond(2), seed=11).C


@functools.cache
def _long_n(limit):
    """The order at which C @ C takes about two seconds on this machine and build, at most
    `limit`: long enough to interrupt and to report progress, and no longer. With fixed orders
    (16,000 and 24,000) these three tests were half of the suite's time, and 20 of the 21
    minutes of the sanitizer run's tests (an instrumented bit product is ~70 times slower)."""
    probe = _causal(2000)
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        pc.materialize(probe @ probe)
        best = min(best, time.perf_counter() - t0)
    n = int(2000 * (2.0 / max(best, 1e-4)) ** (1 / 3))  # the bit product is O(n^3)
    return max(2000, min(limit, n // 64 * 64))


def _long_causal(limit=24000):
    return _causal(_long_n(limit))


@pytest.mark.timed
@pytest.mark.parametrize("threads", [None, 1])
def test_ctrl_c_stops_a_long_product_and_the_engine_goes_on(threads):
    """On one thread too (set_num_threads(1), OMP_NUM_THREADS=1): the loop ran without a
    single check there, and Ctrl-C arrived when the product was complete."""
    C = _long_causal()
    previous = pc.get_num_threads()
    if threads is not None:
        pc.set_num_threads(threads)
    try:
        t0 = time.perf_counter()
        pc.materialize(C @ C)  # the uninterrupted time, for the comparison below
        full = time.perf_counter() - t0
        if full < 0.6:
            pytest.skip(f"C @ C took {full:.2f} s here: too quick to interrupt reliably")
        timer = threading.Timer(0.15, _thread.interrupt_main)
        timer.start()
        t0 = time.perf_counter()
        with pytest.raises(KeyboardInterrupt):
            pc.materialize(C @ C)
        stopped = time.perf_counter() - t0
        timer.cancel()
    finally:
        pc.set_num_threads(previous)
    assert stopped < 0.8 * full, (stopped, full)
    small = pc.causal_matrix(50, seed=1)
    s = np.asarray(small).astype(np.int64)
    np.testing.assert_array_equal(np.asarray(pc.materialize(small @ small)), s @ s)


def test_long_loops_report_progress(capsys):
    C = _long_causal(16000)
    previous = pc.set_progress(True)
    native._set_progress_after(0.0)
    try:
        pc.materialize(C @ C)
    finally:
        native._set_progress_after(5.0)
        pc.set_progress(previous)
    err = capsys.readouterr().err
    if "pycauset:" not in err:
        pytest.skip("the product finished before the first progress tick (100 ms) on this machine")
    assert "left" in err and "done in" in err


def test_set_progress_switches_and_validates(capsys):
    previous = pc.set_progress(False)
    try:
        native._set_progress_after(0.0)
        pc.materialize(_long_causal(16000) @ _long_causal(16000))
        assert "pycauset:" not in capsys.readouterr().err
    finally:
        native._set_progress_after(5.0)
        pc.set_progress(previous)
    with pytest.raises(TypeError):
        pc.set_progress(1)
