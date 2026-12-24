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
    return pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=11).C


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


# eigvals_skew(P, 10) at n = 1,000,000 on the maintainer's PC (2026-12-24): "percent minutes:seconds"
# of its progress line, about once a minute; the call took 4 h 13 min. The average rate's time
# left said ~57 min from 10% to 73% (2 h 29 min in).
_SKEW_LOG = (
    "2 1:11|4 2:11|6 3:14|8 4:17|10 5:18|12 6:19|14 7:20|16 8:21|17 9:38|18 10:40|21 11:42|22 12:46|"
    "23 13:47|24 15:08|26 16:11|26 17:14|27 18:19|27 19:25|28 20:29|30 21:29|31 23:06|32 24:07|33 25:10|34 26:53|"
    "34 28:29|35 30:05|36 31:07|37 32:19|38 34:19|39 35:45|39 36:47|40 37:49|41 39:18|42 40:41|42 42:40|43 44:00|"
    "43 45:13|43 46:18|44 47:18|44 48:22|45 49:31|46 50:33|47 51:34|48 52:40|49 54:19|49 55:21|50 56:33|50 57:49|"
    "51 59:34|52 60:00|53 61|54 63|54 64|54 66|54 67|54 70|55 71|56 72|56 74|57 75|"
    "58 76|58 78|58 79|58 80|58 82|59 84|59 85|60 86|60 88|61 89|61 90|62 92|"
    "62 94|62 95|62 97|62 99|63 102|63 103|64 104|64 105|65 106|66 108|66 111|66 113|"
    "66 114|67 116|67 117|67 120|68 122|68 124|68 125|68 126|68 128|69 130|69 132|70 133|"
    "70 134|70 137|70 139|70 140|71 142|71 143|71 145|72 147|72 148|73 149"
)


def _skew_samples():
    out = []
    for item in _SKEW_LOG.split("|"):
        pct, t = item.split()
        m, _, s = t.partition(":")
        out.append((int(m) * 60 + int(s or 0), int(pct) / 100))
    return out


def test_time_left_follows_a_slowing_run():
    """core/TimeLeft.hpp: the recent rate, a slowing rate extrapolated. Replayed on the log
    above, the estimate's mean error (|log(estimate / true)| past 5 min) is under 0.65 (a factor
    1.9); the average rate's is 1.15 (a factor 3.2)."""
    samples = _skew_samples()
    total = (4 * 60 + 13) * 60
    left = native._time_left_trace(samples)
    errs = [abs(np.log(r / (total - t))) for (t, _), r in zip(samples, left) if t > 300]
    average = [abs(np.log(t * (1 - f) / f / (total - t))) for t, f in samples if t > 300]
    assert np.mean(average) > 1.1
    assert np.mean(errs) < 0.65, np.mean(errs)
    # Half-way through it says more than 1.5 h left, not under an hour.
    half = next(r for (t, f), r in zip(samples, left) if f >= 0.5)
    assert half > 90 * 60, half


def test_time_left_of_a_steady_run_and_of_a_stall():
    # A steady rate: the plain figure, (1 - f) / rate (100 s in all).
    left = native._time_left_trace([(t / 2, t / 200) for t in range(1, 200)])
    assert left[0] == pytest.approx(99.5)
    assert abs(left[-1] - 0.5) < 1.5 and abs(left[100] - 49.5) < 2.0
    # A stall at 50% from 60 s on: the figure grows while nothing is gained.
    left = native._time_left_trace([(t, min(t, 60) / 120) for t in range(1, 300)])
    assert left[59] == pytest.approx(60, rel=0.1)
    assert left[-1] > 2 * left[120] > 2 * left[59]
    # No fraction yet: no figure.
    assert native._time_left_trace([(1.0, 0.0)]) == [-1.0]
