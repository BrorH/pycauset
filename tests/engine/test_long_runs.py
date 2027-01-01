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


@pytest.mark.timed
@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize("ms", [1, 10, 30])
def test_ctrl_c_in_a_write_into_a_scaled_view_leaves_the_other_values(ms, window):
    """The view's factor is multiplied into its storage before one element is written; stopped half way, the view
    kept its factor and 9% to 88% of the values nobody wrote read 6.25, not 2.5."""
    n = 12000
    a = pc.zeros((n, n), dtype="float32")
    a[:, :] = 1.0
    b = a * 2.5
    if window:
        b = b[1:, 1:]
    del a
    timer = threading.Timer(ms / 1e3, _thread.interrupt_main)
    try:
        timer.start()
        b[0, 0] = 2.5
        timer.join()
        time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    timer.cancel()
    values = np.asarray(b)
    assert values.min() == 2.5 and values.max() == 2.5


@pytest.mark.timed
@pytest.mark.parametrize("key", [np.s_[:, :], np.s_[1:, :]], ids=["whole", "in part"])
@pytest.mark.parametrize("share", [0.3, 0.6, 0.9, 1.05])
def test_ctrl_c_while_an_assigned_product_is_computed_leaves_the_target(key, share):
    """The value was computed once the target had been given its new, empty storage: garbage in every value.
    Stopped while that storage is written, the rest of it was garbage too."""
    n = 2500
    x = pc.matrix(np.random.default_rng(0).random((n, n)))
    a = pc.matrix(np.full((n, n), 7.0))
    held = a.T  # (a write goes to a storage of its own)
    t0 = time.perf_counter()
    pc.materialize(x @ x)
    full = time.perf_counter() - t0
    product = (x @ x)[1:, :] if key != np.s_[:, :] else x @ x
    timer = threading.Timer(share * full, _thread.interrupt_main)
    stopped = False
    try:
        timer.start()
        a[key] = product
        timer.join()
        time.sleep(0.01)
    except KeyboardInterrupt:
        stopped = True
    timer.cancel()
    values = np.asarray(a)
    assert (np.asarray(held) == 7.0).all()
    old = values == 7.0
    new = np.zeros_like(old)
    new[key] = np.isclose(values[key], (np.asarray(x) @ np.asarray(x))[key])
    if key == np.s_[:, :]:
        assert new.all() or (stopped and old.all())
    else:  # (written in place once the copy is its own: a stop may leave the part it wrote)
        assert old[0].all() and (new | old).all() and (stopped or new[1:].all())


@pytest.mark.timed
def test_ctrl_c_stops_a_long_packed_read(tmp_path):
    """A packed file read explicitly, an answer a row: two threads took all its parts from a counter of their own, and
    the pool, which asks for Ctrl-C between its items, saw two items (5.2 GB, sum(axis=1): not stopped at all)."""
    path = str(tmp_path / "t.pycauset")
    pc.save(native._pack_as(pc.ones((14000, 14000)), "triangular", True), path)
    T = pc.load(path)
    mode = native._explicit_reads()
    native._set_explicit_reads(2, 0)
    try:
        t0 = time.perf_counter()
        pc.norm(T, 3, axis=1)
        full = time.perf_counter() - t0
        if full < 0.6:
            pytest.skip(f"the norms took {full:.2f} s here: too quick to interrupt reliably")
        timer = threading.Timer(0.1, _thread.interrupt_main)
        timer.start()
        t0 = time.perf_counter()
        with pytest.raises(KeyboardInterrupt):
            pc.norm(T, 3, axis=1)
            time.sleep(1)  # (not stopped: the interrupt arrives here, past the limit below)
        stopped = time.perf_counter() - t0
        timer.cancel()
    finally:
        native._set_explicit_reads(*mode)
    assert stopped < 0.8 * full, (stopped, full)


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


# eigvals_skew(P, 10) at n = 1,000,000 on the maintainer's PC (2026-12-24): its progress line
# ("percent seconds", about once a minute) while the block solver converged, from the start to
# 99% at 3 h 45 min (the call then ran a 28 min stage of its own bar). The average rate's time
# left said ~57 min from 10% to 73%, while 3 h 30 min to 1 h 30 min were left.
_SKEW_LOG = (
    "2 71|4 131|6 194|8 257|10 318|12 379|14 440|16 501|17 578|18 640|21 702|22 766|"
    "23 827|24 908|26 971|26 1034|27 1099|27 1165|28 1229|30 1289|31 1386|32 1447|33 1510|34 1613|"
    "34 1709|35 1805|36 1867|37 1939|38 2059|39 2145|39 2207|40 2269|41 2358|42 2441|42 2560|43 2640|"
    "43 2713|43 2778|44 2838|44 2902|45 2971|46 3033|47 3094|48 3160|49 3259|49 3321|50 3393|50 3469|"
    "51 3574|52 3600|53 3660|54 3780|54 3840|54 3960|54 4020|54 4200|55 4260|56 4320|56 4440|57 4500|"
    "58 4560|58 4680|58 4740|58 4800|58 4920|59 5040|59 5100|60 5160|60 5280|61 5340|61 5400|62 5520|"
    "62 5640|62 5700|62 5820|62 5940|63 6120|63 6180|64 6240|64 6300|65 6360|66 6480|66 6660|66 6780|"
    "66 6840|67 6960|67 7020|67 7200|68 7320|68 7440|68 7500|68 7560|68 7680|69 7800|69 7920|70 7980|"
    "70 8040|70 8220|70 8340|70 8400|71 8520|71 8580|71 8700|72 8820|72 8880|73 8940|73 9060|74 9120|"
    "75 9240|75 9300|75 9480|75 9660|75 9840|76 10020|76 10200|76 10320|76 10440|77 10500|78 10560|78 10620|"
    "78 10740|78 10800|79 10860|80 10980|80 11100|81 11160|82 11280|82 11580|83 11700|84 11760|85 11940|85 12120|"
    "86 12240|87 12660|92 13020|96 13380|99 13440|99 13500"
)
_SKEW_END = 13500


def _skew_samples():
    out = []
    for item in _SKEW_LOG.split("|"):
        pct, t = item.split()
        if int(pct) > 0:
            out.append((float(t), int(pct) / 100))
    return out


def test_time_left_follows_a_slowing_run():
    """core/TimeLeft.hpp: the recent rate, a slowing rate extrapolated. Replayed on the log
    above, the estimate's mean error (|log(estimate / true)| from 5 min to the last minute) is
    under 0.7 (about a factor 1.9); the average rate's is 0.81 (2.2), and it was 2-3 times
    short through the whole middle of the run."""
    samples = _skew_samples()
    left = native._time_left_trace(samples)
    span = [(t, f, r) for (t, f), r in zip(samples, left) if 300 < t < _SKEW_END - 60]
    errs = [abs(np.log(r / (_SKEW_END - t))) for t, _, r in span]
    average = [abs(np.log(t * (1 - f) / f / (_SKEW_END - t))) for t, f, _ in span]
    assert np.mean(average) > 0.75
    assert np.mean(errs) < 0.7, np.mean(errs)
    # Half-way through (2 h 44 min left) it says more than 1.5 h, not under an hour.
    half = next(r for t, f, r in span if f >= 0.5)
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
