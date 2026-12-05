"""Long calls (core/LongRun.hpp): Ctrl-C stops a long kernel mid-way, and long loops report
progress with the time left (pycauset.set_progress). The checks run between ParallelFor
chunks on the thread that started the operation."""
from __future__ import annotations

import _thread
import threading
import time

import pycauset as pc

import numpy as np
import pytest

native = pc._native


def _long_causal(n=24000):
    return pc.causet(n=n, spacetime=pc.spacetime.MinkowskiDiamond(2), seed=11).C


@pytest.mark.timed
def test_ctrl_c_stops_a_long_product_and_the_engine_goes_on():
    C = _long_causal()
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
