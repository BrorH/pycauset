"""benchmarks/guard.py: a breach pauses the run and resumes it; only a lasting pause ends it."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

psutil = pytest.importorskip("psutil")

_GUARD = Path(__file__).resolve().parents[2] / "benchmarks" / "guard.py"


@pytest.fixture
def guard():
    spec = importlib.util.spec_from_file_location("_guard_under_test", _GUARD)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sleeper():
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])


@pytest.mark.skipif(sys.platform == "win32", reason="psutil reports no stopped state on Windows")
def test_a_breach_pauses_the_run_and_room_resumes_it(guard, monkeypatch):
    short = threading.Event()
    short.set()
    monkeypatch.setattr(guard, "breach", lambda disks, floor: "test: short" if short.is_set() and floor > 0 else None)
    p = _sleeper()
    try:
        result = {}
        t = threading.Thread(target=lambda: result.setdefault("why", guard.watch(p.pid, [], 1 << 20, sustain=0.2,
                                                                                    give_up=60)))
        t.start()
        deadline = time.monotonic() + 10
        while psutil.Process(p.pid).status() != psutil.STATUS_STOPPED and time.monotonic() < deadline:
            time.sleep(0.05)
        assert psutil.Process(p.pid).status() == psutil.STATUS_STOPPED  # paused, not killed
        short.clear()
        deadline = time.monotonic() + 10
        while psutil.Process(p.pid).status() == psutil.STATUS_STOPPED and time.monotonic() < deadline:
            time.sleep(0.05)
        assert p.poll() is None and psutil.Process(p.pid).status() != psutil.STATUS_STOPPED  # resumed
    finally:
        p.kill()
        p.wait()
    t.join(10)
    assert result["why"] is None


def test_a_pause_that_lasts_ends_the_run(guard, monkeypatch):
    monkeypatch.setattr(guard, "breach", lambda disks, floor: "test: short" if floor > 0 else None)
    p = _sleeper()
    try:
        why = guard.watch(p.pid, [], 1 << 20, sustain=0.2, give_up=0.5)
        assert why == "test: short"
        assert p.wait(10) is not None
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
