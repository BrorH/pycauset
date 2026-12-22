"""`pc.debug_mode`'s engine events (R2.md 1b): the routine a call chose and an object placed in a
file, printed as the engine decides, for operators too; nothing when off."""
import os
import subprocess
import sys

import pytest


def _stderr(code):
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)})
    assert r.returncode == 0, r.stderr
    return r.stderr


SETUP = ("import numpy as np, pycauset as pc\n"
         "A = pc.matrix(np.random.default_rng(0).random((50, 50)) + 50 * np.eye(50))\n")


def test_events_name_the_routine_and_the_storage():
    err = _stderr(SETUP + "pc.debug_mode = True\nb = pc.vector(np.ones(50))\npc.solve(A, b)\npc.solve(A, b)\n"
                  "pc.zeros((300, 300), storage='disk')\n")
    kernels = [ln for ln in err.splitlines() if ln.startswith("[pycauset] kernel: ")]
    assert "[pycauset] kernel: cpu.lu_factor" in kernels and "[pycauset] kernel: cpu.lu_solve" in kernels
    # A routine is printed when it differs from the thread's previous one (no line per tile).
    assert all(a != b for a, b in zip(kernels, kernels[1:]))
    assert any(ln.startswith("[pycauset] storage: 720000 bytes in a file") for ln in err.splitlines()), err


def test_operators_report_too_and_off_is_silent():
    err = _stderr(SETUP + "pc.debug_mode = True\nB = A @ A\nB[0, 0]\npc.debug_mode = False\npc.inv(A)\n")
    lines = [ln for ln in err.splitlines() if ln.startswith("[pycauset] kernel: ")]
    assert lines and not any("inv" in ln or "getr" in ln for ln in lines), err


def test_debug_mode_takes_a_bool():
    import pycauset as pc

    with pytest.raises(TypeError, match="bool"):
        pc.debug_mode = 1
    assert pc.debug_mode is False
