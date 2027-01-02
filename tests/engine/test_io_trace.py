"""IO traces report facts about a call: its operands and the kernels the engine ran (F-100).

The trace used to carry a Python guess (a "route", tile shape and queue depth planned from a
threshold that the engine never read). Now it lists the kernels the engine ran.
"""
from __future__ import annotations

import re

import pycauset as pc

import numpy as np
import pytest

native = pc._native


@pytest.fixture(autouse=True)
def _clean():
    before = pc.set_io_trace(True)  # off by default
    pc.clear_io_traces()
    yield
    pc.clear_io_traces()
    pc.set_io_trace(before)


def test_trace_is_off_by_default_and_switchable():
    # Maintainer: the trace is a record of the last named call and cost about half
    # of a small call, so it is off by default; set_io_trace / PYCAUSET_IO_TRACE=1 turn it on.
    import os
    import subprocess
    import sys

    code = "import pycauset as pc; pc.trace(pc.matrix([[1.0]])); print(pc.last_io_trace())"
    env = {k: v for k, v in os.environ.items() if k != "PYCAUSET_IO_TRACE"}
    pkg_parent = os.path.dirname(os.path.dirname(pc.__file__))  # (pytest puts it on sys.path, not in the env)
    env["PYTHONPATH"] = pkg_parent + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert out.stdout.strip() == "None"
    env["PYCAUSET_IO_TRACE"] = "1"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert "'op': 'trace'" in out.stdout
    assert pc.set_io_trace(False) is True  # the fixture turned it on
    pc.clear_io_traces()
    pc.trace(pc.matrix([[2.0]]))
    assert pc.last_io_trace() is None
    assert pc.set_io_trace(True) is False
    pc.trace(pc.matrix([[2.0]]))
    assert pc.last_io_trace("trace")["op"] == "trace"


def test_trace_records_operands_and_kernels():
    a = pc.matrix(np.arange(6.0).reshape(2, 3))
    b = pc.matrix(np.ones((3, 4)))
    pc.matmul(a, b)
    trace = pc.last_io_trace()
    assert trace["op"] == "matmul"
    assert [o["shape"] for o in trace["operands"]] == [(2, 3), (3, 4)]
    assert [o["dtype"] for o in trace["operands"]] == ["float64", "float64"]
    assert [o["storage"] for o in trace["operands"]] == ["memory", "memory"]
    assert trace["kernels"], "the engine logs at least one kernel for a matmul"


def test_trace_kernels_are_the_engines_log():
    a = pc.matrix(np.eye(400) * 2.0)  # (past 1 MiB: a small call weighs no plan)
    native._debug_kernel_log_start()
    pc.determinant(a)
    outer = list(native._debug_kernel_log_stop())
    # The trace's own log nests inside the outer one and leaves it intact (DebugTrace.cpp).
    # (The plan's entry is the record's `plan`, not a kernel.)
    assert pc.last_io_trace("determinant")["kernels"] == [k for k in outer if not k.startswith("plan: ")]
    assert pc.last_io_trace("determinant")["plan"]["route"] == "ram.slab_lu"  # lu_factor's


def test_traces_are_kept_per_op():
    a = pc.matrix(np.diag([1.0, 2.0]))
    pc.eigvalsh(a)
    pc.trace(a)
    assert pc.last_io_trace()["op"] == "trace"
    assert pc.last_io_trace("eigvalsh")["op"] == "eigvalsh"
    assert pc.last_io_trace("matmul") is None


def test_nested_traced_ops_record_only_the_outer_call():
    a = pc.matrix(np.array([[4.0, 1.0], [2.0, 3.0]]))
    pc.cond(a, 1)  # cond calls invert and norm, both traced on their own
    assert pc.last_io_trace()["op"] == "cond"
    assert pc.last_io_trace("inv") is None


def test_file_backed_operand_is_reported(tmp_path):
    path = tmp_path / "m.pycauset"
    pc.save(pc.matrix(np.eye(4)), str(path))
    m = pc.load(str(path))
    pc.trace(m)
    (snap,) = pc.last_io_trace()["operands"]
    assert snap["storage"] in ("file", "temp") and snap["backing_file"]


def test_the_threshold_knob_that_controlled_nothing_is_gone():
    assert not hasattr(pc, "set_io_streaming_threshold")
    assert not hasattr(pc, "get_io_streaming_threshold")


def test_3_8_C12_traces_of_other_threads_are_kept():
    """Review 3.8 C-12: one depth counter for the process dropped every trace of another thread
    while a traced call ran."""
    import threading

    big = pc.matrix(np.ones((600, 600)))
    pc.clear_io_traces()
    done = threading.Event()

    def worker():
        for _ in range(5):
            pc.matmul(big, big)
        done.set()

    t = threading.Thread(target=worker)
    t.start()
    v = pc.matrix(np.eye(3))
    pc.trace(v)  # at least one call while the worker runs
    while not done.is_set():
        pc.trace(v)
    t.join()
    assert pc.last_io_trace("trace") is not None
    assert pc.last_io_trace("matmul") is not None


def test_3_8_C8_star_import_keeps_the_builtins():
    """Review 3.8 C-8: `from pycauset import *` replaced the builtin bool with the string "bool"."""
    ns: dict = {}
    exec("from pycauset import *", ns)
    assert ns.get("bool", bool) is bool


def test_slogdet_compute_k_and_the_skew_solvers_are_traced():
    # These four went through the Python layer without a trace, so last_io_trace() after one of
    # them still described the call before it.
    a = pc.matrix(np.array([[2.0, 1.0], [1.0, 3.0]]))
    pc.slogdet(a)
    assert pc.last_io_trace()["op"] == "slogdet"
    c = pc.causal_matrix(np.triu(np.ones((6, 6), dtype=bool), 1))
    pc.compute_k(c, 0.5)
    assert pc.last_io_trace()["op"] == "compute_k"
    s = np.triu(np.arange(1.0, 37.0).reshape(6, 6), 1)
    skew = pc.matrix(s - s.T)
    pc.eigvals_skew(skew, 2)
    assert pc.last_io_trace()["op"] == "eigvals_skew"
    pc.eig_skew(skew, 2)
    assert pc.last_io_trace()["op"] == "eig_skew"
    assert pc.last_io_trace("slogdet")["operands"][0]["shape"] == (2, 2)


def test_the_trace_records_the_plan_made_at_the_entry():
    # MEMORY_PLAN.md §3.2: a LAPACK entry plans its RAM (the copy and its workspace, claimed for the
    # call); past the room it is refused with the numbers before anything is allocated (a call
    # whose working memory is below 1 MiB is not: budget::kSmallBytes, hence n = 400).
    rng = np.random.default_rng(0)
    A = pc.matrix(rng.standard_normal((400, 400)))
    b = pc.matrix(rng.standard_normal((400, 2)))
    before = pc.set_io_trace(True)
    try:
        pc.solve(A, b)
        plan = pc.last_io_trace("solve")["plan"]
        assert plan["route"] == "ram.lapack"
        assert plan["claim"] >= 400 * 402 * 8
        assert not any(k.startswith("plan: ") for k in pc.last_io_trace("solve")["kernels"])
    finally:
        pc.set_io_trace(before)
    old = pc.get_memory_limit()
    pc.set_memory_limit(1)  # no room
    try:
        with pytest.raises(MemoryError, match=r"set_memory_limit\(.*\) less the .* the process holds bounds it"):
            pc.solve(A, b)
        # Below 1 MiB of working memory nothing is refused, as a small object is placed in RAM
        # whatever the room: a 16 x 16 solve, det, eigvalsh and the export of its result.
        s = pc.matrix(rng.standard_normal((16, 16)) + 16 * np.eye(16))
        x = pc.solve(s, pc.vector(np.ones(16)))
        assert np.asarray(x).shape == (16,) and repr(s)
        assert pc.det(s) != 0 and np.asarray(pc.eigvalsh(s + s.T)).shape == (16,)
    finally:
        pc.set_memory_limit(old)


def test_every_family_entry_makes_a_plan():
    # E4 site 31: the element-wise, scan and reduce families make their plan at their one entry
    # (src/math/EntryPlan.hpp), so nothing below them asks the budget about their operands. A call
    # whose storages are all below 1 MiB keeps the trivial plan (hence n = 600: 2.9 MB).
    A = pc.matrix(np.random.default_rng(0).standard_normal((600, 600)))
    calls = {"zip": lambda: A + A, "map": lambda: abs(A), "reduce": lambda: pc.sum(A),
             "scan": lambda: pc.cumsum(A, axis=1), "gather": lambda: pc.flip(A, 0)}
    for name, fn in calls.items():
        native._debug_kernel_log_start()
        try:
            pc.materialize(fn()) if name != "reduce" else fn()
        finally:
            log = list(native._debug_kernel_log_stop())
        assert any(k.startswith("plan: ") and "; route rows;" in k for k in log), (name, log[:8])
    small = pc.matrix(np.ones((8, 8)))
    native._debug_kernel_log_start()
    try:
        pc.materialize(small + small)
    finally:
        log = list(native._debug_kernel_log_stop())
    assert not any(k.startswith("plan: ") for k in log), log

def test_a_refusal_for_ram_is_one_text_naming_its_bound():
    """G4 (EXPLICIT_IO.md): every "does not fit" is the budget's one text: what the call needs,
    the room, and what bounded it with both figures (the machine's free memory less the reserve,
    or set_memory_limit less what PyCauset holds); the export guard's too, from Python as from
    the engine."""
    import numpy as np

    a = pc.matrix(np.random.default_rng(0).standard_normal((600, 600)))
    b = pc.vector(np.ones(600))
    old = pc.get_memory_limit()
    pc.set_memory_limit(1)
    try:
        with pytest.raises(MemoryError) as info:
            pc.solve(a, b)
        text = str(info.value)
        assert text.startswith("linear solve: needs about ") and "set_memory_limit(1 bytes) less the" in text
        assert "the machine's free memory (" in text and "nothing was allocated" in text
    finally:
        pc.set_memory_limit(old)
    pc._native._set_available_override(1)  # the machine has no room; no limit
    try:
        with pytest.raises(MemoryError) as info:
            pc.solve(a, b)
        text = str(info.value)
        assert "the machine's free memory (" in text and "bounds it" in text
        assert "refused rather than swap the machine" in text and "set_memory_limit" not in text
        for export in (np.asarray, lambda m: pc.to_numpy(m, dtype="float32"),
                       lambda m: pc.to_numpy(m, allow_huge=True)):
            with pytest.raises(MemoryError, match=r"^Export to NumPy: needs about \d+ MB of RAM \(the new array\)"):
                export(a)
    finally:
        pc._native._set_available_override(0)


def test_a_refusal_by_the_machines_memory_says_how_much_pycauset_holds():
    # Catalog 724: a solve in a 1 GB cgroup was refused with 637 MB held by the operand a pending
    # S = A + A.T keeps (A changed after it), and the text named only the machine's free memory.
    # It now says what of the process is PyCauset's storage on that bound too, as on the limit's.
    n = 2048  # 32 MB
    a = pc.matrix(np.random.default_rng(724).standard_normal((n, n)) + n * np.eye(n))
    s = a + a.T  # (pending: keeps a's values as they are now)
    a[0, 0] = 1.0
    b = pc.matrix(np.ones((n, 1)))
    pc._native._set_available_override(1)
    try:
        with pytest.raises(MemoryError) as info:
            pc.solve(a, b)
        text = str(info.value)
        assert "refused rather than swap the machine" in text and "set_memory_limit" not in text
        held = re.search(r"the process holds [\d.]+ [MG]B, ([\d.]+) (MB|GB) of it is PyCauset's storage", text)
        assert held, text
        assert float(held.group(1)) * (1000 if held.group(2) == "GB" else 1) >= 30, text  # (s's operand at least)
    finally:
        pc._native._set_available_override(0)
    del s
