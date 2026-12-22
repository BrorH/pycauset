"""A reduction's value never depends on where its operand lives (MEMORY_PLAN.md §3.4): the split of
a line reduction (panels, blocks of rows, the spans an accumulator takes, the route of a packed
kind's rows) is the shape's alone, so a float product, a sum of squares or squared deviations,
whose last bits follow how its sums are grouped, is the same bit for bit in RAM and in a file.
var(A, axis=0) of a dense n = 4096 float64 differed in 3,263 of its columns (the file's one panel
set other row blocks and tiles), var(S, axis=1) of a symmetric one below n = 6,144 (a file took the
stored rows, RAM whole rows)."""

import pycauset as pc

import numpy as np
import pytest

nat = pc._native


def _placed(request, make):
    previous = nat._set_thread_placement(request)
    try:
        return make()
    finally:
        nat._set_thread_placement(previous)


def _pair(make):
    ram = _placed(-2, make)  # (kInRam: in RAM whatever the room, CI's sanitizer runner too)
    file = _placed(1, make)  # (every new matrix in a file)
    assert ram.backing_file in ("", ":memory:") and file.backing_file not in ("", ":memory:")
    return ram, file


@pytest.fixture(scope="module")
def operands():
    rng = np.random.default_rng(3)
    a = rng.standard_normal((1500, 1500))
    s = rng.standard_normal((1100, 1100))
    s = s + s.T
    f32 = rng.standard_normal((2100, 2100)).astype(np.float32)
    return {"dense": _pair(lambda: pc.matrix(a)), "float32": _pair(lambda: pc.matrix(f32)),
            "symmetric": _pair(lambda: pc.symmetric(s))}


@pytest.mark.parametrize("kind", ["dense", "float32", "symmetric"])
@pytest.mark.parametrize("op", ["var", "std", "prod", "argmax", "sum"])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("view", ["plain", "T"])
def test_a_line_reduction_is_the_same_in_ram_and_in_a_file(operands, kind, op, axis, view):
    ram, file = operands[kind]
    f = getattr(pc, op)
    get = (lambda m: m) if view == "plain" else (lambda m: m.T)
    r, d = np.asarray(f(get(ram), axis=axis)), np.asarray(f(get(file), axis=axis))
    np.testing.assert_array_equal(r.view(np.uint8), d.view(np.uint8))  # (bit for bit; nan too)


def test_a_file_s_columns_are_read_in_runs_of_its_rows(operands):
    # (A file's parts: blocks of rows by whole panels 32 KB of a row wide, the split the RAM
    # operand's; in RAM a part a panel: the read gate's budget, tests/atlas/reads.py.)
    ram, file = operands["float32"]
    for m, logged in ((file, True), (ram, False)):
        nat._set_derived_cache(False)
        nat._debug_kernel_log_start()
        try:
            pc.argmax(m, axis=0)
        finally:
            log = list(nat._debug_kernel_log_stop())
            nat._set_derived_cache(True)
        assert ("reduce.columns: a file's runs" in log) == logged, log
