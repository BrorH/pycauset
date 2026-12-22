"""A file read across its stored order in bands (math/Access.hpp bands): a band's run of each
stored row is its rows' values, so in a band that holds at most 64 MB of a wide result every band
read every page of the storage (an int8 operand into a float64 result at n = 4133: 3 reads of each
page, 49 at n = 100 000). A file can page: its bands are as tall as the runs ask where the memory
budget has room. RAM keeps the 64 MB bands (taller ones are slower there; the read gate's budget,
tests/atlas/reads.py)."""

import time

import pycauset as pc

import numpy as np
import pytest

nat = pc._native
N = 3001  # (odd: no row is a whole number of pages; a band of 64 MB of float64 is 2795 rows here)


def _in_file(make):
    margin, placement = nat._get_ram_safety_margin(), nat._set_thread_placement(0)
    nat._set_ram_safety_margin(1 << 62)  # (every new object in a file: test_memory_pressure.py's _NoRam)
    try:
        m = make()
    finally:
        nat._set_ram_safety_margin(margin)
        nat._set_thread_placement(placement)
    assert m.backing_file not in ("", ":memory:")
    return m


def _in_ram(make):
    # Every new matrix in RAM whatever the room (MemoryBudget.hpp kInRam): placed by the room, the
    # RAM operand went to a file on CI's sanitizer runner and took a file's bands.
    previous = nat._set_thread_placement(-2)
    try:
        m = make()
    finally:
        nat._set_thread_placement(previous)
    assert m.backing_file in ("", ":memory:")
    return m


def _logged(f):
    nat._set_derived_cache(False)
    nat._debug_kernel_log_start()
    try:
        got = np.asarray(f())
    finally:
        log = nat._debug_kernel_log_stop()
        nat._set_derived_cache(True)
    return got, log


@pytest.fixture(scope="module")
def operands():
    b = np.random.default_rng(5).integers(-50, 50, (N, N)).astype(np.int8)  # (b - b.T fits int8)
    k = (b - b.T).astype(np.int8)
    return b, k, {"dense": (_in_ram(lambda: pc.matrix(b)), _in_file(lambda: pc.matrix(b))),
                  "antisymmetric": (_in_ram(lambda: pc.antisymmetric(k)), _in_file(lambda: pc.antisymmetric(k)))}


CASES = {
    "astype": ("dense", lambda x: x.T.astype(pc.float64), lambda r: r.T.astype(np.float64)),
    "maximum": ("antisymmetric", lambda x: pc.maximum(x, 0.5), lambda r: np.maximum(r, 0.5)),  # (a dense result)
}


@pytest.mark.parametrize("case", CASES)
def test_a_file_reads_in_bands_as_tall_as_its_runs(operands, case):
    b, k, ms = operands
    kind, op, ref = CASES[case]
    want = ref(b if kind == "dense" else k)
    ram, file = ms[kind]
    got, log = _logged(lambda: op(file))
    assert "access.bands: a file's" in log, log
    np.testing.assert_array_equal(got, want)
    got, log = _logged(lambda: op(ram))
    assert "access.bands: a file's" not in log, log
    np.testing.assert_array_equal(got, want)


def _limit_for_room(room):
    """A memory limit that leaves about `room` bytes beside the process's private memory and the
    claims (test_tiled_gemm.py's)."""
    time.sleep(0.06)  # a fresh reading of the memory (the governor keeps one for 50 ms)
    private = nat._memory_pressure()["process_private"] + nat._memory_budget()[1]
    pc.set_memory_limit(private + room)


def test_a_file_s_tall_bands_are_claimed_and_shorter_where_the_room_is_short(operands):
    # The band's memory past 64 MB is a budget claim ("access.bands", at most half the room), held
    # while the bands are read: with the room short of it the bands keep 64 MB (no log), with the
    # same values.
    b, _, ms = operands
    want = b.T.astype(np.float64)
    file = ms["dense"][1]
    old = pc.get_memory_limit()
    try:
        _limit_for_room(100 << 20)  # (half of it under 64 MB: no taller band)
        nat._set_derived_cache(False)
        nat._debug_kernel_log_start()
        try:
            r = pc.materialize(file.T.astype(pc.float64))
        finally:
            log = nat._debug_kernel_log_stop()
            nat._set_derived_cache(True)
    finally:
        pc.set_memory_limit(old)
    assert "access.bands: a file's" not in log, log
    np.testing.assert_array_equal(np.asarray(r), want)  # (exported once the limit is gone)
    del r
