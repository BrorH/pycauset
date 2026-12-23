"""A file read across its stored order in bands (math/Access.hpp bands): a band's run of each
stored row is its rows' values, so in a band that holds at most 64 MB of a wide result every band
read every page of the storage (an int8 operand into a float64 result at n = 4133: 3 reads of each
page; about 9 at n = 100 000, where RAM's bands keep their floor of 512 rows). A file can page:
its bands are as tall as the runs ask where the memory budget has room, and no taller than what
they hold where it has not (catalog 712). RAM keeps the 64 MB bands (taller ones are slower there;
the read gate's budget, tests/atlas/reads.py), or the floor's 512 rows where its claim is granted."""

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import pinned_room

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
    with pinned_room(1 << 30):  # (a band past 64 MB needs a room past twice that)
        got, log = _logged(lambda: op(file))
    assert "access.bands: a file's" in log, log
    np.testing.assert_array_equal(got, want)
    got, log = _logged(lambda: op(ram))
    assert "access.bands: a file's" not in log, log
    np.testing.assert_array_equal(got, want)


def test_a_file_s_tall_bands_are_claimed_and_shorter_where_the_room_is_short(operands):
    # The band's memory past 64 MB is a budget claim ("access.bands", at most half the room), held
    # while the bands are read: with the room short of it the bands keep 64 MB (no log), with the
    # same values.
    b, _, ms = operands
    want = b.T.astype(np.float64)
    file = ms["dense"][1]
    with pinned_room(100 << 20):  # (half of it under 64 MB: no taller band)
        nat._set_derived_cache(False)
        nat._debug_kernel_log_start()
        try:
            r = pc.materialize(file.T.astype(pc.float64))
        finally:
            log = nat._debug_kernel_log_stop()
            nat._set_derived_cache(True)
    assert "access.bands: a file's" not in log, log
    np.testing.assert_array_equal(np.asarray(r), want)  # (exported outside the pinned room)
    del r


@pytest.mark.parametrize("place", [_in_file, _in_ram])
def test_bands_of_wide_rows_stay_within_what_they_hold(place):
    # 512 rows of a result 70,000 float64 wide are 287 MB: with no room for that claim a band is
    # the 64 MB it holds (119 rows), not the floor, a file's and a matrix's in RAM (A.T.copy() of a
    # 100,000 x 1,000 float32 file went 265 MB past a 300 MB limit, of a 60,000 x 1,000 one in
    # RAM 231 MB: catalog 712).
    a = np.random.default_rng(7).integers(-50, 50, (70_000, 600)).astype(np.int8)
    file = place(lambda: pc.matrix(a))
    with pinned_room(100 << 20):  # (half of it under 64 MB: no claim)
        nat._set_derived_cache(False)
        nat._debug_kernel_log_start()
        try:
            r = pc.materialize(file.T.astype(pc.float64))
        finally:
            log = nat._debug_kernel_log_stop()
            nat._set_derived_cache(True)
    assert "access.bands: below the floor" in log, log
    np.testing.assert_array_equal(np.asarray(r), a.T.astype(np.float64))
    del r
