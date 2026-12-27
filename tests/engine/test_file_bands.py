"""A file read across its stored order in bands (math/Access.hpp bands): a band's run of each
stored row is its rows' values, so in a band that holds at most 64 MB of a wide result every band
read every page of the storage (an int8 operand into a float64 result at n = 4133: 3 reads of each
page). A file can page: its bands are as tall as the runs ask where the memory budget has room.
Every band is as tall as the memory it holds, never taller (catalog 712), and its floor is two
pages of each stored row: a file's is granted past the room, within what giving back PyCauset's own
file pages leaves and under the memory limit (past the memory the room is near zero: catalog 487).
RAM keeps the 64 MB bands (taller ones are slower there; the read gate's budget,
tests/atlas/reads.py), or its floor's 512 rows where its claim is granted."""

import gc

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


def _banded(log):
    return any(e.startswith("access.bands: a file's") for e in log)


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
    assert _banded(log), log
    np.testing.assert_array_equal(got, want)
    got, log = _logged(lambda: op(ram))
    assert not _banded(log), log
    np.testing.assert_array_equal(got, want)


def test_a_file_s_bands_hold_a_page_of_each_row_with_no_room():
    # Past the memory the room is near zero (what the machine has is the files' pages, held or
    # claimed) and the bands fell to the kTile floor of 512 rows: a 6.4 GB int8 file's transposed
    # copy read a 512-byte run of each stored row per band, 65 GB (catalog 487; here 1 GB of PyCauset's
    # file pages in memory, the reading overridden, and no room). The bands' claim
    # has a floor, granted past the room and counted: two pages of each stored row (8192 int8 rows:
    # 197 MB of int16 at n = 12,000, a band past 64 MB). Never past the machine: with 120 MB
    # available, at most half of that or of PyCauset's file pages in memory (an 786 MB floor took
    # 972 MB there; PyCauset's file pages: the process's mapped ones, an operand's read by the call
    # before included, as past the memory). RAM keeps its 64 MB bands.
    n = 12000
    b = np.random.default_rng(6).integers(-50, 50, (n, n)).astype(np.int8)
    file, ram = _in_file(lambda: pc.matrix(b)), _in_ram(lambda: pc.matrix(b))
    floor = f"access.bands: a file's, floor {8192 * n * 2}"
    for m, machine, tall in ((file, None, True), (file, 120 << 20, False), (ram, None, False)):
        # (Past the memory: 1 GB of PyCauset's pages; else the operand's own. The process's figure has its
        # libraries' code in it: past 393 MB of file pages the bound under test does not bind.)
        nat._set_file_pages_override(n * n if machine else 1 << 30)
        with pinned_room(0):
            if machine:
                margin = nat._get_ram_safety_margin()
                nat._set_ram_safety_margin(16 << 20)
                nat._set_available_override(machine)
            try:
                nat._set_derived_cache(False)
                nat._debug_kernel_log_start()
                try:
                    r = pc.materialize(m.T.astype(pc.int16))
                finally:
                    log = nat._debug_kernel_log_stop()
                    nat._set_derived_cache(True)
            finally:
                if machine:
                    nat._set_ram_safety_margin(margin)
                nat._set_file_pages_override(0)
        floors = [int(e.rsplit(" ", 1)[1]) for e in log if e.startswith("access.bands: a file's, floor ")]
        if machine:
            assert all(f < 8192 * n * 2 for f in floors), (machine, log)  # (bounded: half its files' pages)
        else:
            assert (floor in log) == tall, log
        assert np.array_equal(pc.to_numpy(r, allow_huge=True), b.T.astype(np.int16))
        del r  # (a live result's pages are PyCauset's file pages too: the next bound would count them)
        gc.collect()
    # Nor past the memory limit: it caps what PyCauset holds, and the pages given back were not held
    # (the floor of a tall A.T.copy() under set_memory_limit would go past it again: catalog 712).
    nat._set_file_pages_override(1 << 30)
    with pinned_room(0):
        pc.set_memory_limit(64 << 20)
        try:
            nat._set_derived_cache(False)
            nat._debug_kernel_log_start()
            try:
                r = pc.materialize(file.T.astype(pc.int16))
            finally:
                log = nat._debug_kernel_log_stop()
                nat._set_derived_cache(True)
        finally:
            pc.set_memory_limit(None)
            nat._set_file_pages_override(0)
    assert not any(e.startswith("access.bands: a file's") for e in log), log
    assert "access.bands: below the floor" in log, log
    assert np.array_equal(pc.to_numpy(r, allow_huge=True), b.T.astype(np.int16))


@pytest.mark.parametrize("place", [_in_file, _in_ram])
def test_bands_of_wide_rows_stay_within_what_they_hold(place):
    # 512 rows of a result 70,000 float64 wide are 287 MB: with no room for that claim a band is
    # the 64 MB it holds (119 rows), not the floor, a file's and a matrix's in RAM (A.T.copy() of a
    # 100,000 x 1,000 float32 file went 265 MB past a 300 MB limit, of a 60,000 x 1,000 one in
    # RAM 231 MB: catalog 712).
    a = np.random.default_rng(7).integers(-50, 50, (70_000, 600)).astype(np.int8)
    file = place(lambda: pc.matrix(a))
    # (No file pages to give back: the process's own, its libraries' code and earlier tests' files in
    # them, grant a file's floor past 572 MB of them, and then the band rightly has it.)
    nat._set_file_pages_override(1)
    try:
        with pinned_room(100 << 20):  # (half of it under 64 MB: no claim)
            nat._set_derived_cache(False)
            nat._debug_kernel_log_start()
            try:
                r = pc.materialize(file.T.astype(pc.float64))
            finally:
                log = nat._debug_kernel_log_stop()
                nat._set_derived_cache(True)
    finally:
        nat._set_file_pages_override(0)
    assert "access.bands: below the floor" in log, log
    np.testing.assert_array_equal(np.asarray(r), a.T.astype(np.float64))
    del r
