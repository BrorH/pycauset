"""A file read across its stored order in bands (math/Access.hpp bands): a band's run of each
stored row is its rows' values, so in a band that holds at most 64 MB of a wide result every band
read every page of the storage (an int8 operand into a float64 result at n = 4133: 3 reads of each
page). A file can page: its bands are as tall as the runs ask where the memory budget has room,
the file's own pages in memory counted as room (past the memory the room is near zero: catalog 487). RAM
keeps the 64 MB bands (taller ones are slower there; the read gate's budget, tests/atlas/reads.py)."""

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
    # Past the memory the room is near zero and the bands fell to the kTile floor of 512 rows: a
    # 6.4 GB int8 file's transposed copy read a 512-byte run of each stored row per band, 65 GB
    # (catalog 487). The bands' claim has a floor, granted past the room and counted: two pages of
    # each stored row (8192 int8 rows: 197 MB of int16 at n = 12,000, a band past 64 MB with no room
    # at all), whatever of the file is in memory. RAM keeps its 64 MB bands.
    n = 12000
    b = np.random.default_rng(6).integers(-50, 50, (n, n)).astype(np.int8)
    file, ram = _in_file(lambda: pc.matrix(b)), _in_ram(lambda: pc.matrix(b))
    for m, tall in ((file, True), (ram, False)):
        with pinned_room(0):
            got, log = _logged(lambda: pc.materialize(m.T.astype(pc.int16)))
        assert (f"access.bands: a file's, floor {8192 * n * 2}" in log) == tall, log
        assert np.array_equal(got, b.T.astype(np.int16))
