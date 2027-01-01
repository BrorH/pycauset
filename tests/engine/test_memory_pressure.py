"""Memory safety's mechanisms, one at a time (documentation/dev/design/MEMORY_SAFETY.md; the whole-machine
proof is tests/scale/test_memory_safety.py): the OS's pressure signal, the dirty-data budget,
the release of written pages, the pause and its Ctrl-C, placement under pressure."""
from __future__ import annotations

import _thread
import mmap
import os
import sys
import tempfile
import threading
import time

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import pinned_room, to_np
from tests.engine._own_memory import own_memory_env

native = pc._native
MIB = 1 << 20


class _NoRam:
    """Inside it every new object goes to a file (tests/engine/test_out_of_core.py)."""

    def __enter__(self):
        self.previous = native._get_ram_safety_margin()
        native._set_ram_safety_margin(1 << 62)
        self.threshold = pc._native._set_thread_placement(0)
        return self

    def __exit__(self, *exc):
        native._set_ram_safety_margin(self.previous)
        pc._native._set_thread_placement(self.threshold)
        return False


class _MappedWrites(_NoRam):
    """_NoRam, with results written through their mappings (explicit writes off): the route whose
    dirty pages the write-behind's budget governs (a result past the memory is otherwise written
    straight to its file: core/RangeWriter.hpp, tested in test_explicit_writes.py)."""

    def __enter__(self):
        native._set_explicit_writes(0)
        return super().__enter__()

    def __exit__(self, *exc):
        native._set_explicit_writes(1)
        return super().__exit__(*exc)


class _Pressure:
    """Every pressure reading reports `level` (0 none, 1 rising, 2 high) inside it."""

    def __init__(self, level: int):
        self.level = level

    def __enter__(self):
        native._set_pressure_override(self.level)
        return self

    def __exit__(self, *exc):
        native._set_pressure_override(-1)
        return False


def _in_file(x) -> bool:
    return x.backing_file not in ("", ":memory:")


def _wait_for(cond, seconds: float) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return cond()


def test_pressure_reading_is_sane():
    q = native._memory_pressure()
    assert q["level"] in (0, 1, 2)
    assert 0 < q["available"] <= q["total"] * 1.01
    assert q["floor"] == native._get_ram_safety_margin()
    assert q["process_private"] > 0
    if sys.platform.startswith("linux"):
        # PSI where the kernel has it (-1 without): a share of the time.
        assert q["stall"] == -1 or 0.0 <= q["stall"] <= 1.0
        # "full" is a part of "some", up to the kernel's rounding: each total is cut to whole
        # microseconds on its own, so an increment of one can be 1 us ahead of the other's. The
        # smoothing weighs an increment by 1e-6 / (dt + 1) a microsecond and the cuts cancel from
        # one reading to the next: 2e-6 at most.
        assert q["full_stall"] == -1 or 0.0 <= q["full_stall"] <= q["stall"] + 2e-6 or q["stall"] == -1


def test_a_reserve_above_half_the_ram_never_makes_memory_short():
    # A test setting or a mistake: no write-behind can meet it, so it must not pause anything
    # (macOS CI hung so once). It still sends new objects to files.
    previous = native._get_ram_safety_margin()
    try:
        native._set_ram_safety_margin(1 << 62)
        q = native._memory_pressure()
        # High only from the machine's own signals (stall, the OS's low flag, its unwritten data
        # past 1/8 of the RAM: another program writing; it failed so under a tester's files).
        dirty_high = q["total"] and q["system_dirty"] > max(q["total"] // 8, 2 * max(q["total"] // 16, 1 << 30))
        assert q["stall"] >= 0.30 or q["full_stall"] >= 0.10 or q["os_low"] or dirty_high or q["level"] < 2
    finally:
        native._set_ram_safety_margin(previous)


@pytest.mark.skipif(not sys.platform.startswith("linux"),
                    reason="Windows: test_opened_file_pages_are_released_and_values_kept")
def test_written_file_pages_leave_the_process_on_linux():
    # The passes "released" written pages with posix_madvise(POSIX_MADV_DONTNEED), which glibc
    # ignores: a sprinkle into a 24 GB file kept 12.6 GB of mapped pages in the process and other
    # programs' allocations waited for reclaim. A pass now writes them and unmaps them. (Measured
    # as the process's file-backed resident memory against the figure before the matrix existed:
    # a pass of the write-behind's own may already have released some.)
    def rss_file() -> int:
        kb = 0
        for line in open("/proc/self/status"):
            if line.startswith(("RssFile:", "RssShmem:")):
                kb += int(line.split()[1])
        return kb * 1024

    base = rss_file()
    with _NoRam():
        m = pc.zeros((4096, 4096), dtype=pc.float64)  # 128 MB, a file
        m.fill(1.5)  # every page written
    assert _in_file(m)
    native._write_behind_flush_now()
    after = rss_file()
    assert after - base < 32 * MIB, (base / MIB, after / MIB)
    assert float(to_np(m).sum()) == 1.5 * 4096 * 4096  # read back from the file


def test_sprinkle_into_a_file_keeps_unwritten_data_within_the_budget():
    # A sprinkle's threads wrote rows between two throttle checks that were ~15 GB apart at
    # n = 2,000,000: unwritten data grew until the machine ran short. Each row is now reported to
    # the write-behind's budget, and writers wait for a pass past it. Same values either way.
    n = 50_000  # 156 MB of bits
    sp = pc.spacetime.MinkowskiDiamond(4)
    ref = sp.sprinkle(n, seed=11)
    ref_rel = int(ref.C.sum())
    ref_rows = to_np(ref.C[::997, :]).copy()
    del ref
    budget = 16 * MIB
    native._set_write_budget(budget)
    native._write_behind_flush_now()  # other tests' open files: their reported bytes written first
    native._reset_write_behind_stats()
    try:
        with _MappedWrites():
            cs = sp.sprinkle(n, seed=11)
            native._build_bits(cs.C)  # the sprinkle stores points: its bits are written here
        assert _in_file(cs.C)
        q = native._memory_pressure()
    finally:
        native._set_write_budget(0)
    # One report step per thread past the budget at most (a quarter of the budget shared by the
    # threads, at least 1 MB: with fixed 32 MB steps, 20 threads writing 8 MB each never reported).
    step = max(budget // (4 * pc.get_num_threads()), MIB)
    seen = {k: q[k] for k in ("max_pending", "budget_waits", "pending", "level", "pauses")}
    assert q["max_pending"] <= budget + (pc.get_num_threads() + 1) * step, seen
    # The budget saw the writes (with 32 MB steps, 20 threads writing 8 MB each reported none),
    # and past it a writer waited. (With steps of 1 MB the passes may keep up without a wait.)
    assert q["max_pending"] > 0, seen
    if q["max_pending"] > budget:
        assert q["budget_waits"] > 0, seen
    assert int(cs.C.sum()) == ref_rel
    np.testing.assert_array_equal(to_np(cs.C[::997, :]), ref_rows)


def test_a_forced_level_applies_at_once():
    # The 50 ms cached reading kept the machine's level after the override was set (CI: the
    # placement test below found its 72 MB matrix in RAM).
    for level in (2, 1, 0, 2):
        native._memory_pressure()  # a fresh reading, cached
        with _Pressure(level):
            assert native._memory_pressure()["level"] == level


def test_new_objects_go_to_files_while_memory_is_short():
    a = np.ones((3000, 3000))  # 72 MB
    with _Pressure(2):
        m = pc.matrix(a)
        small = pc.matrix(np.ones((100, 100)))
    assert _in_file(m)  # above 64 MB: a file while memory is short
    assert not _in_file(small)
    np.testing.assert_array_equal(to_np(m), a)
    with pinned_room(1 << 30):  # memory fine again, whatever the machine holds while the suite runs
        m2 = pc.matrix(a)
    assert not _in_file(m2)  # RAM


def _dirty(grow):
    """The machine's unwritten data grows by 96 MB (a mapped file written, not synced): what a
    pause lets the disk catch up on (growth of private memory alone, which a pause cannot give
    back, does not pause: the A + A.T rule in WriteBehind.cpp). On Windows the written pages count
    as unwritten once they leave the working set (the modified page list), so it is emptied."""
    fd, path = tempfile.mkstemp(prefix="pycauset_dirty_")
    os.ftruncate(fd, 96 * MIB)
    m = mmap.mmap(fd, 96 * MIB)
    os.close(fd)
    m[:] = b"\1" * (96 * MIB)
    if sys.platform == "win32":
        import ctypes

        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessWorkingSetSize.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t)
        k32.SetProcessWorkingSetSize(k32.GetCurrentProcess(), ctypes.c_size_t(-1), ctypes.c_size_t(-1))
    grow.append((m, path))


def _clean(grow):
    for m, path in grow:
        m.close()
        os.remove(path)


def _start_pause():
    """A file view registered, memory "short", and unwritten data growing: the write-behind pauses."""
    with _NoRam():
        f = pc.zeros((512, 512), dtype=pc.float64)  # a file view keeps the write-behind running
    assert _in_file(f)
    # From "fine" (forced: the machine itself may be short while the suite runs), so the pause
    # counted below is this one.
    native._set_pressure_override(0)
    _wait_for(lambda: not native._write_behind_throttled(), 3.0)
    native._reset_write_behind_stats()
    native._set_pressure_override(2)
    grow = []
    ok = False
    for _ in range(10):  # unwritten data grows while memory is short
        _dirty(grow)
        if _wait_for(native._write_behind_throttled, 0.6):
            ok = True
            break
    return f, grow, ok


def test_writers_pause_while_memory_is_short_and_pycauset_grows():
    try:
        f, grow, ok = _start_pause()
        assert ok, native._memory_pressure()
        assert native._memory_pressure()["pauses"] >= 1
        # Memory comes back: the pause ends.
        native._set_pressure_override(0)
        assert _wait_for(lambda: not native._write_behind_throttled(), 2.0)
        _clean(grow)
        np.testing.assert_array_equal(to_np(f), np.zeros((512, 512)))
    finally:
        native._set_pressure_override(-1)


def test_a_pause_lasts_while_pycauset_has_memory_to_give_back():
    # The pause had a 5 s cap after which writers went on whatever the memory: it let a run with
    # an 8 GiB reserve write until the machine had 2 GB left. It now ends when memory comes back,
    # or once PyCauset gave back what it can and the shortage is still there two seconds later
    # (another program's): then PyCauset goes on taking nothing more and pauses again when it grows.
    try:
        f, grow, ok = _start_pause()
        assert ok
        t0 = time.monotonic()
        assert _wait_for(lambda: not native._write_behind_throttled(), 6.0)
        held = time.monotonic() - t0
        assert held >= 1.5, held  # not an instant release: it held while the passes gave back
        _clean(grow)
        del f
    finally:
        native._set_pressure_override(-1)


def test_a_pause_ends_when_the_passes_and_resident_parts_are_switched_off():
    # inv at n = 54,000 on Windows froze for 2.5 hours at 0 CPU and 0 I/O (bug catalog 855): the
    # loaded operand's view held a resident part (Windows gives one at mapping), then
    # _set_io_hints(False, True, False) switched the passes and resident parts off. A pause ends
    # once PyCauset gave back what it can, but the unwritten bytes and the resident part were
    # still counted as "could give back" while nothing could take them off any more.
    import gc

    native._set_pressure_override(0)
    _wait_for(lambda: not native._write_behind_throttled(), 3.0)
    threads = pc.get_num_threads()
    pc.set_num_threads(2)
    grow = []
    try:
        with _NoRam():
            f = pc.zeros((4096, 4096), dtype=pc.float64)  # 128 MB, a file
        assert _in_file(f)
        native._write_behind_set_keep(f, 64 * MIB)  # its resident part, as Windows gives one
        native._set_io_hints(False, True, False)
        native._set_write_budget(4 * MIB)  # small report steps: the writes below are reported
        with _MappedWrites():
            cs = pc.spacetime.MinkowskiDiamond(2).sprinkle(40_000, seed=3)
            native._build_bits(cs.C)  # 100 MB written into a file, never passed
        assert _in_file(cs.C)
        assert native._memory_pressure()["pending"] > 0
        native._reset_write_behind_stats()
        native._set_pressure_override(2)
        ok = False
        for _ in range(10):
            _dirty(grow)
            if _wait_for(native._write_behind_throttled, 0.6):
                ok = True
                break
        assert ok, native._memory_pressure()
        assert _wait_for(lambda: not native._write_behind_throttled(), 6.0), native._memory_pressure()
        assert native._memory_pressure()["held_resident"] == 0  # (the ledger agrees with the views)
        del cs, f
        gc.collect()
    finally:
        native._set_pressure_override(-1)
        native._set_write_budget(0)
        native._set_io_hints(True, True, True)  # (the defaults; no getter)
        pc.set_num_threads(threads)
        _clean(grow)


@pytest.mark.timed
def test_ctrl_c_ends_a_pause():
    # A pause has no time limit while PyCauset is what grows: Ctrl-C must end it.
    try:
        f, grow, ok = _start_pause()
        assert ok
        a = pc.matrix(np.ones((2000, 2000)))
        timer = threading.Timer(0.3, _thread.interrupt_main)
        timer.start()
        t0 = time.perf_counter()
        try:
            with pytest.raises(KeyboardInterrupt):
                for _ in range(200):  # each call waits at its first chunk while paused
                    pc.materialize(a + 1.0)
                    if not native._write_behind_throttled():
                        native._set_pressure_override(2)
                        _dirty(grow)
                        _wait_for(native._write_behind_throttled, 0.6)
        finally:
            timer.cancel()
        assert time.perf_counter() - t0 < 5.0
    finally:
        native._set_pressure_override(-1)
    _clean(grow)
    del f
    assert _wait_for(lambda: not native._write_behind_throttled(), 3.0)
    np.testing.assert_array_equal(to_np(pc.matrix(np.ones((4, 4))) + 1.0), np.full((4, 4), 2.0))


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/status")
def test_a_rising_level_with_room_to_spare_leaves_mapped_pages_in_place():
    # With the machine's own dirty data the level read "rising", and every pass
    # released the mapped pages of operands a product was reading (a 1.15 GB file-backed dgemm:
    # 236 s against 17). Pages are released only when memory is short now.
    def rss_file() -> int:
        kb = 0
        for line in open("/proc/self/status"):
            if line.startswith(("RssFile:", "RssShmem:")):
                kb += int(line.split()[1])
        return kb * 1024

    with _NoRam():
        m = pc.zeros((4096, 4096), dtype=pc.float64)  # 128 MB, a file
        m.fill(1.5)
    assert _in_file(m)
    native._write_behind_flush_now()
    q = native._memory_pressure()
    if q["available"] < 4 * q["floor"] + 256 * MIB:
        pytest.skip("too little memory to spare for a 'rising, not short' reading")
    with _Pressure(1):
        assert float(to_np(m).sum()) == 1.5 * 4096 * 4096  # every page mapped in
        before = rss_file()
        time.sleep(2.0)  # several write-behind periods
        after = rss_file()
    assert before - after < 32 * MIB, (before / MIB, after / MIB)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc (Linux; the only system that pages out)")
def test_a_file_that_is_read_again_and_again_stays_in_the_page_cache_under_pressure():
    # Every pass under a rising level pushed the whole file out of the page cache, written or not:
    # products over a 72 MB file read it back from the disk after each pass, those reads counted as
    # stalls and held the level up, so it went on after the cause was gone (eigvals_arnoldi(A, 4),
    # 1,672 products: 9 s, not done in 55 s once the level had been rising for two seconds).
    def read_bytes() -> int:
        return next(int(line.split()[1]) for line in open("/proc/self/io") if line.startswith("read_bytes:"))

    n = 3000
    with _MappedWrites():
        a = pc.matrix(np.random.default_rng(7).standard_normal((n, n)))
        assert _in_file(a)
        v = pc.matrix(np.ones((n, 4)))  # (a block of vectors is multiplied through the mapping)
        want = to_np(a @ v)
        native._write_behind_flush_now()  # nothing of it unwritten
        before = read_bytes()
        t0 = time.monotonic()
        with _Pressure(1):
            while time.monotonic() - t0 < 2.0:
                got = to_np(a @ v)
        while time.monotonic() - t0 < 4.0:  # (the machine's own level again)
            got = to_np(a @ v)
        read = read_bytes() - before
    assert np.array_equal(got, want)
    # At most the file once or twice (a pass that writes a page's last values may still page it out).
    assert read <= 3 * 8 * n * n, f"{read / MIB:.0f} MB read back of a {8 * n * n / MIB:.0f} MB file"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc (Linux; the only system that pages out)")
def test_only_the_slices_written_since_a_pass_leave_the_page_cache():
    # What was written was kept per file: the last bytes of a 293 MB file, written after a pass, pushed all of it out of
    # the page cache, and the next call read the 256 MB before them back from the disk. It is kept per 256 MB slice.
    def read_bytes() -> int:
        return next(int(line.split()[1]) for line in open("/proc/self/io") if line.startswith("read_bytes:"))

    n = 6200
    threads = pc.get_num_threads()
    try:
        with _MappedWrites():
            unread = pc.zeros((9000, 9000), dtype=pc.float64)  # (mapped and not in memory: the passes release pages)
            m = pc.zeros((n, n), dtype=pc.float64)
            assert _in_file(m) and _in_file(unread)
            v = pc.matrix(np.ones((n, 4)))
            pc.set_num_threads(1)  # (front to back)
            native._set_write_budget(20 * MIB)  # a pass every 10 MB: 5 MB are left at the end
            with _Pressure(1):
                m.fill(2.5)
                native._set_io_hints(False, True, False)  # no pass until every page is mapped in
                to_np(m @ v)
                passes = native._write_behind_passes()
                native._set_io_hints(True, True, False)
                assert _wait_for(lambda: native._write_behind_passes() >= passes + 2, 10)
                before = read_bytes()
                got = to_np(m @ v)
                read = read_bytes() - before
    finally:
        native._set_io_hints(True, True, True)
        native._set_write_budget(0)
        pc.set_num_threads(threads)
    assert np.array_equal(got, np.full((n, 4), 2.5 * n))
    last = 8 * n * n - 256 * MIB
    assert read <= last + 8 * MIB, f"{read / MIB:.0f} MB read back; {last / MIB:.0f} MB were written last"


def test_reported_bytes_of_a_freed_file_do_not_stay_counted():
    """Bytes a writer reported into a file freed before a pass stayed in the
    write-behind's unwritten count: the next file's writers waited on them, and a pause could not
    see that PyCauset had given back everything (what ends it when another program is short).
    Seen as the budget test failing after other tests in the same process."""
    import gc

    native._set_io_hints(False, True, True)  # no passes: the reported bytes stay pending
    native._set_write_budget(4 * MIB)  # small report steps (1 MB a thread)
    threads = pc.get_num_threads()
    pc.set_num_threads(2)  # 50 MB a thread: reported whatever the step
    try:
        with _MappedWrites():
            cs = pc.spacetime.MinkowskiDiamond(2).sprinkle(40_000, seed=3)
            native._build_bits(cs.C)  # 100 MB of bits, from the points
        assert _in_file(cs.C)
        assert native._memory_pressure()["pending"] > 0
        del cs
        gc.collect()
        assert native._memory_pressure()["pending"] == 0
    finally:
        pc.set_num_threads(threads)
        native._set_write_budget(0)
        native._set_io_hints(True, True, True)


def _file_pages_in_memory(m):
    """The pages of m's file in this process's memory, as the reading counts them: Linux the
    resident pages of its mappings (smaps' Rss: mapped in, as statm's shared pages; mincore would
    count the page cache's, mapped or not), Windows its pages in the working set."""
    if not sys.platform.startswith("linux"):
        return native._io_resident_bytes(m)
    path, total, inside = os.path.realpath(m.backing_file), 0, False
    with open("/proc/self/smaps") as f:
        for line in f:
            head = line.split()
            if head and "-" in head[0] and len(head) >= 5:  # a mapping's first line
                inside = len(head) >= 6 and os.path.realpath(" ".join(head[5:]).removesuffix(" (deleted)")) == path
            elif inside and head[0] == "Rss:":
                total += int(head[1]) * 1024
    return total


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS: no reading, 0")
def test_the_reading_counts_the_mapped_file_pages_in_memory():
    # One reading on both systems (bug catalog 615): Linux statm's shared pages, Windows the
    # working set above the private one (it read 0 there, against the commit).
    # The write-behind counts only the part of its mappings not yet in memory against the
    # available memory, which already excludes the resident part (bug catalog 521: counted
    # whole, a product whose files fit ran 126 passes and wrote its result three times).
    with _NoRam():
        m = pc.zeros((4096, 4096), dtype=pc.float64)  # 128 MB, a file
        m.fill(1.5)
    assert _in_file(m)
    # The reading is checked against the file's own pages in memory, read just before and just
    # after it: not against the 128 MB the read touched. Pages leave the working set between a
    # read and a reading by design: the write-behind's passes take written pages out every 200 ms
    # while memory is short, and Windows' memory manager trims working sets itself while free
    # pages run low. On CI's Windows runner the touched file read 66, 87 and 23 MB in memory,
    # every time matching what was there (PRs 363, 366, 369). The passes are off from the read
    # to the reading (the fill written first: nothing unwritten meanwhile), so on a machine
    # with room every page is still in.
    native._write_behind_flush_now()
    native._set_io_hints(False, True, True)
    try:
        assert float(to_np(m).sum()) == 1.5 * 4096 * 4096  # every page mapped in
        # A reading is kept for 50 ms (MemoryGovernor::read_pressure) and the export takes one
        # partway through its read: the next reading within 50 ms was that figure (PR 374).
        time.sleep(0.1)
        before = _file_pages_in_memory(m)
        reading = native._memory_pressure()["process_file_resident"]
        after = _file_pages_in_memory(m)
    finally:
        native._set_io_hints(True, True, True)  # (the defaults; no getter)
    assert max(before, after) > 0, (before, after)  # the file's pages were in memory
    assert reading >= min(before, after) - 4 * MIB, (reading, before, after)


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS: no reading, 0")
def test_held_pages_already_in_memory_are_not_taken_off_the_room_again():
    # The room is the available figure less the reserve and what is still to come out of it. The
    # write-behind's resident parts (Windows) are held in the ledger, but once in memory they are
    # outside the available figure already: taken off again, a 28.8 GB operand written with 24 GB
    # free left 0.8 GB of room, and cholesky, solve and slogdet after it were refused (PC, n =
    # 60,000, a 14 GB limit). The part of a hold not yet in memory still comes off, and the limit
    # counts the held pages in full.
    with _NoRam():
        m = pc.zeros((4096, 4096), dtype=pc.float64)  # 128 MB, a file
        m.fill(1.5)
    assert _in_file(m)
    native._write_behind_flush_now()
    native._set_io_hints(False, True, True)  # (no passes from here: the pages stay mapped in)
    limit = pc.get_memory_limit()
    pc.set_memory_limit(None)
    previous = native._set_held_resident(0)
    try:
        assert float(to_np(m).sum()) == 1.5 * 4096 * 4096  # every page mapped in
        time.sleep(0.1)  # past the kept reading's 50 ms
        resident = native._memory_pressure()["process_file_resident"]
        assert resident >= 100 * MIB, resident
        native._set_available_override(native._get_ram_safety_margin() + (1 << 30))
        native._set_pressure_override(0)
        room = native._memory_budget()[0]
        native._set_held_resident(64 * MIB)  # in memory: the reading has them
        assert native._memory_budget()[0] >= room - 8 * MIB
        native._set_held_resident(resident + 256 * MIB)  # 256 MB of it still to come in
        assert abs(native._memory_budget()[0] - (room - 256 * MIB)) <= 16 * MIB
        native._set_held_resident(64 * MIB)
        pc.set_memory_limit(native._memory_pressure()["process_private"] + 512 * MIB)
        assert abs(native._memory_budget()[0] - 448 * MIB) <= 32 * MIB  # the limit counts them
    finally:
        native._set_held_resident(previous)
        pc.set_memory_limit(limit)
        native._set_pressure_override(-1)
        native._set_available_override(0)
        native._set_io_hints(True, True, True)  # (the defaults; no getter)
    del m


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux's MemAvailable counts the file cache in")
def test_the_available_figure_leaves_out_pycausets_own_resident_file_pages():
    # One meaning on every system (bug catalog 615): PyCauset's resident file pages are outside
    # the available figure, as Windows' available list never holds a working set. Linux's
    # MemAvailable counts them in; the write-behind and keep_resident, written for "outside",
    # then counted them twice (the room for a file's pages larger by the file's own size).
    with _NoRam():
        m = pc.zeros((8192, 4096), dtype=pc.float64)  # 256 MB, a file
        m.fill(1.5)
    assert _in_file(m)
    # The write-behind's passes stay off from the read to the reading (the fill written first:
    # nothing unwritten meanwhile): while memory is short they release written pages every
    # 200 ms (MADV_DONTNEED), the ones just read included. The reserve is 0 meanwhile: past the
    # room above it the read lets the panels beyond budget::keep_resident go (Panels.hpp).
    # The reading is fresh: a reading is kept for 50 ms (MemoryGovernor::read_pressure) and the
    # export takes one while it reads, so the next one within 50 ms was the figure from part of
    # the way through (21 of 277 MB locally in a third of the runs, 126 MB on CI).
    native._write_behind_flush_now()
    native._set_io_hints(False, True, True)
    margin = native._get_ram_safety_margin()
    native._set_ram_safety_margin(0)
    try:
        assert float(to_np(m).sum()) == 1.5 * 8192 * 4096  # every page mapped in
        time.sleep(0.1)  # past the kept reading's 50 ms
        r = native._memory_pressure()
    finally:
        native._set_ram_safety_margin(margin)
        native._set_io_hints(True, True, True)  # (the defaults; no getter)
    with open("/proc/meminfo") as f:
        mem_available = next(int(line.split()[1]) * 1024 for line in f if line.startswith("MemAvailable:"))
    assert r["process_file_resident"] >= 200 * MIB
    # (Two readings a few ms apart: 64 MB of slack for the rest of the machine.)
    assert r["available"] + r["process_file_resident"] <= mem_available + 64 * MIB
    assert r["commit_room"] == r["available"]  # (the commit room differs on Windows only)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the repros read /proc (hunt 18)")
@pytest.mark.parametrize("case", ["closing", "pool"])
def test_a_plan_gives_back_what_is_held_by_choice_before_it_refuses(case):
    # Hunt 18 H18-1, H18-2 (E4 site 23): a call straight after det of a file-backed matrix was
    # refused ("about 0 MB are free") while the slab LU's scratch file was still being closed
    # (its pages counted as held, and counted again off the available figure); and freed storage
    # kept by the memory pool counted against the limit and was never given back to a plan. Each
    # in a fresh process: the room is set from its own resident size.
    import subprocess

    code = r"""
import sys, time
import numpy as np, pycauset as pc
case = sys.argv[1]
n = 6000
a = np.random.default_rng(0).standard_normal((n, n))
s = (a + a.T) / 2 if case == "pool" else None
# The limit counts the process's private memory (the engine's own figure), not VmRSS: under ASan
# the instrumented library's 260 MB of file pages in VmRSS gave the limit that much more room, A
# went to RAM, and det was refused past the room (PR 868's sanitizer runs).
own = pc._native._memory_pressure()["process_private"]
pc.set_memory_limit(own + ((100 if case == "pool" else 150) << 20))
pc._native._set_slab_bytes(32 << 20)  # det past the room by slabs: one 274 MB slab would need it all (PR 555)
A = pc.matrix(a)  # 274 MB: a file
time.sleep(1.5)
if case == "pool":
    S = pc.symmetric(s)  # leaves freed blocks in the pool
    time.sleep(1.5)
    pc.det(A)
else:
    for _ in range(5):
        pc.det(A)
        pc.slogdet(A)  # straight after: the scratch file still closing
print("ok")
"""
    # (A child whose memory is PyCauset's own: under ASan the sanitizer's quarantine held 250 MB
    # past the room that nothing could give back; _own_memory.py.)
    r = subprocess.run([sys.executable, "-c", code, case], env=own_memory_env(), capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-2000:]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="mincore and MADV_PAGEOUT")
@pytest.mark.parametrize("file", ["loaded", "written"])
def test_a_refusal_gives_back_its_own_mapped_file_pages_first(tmp_path, file):
    # Catalog 723: PyCauset's own clean file pages count as used where the page cache is charged
    # (a memory cgroup takes them back only under pressure) and give_back left them cached:
    # slogdet after A @ B on two loaded 648 MB files was refused in a 1.5 GB cgroup. A plan now
    # hands them back, out of the page cache, before it refuses. In a fresh process: another
    # test's settings would page them out on their own.
    import subprocess

    code = r"""
import ctypes, mmap, os, sys
import numpy as np, pycauset as pc
libc = ctypes.CDLL(None)
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
def cached(path):  # the file's bytes in the page cache (an unread private mapping of it)
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        m = mmap.mmap(f.fileno(), size, access=mmap.ACCESS_COPY)
    vec = (ctypes.c_ubyte * ((size + 4095) // 4096))()
    c = ctypes.c_char.from_buffer(m)
    assert libc.mincore(ctypes.addressof(c), size, vec) == 0
    del c
    m.close()
    return sum(v & 1 for v in vec) * mmap.PAGESIZE
path = sys.argv[1]
a = np.random.default_rng(0).standard_normal((3000, 3000))  # 72 MB
if sys.argv[2] == "loaded":
    pc.save(pc.matrix(a), path)
    A = pc.load(path)
    pc.sum(A)  # reads every page of the file through its mapping
else:  # a file of its own (a writable mapping), nothing of it unwritten: the passes leave it cached
    d = os.path.dirname(path)
    pc.set_backing_dir(d)
    native = pc._native
    margin, threshold = native._get_ram_safety_margin(), native._set_thread_placement(0)
    native._set_ram_safety_margin(1 << 62)
    native._set_explicit_writes(0)  # (written through its mapping, so its pages are in the page cache)
    A = pc.matrix(a)
    native._set_explicit_writes(1)
    native._set_ram_safety_margin(margin)
    native._set_thread_placement(threshold)
    # (Its name is already gone from the directory: the open file is reached through /proc.)
    path = max((f"/proc/self/fd/{f}" for f in os.listdir("/proc/self/fd") if os.path.exists(f"/proc/self/fd/{f}")),
               key=os.path.getsize)
    assert os.path.getsize(path) >= a.nbytes
    native._write_behind_flush_now()
    pc.materialize(A @ pc.matrix(np.ones((3000, 4))))  # (its pages mapped again: a block product reads the mapping)
before = cached(path)
pc.set_memory_limit(1)
try:
    pc.slogdet(A)
    sys.exit("not refused")
except MemoryError:
    pass
pc.set_memory_limit(None)
after = cached(path)
assert np.array_equal(np.asarray(A[0:1, :])[0], a[0])
print(before >> 20, after >> 20)
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    r = subprocess.run([sys.executable, "-c", code, str(tmp_path / "A.pyc"), file], env=env, capture_output=True,
                       text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    before, after = map(int, r.stdout.split()[-2:])
    assert before > 60 and after < 8, (before, after)


def test_a_saved_causal_set_loads_under_a_limit_the_session_is_past(tmp_path):
    # Catalog 658: the load read its points through the user export's guard, whose room under a
    # limit the process is past (NumPy work it holds) is 0: a 1.6 MB read was refused.
    import subprocess

    code = r"""
import os, sys
os.environ["PYCAUSET_MEMORY_LIMIT"] = "100M"
import numpy as np, pycauset as pc
from pycauset.spacetime import MinkowskiDiamond
p = os.path.join(sys.argv[1], "c.pycauset")
c = MinkowskiDiamond(4).sprinkle(50_000, seed=12)
ballast = np.ones(150_000_000 // 8)  # what a session holds (NumPy work)
c.save(p)
print(pc.load(p).n)
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    r = subprocess.run([sys.executable, "-c", code, str(tmp_path)], env=env, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0 and r.stdout.strip().endswith("50000"), r.stderr[-2000:]


def test_a_refusal_under_the_limit_says_the_limit_counts_the_whole_process():
    # E4 site 24: the refusal said "the N PyCauset holds" for the whole process's private memory
    # (Python, NumPy and every library in it): the limit counts the whole process, and the text
    # says how much of it is PyCauset's.
    rng = np.random.default_rng(0)
    a, b = pc.matrix(rng.standard_normal((400, 400))), pc.matrix(rng.standard_normal((400, 2)))
    limit = pc.get_memory_limit()
    pc.set_memory_limit(1)  # no room: a LAPACK solve (in RAM only) is refused
    try:
        with pytest.raises(MemoryError) as e:
            pc.solve(a, b)
    finally:
        pc.set_memory_limit(limit)
    msg = str(e.value)
    assert "set_memory_limit(" in msg and "whole process" in msg and "PyCauset's storage" in msg, msg


@pytest.mark.skipif(sys.platform != "win32", reason="Windows: only there does a view keep a resident part")
def test_a_refused_call_first_gets_back_the_resident_part_of_a_written_operand():
    # Catalog 831. On Windows the write-behind keeps a resident part of a new file, up to three
    # quarters of the room for held memory, and the limit counts it in full. give_back never
    # released it, so after writing an operand under set_memory_limit, slogdet, solve and cholesky
    # all refused (n = 16,000 under 1 GB: "needs about 410 MB", where Linux ran them). Now it is held by
    # choice like the pool and is given back before a refusal. Regrowth stays within the same share.
    n = 6000  # 288 MB: two slabs, the slab LU's route needs about 230 MB
    rng = np.random.default_rng(831)
    M = rng.standard_normal((n, n))
    M[np.arange(n), np.arange(n)] += 2 * np.sqrt(n)
    expected = np.linalg.slogdet(M)
    limit = pc.get_memory_limit()
    native._set_pressure_override(0)
    try:
        time.sleep(0.1)  # (past the kept reading's 50 ms)
        # (A limit about the operand's size: its resident part, 3/4 of the room but at most the
        # file, then leaves less than the slab LU's route needs, as at n = 16,000 under 1 GB.)
        pc.set_memory_limit(native._memory_pressure()["process_private"] + 352 * MIB)
        A = pc.zeros((n, n), dtype=pc.float64, storage="disk")
        # (20 rows, under 1 MiB: a larger piece's import asks a plan, which takes the resident part for it.)
        for r0 in range(0, n, 20):
            A[r0:r0 + 20, :] = M[r0:r0 + 20]
        held = native._memory_pressure()["held_resident"]
        assert held >= 200 * MIB, held  # (the case: the operand's resident part holds the room)
        room = native._memory_budget()[0]
        assert room < 200 * MIB, (room, held)  # (below the ~230 MB the slab LU needs, until it is given back)
        sign, logdet = pc.slogdet(A)
        assert sign == expected[0]
        assert abs(logdet - expected[1]) <= 1e-9 * abs(expected[1])
    finally:
        pc.set_memory_limit(limit)
        native._set_pressure_override(-1)
