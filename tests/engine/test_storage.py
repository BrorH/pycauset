"""Storage choices, the backing directory, export limits and container validation (moved from
the old suite while retiring it)."""
from __future__ import annotations

import warnings
from pathlib import Path

import pycauset as pc

import numpy as np
import pytest


@pytest.fixture
def backing_dir(tmp_path):
    old = pc._storage_root()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pc.PyCausetStorageWarning)
        pc.set_backing_dir(tmp_path)
    yield tmp_path
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pc.PyCausetStorageWarning)
        pc.set_backing_dir(old)


def test_storage_kwarg(backing_dir):
    assert pc.matrix(np.eye(3), storage="ram").backing_file == ":memory:"
    disk = pc.matrix(np.eye(3), storage="disk")
    assert disk.backing_file.startswith(str(backing_dir))
    np.testing.assert_array_equal(pc.to_numpy(disk, allow_huge=True), np.eye(3))
    with pytest.raises(ValueError, match="'ram' or 'disk'"):
        pc.matrix(np.eye(2), storage="gpu")


def test_new_disk_allocations_follow_the_backing_dir(backing_dir, tmp_path_factory):
    previous = pc._native._set_thread_placement(1)  # every new matrix is file-backed
    try:
        m1 = pc.TriangularMatrix(64, dtype="bool")
        assert Path(m1.backing_file).resolve().parent == backing_dir.resolve()
        other = tmp_path_factory.mktemp("other")
        # Class constructors register the object; changing the directory under it warns.
        # (pc.matrix results are not registered: the tracking is partial.)
        with pytest.warns(pc.PyCausetStorageWarning, match="Changing the backing directory"):
            pc.set_backing_dir(other)
        m2 = pc.TriangularMatrix(64, dtype="bool")
        assert Path(m2.backing_file).resolve().parent == other.resolve()
        m1.close()
        m2.close()
    finally:
        pc._native._set_thread_placement(previous)


def test_export_ceiling():
    pc.set_export_max_bytes(16)
    try:
        with pytest.raises(MemoryError, match="ceiling"):
            np.asarray(pc.matrix(np.eye(4)))
        np.testing.assert_array_equal(pc.to_numpy(pc.matrix(np.eye(4)), allow_huge=True), np.eye(4))
    finally:
        pc.set_export_max_bytes(None)


@pytest.mark.parametrize("payload", [b"PYC", b"not a container at all...." * 10])
def test_load_rejects_non_containers(tmp_path, payload):
    path = tmp_path / "x.pycauset"
    path.write_bytes(payload)
    with pytest.raises(ValueError, match="unsupported file format"):
        pc.load(str(path))


def test_load_rejects_a_truncated_header(tmp_path):
    path = tmp_path / "x.pycauset"
    pc.save(pc.matrix(np.eye(2)), str(path))
    path.write_bytes(path.read_bytes()[:12])  # magic, then less than the 16-byte preamble
    with pytest.raises(ValueError, match="truncated header|unsupported file format"):
        pc.load(str(path))


class _Closable:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def test_runtime_cleanup_sweeps_tmp_files_only(tmp_path):
    """A private Runtime (the global one would sweep the test run's own files)."""
    from pycauset._internal.storage import Runtime

    rt = Runtime()
    rt.set_storage_root(tmp_path)
    (tmp_path / "keep.pycauset").write_bytes(b"x")
    tmp = tmp_path / "dense_float64_999999999_0.pycauset-tmp"  # a dead process's file
    tmp.write_bytes(b"x")
    rt.cleanup_all_roots()
    assert not tmp.exists() and (tmp_path / "keep.pycauset").exists()


def test_set_backing_dir_warns_only_when_this_process_has_files_there(tmp_path):
    import warnings as w

    old = pc._storage_root()
    first, second = tmp_path / "a", tmp_path / "b"
    try:
        with w.catch_warnings():
            w.simplefilter("ignore", pc.PyCausetStorageWarning)
            pc.set_backing_dir(first)
        with w.catch_warnings():
            w.simplefilter("error", pc.PyCausetStorageWarning)
            pc.set_backing_dir(second)  # nothing of ours in `first`: no warning
            pc.set_backing_dir(first)
        keep = pc.matrix(np.ones((4, 4)), storage="disk")  # a file of ours in `first`
        with pytest.warns(pc.PyCausetStorageWarning, match="backing directory"):
            pc.set_backing_dir(second)
        del keep
    finally:
        with w.catch_warnings():
            w.simplefilter("ignore", pc.PyCausetStorageWarning)
            pc.set_backing_dir(old)


def test_export_size_estimate_for_objects_without_a_native_exporter():
    from pycauset._internal import export_guard

    class Fake:
        def __init__(self, shape, dtype):
            self.shape, self.dtype = shape, dtype

    assert export_guard.estimate_materialized_bytes(Fake((3, 4), "float64")) == 96
    assert export_guard.estimate_materialized_bytes(Fake((5,), "int16")) == 10  # 1-D: n x 1
    assert export_guard.estimate_materialized_bytes(Fake((2, 2), "complex_float16")) == 32  # exported as complex64
    assert export_guard.estimate_materialized_bytes(Fake((2, 2), "unknown")) is None


def test_storage_sweep_helpers(tmp_path):
    from pycauset._internal import storage as _storage

    _storage.cleanup_storage(tmp_path / "missing")  # a missing root is a no-op
    ours = tmp_path / "dense_float64_999999999_3.pycauset-tmp"
    ours.write_bytes(b"x")
    _storage.cleanup_storage(tmp_path)
    assert not ours.exists()


def test_3_8_C1_the_sweep_leaves_other_files_alone(tmp_path):
    """Review 3.8 C-1: the sweep deleted every *.tmp / *.raw_tmp file below the backing
    directory, recursively (a user's notes.tmp, a build's obj_1234_5.tmp)."""
    import subprocess
    import sys

    from pycauset._internal import storage as _storage

    (tmp_path / "sub").mkdir()
    keep = [tmp_path / "notes.tmp", tmp_path / "obj_1234_5.tmp", tmp_path / "a.raw_tmp",
            tmp_path / "sub" / "dense_float64_999999999_0.pycauset-tmp", tmp_path / "x_1_2.pycauset-tmp.bak"]
    for p in keep:
        p.write_bytes(b"x")
    stale = tmp_path / "dense_float64_999999999_0.pycauset-tmp"
    stale.write_bytes(b"x")
    old = pc._storage_root()
    import warnings as w
    try:
        with w.catch_warnings():
            w.simplefilter("ignore", pc.PyCausetStorageWarning)
            pc.set_backing_dir(tmp_path)
    finally:
        with w.catch_warnings():
            w.simplefilter("ignore", pc.PyCausetStorageWarning)
            pc.set_backing_dir(old)
    _storage.cleanup_storage(tmp_path)
    # A fresh interpreter: import-time and exit sweeps.
    code = f"import pycauset as pc; pc.set_backing_dir({str(tmp_path)!r})"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=tmp_path,
                   env={**__import__("os").environ, "PYTHONPATH": str(Path(pc.__file__).parent.parent)})
    assert all(p.exists() for p in keep)
    assert not stale.exists()


# --- area 3.1 review: several processes, one storage directory (F-121) ---------------------

_CHILD = r"""
import sys, time
import numpy as np
import pycauset as pc
pc.set_backing_dir(sys.argv[1])
m = pc.matrix(np.full((32, 32), float(sys.argv[2])), storage="disk")
print(m.backing_file, flush=True)
sys.stdin.readline()  # hold the file until the parent says go
print(float(np.asarray(m)[0, 0]), flush=True)
"""


def _child(backing_dir, value):
    import os
    import subprocess
    import sys

    env = dict(os.environ, PYTHONPATH=str(Path(pc.__file__).resolve().parents[1]))
    p = subprocess.Popen([sys.executable, "-W", "ignore", "-c", _CHILD, str(backing_dir), str(value)],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
    return p, p.stdout.readline().strip()


def test_F121_temp_names_carry_the_pid(backing_dir):
    import os

    m = pc.matrix(np.ones((4, 4)), storage="disk")
    assert f"_{os.getpid()}_" in Path(m.backing_file).name


def test_F121_two_processes_one_directory(backing_dir):
    """Two processes used to name their first file dense_float_0.tmp alike: the second
    truncated the first's data. And one process's sweep deleted the other's live files (on
    Windows too, until it checked the pid there: the engine's files share delete)."""
    from pycauset._internal import storage as _storage

    a, path_a = _child(backing_dir, 7.0)
    b, path_b = _child(backing_dir, 3.0)
    try:
        assert path_a != path_b
        # Our sweep spares their live files (on POSIX their names are gone once mapped, catalog
        # 247: the sweep cannot reach them; their data must still read back below).
        live = Path(backing_dir) / f"dense_float64_{a.pid}_99.pycauset-tmp"  # a file named by a live process
        live.write_bytes(b"x")
        _storage.cleanup_storage(backing_dir)
        assert live.exists()
        live.unlink()
        for p, want in ((a, 7.0), (b, 3.0)):
            out, _ = p.communicate("\n", timeout=60)
            assert float(out.strip()) == want
    finally:
        for p in (a, b):
            if p.poll() is None:
                p.kill()
    # A dead process's leftovers are swept.
    stale = backing_dir / "dense_float64_999999999_0.pycauset-tmp"
    stale.write_bytes(b"x")
    _storage.cleanup_storage(backing_dir)
    assert not stale.exists()


@pytest.mark.skipif(__import__("sys").platform != "win32", reason="the name is removed at creation on Windows")
def test_a_new_temporary_result_has_no_name_while_it_is_computed(backing_dir):
    """A temporary file's name was removed once it was mapped: it stayed while the file was sized
    and mapped (5 ms for a 200 MB result, 0.45 s with the disk busy), and a process killed then
    left the file behind (`C + C` in a loop). Now it goes right after creation: a poll
    of the directory sees a name once at most, never for several polls in a row."""
    import os
    import threading
    import time

    threshold = pc._native._set_thread_placement(0)
    try:
        C = pc.spacetime.MinkowskiDiamond(2).sprinkle(20000, seed=1).C.copy()  # stored bits, in a file
        runs, current, stop = {}, {}, [False]

        def watch():
            while not stop[0]:
                names = {f for f in os.listdir(backing_dir) if f.startswith("triangular_int8")}
                for f in names:
                    current[f] = current.get(f, 0) + 1
                    runs[f] = max(runs.get(f, 0), current[f])
                for f in list(current):
                    if f not in names:
                        current[f] = 0
                time.sleep(0.0005)

        th = threading.Thread(target=watch)
        th.start()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for _ in range(20):
                    pc.materialize(C + C)  # made and freed
        finally:
            stop[0] = True
            th.join()
        assert max(runs.values(), default=0) < 3, runs
    finally:
        pc._native._set_thread_placement(threshold)


@pytest.mark.timed
@pytest.mark.skipif(__import__("sys").platform != "win32", reason="Windows writes a deleted file's pages on close")
def test_del_of_a_large_written_temporary_returns_at_once(backing_dir):
    """Closing a written temporary's mapping writes its modified pages to the deleted file on
    Windows, synchronously: `del` of a 12.8 GB result took 7-12 s. Large temporaries
    close on a thread of their own: `del` returns at once and the space comes back when the
    write is done."""
    import shutil
    import time

    threshold = pc._native._set_thread_placement(0)
    try:
        n = 16000  # 1.9 GiB
        Z = pc.zeros((n, n))
        Z.fill(1.5)
        free0 = shutil.disk_usage(backing_dir).free
        t0 = time.perf_counter()
        del Z
        assert time.perf_counter() - t0 < 0.5
        t0 = time.perf_counter()
        while shutil.disk_usage(backing_dir).free < free0 + 0.9 * n * n * 8 and time.perf_counter() - t0 < 60:
            time.sleep(0.1)
        assert shutil.disk_usage(backing_dir).free >= free0 + 0.9 * n * n * 8
    finally:
        pc._native._set_thread_placement(threshold)


def test_F122_save_of_a_written_disk_object(backing_dir, tmp_path):
    """msync used an unaligned start (EINVAL, ignored), so flushes did nothing. It is aligned
    and checked now (a failure raises); save flushes the source first."""
    disk = pc.matrix(np.arange(400.0).reshape(20, 20), storage="disk")
    disk[3, 4] = -1.0
    pc.save(disk, tmp_path / "d.pycauset")
    back = pc.load(tmp_path / "d.pycauset")
    assert float(np.asarray(back)[3, 4]) == -1.0


def test_F120_no_object_moves_to_disk_after_creation(backing_dir):
    """The governor used to spill live RAM objects to files to make room, while kernels held
    pointers into them. An object's placement is now fixed when it is made."""
    previous = pc._native._set_thread_placement(-1)
    try:
        small = [pc.matrix(np.full((16, 16), float(i)), storage="ram") for i in range(8)]
        pc._native._set_thread_placement(1)  # new objects go to files; existing ones stay put
        big = pc.zeros((64, 64))
        assert big.backing_file != ":memory:"
        assert all(m.backing_file == ":memory:" for m in small)
        assert [float(np.asarray(m)[0, 0]) for m in small] == [float(i) for i in range(8)]
    finally:
        pc._native._set_thread_placement(previous)


def test_F122_prefetch_and_discard_keep_values(backing_dir, tmp_path):
    """The madvise hints were EINVAL no-ops (unaligned start). Now they run, so discard must
    only drop pages that read back: shared file pages, never a loaded snapshot's writes."""
    m = pc.matrix(np.arange(512 * 512, dtype=np.float64).reshape(512, 512), storage="disk")
    m._io_prefetch()
    m._io_discard()
    np.testing.assert_array_equal(np.asarray(m), np.arange(512 * 512.0).reshape(512, 512))
    pc.save(m, tmp_path / "s.pycauset")
    s = pc.load(tmp_path / "s.pycauset")
    s[0, 0] = -5.0
    s._io_discard()
    assert float(np.asarray(s)[0, 0]) == -5.0


# --- area 3.1 review: the storage owns its file (F-123) ------------------------------------

@pytest.fixture
def file_backed(backing_dir):
    previous = pc._native._set_thread_placement(1)  # every new object is file-backed
    yield backing_dir
    pc._native._set_thread_placement(previous)


def _tmp_files(d):
    # This process's live temporary files in `d` (on POSIX their names leave the directory once
    # mapped), and any still in the directory.
    d = Path(d).resolve()
    live = {Path(f).name for f in pc._native._live_temp_files() if Path(f).resolve().parent == d}
    return sorted(live | {p.name for p in d.glob("*.pycauset-tmp")})


def test_F123_a_temp_file_goes_with_its_last_owner(file_backed):
    import gc

    a = pc.matrix(np.ones((32, 32)))
    b = a + a
    v = b.T  # a view: shares b's storage and file
    assert len(_tmp_files(file_backed)) == 2
    del a, b
    gc.collect()
    assert len(_tmp_files(file_backed)) == 1  # a's is gone; b's lives on in v
    np.testing.assert_array_equal(np.asarray(v), np.full((32, 32), 2.0))
    del v
    gc.collect()
    assert _tmp_files(file_backed) == []


def test_F123_named_files_and_snapshots_stay(file_backed, tmp_path):
    import gc

    pc.save(pc.matrix(np.eye(4)), tmp_path / "s.pycauset")
    s = pc.load(tmp_path / "s.pycauset")
    s[0, 0] = 9.0  # a private copy; the snapshot file is untouched
    del s
    gc.collect()
    assert (tmp_path / "s.pycauset").exists()
    np.testing.assert_array_equal(np.asarray(pc.load(tmp_path / "s.pycauset")), np.eye(4))


@pytest.mark.skipif(not Path("/proc/self/fd").exists(), reason="needs /proc")
def test_F123_file_backed_objects_hold_no_descriptor(file_backed):
    """One open fd per file-backed object: about 1,020 objects hit the default limit."""
    import os

    before = len(os.listdir("/proc/self/fd"))
    keep = [pc.zeros((4, 4)) for _ in range(200)]
    assert all(m.backing_file != ":memory:" for m in keep)
    assert len(os.listdir("/proc/self/fd")) - before < 10


@pytest.mark.skipif(not Path("/proc/self/maps").exists(), reason="needs /proc")
def test_F123_random_causal_matrix_leaks_no_mapping(file_backed):
    """fill_random mapped 64 MB windows and never unmapped them on POSIX."""
    import gc

    for _ in range(3):
        m = pc.TriangularMatrix.random(2000, p=0.5, seed=1)
        del m
    gc.collect()
    maps = Path("/proc/self/maps").read_text()
    assert str(file_backed) not in maps


def test_F123_random_causal_matrix_same_in_ram_and_file(backing_dir):
    previous = pc._native._set_thread_placement(-1)
    try:
        for p in (0.5, 0.3):
            ram = np.asarray(pc.TriangularMatrix.random(300, p=p, seed=7))
            pc._native._set_thread_placement(1)
            disk_m = pc.TriangularMatrix.random(300, p=p, seed=7)
            assert disk_m.backing_file != ":memory:"
            np.testing.assert_array_equal(np.asarray(disk_m), ram)
            pc._native._set_thread_placement(previous)
            assert abs(ram[np.triu_indices(300, 1)].mean() - p) < 0.02
    finally:
        pc._native._set_thread_placement(previous)


def test_F123_copy_of_a_small_loaded_matrix_goes_to_ram(backing_dir, tmp_path):
    """Writing to a loaded snapshot that a view shares copied it into a file (never deleted),
    however small. Copies are placed like new objects now."""
    pc.save(pc.matrix(np.eye(4)), tmp_path / "a.pycauset")
    m = pc.load(tmp_path / "a.pycauset")
    v = m.T
    m[0, 0] = 5.0
    assert m.backing_file == ":memory:"
    assert float(np.asarray(v)[0, 0]) == 1.0 and float(np.asarray(m)[0, 0]) == 5.0


def test_F131_export_guard_counts_dtype_and_copy_false_raises():
    """3.9 C-6: dtype= was not counted; copy=False returned a copy silently."""
    m = pc.matrix(np.ones((30, 30), dtype=bool))  # 900 bytes; as complex128 14,400
    old = pc.get_export_max_bytes() if hasattr(pc, "get_export_max_bytes") else None
    pc.set_export_max_bytes(2000)
    try:
        assert pc.to_numpy(m).nbytes == 900
        with pytest.raises(MemoryError, match="ceiling"):
            pc.to_numpy(m, dtype="complex128")
    finally:
        pc.set_export_max_bytes(old)
    with pytest.raises(ValueError, match="copy"):
        pc.to_numpy(m, copy=False)


def test_F131_block_matrix_export_is_checked_once_as_a_whole():
    from pycauset import BlockMatrix

    leaf = pc.matrix(np.ones((2, 2)))  # 32 bytes each, 128 in all
    bm = BlockMatrix([[leaf, leaf], [leaf, leaf]])
    pc.set_export_max_bytes(100)
    try:
        with pytest.raises(MemoryError, match="ceiling"):
            pc.to_numpy(bm)
        np.testing.assert_array_equal(pc.to_numpy(bm, allow_huge=True), np.ones((4, 4)))
    finally:
        pc.set_export_max_bytes(None)


def test_3_8_C6_import_creates_nothing_and_chdir_keeps_the_root(tmp_path):
    """Review 3.8 C-6: import made ./.pycauset in the working directory (and failed where it
    is not writable); after os.chdir, Python and the engine used different roots."""
    import os
    import subprocess
    import sys

    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    code = (
        "import os, numpy as np, pycauset as pc\n"
        "assert not os.path.exists('.pycauset')\n"
        "os.chdir('../b')\n"
        "m = pc.matrix(np.ones((4, 4)), storage='disk')\n"
        "print(os.path.dirname(m.backing_file), pc._storage_root())\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(pc.__file__).parent.parent)}
    out = subprocess.run([sys.executable, "-c", code], cwd=a, env=env, check=True,
                         capture_output=True, text=True).stdout.split()
    assert Path(out[0]).resolve() == Path(out[1]).resolve() == (a / ".pycauset").resolve()
    assert not (b / ".pycauset").exists()
    if os.name != "nt" and os.geteuid() != 0:  # root ignores directory permissions
        ro = tmp_path / "ro"
        ro.mkdir()
        ro.chmod(0o555)
        try:
            subprocess.run([sys.executable, "-c", "import pycauset"], cwd=ro, env=env, check=True)
            assert not (ro / ".pycauset").exists()
        finally:
            ro.chmod(0o755)
    if os.path.isdir("/proc/self"):  # not writable even for root
        subprocess.run([sys.executable, "-c", "import pycauset"], cwd="/proc", env=env, check=True)


def test_3_8_C5_per_call_placement_is_per_thread(backing_dir):
    """Review 3.8 C-5: storage="disk" set the process-wide threshold for the call, so other
    threads' small matrices went to files meanwhile, and interleaved calls left it at 0."""
    import threading

    stop = threading.Event()
    misplaced = []

    def other():
        while not stop.is_set():
            m = pc.zeros((8, 8))
            if m.backing_file != ":memory:":
                misplaced.append(m.backing_file)

    t = threading.Thread(target=other)
    t.start()
    try:
        for _ in range(300):
            assert pc.matrix(np.ones((16, 16)), storage="disk").backing_file != ":memory:"
    finally:
        stop.set()
        t.join()
    assert misplaced == []
    assert pc._native._set_thread_placement(-1) == -1  # no request left behind


@pytest.mark.parametrize("budget", [None, 1 << 20])
def test_560_an_exported_view_owns_its_written_out_values(budget, backing_dir):
    """560: a view's export wrote the values out, then copied them into the array (twice the
    result's memory). The array is that storage now: independent of the matrix, writable, alive
    after the matrix is gone, in RAM and past the budget (a file the array maps)."""
    r = np.random.default_rng(560).random((300, 200))
    old = pc.get_memory_limit()
    if budget:
        pc.set_memory_limit(budget)
    try:
        A = pc.matrix(r)
        for view, expect in ((A.T, r.T), (A[10:250, 5:], r[10:250, 5:]), (2.0 * A[:100], 2.0 * r[:100])):
            a = pc.to_numpy(view, allow_huge=True)
            assert a.flags.writeable and not a.flags.owndata
            np.testing.assert_array_equal(a, expect)
            a[0, 0] = -7.0
            np.testing.assert_array_equal(pc.to_numpy(A, allow_huge=True), r)
        del A, view
        np.testing.assert_array_equal(a[1:], expect[1:])
        p = pc.to_numpy(pc.matrix(r), allow_huge=True)  # plain storage: still one copy, its own
        assert p.flags.owndata
    finally:
        pc.set_memory_limit(old)


@pytest.mark.parametrize("call", ["I + 1", "abs(I + 1)", "flip(I + 1)", "cumsum(I)", "(I + 1)[rows]"])
def test_entry_point_result_past_the_disk_refused_before_its_file(backing_dir, call):
    # An element-wise, map, gather or scan result past the memory whose file the backing
    # directory's disk cannot hold is refused by the entry's plan, before any file, with the plan's
    # one message (E6d): it failed at the file's sizing, each entry with its own text.
    N = 10_000_000  # a dense float64 result of 800 TB
    I = pc.identity(N)
    rows = [0, 1, 2] * 100_000
    env = {"I": I, "abs": abs, "flip": lambda a, k: pc.flip(a, k), "cumsum": lambda a: pc.cumsum(a, axis=1),
           "rows": rows}
    expr = call.replace("flip(I + 1)", "flip(I + 1, 0)")
    with pytest.raises(MemoryError, match="would write about .* into the backing directory"):
        pc.materialize(eval(expr, env))
    assert not list(backing_dir.rglob("*.pycauset-tmp"))
