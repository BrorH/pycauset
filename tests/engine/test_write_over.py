"""What the shared writer can do beside a new file (core/RangeWriter.hpp): write over a file that holds values
(`A += x`, `A[...] = B`), and put a write in part into the copy it needs first, while the copy is made
(core::CopyEdit). Each byte then goes to the disk once, none through the mapping, and the plan says so."""
import functools

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import pinned_room

nat = pc._native
MB = 1 << 20
N = 1100  # (9.7 MB a float64 matrix: two stripes)
OVER = "io.write.explicit, over the file's values"


@pytest.fixture(autouse=True)
def past_memory():
    """Files past a room of 4 MB, read and written explicitly from 1 MB on, and no part of one kept in memory: Windows
    keeps one where there is room, more of it once earlier tests' files are let go, and a walk reads that part through
    the mapping."""
    reads = nat._explicit_reads()
    kept = nat._set_derived_cache(False)
    nat._set_explicit_reads(reads[0], MB)
    nat._set_io_hints(True, True, False)
    threads = pc.get_num_threads()
    with pinned_room(4 * MB):
        yield
    pc.set_num_threads(threads)
    nat._set_io_hints(True, True, True)  # (the defaults; no getter)
    nat._set_explicit_reads(*reads)
    nat._set_derived_cache(kept)


def _values(shape, dtype, seed=0):
    x = np.random.default_rng(seed).integers(0, 90, shape)
    if dtype == "bool":
        return x % 2 == 0
    return (x + 1j * x[::-1]).astype(dtype) if "complex" in dtype else x.astype(dtype)


def _traffic(call, m):
    """The call's bytes of m's storage before and after it: (read, written by the writer, written through a mapping)."""
    keys = {nat._storage_key(m)[0]}
    nat._debug_kernel_log_start()
    nat._io_ledger_start()
    try:
        call()
    finally:
        entries = nat._io_ledger_stop()
        log = nat._debug_kernel_log_stop()
    keys.add(nat._storage_key(m)[0])
    mine = [e for e in entries if e["key"] in keys]
    return [sum(e[k] for e in mine) for k in ("read", "written", "mapped_written")], log


IN_PLACE = {
    "a scalar": lambda a, b: a.__iadd__(1),
    "a matrix": lambda a, b: a.__iadd__(b),
    "a turned matrix": lambda a, b: a.__iadd__(b.T),
    "whole": lambda a, b: a.__setitem__(slice(None), b),
    "whole, turned": lambda a, b: a.__setitem__(slice(None), b.T),
}


@pytest.mark.parametrize("name", IN_PLACE)
@pytest.mark.parametrize("dtype", ["float64", "float32", "complex128"])
def test_a_file_is_written_over_once(name, dtype):
    n = N * 2 if dtype == "float32" else N
    x, y = _values((n, n), dtype), _values((n, n), dtype, 1)
    a, b = pc.matrix(x), pc.matrix(y)
    made = nat._files_created_bytes()
    (read, written, mapped), log = _traffic(lambda: IN_PLACE[name](a, b), a)
    assert nat._files_created_bytes() == made or name == "whole, turned"  # (its values are laid out first)
    IN_PLACE[name](x, y)
    np.testing.assert_array_equal(np.asarray(a), x)
    assert OVER in log
    assert abs(written - x.nbytes) <= 8192 and mapped <= 8192
    assert read <= x.nbytes * 1.02


@pytest.mark.parametrize("shape", [(2, 1500), (700, 3), (40, 30000)])
def test_rows_that_are_one_run_are_all_put(shape):
    """Whole rows of values laid out as the target are written as one long line: its length was reported as one row's,
    and the rest of the rows, never put, kept the old values."""
    nat._set_explicit_reads(2, 4096)
    nat._set_explicit_writes(2)
    try:
        nat._set_thread_placement(0)
        x, y = _values(shape, "int32"), _values(shape, "int32", 1)
        a = pc.matrix(x)
        a[:] = pc.matrix(y)
        np.testing.assert_array_equal(np.asarray(a), y)
    finally:
        nat._set_thread_placement(-1)
        nat._set_explicit_writes(1)


@pytest.mark.parametrize("form", [pc.triu, lambda a: a + a.T, lambda a: a - a.T])
def test_packed_classes_are_written_over_too(form):
    a, b = (form(pc.matrix(_values((1600, 1600), "float64", seed))) for seed in (0, 1))
    want = np.asarray(a) + np.asarray(b)
    (_, written, mapped), log = _traffic(lambda: a.__iadd__(b), a)
    np.testing.assert_array_equal(np.asarray(a), want)
    assert OVER in log and mapped <= 8192 and abs(written - nat._storage_bytes(a)) <= 8192


def _selections(n, m, rng):
    mask = rng.random((n, m)) < 0.4
    rows, cols = np.sort(rng.choice(n, n // 2, replace=False)), np.sort(rng.choice(m, max(m // 2, 1), replace=False))
    flat = np.sort(rng.choice(n * m, n * m // 3, replace=False))
    return {
        "mask": mask,
        "matrix mask": mask,
        "window": (slice(n // 7, n - 3), slice(m // 5, m)),
        "steps": (slice(None, None, 3), slice(None, None, 2)),
        "backwards": (slice(None, None, -1), slice(None, None, -2)),
        "rows": rows,
        "grid": (slice(n // 5, n - n // 9), cols),
        "columns": (slice(None), cols),
        "pairs": (flat // m, flat % m),
    }


SHAPES = {"square": (1200, 1200), "one row": (1, 1500007), "one column": (1500007, 1), "narrow": (500009, 3),
          "wide": (3, 500009)}


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", ["float64", "int8", "bool", "complex128"])
def test_a_write_in_part_goes_into_the_copy(shape, dtype, tmp_path):
    """Into a loaded file and into a storage another matrix shares, turned or not, by one value or by many."""
    n, m = SHAPES[shape]
    if dtype in ("int8", "bool") and n <= m:  # (from 1.1 MB on; a row of bits takes 64 bytes at least)
        m *= {"int8": 2, "bool": 7}[dtype]
    elif dtype == "bool":
        n = 20011
    x = _values((n, m), dtype)
    path = tmp_path / "a.pycauset"
    pc.save(pc.matrix(x), path)
    rng = np.random.default_rng(3)
    for turned in (False, True):
        for name, key in _selections(*(x.T if turned else x).shape, rng).items():
            want = x.copy()
            view = want.T if turned else want
            many = view[key]
            many = ~many if dtype == "bool" else many + 1
            values = (np.dtype(dtype).type(1), many)
            for value in values if shape == "square" else values[int(rng.random() < 0.5):][:1]:
                pc.set_num_threads(int(rng.choice([1, 2, 3, 12, 20])))
                a = pc.load(path) if rng.random() < 0.5 else pc.matrix(x)
                hold = a.T
                t = a.T if turned else a
                want[:] = x
                view[key] = value
                t[pc.matrix(key) if name == "matrix mask" else key] = value
                assert np.array_equal(np.asarray(t), view), (name, turned, np.shape(value))
                assert np.array_equal(np.asarray(hold), x.T), (name, turned)


@pytest.mark.parametrize("name", ["mask", "window", "backwards", "rows", "grid", "pairs"])
@pytest.mark.parametrize("loaded", [True, False])
def test_such_a_write_reads_the_file_once_and_writes_it_once(name, loaded, tmp_path):
    n = 1500
    x = _values((n, n), "float64")
    key = _selections(n, n, np.random.default_rng(5))[name]
    a = pc.matrix(x)
    if loaded:
        pc.save(a, tmp_path / "a.pycauset")
        a = pc.load(tmp_path / "a.pycauset")
    hold = a.T
    write = functools.partial(a.__setitem__, key, -1.0)
    planned = nat._plan_preview(write, 4 * MB)
    (read, written, mapped), _ = _traffic(write, a)
    assert np.array_equal(np.asarray(hold), x.T)
    assert mapped <= 8192 and abs(written - x.nbytes) <= 8192 and read <= x.nbytes * 1.01
    assert abs(planned["write"] - written) <= 8192


def test_positions_in_no_order_are_written_after_the_copy():
    """Nothing says which piece such a value lies in: the copy is made whole, and the plan has both writes."""
    n = 1500
    x = _values((n, n), "float64")
    rng = np.random.default_rng(6)
    r, c = rng.integers(0, n, 400_000), rng.integers(0, n, 400_000)
    a = pc.matrix(x)
    hold = a.T
    write = functools.partial(a.__setitem__, (r, c), -1.0)
    planned = nat._plan_preview(write, 4 * MB)
    (_, written, mapped), _ = _traffic(write, a)
    x0 = x.T.copy()
    x[r, c] = -1.0
    np.testing.assert_array_equal(np.asarray(a), x)
    np.testing.assert_array_equal(np.asarray(hold), x0)
    assert mapped > 0 and planned["write"] >= (written + mapped) * 0.99


@pytest.mark.parametrize("key", [slice(None), (slice(1, None), slice(1, None))])
def test_the_ledger_has_the_read_of_a_written_matrix(key):
    a, b = (pc.matrix(_values((1500, 1500), "float64", seed)) for seed in (0, 1))
    values = b if key == slice(None) else b[1:, 1:].copy()
    nat._io_ledger_start()
    try:
        a[key] = values
    finally:
        entries = nat._io_ledger_stop()
    mine = [e for e in entries if e["key"] == nat._storage_key(values)[0]]
    nbytes = np.asarray(values).nbytes  # (and a page more at each band's end)
    assert nbytes <= sum(e["read"] + e["mapped_read"] for e in mine) <= nbytes * 1.01


@pytest.mark.parametrize("name", ["mask", "matrix mask", "window"])
def test_with_little_room_such_a_write_holds_what_it_claims(name, tmp_path):
    """The writer's own stripe is in the copy's grant: nothing is queued beside it."""
    n = 4000
    x = _values((n, n), "float64")
    pc.save(pc.matrix(x), tmp_path / "a.pycauset")
    mask = np.random.default_rng(7).random((n, n)) < 0.5
    key = {"mask": mask, "matrix mask": pc.matrix(mask), "window": np.s_[100 : n - 100, :]}[name]
    with pinned_room(16 * MB):
        a = pc.load(tmp_path / "a.pycauset")
        nat._account_check(True)
        try:
            a[key] = -1.0
            account = nat._plan_account()
        finally:
            nat._account_check(False)
    x[mask if "mask" in name else key] = -1.0
    assert np.array_equal(np.asarray(a), x)
    assert account["claimed"] <= 20 * MB and account["grown"] <= account["claimed"] + 3 * MB, account


def _sources(call, target):
    """The call's bytes read of every storage but the target's: (explicitly, through a mapping); and its kernel log."""
    nat._debug_kernel_log_start()
    nat._io_ledger_start()
    try:
        call()
    finally:
        entries = nat._io_ledger_stop()
        log = nat._debug_kernel_log_stop()
    mine = [e for e in entries if e["key"] not in target]
    return [sum(e[k] for e in mine) for k in ("read", "mapped_read")], log


@pytest.mark.parametrize("name", ["whole", "mask", "window", "steps", "backwards", "rows", "grid", "pairs"])
@pytest.mark.parametrize("target", ["own", "shared", "loaded", "in memory"])
def test_the_matrix_assigned_from_is_read_from_its_file_once(name, target, tmp_path):
    """A band at a time beside the write, whether the values go over the target or into a copy of it: read through its
    mapping, a file past the memory came in by page faults."""
    n = 1500
    x = _values((n, n), "float64")
    key = slice(None) if name == "whole" else _selections(n, n, np.random.default_rng(8))[name]
    y = x[key] + 1000
    with pinned_room(400 * MB):
        a = pc.matrix(x)
    nat._set_explicit_reads(2, MB)  # (always: whether a file fits is not the question here)
    with pinned_room(2 * MB):
        if target != "in memory":
            a = pc.matrix(x)
        if target == "loaded":
            pc.save(a, tmp_path / "a.pycauset")
            a = pc.load(tmp_path / "a.pycauset")
        hold = a.T if target == "shared" else None
        values = pc.matrix(y) if y.ndim == 2 else pc.vector(y)
        keys = {nat._storage_key(a)[0]}
        if y.ndim == 2:  # (however much room there was: from a file)
            pc.save(values, tmp_path / "b.pycauset")
            values = pc.load(tmp_path / "b.pycauset")
        (read, mapped), log = _sources(lambda: a.__setitem__(key, values), keys)
    x0, want = x.T, x.copy()
    want[key] = y
    np.testing.assert_array_equal(np.asarray(a), want)
    if hold is not None:
        np.testing.assert_array_equal(np.asarray(hold), x0)
    if y.ndim == 2:  # (a vector's values are laid out in a storage of the call's first)
        assert y.nbytes <= read <= y.nbytes * 1.08 and mapped == 0, (read, mapped, log)  # (a page a band more)


@pytest.mark.parametrize("dtype", ["bool", "int8", "float16", "complex128"])
@pytest.mark.parametrize("shape", [(1, 2_000_003), (2_000_003, 1), (3, 700_001), (700_001, 3), (1700, 1300)])
def test_values_by_bands_are_the_values(dtype, shape):
    """The smallest bands (64 KiB), every read explicit: lines, one line's places, pairs, masks, either way round."""
    nat._set_explicit_reads(2, 4096)
    rng = np.random.default_rng(9)
    x = _values(shape, dtype)
    for name, key in _selections(*shape, rng).items():
        for turned in (False, True):
            k = key
            if turned:
                k = key.T if name.endswith("mask") else key[::-1] if isinstance(key, tuple) else (slice(None), key)
            a, want = pc.matrix(x), x.copy()
            t, view = (a.T, want.T) if turned else (a, want)
            values = _values(view[k].shape, dtype, 4)
            view[k] = values
            t[pc.matrix(k) if name == "matrix mask" else k] = pc.matrix(values) if values.ndim == 2 else values
            np.testing.assert_array_equal(np.asarray(t), view, err_msg=f"{name} turned={turned}")


@pytest.mark.parametrize("key", [np.s_[:, 3:-2], slice(None, None, -1)])
def test_bands_of_a_few_long_lines_stay_in_the_grant(key):
    """Two bands are in hand, each of whole lines: lines too long for that come through the mapping, as they did."""
    x = _values((4, 1_500_000), "float64")
    with pinned_room(8 * MB):
        nat._set_explicit_writes(0)  # (the shared writer's own stripes are not the question)
        try:
            a, b = pc.matrix(x), pc.matrix(x[key] + 1000)
            nat._account_check(True)
            a[key] = b
            account = nat._plan_account()
        finally:
            nat._account_check(False)
            nat._set_explicit_writes(1)
    x[key] += 1000
    np.testing.assert_array_equal(np.asarray(a), x)
    assert account["grown"] <= account["claimed"] + 3 * MB, account


def test_a_walk_that_stays_in_the_mapping_says_so():
    """Every route of a file is in the kernel log: a window's (it begins inside the storage) had no line."""
    a = pc.matrix(_values((1500, 1500), "float64"))
    v = pc.vector(np.ones(1493))
    nat._debug_kernel_log_start()
    a[5:, 7:] @ v
    assert "io.mapped: a window of the file" in nat._debug_kernel_log_stop()


def test_a_copy_holds_what_its_plan_states():
    a = pc.matrix(_values((4000, 4000), "float64"))
    with pinned_room(24 * MB):
        nat._account_check(True)
        try:
            b = a.copy()
            account = nat._plan_account()
        finally:
            nat._account_check(False)
    assert account["claimed"] > 0 and account["grown"] <= account["claimed"] + 3 * MB, account
    np.testing.assert_array_equal(np.asarray(b), np.asarray(a))


def test_a_kept_value_and_a_zero_matrix_are_answered_before_any_plan():
    nat._set_derived_cache(True)
    a, zeros = pc.matrix(_values((1500, 1500), "float64")), pc.zeros((1500, 1500))
    calls = [lambda: pc.sum(a), lambda: pc.max(a), lambda: pc.trace(a), lambda: pc.norm(a, 1), lambda: pc.sum(zeros)]
    for call in calls:
        want = call()
        nat._debug_kernel_log_start()
        nat._io_ledger_start()
        try:
            again = call()
        finally:
            entries = nat._io_ledger_stop()
            log = nat._debug_kernel_log_stop()
        assert again == want and not log and not sum(e["read"] + e["mapped_read"] for e in entries)
