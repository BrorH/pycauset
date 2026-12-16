"""pc.save: the container layout, paths and the fixed cost of a crash-safe write."""
from __future__ import annotations

import os

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import to_np

native = pc._native


# ---------------------------------------------------------------- pc.save fixed cost (speed path "save")
def _save_cases():
    B = np.triu(np.arange(1, 50).reshape(7, 7) % 5 + 1).astype(float)
    c = pc.causal_matrix(7, seed=2)
    i = pc.IdentityMatrix(7)
    tri = native._pack_as(pc.matrix(B), "triangular", True)
    cases = {
        "causal": c, "causal.T*2": (2 * c).T, "I-C closure": i - c, "C[1:5,1:5]": c[1:5, 1:5],
        "triangular.T*2": tri.T * 2, "symmetric*1j": native._pack_as(pc.matrix(B + B.T), "symmetric") * 1j,
        "hermitian.T": pc.hermitian(np.array([[1.0, 1j], [-1j, 2.0]])).T,
        "diagonal int*3": pc.diag(pc.diagonal(pc.matrix(B, dtype="int32"))) * 3,
        "identity*2.5": 2.5 * i, "dense window": pc.matrix(B)[1:4, 2:6],
        "dense.T.conj": pc.matrix(B + 1j).T.conj(), "vector.T": pc.vector(np.arange(5.0)).T,
        "unit vector*3": pc.UnitVector(5, 2) * 3,
    }
    for dt in ("bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
               "float16", "float32", "float64", "complex_float16", "complex_float32", "complex_float64"):
        z = B + (1j if dt.startswith("complex") else 0)
        cases[f"dense {dt}"] = pc.matrix(z if dt != "bool" else B > 2, dtype=dt)
    return cases


def _container_layout(path):
    """The bytes the save wrote, checked against the container format: preamble, slot A
    (generation 1) and B (0) agreeing, zeros to the payload, the payload, zeros to the 16-byte
    aligned metadata block, nothing after it."""
    from pycauset._internal import container

    raw = path.read_bytes()
    assert raw[:8] == b"PYCAUSET"
    a = container._unpack_slot(raw[container._SLOT_A_OFFSET:container._SLOT_A_OFFSET + container._SLOT_SIZE])
    b = container._unpack_slot(raw[container._SLOT_B_OFFSET:container._SLOT_B_OFFSET + container._SLOT_SIZE])
    assert a["crc_ok"] and b["crc_ok"] and (a["generation"], b["generation"]) == (1, 0)
    for k in ("payload_offset", "payload_length", "metadata_offset", "metadata_length"):
        assert a[k] == b[k]
    assert a["payload_offset"] == container._HEADER_BYTES
    gap = container._HEADER_BYTES - container._SLOT_B_OFFSET - container._SLOT_SIZE
    assert raw[container._SLOT_B_OFFSET + container._SLOT_SIZE:container._HEADER_BYTES] == bytes(gap)
    assert a["metadata_offset"] % 16 == 0 and a["metadata_offset"] + a["metadata_length"] == len(raw)
    return raw, a


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", list(_save_cases()))
def test_save_container_layout_and_round_trip(name, tmp_path):
    # pc.save writes the payload after an unwritten header, then the metadata block and the
    # header in one write each (five writes before); the bytes are the format's, every gap zero.
    o = _save_cases()[name]
    p = tmp_path / "x.pycauset"
    pc.save(o, p)
    raw, slot = _container_layout(p)
    end = slot["payload_offset"] + slot["payload_length"]
    assert raw[end:slot["metadata_offset"]] == bytes(slot["metadata_offset"] - end)
    got = pc.load(p)
    saved = native._materialize_for_save(o) if isinstance(o, native.MatrixBase) else o
    assert type(got) is type(saved) and got.dtype == o.dtype
    want = pc.to_numpy(o, allow_huge=True)
    assert np.array_equal(pc.to_numpy(got, allow_huge=True), want)
    assert [q.name for q in tmp_path.iterdir()] == ["x.pycauset"]  # no staging file left


def test_save_derived_sections_and_gaps(tmp_path):
    # Derived values written as sections after the payload (64-byte aligned, zero gaps) load back.
    rng = np.random.default_rng(3)
    a = rng.random((9, 9)) + 9 * np.eye(9)
    m = pc.matrix(a)
    d = pc.det(m)
    inv = pc.inv(m)
    p = tmp_path / "d.pycauset"
    pc.save(m, p)
    raw, slot = _container_layout(p)
    from pycauset._internal import container

    meta = container._read_active_slot_and_typed_metadata(p)[2]
    end = slot["payload_offset"] + slot["payload_length"]
    for entry in meta.get("derived_objects", []):
        for part in entry["parts"]:
            assert part["offset"] % 64 == 0 and part["offset"] >= end
            assert raw[end:part["offset"]] == bytes(part["offset"] - end)
            end = part["offset"] + part["length"]
    got = pc.load(p)
    assert np.array_equal(to_np(got), a)
    assert pc.det(got) == d
    np.testing.assert_array_equal(to_np(pc.inv(got)), to_np(inv))


def test_save_paths_relative_missing_directories_and_over_a_loaded_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    m = pc.matrix(np.arange(6.0).reshape(2, 3))
    pc.save(m, "a/b/c.pycauset")  # relative, two missing directories: created
    assert np.array_equal(to_np(pc.load(tmp_path / "a" / "b" / "c.pycauset")), np.arange(6.0).reshape(2, 3))
    pc.save(m, "top.pycauset")  # a bare name: the current directory
    old = pc.load("top.pycauset")
    pc.save(pc.matrix(np.ones((2, 3))), "top.pycauset")  # over a loaded (mapped) file
    assert np.array_equal(to_np(old), np.arange(6.0).reshape(2, 3))
    assert np.array_equal(to_np(pc.load("top.pycauset")), np.ones((2, 3)))
    assert sorted(q.name for q in tmp_path.iterdir()) == ["a", "top.pycauset"]
    (tmp_path / "file").write_bytes(b"x")
    with pytest.raises(FileExistsError):  # a parent that is a file: what mkdir raised before
        pc.save(m, "file/x.pycauset")
    with pytest.raises(IsADirectoryError if os.name != "nt" else OSError):
        pc.save(m, "a")  # a target that is a directory
    assert sorted(q.name for q in tmp_path.iterdir()) == ["a", "file", "top.pycauset"]  # no staging file


def test_save_dotdot_paths(tmp_path, monkeypatch):
    # mkstemp collapses `..` by text and the rename by following directories: a path with `..` is
    # resolved first, so the staging file and the result share a directory.
    monkeypatch.chdir(tmp_path)
    m = pc.matrix(np.eye(2))
    pc.save(m, "missing/../x.pycauset")  # a missing directory before `..`: saved, nothing created
    assert sorted(q.name for q in tmp_path.iterdir()) == ["x.pycauset"]
    (tmp_path / "real" / "deep").mkdir(parents=True)
    try:
        os.symlink(tmp_path / "real" / "deep", tmp_path / "lnk", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("no symlinks here (Windows without developer mode)")
    pc.save(m, "lnk/../y.pycauset")
    # `..` after a symlinked directory: POSIX follows the link (its target's parent); Windows
    # collapses `..` by text before it opens anything, as for any other file it opens.
    where = "y.pycauset" if os.name == "nt" else "real/y.pycauset"
    assert sorted(q.relative_to(tmp_path).as_posix() for q in tmp_path.rglob("*")) == sorted([
        "lnk", "real", "real/deep", where, "x.pycauset"])
    assert np.array_equal(to_np(pc.load(tmp_path / where)), np.eye(2))


def test_save_through_a_symlink_replaces_the_target(tmp_path):

    target = tmp_path / "real.pycauset"
    pc.save(pc.matrix(np.zeros((2, 2))), target)
    link = tmp_path / "link.pycauset"
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        pytest.skip("no symlinks here (Windows without developer mode)")
    pc.save(pc.matrix(np.eye(2)), link)
    assert link.is_symlink()
    assert np.array_equal(to_np(pc.load(target)), np.eye(2))


def test_save_does_not_resolve_or_create_an_existing_directory(tmp_path, monkeypatch):
    # Path.resolve (it opens the file on Windows) and Path.mkdir cost 0.4-0.7 ms of a 2.9 ms save;
    # neither is needed when the path is not a symlink and its directory exists.
    import pathlib

    def no(*args, **kwargs):
        raise AssertionError("called")

    monkeypatch.setattr(pathlib.Path, "resolve", no)
    monkeypatch.setattr(pathlib.Path, "mkdir", no)
    pc.save(pc.matrix(np.eye(3)), tmp_path / "x.pycauset")
    monkeypatch.undo()
    assert np.array_equal(to_np(pc.load(tmp_path / "x.pycauset")), np.eye(3))


@pytest.mark.timed
@pytest.mark.skipif("ASAN_OPTIONS" in os.environ,
                    reason="a speed ratio against NumPy says nothing in a sanitized build (every call is instrumented)")
def test_save_fixed_cost_is_the_crash_safe_write():
    """pc.save of a 2 x 2 matrix took 2.9 ms on Windows against np.save's 0.3 ms: 1.2-1.7 ms
    fsync and 0.5-1.1 ms rename (the crash-safe write, kept), and 0.5-0.7 ms of path resolving,
    directory creation and five small writes (gone). Measured against NumPy written the same
    crash-safe way (staging file, fsync, rename) in the same directory."""
    import tempfile
    import time
    from pathlib import Path

    a = np.random.default_rng(0).random((2, 2))
    m = pc.matrix(a)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)

        def np_safe():
            tmp = d / "n.npy.part"
            with open(tmp, "wb") as f:
                np.save(f, a)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, d / "n.npy")
            if os.name != "nt":  # pc.save also makes the rename durable (_fsync_dir)
                dfd = os.open(d, os.O_RDONLY)
                try:
                    os.fsync(dfd)
                finally:
                    os.close(dfd)

        def best(fn, reps=15):
            ts = []
            for _ in range(reps):
                t = time.perf_counter()
                fn()
                ts.append(time.perf_counter() - t)
            return min(ts)

        best(np_safe, 3), best(lambda: pc.save(m, d / "m.pycauset"), 3)  # warm up
        ours = best(lambda: pc.save(m, d / "m.pycauset"))
        theirs = best(np_safe)
    assert ours < 1.5 * theirs + 0.5e-3, (ours, theirs)
