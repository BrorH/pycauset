"""Container robustness and the other persistence paths.

Round trips of every structure x dtype x view are the atlas's `save_load` op; this file pins
what the atlas can't express: crash consistency of the A/B header slots (Container Format
doc) and the .npy / .npz / convert_file helpers. Moved from the old suite.
"""
from __future__ import annotations

import os
import struct

import pycauset as pc
from pycauset._internal import container as C
from pycauset._internal import persistence as P

import numpy as np
import pytest

from tests.conftest import to_np


def _active(path) -> str:
    return C._read_active_slot_and_typed_metadata(path)[1]


def _flip_byte(path, offset: int) -> None:
    with open(path, "rb+") as f:
        f.seek(offset)
        b = f.read(1)
        f.seek(offset)
        f.write(bytes([b[0] ^ 0xFF]))


@pytest.fixture
def saved(tmp_path):
    path = tmp_path / "m.pycauset"
    data = np.arange(16.0).reshape(4, 4)
    pc.save(pc.matrix(data), str(path))
    return path, data


def test_corrupt_slot_a_falls_back_to_b(saved):
    path, data = saved
    assert _active(path) == "A"
    _flip_byte(path, C._SLOT_A_OFFSET)
    assert _active(path) == "B"
    np.testing.assert_array_equal(to_np(pc.load(str(path))), data)


def test_both_slots_corrupt_fails(saved):
    path, _ = saved
    _flip_byte(path, C._SLOT_A_OFFSET)
    _flip_byte(path, C._SLOT_B_OFFSET)
    with pytest.raises(ValueError, match="no valid header slot"):
        pc.load(str(path))


def test_trailing_garbage_does_not_change_load(saved):
    path, data = saved
    with open(path, "ab") as f:
        f.write(b"GARBAGE" * 128)
    np.testing.assert_array_equal(to_np(pc.load(str(path))), data)


def test_newer_slot_over_a_corrupt_metadata_block_fails_loudly(saved):
    """The writer writes metadata before the header (Container Format), so a valid newer
    header over a bad metadata block is corruption, not a crash: load raises."""
    path, _ = saved
    active, name, _ = C._read_active_slot_and_typed_metadata(path)
    with open(path, "rb+") as f:
        f.seek(active["metadata_offset"])
        block = f.read(active["metadata_length"])
        payload = block[32:]
        bad = C._METADATA_BLOCK_MAGIC + struct.pack("<III", C._METADATA_BLOCK_VERSION, C._METADATA_ENCODING_VERSION, 0)
        bad += struct.pack("<QII", len(payload), 0x12345678, 0) + payload  # wrong CRC
        f.seek(0, os.SEEK_END)
        offset = C._align_up(f.tell(), 16)
        f.write(b"\0" * (offset - f.tell()) + bad)
        f.seek(C._SLOT_B_OFFSET if name == "A" else C._SLOT_A_OFFSET)
        f.write(C._pack_slot(generation=active["generation"] + 1, payload_offset=active["payload_offset"],
                             payload_length=active["payload_length"], metadata_offset=offset,
                             metadata_length=len(bad), hot_offset=active.get("hot_offset", 0),
                             hot_length=active.get("hot_length", 0)))
    with pytest.raises(ValueError, match="metadata payload checksum failed"):
        pc.load(str(path))



@pytest.mark.parametrize("dtype", ["float64", "int16", "bool", "complex128"])
def test_npy_and_npz_round_trip(tmp_path, dtype):
    x = (np.arange(12).reshape(3, 4) % 2).astype(dtype)
    m = pc.matrix(x)
    npy, npz = tmp_path / "x.npy", tmp_path / "x.npz"
    pc.save_npy(m, str(npy))
    pc.save_npz(m, str(npz))
    np.testing.assert_array_equal(np.load(npy), x)
    np.testing.assert_array_equal(to_np(pc.load_npy(str(npy))), x)
    np.testing.assert_array_equal(to_np(pc.load_npz(str(npz))), x)


@pytest.mark.parametrize("dtype", ["bit", "single", "int", "float32", np.float32, "complex128", None])
def test_save_npy_takes_the_dtypes_to_numpy_takes(tmp_path, dtype):
    for a in (pc.matrix([[0.0, 1.5], [2.0, 0.0]]), pc.vector([0.0, 2.0]), pc.matrix([[True, False]])):
        pc.save_npy(a, tmp_path / "a.npy", dtype=dtype)
        out, expected = np.load(tmp_path / "a.npy"), pc.to_numpy(a, dtype=dtype)
        assert out.dtype == expected.dtype
        np.testing.assert_array_equal(out, expected)
    with pytest.raises(TypeError, match="unsupported dtype"):
        pc.save_npy(a, tmp_path / "a.npy", dtype="nonsense")


def test_npy_and_npz_stream_every_view_by_panels_and_map_back(tmp_path, monkeypatch):
    # save_npy / save_npz write a panel of rows at a time (never the whole object in NumPy; a
    # transposed matrix in Fortran order, as stored); load_npz maps an uncompressed member and
    # streams a compressed one (bug catalog 531, 534).
    from pycauset._internal.api import io as pio

    monkeypatch.setattr(pio, "_PANEL_BYTES", 64)  # panels of 2 rows of 4 float64
    rng = np.random.default_rng(3)
    a = rng.standard_normal((7, 4))
    A = pc.matrix(a)
    s, c = a[:4] + a[:4].T, np.triu(a[:4] > 0, 1)
    cases = [(A, a), (A.T, a.T), (2.5 * A, 2.5 * a), (pc.vector(a[:, 0]), a[:, 0]),
             (pc.vector(a[:, 0]).reshape(1, -1), a[None, :, 0]), (pc.matrix(a > 0), a > 0), (pc.symmetric(s), s),
             (pc.causal_matrix(c), c), (pc.causal_matrix(c).T, c.T)]
    for obj, ref in cases:
        npy, npz, comp = tmp_path / "x.npy", tmp_path / "x.npz", tmp_path / "c.npz"
        pc.save_npy(obj, npy)
        pc.save_npz(obj, npz, key="k")
        np.savez_compressed(comp, k=ref)
        np.testing.assert_array_equal(np.load(npy), ref)
        np.testing.assert_array_equal(np.load(npz)["k"], ref)
        for loaded in (pc.load_npy(npy), pc.load_npz(npz), pc.load_npz(comp)):
            np.testing.assert_array_equal(np.asarray(loaded), ref)
        if ref.dtype != bool:
            assert pc.load_npz(npz).backing_file == str(npz.resolve())  # mapped from the archive
    # np.savez puts a member's data after its zip header at any byte: mapped only where its
    # elements are aligned (a misaligned double is undefined behaviour), else read once.
    for name in ("k", "kk", "kkk", "kkkk", "kkkkkkk"):
        np.savez(tmp_path / "n.npz", **{name: a})
        np.testing.assert_array_equal(np.asarray(pc.load_npz(tmp_path / "n.npz")), a)
    pc.save_npy(A.T, tmp_path / "t.npy")
    with open(tmp_path / "t.npy", "rb") as f:
        np.lib.format.read_magic(f)
        assert np.lib.format.read_array_header_1_0(f)[1]  # Fortran order: A's rows as stored
    pc.save_npy(A, tmp_path / "f.npy", dtype=np.float32)
    np.testing.assert_array_equal(np.load(tmp_path / "f.npy"), a.astype(np.float32))
    # The file is replaced, not rewritten in place: a mapping of the old one keeps its values.
    old = pc.load_npy(tmp_path / "x.npy")
    pc.save_npy(pc.zeros((3, 3)), tmp_path / "x.npy")
    np.testing.assert_array_equal(np.asarray(old), cases[-1][1])


def test_save_npy_past_the_budget_writes_the_values_straight_into_the_payload(tmp_path, monkeypatch):
    # A matrix the budget sends to a file is written out dense by the engine into the .npy's payload
    # (each value once); a panel of rows was a new storage first, a file of its own (catalog 600).
    from pycauset._internal.context import native as _native

    taken = []
    write = _native._write_dense_section
    monkeypatch.setattr(_native, "_write_dense_section", lambda *a: taken.append(write(*a)) or taken[-1])
    rng = np.random.default_rng(6)
    old = pc.get_memory_limit()
    for dt in ("float32", "float64", "int8", "float16", "complex64"):
        a = (rng.standard_normal((1100, 1100)) * 50).astype(dt)  # over 1 MB (below it, RAM)
        T, S = pc.triu(pc.matrix(a)), pc.symmetric(pc.matrix(a + a.T))
        for obj in (T, T.T, T * 3, S, S.T * 2):
            ref = pc.to_numpy(obj)
            pc.set_memory_limit(1 << 20)
            try:
                pc.save_npy(obj, tmp_path / "x.npy")
            finally:
                pc.set_memory_limit(old)
            got = np.load(tmp_path / "x.npy")
            assert got.dtype == ref.dtype
            np.testing.assert_array_equal(got, ref)
            assert taken.pop() is True
    # In the budget: the export's panels. (In RAM whatever the room: other processes' memory moves
    # the room, and the budget's answer with it.)
    previous = _native._set_thread_placement(-2)
    try:
        pc.save_npy(T, tmp_path / "x.npy")
    finally:
        _native._set_thread_placement(previous)
    assert taken.pop() is False


def test_convert_file_between_formats(tmp_path):
    x = np.arange(9.0).reshape(3, 3)
    src = tmp_path / "x.npy"
    np.save(src, x)
    dst = tmp_path / "x.pycauset"
    pc.convert_file(str(src), str(dst))
    np.testing.assert_array_equal(to_np(pc.load(str(dst))), x)
    back = tmp_path / "back.npz"
    pc.convert_file(str(dst), str(back))
    np.testing.assert_array_equal(np.load(back)["array"], x)
    with pytest.raises(ValueError):
        pc.convert_file(str(src), str(tmp_path / "x.unknown"))


def test_corrupt_metadata_magic_fails(saved):
    path, _ = saved
    active, _, _ = C._read_active_slot_and_typed_metadata(path)
    _flip_byte(path, active["metadata_offset"])  # first byte of the block magic
    with pytest.raises(ValueError, match="metadata block magic mismatch|no valid header slot"):
        pc.load(str(path))



def test_convert_npz_to_npy_and_one_dimensional_data(tmp_path):
    src = tmp_path / "v.npz"
    np.savez(src, array=np.arange(5.0))
    dst = tmp_path / "v.npy"
    pc.convert_file(str(src), str(dst))
    np.testing.assert_array_equal(np.load(dst), np.arange(5.0))
    v = pc.load_npy(str(dst))
    assert isinstance(v, pc.VectorBase)


@pytest.mark.parametrize("make", [pc.matrix, pc.vector])
def test_max_in_ram_bytes_imports_large_arrays_to_disk(make, tmp_path):
    x = np.arange(64.0).reshape(8, 8) if make is pc.matrix else np.arange(64.0)
    obj = make(x, max_in_ram_bytes=64)  # 512 bytes > 64: file-backed import
    assert obj.backing_file != ":memory:"
    np.testing.assert_array_equal(pc.to_numpy(obj, allow_huge=True), x)
    small = make(x, max_in_ram_bytes=1 << 20)
    assert small.backing_file == ":memory:"


# --- area 3.9 review (F-129) ---------------------------------------------------------------

def test_F129_concurrent_saves_keep_their_own_payloads(tmp_path):
    """C-1: `r.pycauset` and `r.bak` shared the staging file `r.raw_tmp`; one file got the
    other's payload."""
    import threading

    ones, twos = pc.matrix(np.full((300, 300), 1.0)), pc.matrix(np.full((300, 300), 2.0))
    for _ in range(3):
        ts = [threading.Thread(target=pc.save, args=(ones, tmp_path / "r.pycauset")),
              threading.Thread(target=pc.save, args=(twos, tmp_path / "r.bak"))]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        assert float(np.asarray(pc.load(tmp_path / "r.pycauset")).max()) == 1.0
        assert float(np.asarray(pc.load(tmp_path / "r.bak")).min()) == 2.0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["r.bak", "r.pycauset"]  # no leftovers


def test_F129_saving_to_a_raw_tmp_name(tmp_path):
    """C-1: saving to "x.raw_tmp" deleted the result (it was its own staging file)."""
    pc.save(pc.matrix(np.eye(3)), tmp_path / "x.raw_tmp")
    np.testing.assert_array_equal(np.asarray(pc.load(tmp_path / "x.raw_tmp")), np.eye(3))


def test_F129_saved_derived_values_need_the_same_engine(tmp_path, monkeypatch):
    """C-3: values computed by another engine build are not served (a fixed kernel must not
    keep returning the old answer)."""
    m = pc.matrix(np.diag([2.0, 3.0]))
    pc.determinant(m)
    pc.save(m, tmp_path / "d.pycauset")
    hits = lambda: pc._native._derived_cache_stats()[0]  # noqa: E731
    same = pc.load(tmp_path / "d.pycauset")
    before = hits()
    assert pc.determinant(same) == pytest.approx(6.0)
    assert hits() == before + 1  # served from the file
    monkeypatch.setattr(P, "_engine_stamp", lambda native: "another build")
    other = pc.load(tmp_path / "d.pycauset")
    before = hits()
    assert pc.determinant(other) == pytest.approx(6.0)
    assert hits() == before  # recomputed


def test_F129_payload_shorter_than_the_shape_raises(tmp_path):
    """3.9 C-7: a valid file whose metadata says 9 x 9 over an 8 x 8 payload loaded, reading
    the metadata block as values."""
    from pathlib import Path

    src = tmp_path / "s.pycauset"
    pc.save(pc.matrix(np.arange(64.0).reshape(8, 8)), src)
    active, _, meta = C._read_active_slot_and_typed_metadata(Path(src))
    m = dict(meta)
    m.update(rows=9, cols=9)
    payload = C._encode_metadata_top_map(m)
    block = (C._METADATA_BLOCK_MAGIC + struct.pack("<III", 1, 1, 0)
             + struct.pack("<QII", len(payload), C._crc32(payload), 0) + payload)
    with open(src, "r+b") as f:  # a newer slot pointing at the rewritten metadata
        f.seek(0, 2)
        off = C._align_up(f.tell(), 16)
        f.write(b"\0" * (off - f.tell()) + block)
        f.seek(C._SLOT_B_OFFSET)
        f.write(C._pack_slot(generation=5, payload_offset=4096, payload_length=active["payload_length"],
                             metadata_offset=off, metadata_length=len(block), hot_offset=0, hot_length=0))
    with pytest.raises(ValueError, match="payload is 512 bytes"):
        pc.load(src)


@pytest.mark.parametrize("make", [
    lambda: pc.matrix(np.arange(12.0).reshape(3, 4)),
    lambda: pc.TriangularMatrix(5, dtype="bool", has_diagonal=True),
    lambda: pc.TriangularMatrix(5, dtype="int16"),
    lambda: pc.symmetric(np.eye(4)),
    lambda: pc.diag(np.arange(4.0)),
    lambda: pc.IdentityMatrix(3),
    lambda: pc.vector(np.arange(5.0)),
    lambda: pc.matrix(np.ones((3, 70), dtype=bool)),
    lambda: pc.matrix(np.ones((3, 3)) * (1 + 1j)).T,
])
def test_round_trip_passes_the_payload_length_check(tmp_path, make):
    m = make()
    pc.save(m, tmp_path / "m.pycauset")
    np.testing.assert_array_equal(to_np(pc.load(tmp_path / "m.pycauset")), to_np(m))


def _rewrite_metadata(src, in_place=False, **changes):
    """A newer slot pointing at the metadata with `changes` (valid CRCs, payload untouched);
    `in_place`: over the old block, the file cut after it (as small as such a file can be)."""
    from pathlib import Path

    active, _, meta = C._read_active_slot_and_typed_metadata(Path(src))
    m = dict(meta)
    m.update(changes)
    payload = C._encode_metadata_top_map(m)
    block = (C._METADATA_BLOCK_MAGIC + struct.pack("<III", 1, 1, 0)
             + struct.pack("<QII", len(payload), C._crc32(payload), 0) + payload)
    with open(src, "r+b") as f:
        if in_place:
            off = active["metadata_offset"]
            f.seek(off)
            f.write(block)
            f.truncate(off + len(block))
        else:
            f.seek(0, 2)
            off = C._align_up(f.tell(), 16)
            f.write(b"\0" * (off - f.tell()) + block)
        f.seek(C._SLOT_B_OFFSET)
        f.write(C._pack_slot(generation=5, payload_offset=4096, payload_length=active["payload_length"],
                             metadata_offset=off, metadata_length=len(block), hot_offset=0, hot_length=0))


def test_saved_derived_values_need_the_shape_they_were_computed_for(tmp_path):
    """A file whose rows / cols were rewritten (3 x 3 to 1 x 9, the same bytes)
    served the 3 x 3 matrix's saved norms and rank: the payload checksum covers bytes only."""
    a = np.array([[-1, 2, 3], [4, -5, 6], [7, 8, -9]], np.int16)
    M = pc.matrix(a)
    pc.norm(M, 1), pc.norm(M, np.inf), pc.matrix_rank(M)
    src = tmp_path / "m.pycauset"
    pc.save(M, src)
    assert pc.norm(pc.load(src), 1) == 18.0  # unchanged: the saved values serve
    _rewrite_metadata(src, rows=1, cols=9)
    with pytest.warns(Warning, match="derived values"):
        L = pc.load(src)
    flat = a.reshape(1, 9)
    assert pc.norm(L, 1) == np.linalg.norm(flat, 1) == 9.0
    assert pc.norm(L, np.inf) == np.linalg.norm(flat, np.inf) == 45.0
    assert pc.matrix_rank(L) == 1


def test_a_dense_bool_file_with_a_short_payload_raises_value_error(tmp_path):
    """A dense float16 16 x 16 file (512 bytes) relabelled bool (rows of 512 bits:
    1024 bytes) in a file smaller than that raised RuntimeError "File smaller than expected";
    at 64 x 64 the message said "needs at least 512" where the storage needs 4096."""
    src = tmp_path / "h.pycauset"
    pc.save(pc.matrix(np.ones((16, 16), np.float16)), src)
    _rewrite_metadata(src, in_place=True, dtype="bool")
    with pytest.raises(ValueError, match="invalid file.*needs (at least )?1024"):
        pc.load(src)
    src = tmp_path / "c.pycauset"
    pc.save(pc.causal_matrix(np.triu(np.ones((16, 16), bool), 1)), src)
    _rewrite_metadata(src, in_place=True, structure="dense", payload_layout={"kind": "raw_dense", "params": {}})
    with pytest.raises(ValueError, match="invalid file"):
        pc.load(src)


@pytest.mark.parametrize("dtype", ["float64", "float32", "float16", "complex128", "complex64", "int8", "int64",
                                   "uint16", "uint64", "bool"])
@pytest.mark.parametrize("order", ["C", "F"])
def test_load_npy_mmap_mode_c_maps_the_file_copy_on_write(tmp_path, dtype, order):
    # Bug catalog 525: the import copied the whole file. mmap_mode="c" maps it (bool: packed
    # bits, still copied); writes go to private pages, never to the file.
    a = (np.arange(35).reshape(5, 7) * 1.5 % 4).astype(dtype)
    a = np.asfortranarray(a) if order == "F" else np.ascontiguousarray(a)
    path = tmp_path / "a.npy"
    np.save(path, a)
    m = pc.load_npy(path, mmap_mode="c")
    assert m.dtype == a.dtype
    np.testing.assert_array_equal(np.asarray(m), a)
    mapped = dtype != "bool"
    assert (m.backing_file == str(path.resolve())) == mapped
    m[0, 0] = 1
    assert np.asarray(m)[0, 0] == 1
    np.testing.assert_array_equal(np.load(path), a)  # the file is unchanged
    v = pc.load_npy(path, mmap_mode="c")
    np.testing.assert_array_equal(np.asarray(v), a)  # a second mapping sees the file, not m's write


def test_load_npy_mmap_mode_c_vectors_byte_order_and_refusals(tmp_path):
    np.save(tmp_path / "v.npy", np.arange(5.0))
    v = pc.load_npy(tmp_path / "v.npy", mmap_mode="c")
    assert isinstance(v, pc.DenseVector)
    np.testing.assert_array_equal(np.asarray(v), np.arange(5.0))
    big_endian = np.arange(6.0).reshape(2, 3).astype(">f8")
    np.save(tmp_path / "b.npy", big_endian)
    np.testing.assert_array_equal(np.asarray(pc.load_npy(tmp_path / "b.npy", mmap_mode="c")), big_endian)  # copied
    assert pc.load_npy(tmp_path / "v.npy").backing_file == str((tmp_path / "v.npy").resolve())  # the default maps
    assert pc.load_npy(tmp_path / "v.npy", mmap_mode=None).backing_file != str((tmp_path / "v.npy").resolve())
    with pytest.raises(ValueError, match="mmap_mode"):
        pc.load_npy(tmp_path / "v.npy", mmap_mode="r+")
