"""Saving, pickling and copying keep everything: the class, the dtype, the values bit for bit, and
the storage's size (a structured matrix never comes back as more bytes than it holds), for every
structure, view and storage, also for an object loaded from a file (slot 12: hidden.md 2, 3, 8)."""
import contextlib
import copy
import os
import pickle
import sys
import warnings
import zlib

import pycauset as pc
from pycauset._internal.context import native as _native

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from tests.atlas import atlas as A  # noqa: E402

DTYPES = ["bool", "int8", "uint32", "int64", "float16", "float64", "complex_float32", "complex_float64"]
if sys.platform == "win32":
    # A save, a load and a mapping cost tens of ms on CI's Windows runner (the sweep was 3.5 of
    # its suite's minutes): there, one dtype per element width and kind, the bits, an integer,
    # a float and a complex. Linux runs every dtype; the stored form has no per-dtype code.
    DTYPES = ["bool", "int8", "float64", "complex_float64"]


@pytest.fixture(autouse=True)
def _lazy():
    """Bit views exist (PYCAUSET_LAZY=0 writes C + C.T and k * C out)."""
    before = _native._get_lazy()
    _native._set_lazy(True)
    yield
    _native._set_lazy(before)


@pytest.fixture(autouse=True)
def _no_sync(monkeypatch):
    """The sweep saves ~4,000 files to check what comes back, not that it reached the disk: a
    save's sync (FlushFileBuffers on Windows, tens of ms on CI's runner: 5 of the Windows suite's
    minutes) is skipped here. The crash safety of a save is checked by test_save_write.py and
    the interrupted-save tests, with every sync."""
    monkeypatch.setattr(os, "fsync", lambda fd: None)


def _storage_bytes(x):
    try:
        return int(_native._storage_buffer(x).size)
    except (TypeError, ValueError):  # a block matrix: no one storage
        return None


def _same(x, y, what, storage=True):
    assert type(x) is type(y), what
    assert str(x.dtype) == str(y.dtype), what
    a, b = pc.to_numpy(x, allow_huge=True), pc.to_numpy(y, allow_huge=True)
    assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(), what
    sx, sy = _storage_bytes(x), _storage_bytes(y)
    # A window or a factor is written out (its own elements), never more than the view holds.
    if storage and sx is not None and sy is not None:
        assert sy <= max(sx, 64), f"{what}: storage {sx} -> {sy} bytes"


def _round_trips(x, d):
    p = os.path.join(d, "x.pycauset")
    pc.save(x, p)
    loaded = pc.load(p)  # (one load serves the checks of a loaded object too)
    yield "save", loaded
    for protocol in (2, 5):
        yield f"pickle{protocol}", pickle.loads(pickle.dumps(x, protocol=protocol))
    yield "deepcopy", copy.deepcopy(x)
    yield "pickle of a loaded object", pickle.loads(pickle.dumps(loaded, protocol=5))
    yield "deepcopy of a loaded object", copy.deepcopy(loaded)
    q = os.path.join(d, "y.pycauset")
    pc.save(loaded, q)
    yield "save of a loaded object", pc.load(q)


@pytest.mark.parametrize("storage", ["ram", "disk"])
@pytest.mark.parametrize("structure", A.STRUCTURES)
def test_every_structure_dtype_and_view_comes_back_whole(structure, storage, tmp_path):
    checked = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for dtype in DTYPES:
            for view, (view_fn, _, vec_ok) in A.VIEWS.items():
                is_vec = structure in ("vector", "unit_vector")
                if (vec_ok is False and is_vec) or (vec_ok is None and not is_vec):
                    continue
                key = f"{storage}/{structure}/{dtype}/{view}"
                seed = zlib.crc32(key.encode()) % 1000
                with A._storage(storage):
                    try:
                        x = view_fn(A.build(structure, dtype, A.reference(structure, dtype, seed), seed))
                    except Exception:  # the cell does not exist (structure x dtype or view refused)
                        continue
                    d = tmp_path / str(checked)
                    d.mkdir()
                    got = []
                    for name, y in _round_trips(x, str(d)):
                        _same(x, y, f"{key}: {name}")
                        got.append(y)
                    for y in got:  # (after the trips: the loaded object serves several)
                        with contextlib.suppress(Exception):
                            y.close()
                    checked += 1
    assert checked > 0


@pytest.mark.parametrize("make", [lambda: pc.identity(5, dtype="int8") * 3, lambda: pc.identity(4).T,
                                  lambda: pc.UnitVector(6, 2, dtype="complex_float32")])
def test_a_loaded_identity_or_unit_vector_pickles(make, tmp_path):
    """They store nothing; loaded, they mapped the file's metadata block as their storage and
    their pickle was refused ("storage holds 676 bytes, 0 expected")."""
    x = make()
    p = tmp_path / "x.pycauset"
    pc.save(x, p)
    y = pc.load(p)
    assert _storage_bytes(y) == 0
    for r in (pickle.loads(pickle.dumps(y)), copy.deepcopy(y)):
        _same(x, r, "loaded")


def _bits(n=600):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pc.PyCausetPerformanceWarning)
        return pc.causet(pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=3).C.copy(), validate=False)


@pytest.mark.parametrize("view", ["pauli_jordan", "C+CT", "(C-CT).T*2", "C*2.5", "pj.H*1j", "C.T*2"])
def test_a_lazy_bit_view_saves_its_bits_and_loads_back_lazy(view, tmp_path):
    """iΔ at n = 4000 saved as a 128 MB file of complex values over 1 MB of bits."""
    c = _bits()
    C = c.C
    x = {"pauli_jordan": lambda: c.pauli_jordan(), "C+CT": lambda: C + C.T, "(C-CT).T*2": lambda: (C - C.T).T * 2,
         "C*2.5": lambda: C * 2.5, "pj.H*1j": lambda: c.pauli_jordan().H * 1j, "C.T*2": lambda: C.T * 2}[view]()
    assert _native._bit_view_parts(x) is not None
    p = tmp_path / "v.pycauset"
    pc.save(x, p)
    pc.save(C, tmp_path / "c.pycauset")
    assert os.path.getsize(p) <= os.path.getsize(tmp_path / "c.pycauset") + 4096
    y = pc.load(p, verify=True)
    assert _native._bit_view_parts(y) is not None
    _same(x, y, view)
    meta = pc.info(p)
    assert (meta["structure"], meta["dtype"]) == (_native._structure_of(x), str(x.dtype))
    i, j = (1, 0) if view == "C.T*2" else (0, 1)
    y[i, j] = 7  # a write copies (the file is not touched)
    assert pc.load(p)[i, j] == x[i, j]


def test_a_written_bit_view_still_saves_its_values(tmp_path):
    c = _bits(64)
    x = c.C + c.C.T
    x[0, 1] = 5  # written: no longer a view over the bits
    pc.save(x, tmp_path / "w.pycauset")
    _same(x, pc.load(tmp_path / "w.pycauset"), "written", storage=False)


def test_a_bit_view_saved_with_laziness_off_is_its_values(tmp_path):
    """(PYCAUSET_LAZY=0 writes C - C.T out: the file holds its values, and loads as them.)"""
    c = _bits(64)
    _native._set_lazy(False)
    try:
        x = c.C - c.C.T
        pc.save(x, tmp_path / "w.pycauset")
    finally:
        _native._set_lazy(True)
    y = pc.load(tmp_path / "w.pycauset")
    assert _native._bit_view_parts(y) is None
    _same(x, y, "written", storage=False)


def test_a_block_matrix_saves_its_bit_view_leaves_as_bits(tmp_path):
    c = _bits(800)
    n = c.n
    grid = pc.BlockMatrix([[c.pauli_jordan(), pc.matrix(np.zeros((n, 2), dtype=np.complex128))],
                           [pc.matrix(np.ones((2, n), dtype=np.complex128)), pc.identity(2, dtype="complex_float64")]])
    p = tmp_path / "g.pycauset"
    pc.save(grid, p)
    pc.save(c.C, tmp_path / "c.pycauset")
    # the bits and the two thin complex blocks, not the n x n complex values (5 MB here)
    assert os.path.getsize(p) <= os.path.getsize(tmp_path / "c.pycauset") + 4 * n * 16 + 16384
    y = pc.load(p)
    assert _native._bit_view_parts(y.get_block(0, 0)) is not None
    assert pc.to_numpy(y).tobytes() == pc.to_numpy(grid).tobytes()
    for r in (pickle.loads(pickle.dumps(y)), copy.deepcopy(y)):
        assert _native._bit_view_parts(r.get_block(0, 0)) is not None
        assert pc.to_numpy(r).tobytes() == pc.to_numpy(grid).tobytes()


def test_a_pickle_of_the_older_layout_is_refused_with_what_to_do():
    """Pickles from before the stored form called `_unpickle` with ten arguments (and
    `_unpickle_bit_view`): refused with a message, never another object."""
    from pycauset._internal.api import methods

    for call in (lambda: methods._unpickle("dense", "float64", 2, 2, b"\0" * 32, 0, 1.0, False, False, False),
                 lambda: methods._unpickle_bit_view(None, 1, 1, 0, None, "int8", 1.0, False, False)):
        with pytest.raises(ValueError, match="older PyCauset.*pc.save"):
            call()
