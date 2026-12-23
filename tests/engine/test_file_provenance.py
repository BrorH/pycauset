"""Files carry their provenance (hidden.md 7; Bror's answer 8): the writer record, the date and the
user's attrs, read by `pc.info` without loading; the format's revision moved with #133."""
import re
import struct

import pycauset as pc
from pycauset import spacetime
from pycauset._internal.container import _FORMAT_VERSION

import numpy as np
import pytest


def _set_revision(path, revision):
    raw = bytearray(path.read_bytes())
    raw[8:12] = struct.pack("<I", revision)
    path.write_bytes(bytes(raw))


def test_info_reads_the_writer_the_date_and_the_attrs(tmp_path):
    p = tmp_path / "a.pycauset"
    attrs = {"n": 1000, "seed": np.int64(4), "rho": 0.25, "label": "run 3", "z": 1 - 2j,
             "grid": [1, 2.5, "x"], "nested": {"ok": True}}
    pc.save(pc.matrix(np.eye(3)), p, attrs=attrs)
    i = pc.info(p)
    assert i["kind"] == "matrix" and i["shape"] == (3, 3) and i["dtype"] == "float64"
    assert i["format"] == _FORMAT_VERSION == 3
    assert i["attrs"] == {**attrs, "seed": 4}
    w = i["writer"]
    assert set(w) >= {"pycauset", "platform", "machine", "python", "numpy", "blas", "sampler"}
    assert w["sampler"] == spacetime._SAMPLER_VERSION
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d", i["created"])  # local time, with its offset
    np.testing.assert_array_equal(np.asarray(pc.load(p)), np.eye(3))  # attrs do not change the load


def test_info_of_every_kind(tmp_path):
    c = pc.spacetime.MinkowskiDiamond(2).sprinkle(40, seed=1)
    A = pc.matrix(np.eye(2))
    for obj, kind, shape in ((pc.vector([1.0, 2.0]), "vector", (2,)), (c, "causal set", (40, 40)),
                             (pc.matrix(((A, A), (A, A))), "block matrix", (4, 4))):
        p = tmp_path / f"{kind}.pycauset"
        pc.save(obj, p, attrs={"k": kind})
        i = pc.info(p)
        assert (i["kind"], i["shape"], i["attrs"]) == (kind, shape, {"k": kind})
        assert i["writer"] is not None


def test_bad_attrs_raise_before_anything_is_written(tmp_path):
    p = tmp_path / "a.pycauset"
    for bad, msg in (({"f": object()}, r"attrs\['f'\] is a object"), ({1: 2}, "keys must be strings"),
                     ({"x": None}, "NoneType"), ([1], "must be a dict")):
        with pytest.raises(TypeError, match=msg):
            pc.save(pc.identity(2), p, attrs=bad)
    assert list(tmp_path.iterdir()) == []


def test_info_does_not_read_the_values(tmp_path):
    p = tmp_path / "big.pycauset"
    pc.save(pc.zeros((2000, 2000)), p)
    raw = bytearray(p.read_bytes())
    raw[5000:5100] = b"\xff" * 100  # the payload: load(verify=True) would refuse it
    p.write_bytes(bytes(raw))
    assert pc.info(p)["shape"] == (2000, 2000)
    with pytest.raises(ValueError):
        pc.load(p, verify=True)


def test_a_file_of_another_revision_says_so(tmp_path):
    """One revision is read (no user data to carry over): any other is refused with what to do."""
    p = tmp_path / "m.pycauset"
    pc.save(pc.matrix(np.eye(2)), p)
    older = "written by an older PyCauset; this PyCauset reads revision 3 only: export it with pc.save_npy"
    newer = "written by a newer PyCauset; this PyCauset reads revision 3 only: upgrade PyCauset"
    for revision, says in ((1, older), (2, older), (4, newer), (99, newer)):
        _set_revision(p, revision)
        with pytest.raises(ValueError, match=f"m.pycauset: this file has format revision {revision}, {says}"):
            pc.load(p)
