"""Golden files (tests/files/format<N>/, written once by tests/files/make_fixtures.py): every
build loads every revision's files with the same values, class and dtype, and `pc.info` reads
them without loading (no fixture held the format, and #133 changed it unnoticed)."""
import json
from datetime import datetime
from pathlib import Path

import pycauset as pc

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1] / "files"
CASES = [(d, name) for d in sorted(ROOT.glob("format*")) for name in json.loads((d / "expected.json").read_text())]


@pytest.mark.parametrize("folder,name", CASES, ids=[f"{d.name}/{n}" for d, n in CASES])
def test_a_golden_file_loads_as_it_was_saved(folder, name):
    meta = json.loads((folder / "expected.json").read_text())[name]
    want = np.load(folder / "expected.npz")
    path = folder / f"{name}.pycauset"
    o = pc.load(path, verify=True)
    assert type(o).__name__ == meta["class"]
    if isinstance(o, pc.CausalSet):
        np.testing.assert_array_equal(np.asarray(o.C), want[f"{name}/C"])
        if f"{name}/coordinates" in want:
            np.testing.assert_array_equal(np.asarray(o.coordinates()), want[f"{name}/coordinates"])
    else:
        assert str(o.dtype) == meta["dtype"]
        got, exp = np.asarray(o), want[f"{name}/values"]
        assert got.dtype == exp.dtype and got.tobytes() == exp.tobytes()
    i = pc.info(path)
    for k, v in meta["info"].items():
        assert (list(i[k]) if isinstance(i[k], tuple) else i[k]) == v, k
    assert i["attrs"] == {"fixture": name, "n": 3, "ratio": 0.5, "z": 1j}
    assert i["writer"]["pycauset"] and datetime.fromisoformat(i["created"]).tzinfo is not None  # (with its offset)


def test_every_format_revision_has_golden_files():
    from pycauset._internal.container import _FORMAT_VERSION

    assert (ROOT / f"format{_FORMAT_VERSION}" / "expected.json").exists(), (
        "a new file-format revision needs its golden files: python tests/files/make_fixtures.py")
