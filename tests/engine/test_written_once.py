"""A result that ends in a file is written once, into that file (catalog 530, 553, 600, 853).

One check for every way a pending (lazy) result reaches `pc.save` / `pc.save_npy`, rather than one
test per routine: past the memory each new temporary file is a second write of the result, and in
RAM the same mistake is a hidden copy, so the check counts the files the call creates, not time.
A new kind of pending result goes in `_cases` and is checked with all the others."""

import warnings

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import requires_lazy

pytestmark = requires_lazy


def _cases():
    rng = np.random.default_rng(3)
    a, b = rng.standard_normal((300, 80)), rng.standard_normal((80, 280))
    s = rng.standard_normal((260, 260))
    tri = np.triu(rng.standard_normal((260, 260)), 1)
    return {
        # The causal matrix of a sprinkled set: its bits built from the points (853).
        "causal bits": lambda: pc.spacetime.MinkowskiDiamond(2).sprinkle(2000, seed=1).C,
        "dense product": lambda: pc.matrix(a) @ pc.matrix(b),
        "path count C @ C": lambda: (lambda C: C @ C)(pc.causal_matrix(700, seed=2)),
        "dense sum": lambda: pc.matrix(s) + pc.matrix(s * 2),
        "triangle sum": lambda: (lambda T: T + T)(pc._native._pack_as(pc.matrix(tri), "triangular", False)),
        "abs": lambda: abs(pc.matrix(s)),
        "cast": lambda: pc.matrix(s.astype(np.float32)).astype("float64"),
    }


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", list(_cases()))
def test_a_saved_pending_result_creates_no_temporary_file(name, tmp_path, force_disk):
    make = _cases()[name]
    lazy = make()
    assert lazy._pending, f"{name}: not pending (the case no longer tests the route)"
    created = pc._native._files_created_bytes()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pc.save(lazy, tmp_path / "x.pycauset")
    assert pc._native._files_created_bytes() == created, f"{name}: written to a temporary file first"
    want = make()
    np.testing.assert_array_equal(np.asarray(pc.load(tmp_path / "x.pycauset")), np.asarray(want))
    np.testing.assert_array_equal(np.asarray(lazy), np.asarray(want))
