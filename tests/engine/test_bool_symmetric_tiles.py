"""A bool symmetric matrix (a byte an element) is read by the value reader's mirror tiles as the other
symmetric dtypes are (planner D2): where(B, B, B) read its storage 16+ times through the read gate,
the lower half of every row down a stored column. NumPy's values, each page read about once."""
import pycauset as pc

import numpy as np
import pytest

nat = pc._native
pytestmark = pytest.mark.usefixtures("roomy")  # (the read gate takes RAM storage only)


def _bool_symmetric(n, seed):
    u = np.triu(np.random.default_rng(seed).random((n, n)) > 0.5)
    a = u | u.T
    return pc.symmetric(a), a


@pytest.mark.parametrize("n", [5, 64, 300])
def test_bool_symmetric_operands_match_numpy(n):
    B, b = _bool_symmetric(n, 1)
    C, c = _bool_symmetric(n, 2)
    x = np.random.default_rng(3).standard_normal((n, n))
    X = pc.matrix(x)
    for r, want in ((pc.where(B, B, C), np.where(b, b, c)), (pc.where(B, X, 0), np.where(b, x, 0)),
                    (pc.where(B.T, X.T, 1), np.where(b.T, x.T, 1)), (B & C, b & c), (B + X, b + x)):
        np.testing.assert_array_equal(np.asarray(r), want)
        assert np.asarray(r).dtype == want.dtype


@pytest.mark.skipif(not nat._debug_read_gate_supported(), reason="Linux and Windows only")
def test_where_of_a_bool_symmetric_reads_it_in_stored_order():
    B, b = _bool_symmetric(4096, 4)  # (1 byte: every line across the stored order touches more pages than the window)
    nat._debug_read_gate_start([B], 1 / 8, 16)
    try:
        r = pc.where(B, B, B)
        nat.materialize(r)
    finally:
        g = nat._debug_read_gate_stop()
    np.testing.assert_array_equal(np.asarray(r), b)
    assert g["faults"] / g["stored_pages"] < 1.5
