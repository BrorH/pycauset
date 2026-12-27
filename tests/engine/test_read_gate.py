"""The read gate (core/ReadGate.hpp): page reads counted through a window of accessible pages."""
import pycauset as pc

import numpy as np
import pytest

nat = pc._native
pytestmark = [pytest.mark.skipif(not nat._debug_read_gate_supported(), reason="Linux and Windows only"),
              pytest.mark.usefixtures("roomy")]  # (the gate takes RAM storage only)


def _gated(objs, f, window=1 / 8, cap=16):
    nat._debug_read_gate_start(objs, window, cap)
    try:
        r = f()
        if isinstance(r, (nat.MatrixBase, nat.VectorBase)):
            nat.materialize(r)
    finally:
        g = nat._debug_read_gate_stop()
    return g, r


def test_a_stored_order_pass_reads_each_page_once():
    a = np.random.default_rng(1).random((1500, 1500))
    m = pc.matrix(a)
    g, s = _gated([m], lambda: pc.sum(m))
    assert g["stored_pages"] == g["distinct"] > 500
    assert g["faults"] <= 1.01 * g["stored_pages"]
    assert float(s) == pytest.approx(a.sum())
    m[3, 4] = 7.0  # every page given back, readable and writable
    assert float(m[3, 4]) == 7.0


def test_a_walk_across_the_stored_order_reads_again_and_stops_at_the_cap():
    n = 1500
    m = pc.matrix(np.arange(n * n, dtype=np.float64).reshape(n, n))
    # Element by element down the columns: every column touches every stored row's page.
    def walk():
        t = 0.0
        for j in range(0, 600, 3):
            for i in range(n):
                t += m[i, j]
        return t

    g, _ = _gated([m], walk, window=0.0, cap=4)  # (the floor: 256 pages)
    assert g["capped"] and g["faults"] >= 4 * g["stored_pages"]


def test_views_share_their_base_storage():
    m = pc.matrix(np.ones((800, 800)))
    nat._debug_read_gate_start([m, m], 1 / 8, 16)
    g = nat._debug_read_gate_stop()
    assert g["stored_pages"] <= 800 * 800 * 8 // 4096


@pytest.mark.parametrize("op", ["add", "multiply", "maximum"])
def test_a_triangle_and_its_transpose_into_a_symmetric_result_read_the_triangle_once(op):
    # T + T.T read T.T's rows down the stored columns, a whole stored column for each logical row
    # (16+ reads here; 4.1 GB complex64 past the memory timed out at 240 s and 116 GB read, now
    # 4.9 s and one pass: catalog 771). A transpose's zeros are known (values::Reader::zeros_known)
    # and one element of it is read where it is stored.
    a = np.random.default_rng(2).standard_normal((1448, 1448))
    t = np.triu(a)
    T = pc.triu(pc.matrix(a))
    g, r = _gated([T], lambda: getattr(pc, op)(T, T.T))
    assert isinstance(r, nat.SymmetricMatrix)
    assert g["faults"] <= 1.1 * g["stored_pages"], g
    np.testing.assert_array_equal(np.asarray(r), getattr(np, op)(t, t.T))
