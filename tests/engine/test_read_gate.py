"""The read gate (core/ReadGate.hpp): page reads counted through a window of accessible pages."""
import pycauset as pc

import numpy as np
import pytest

nat = pc._native
pytestmark = pytest.mark.skipif(not nat._debug_read_gate_supported(), reason="Linux and Windows only")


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
