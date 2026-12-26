"""The I/O ledger (core/IoLedger.hpp) keeps its counts by address: a file mapped where an older one
had been is judged by its own size, not the older one's."""
from __future__ import annotations

import gc

import pycauset as pc
from pycauset import _ledger as L

import numpy as np

from tests.atlas import atlas as A
from tests.engine.test_io_gate import N, checking  # noqa: F401  (the fixture)


def test_a_violation_is_caught_at_an_address_a_larger_file_had(checking):  # noqa: F811
    """The counts are kept by address. A file mapped where a larger one had been was judged by the
    larger one's size: its double read passed the check (in whole-suite runs only), and a file under
    the 1 MiB floor was judged at all. The larger file goes; a small one takes its place (gaps
    higher up are filled first; Linux then puts it at the same address, at one side or another)."""
    values = np.ones((N, N))

    def small():
        x = pc.matrix(values)
        pc._native.materialize(x)
        return x

    with A.past_memory():
        for side in (690, 700, 720):
            held = [small() for _ in range(40)]
            big = pc.matrix(np.ones((side, side)))
            pc._native.materialize(big)
            pc.sum(big)
            del big
            gc.collect()
            held.append(small())
            L.breaches()
            pc._native._debug_io_plant("double_read", held[-1])
            got = L.breaches()
            assert any("read a storage of 2.0 MiB" in b for b in got), (side, got)
