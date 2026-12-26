"""The I/O gates catch what they exist to catch (documentation/dev/design/IO_LEDGER.md).

Each planted violation (_native._debug_io_plant: a double read, a read past the stored-rows source,
a double write, a write past the shared writer) runs past the memory, as the atlas's I/O column
runs every cell, and must be flagged:

- by the call boundary's check (core/IoLedger.hpp, every public call under PYCAUSET_IO_CHECK),
  except the mapped read, whose page faults the engine cannot count: the one read path closes
  that door (ONE_READ_PATH.md), and the column's read gate counts the faults meanwhile;
- by the column's judge (tests/atlas/io_column.py), the gate CI runs over every atlas cell.

A gate that stops biting fails here, not silently on the PC at full size.
"""
from __future__ import annotations

import gc

import pycauset as pc
from pycauset import _ledger as L

import numpy as np
import pytest

from tests.atlas import atlas as A
from tests.atlas import io_column as IO

N = 512  # 2 MiB of float64: over the gates' 1 MiB floor


@pytest.fixture
def checking():
    was = pc._native._io_ledger_checking()
    pc._native._io_ledger_set_checking(True)
    L.breaches()
    try:
        yield
    finally:
        L.breaches()
        pc._native._io_ledger_set_checking(was)


def _operand():
    x = pc.matrix(np.arange(N * N, dtype=np.float64).reshape(N, N))
    pc._native.materialize(x)
    return x


class _Cell:  # what io_column.judge reads of a cell
    op, structure, view = "planted", "dense", "plain"


@pytest.mark.parametrize("kind, boundary, column", [
    ("double_read", "read a storage", "op0 read 2."),
    ("mapped_read", None, "read through the mapping"),
    ("double_write", "times", "written 2."),
    ("raw_write", "past the shared writer", "written raw"),
])
def test_planted_violation_is_caught(checking, kind, boundary, column):
    with A.past_memory():
        x = _operand()
        L.breaches()
        m = L.measure(lambda: pc._native._debug_io_plant(kind, x), op0=x)
    got = L.breaches()
    if boundary:
        assert any(boundary in b and "planted" in b for b in got), (kind, got, str(m))
    problems = IO.judge(_Cell(), m)
    assert any(column in p for p in problems), (kind, problems, str(m))


def test_a_violation_is_caught_at_an_address_a_larger_file_had(checking):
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


def test_one_read_one_write_passes(checking):
    """The control: a call that reads its operand once and writes its result once is clean."""
    with A.past_memory():
        x = _operand()
        L.breaches()
        m = L.measure(lambda: pc.exp(x), op0=x)  # dense plain: the flat walk, on the explicit route
    assert not [b for b in L.breaches() if b.startswith("io check")], str(m)
    assert not IO.judge(_Cell(), m), str(m)
