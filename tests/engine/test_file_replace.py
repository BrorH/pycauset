"""Saving over a file that a loaded object still maps (review 3.9 C-10; the Windows run).

On POSIX a rename onto a mapped file always worked. On Windows `os.replace` onto it fails with
PermissionError (WinError 5) even with FILE_SHARE_DELETE; `_internal/fs.replace` falls back to a
POSIX-semantics rename. The loaded object keeps reading its snapshot either way.
"""
from __future__ import annotations

import os

import pycauset as pc
from pycauset._internal import fs
from pycauset._internal.blockmatrix import BlockMatrix

import numpy as np
import pytest


@pytest.mark.parametrize("n", [8, 1200])
def test_save_over_a_loaded_matrix(tmp_path, n):
    f = tmp_path / "m.pycauset"
    pc.save(pc.matrix(np.full((n, n), 1.0)), f)
    first = pc.load(f)
    assert first[0, n - 1] == 1.0  # touch the mapping
    pc.save(pc.matrix(np.full((n, n), 2.0)), f)
    second = pc.load(f)
    pc.save(pc.matrix(np.full((n, n), 3.0)), f)  # over a file two objects map
    assert first[n - 1, 0] == 1.0 and second[n - 1, 0] == 2.0
    assert pc.load(f)[n - 1, n - 1] == 3.0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m.pycauset"]  # no staging file left


def test_save_over_a_loaded_block_matrix(tmp_path):
    f = tmp_path / "b.pycauset"
    blk = lambda v: pc.matrix(np.full((300, 300), float(v)))  # noqa: E731
    pc.save(BlockMatrix([[blk(1), blk(2)], [blk(3), blk(4)]]), f)
    first = pc.load(f)
    assert first.get(0, 0) == 1.0
    pc.save(BlockMatrix([[blk(5), blk(6)], [blk(7), blk(8)]]), f)
    assert first.get(299, 299) == 1.0 and first.get(300, 300) == 4.0
    assert pc.load(f).get(300, 300) == 8.0
    # One parent and one tree: the previous tree was deleted although `first` maps its files.
    assert len([p for p in tmp_path.iterdir() if p.name.startswith("b.pycauset.blocks.")]) == 1


def test_replace_raises_for_a_missing_source(tmp_path):
    with pytest.raises(FileNotFoundError):
        fs.replace(tmp_path / "missing", tmp_path / "dst")


@pytest.mark.skipif(os.name != "nt", reason="the Windows fallback")
def test_windows_fallback_replaces_a_mapped_target(tmp_path):
    f = tmp_path / "m.pycauset"
    pc.save(pc.matrix(np.full((16, 16), 1.0)), f)
    loaded = pc.load(f)
    assert loaded[0, 0] == 1.0
    g = tmp_path / "new.pycauset"
    pc.save(pc.matrix(np.full((16, 16), 2.0)), g)
    with pytest.raises(PermissionError):
        os.replace(g, f)  # the reason for the fallback; if Windows ever allows it, fine to drop
    fs.replace(g, f)
    assert not g.exists() and pc.load(f)[0, 0] == 2.0 and loaded[0, 0] == 1.0
