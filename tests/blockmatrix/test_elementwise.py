from pycauset._internal.blockmatrix import BlockMatrix
from pycauset._internal.thunks import StaleThunkError, ThunkBlock

import pytest


class ToyMatrix:
    def __init__(self, data, *, counters=None):
        self._data = [list(row) for row in data]
        self._rows = len(self._data)
        self._cols = len(self._data[0]) if self._rows else 0
        self._counters = counters if counters is not None else {"add": 0}

    def rows(self):
        return self._rows

    def cols(self):
        return self._cols

    @property
    def shape(self):
        return (self._rows, self._cols)

    def get(self, i, j):
        return self._data[i][j]

    def __add__(self, other):
        self._counters["add"] += 1
        assert self.shape == other.shape
        out = []
        for i in range(self.rows()):
            out.append([self.get(i, j) + other.get(i, j) for j in range(self.cols())])
        return ToyMatrix(out, counters=self._counters)


def test_block_add_creates_thunks_and_is_lazy_on_repr():
    counters = {"add": 0}

    A = ToyMatrix([[1, 2], [3, 4]], counters=counters)
    B = ToyMatrix([[10, 20], [30, 40]], counters=counters)

    left = BlockMatrix([[A]])
    right = BlockMatrix([[B]])

    out = (left + right)
    blk = out.get_block(0, 0)
    assert isinstance(blk, ThunkBlock)

    _ = repr(out)
    _ = str(out)
    _ = repr(blk)
    assert counters["add"] == 0


def test_block_add_evaluates_on_element_access():
    counters = {"add": 0}

    A = ToyMatrix([[1, 2], [3, 4]], counters=counters)
    B = ToyMatrix([[10, 20], [30, 40]], counters=counters)

    out = (BlockMatrix([[A]]) + BlockMatrix([[B]]))

    assert out.get(0, 0) == 11
    assert out.get(1, 1) == 44
    assert counters["add"] == 1


def test_block_add_aligns_partitions_by_refinement_union():
    import pycauset as pc

    # Same overall 2x2, but left is refined into 1x1 tiles while right is 1 block. (Cut tiles
    # are engine slices: the leaves are PyCauset matrices; review 3.10 C-12.)
    A = pc.matrix([[1, 2], [3, 4]])
    B = pc.matrix([[10, 20], [30, 40]])

    left = BlockMatrix([[A]]).refine_partitions(row_partitions=[0, 1, 2], col_partitions=[0, 1, 2])
    right = BlockMatrix([[B]])

    out = (left + right)

    assert out.block_rows == 2
    assert out.block_cols == 2

    for i in range(2):
        for j in range(2):
            assert out.get(i, j) == (A.get(i, j) + B.get(i, j))


def test_block_add_stale_thunk_raises_after_input_version_changes():
    counters = {"add": 0}

    A = ToyMatrix([[1, 2], [3, 4]], counters=counters)
    B = ToyMatrix([[10, 20], [30, 40]], counters=counters)

    left = BlockMatrix([[A]])
    right = BlockMatrix([[B]])

    out = (left + right)

    left.set_block(0, 0, A)

    with pytest.raises(StaleThunkError):
        out.get(0, 0)


def test_block_add_stale_thunk_raises_when_leaf_version_changes_even_if_parent_does_not():
    import pycauset as pc

    A = pc.matrix([[1, 2], [3, 4]])  # engine leaves are pinned by their storage version
    B = pc.matrix([[10, 20], [30, 40]])

    left = BlockMatrix([[A]]).refine_partitions(row_partitions=[0, 1, 2], col_partitions=[0, 1, 2])
    right = BlockMatrix([[B]])

    out = (left + right)
    assert out.get(0, 0) == 11

    # Mutate leaf in-place; no BlockMatrix.set_block() call.
    A[1, 1] = 9
    with pytest.raises(StaleThunkError):
        out.get(0, 0)


def test_block_matrix_transpose_and_thunk_indexing():
    # Phase 4.1 (session 11): public methods the coverage run found unexecuted.
    import pycauset as pc

    import numpy as np

    a = pc.matrix(np.arange(4.0).reshape(2, 2))
    b = pc.matrix(np.ones((2, 2)))
    bm = BlockMatrix([[a, b]])
    np.testing.assert_array_equal(np.asarray(bm.transpose()), np.asarray(bm.T))
    out = BlockMatrix([[a]]) + BlockMatrix([[b]])
    blk = out.get_block(0, 0)
    assert blk[1, 1] == 4.0 and str(blk) == repr(blk)
    with pytest.raises(TypeError):
        blk[0]
