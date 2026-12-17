import threading
import time

from pycauset._internal.blockmatrix import BlockMatrix, block_matmul
from pycauset._internal.thunks import ThunkBlock


class ToyMatrix:
    def __init__(self, data, *, counters=None):
        self._data = [list(row) for row in data]
        self._rows = len(self._data)
        self._cols = len(self._data[0]) if self._rows else 0
        self._counters = counters if counters is not None else {"matmul": 0, "add": 0}

    def rows(self):
        return self._rows

    def cols(self):
        return self._cols

    @property
    def shape(self):
        return (self._rows, self._cols)

    def get(self, i, j):
        return self._data[i][j]

    def __matmul__(self, other):
        self._counters["matmul"] += 1
        assert self.cols() == other.rows()
        out = []
        for i in range(self.rows()):
            row = []
            for j in range(other.cols()):
                s = 0
                for k in range(self.cols()):
                    s += self.get(i, k) * other.get(k, j)
                row.append(s)
            out.append(row)
        return ToyMatrix(out, counters=self._counters)

    def __add__(self, other):
        self._counters["add"] += 1
        assert self.shape == other.shape
        out = []
        for i in range(self.rows()):
            out.append([self.get(i, j) + other.get(i, j) for j in range(self.cols())])
        return ToyMatrix(out, counters=self._counters)


def test_block_matmul_creates_thunks_and_is_lazy_on_repr():
    counters = {"matmul": 0, "add": 0}

    A0 = ToyMatrix([[1]], counters=counters)
    A1 = ToyMatrix([[2]], counters=counters)
    B0 = ToyMatrix([[3]], counters=counters)
    B1 = ToyMatrix([[4]], counters=counters)

    left = BlockMatrix([[A0, A1]])   # 1x2
    right = BlockMatrix([[B0], [B1]])  # 2x1

    out = block_matmul(left, right)

    blk = out.get_block(0, 0)
    assert isinstance(blk, ThunkBlock)

    # Printing must not evaluate.
    _ = repr(out)
    _ = str(out)
    _ = repr(blk)
    assert counters["matmul"] == 0
    assert counters["add"] == 0


def test_block_matmul_evaluates_on_element_access_and_deterministic_k_order():
    counters = {"matmul": 0, "add": 0}

    A0 = ToyMatrix([[1]], counters=counters)
    A1 = ToyMatrix([[2]], counters=counters)
    B0 = ToyMatrix([[3]], counters=counters)
    B1 = ToyMatrix([[4]], counters=counters)

    left = BlockMatrix([[A0, A1]])
    right = BlockMatrix([[B0], [B1]])

    out = block_matmul(left, right)

    # Access triggers evaluation of the single output block:
    # acc = (A0@B0) + (A1@B1)
    assert out[0, 0] == (1 * 3) + (2 * 4)
    assert counters["matmul"] == 2
    assert counters["add"] == 1


def test_block_results_keep_the_values_their_inputs_had_when_made():
    """Value semantics (design/BLOCK_MATRICES.md §3.1): writing a leaf or replacing a block after
    an operation changes neither its lazy nor its evaluated result (it raised StaleThunkError)."""
    import pycauset as pc

    import numpy as np

    a, b = pc.matrix(np.arange(4.0).reshape(2, 2)), pc.matrix(np.eye(2))
    left, right = BlockMatrix([[a, b]]), BlockMatrix([[b], [a]])
    want_mm = np.asarray(a) @ np.asarray(b) + np.asarray(b) @ np.asarray(a)
    want_add = np.hstack([np.asarray(a) + 1, np.asarray(b) + 1])
    mm, add = left @ right, left + 1
    np.asarray(add)  # one evaluated before the writes, one not
    a[0, 0] = 100.0
    left.set_block(0, 1, pc.matrix(np.full((2, 2), 7.0)))
    np.testing.assert_array_equal(np.asarray(mm), want_mm)
    np.testing.assert_array_equal(np.asarray(add), want_add)
    assert a[0, 0] == 100.0  # the leaf itself took the write
    assert np.asarray(left + 1)[0, 2] == 8.0  # a new operation reads the grid as it is now


def test_thunkblock_single_eval_under_concurrency():
    calls = {"n": 0}
    calls_lock = threading.Lock()

    def compute():
        with calls_lock:
            calls["n"] += 1
        time.sleep(0.05)
        return ToyMatrix([[123]])

    thunk = ThunkBlock(rows=1, cols=1, compute=compute)

    n = 8
    barrier = threading.Barrier(n)
    results = [None] * n

    def worker(i: int):
        barrier.wait()
        results[i] = thunk.materialize()

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert calls["n"] == 1
    assert all(r is results[0] for r in results)
