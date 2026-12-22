"""A forked worker's write into its parent's file-backed matrix: the worker writes its own copy,
the parent's matrix keeps its values (as for a matrix in RAM: NumPy's fork semantics). A file's
mapping is shared across a fork, so without the write gate's copy the parent's values changed
(docs test, storage.md 1). Reads in the worker copy nothing."""
import os
import sys

import numpy as np
import pytest

import pycauset as pc

pytestmark = pytest.mark.skipif(sys.platform == "win32" or not hasattr(os, "fork"), reason="no fork")


def _in_child(body):
    """Run body() in a forked child; its result (a list of floats / strings) comes back."""
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:  # pragma: no cover (the child)
        os.close(r)
        try:
            out = repr(body())
        except BaseException as e:
            out = repr(["raised", type(e).__name__, str(e)])
        os.write(w, out.encode())
        os._exit(0)
    os.close(w)
    data = b""
    while chunk := os.read(r, 65536):
        data += chunk
    os.close(r)
    os.waitpid(pid, 0)
    return eval(data.decode())  # noqa: S307 (our own child's repr)


@pytest.fixture
def filed():
    m = pc.zeros((300, 300), storage="disk")
    assert m.backing_file != ":memory:"
    return m


@pytest.mark.parametrize("write", ["setitem", "slice", "iadd", "out", "fill"])
def test_a_forked_workers_write_leaves_the_parents_matrix(filed, write):
    M = filed

    def child():
        if write == "setitem":
            M[0, 0] = 5.0
        elif write == "slice":
            M[0:2, :] = 5.0
        elif write == "iadd":
            M.__iadd__(5.0)
        elif write == "out":
            pc.add(M, 5.0, out=M)
        else:
            M.fill(5.0)
        return [float(M[0, 0]), float(M[1, 1]) if write != "setitem" else 0.0]

    got = _in_child(child)
    assert got[0] == 5.0  # the worker sees its write
    assert float(M[0, 0]) == 0.0 and float(pc.sum(M)) == 0.0  # the parent's matrix is unchanged


def test_a_copy_made_in_the_worker_is_writable_and_its_own(filed):
    M = filed

    def child():
        A = M.copy()
        A[0, 0] = 7.0
        return [float(A[0, 0]), float(M[0, 0])]

    assert _in_child(child) == [7.0, 0.0]
    assert float(M[0, 0]) == 0.0


def test_reads_in_the_worker_copy_nothing(filed):
    M = filed
    M[3, 3] = 2.0
    before = M.backing_file

    def child():
        s = float(pc.sum(M))  # (remembered: a derived value the worker caches)
        n = float(pc.norm(M))
        return [s, n, M.backing_file == before]

    assert _in_child(child) == [2.0, 2.0, True]
    # The parent's own writes after the fork still go to its file (no copy).
    M[4, 4] = 1.0
    assert M.backing_file == before and float(pc.sum(M)) == 3.0
