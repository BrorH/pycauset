"""A file-backed matrix across a fork: each process's writes are its own, as for a matrix in RAM
(NumPy's fork semantics). A file's mapping is shared across a fork, so without the write gate's
copy a worker's write changed the parent's matrix, and the parent's write after the fork showed
in the worker (catalog 639). Reads copy nothing."""
import os
import sys

import pycauset as pc

import pytest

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
    assert M.backing_file == before  # nothing copied in the parent either


@pytest.mark.parametrize("write", ["setitem", "iadd", "out", "fill"])
def test_the_parents_write_after_the_fork_leaves_the_workers_matrix(filed, write):
    """The worker keeps the values it had at the fork while the parent writes (a Pool whose
    parent updates a matrix its workers read); the parent copies once, at its first write."""
    M = filed
    go_r, go_w = os.pipe()
    res_r, res_w = os.pipe()
    pid = os.fork()
    if pid == 0:  # pragma: no cover (the child)
        os.close(go_w)
        os.close(res_r)
        os.read(go_r, 1)  # the parent has written
        os.write(res_w, repr([float(M[0, 0]), float(pc.sum(M))]).encode())
        os._exit(0)
    os.close(go_r)
    os.close(res_w)
    before = M.backing_file
    if write == "setitem":
        M[0, 0] = 9.0
    elif write == "iadd":
        M.__iadd__(9.0)
    elif write == "out":
        pc.add(M, 9.0, out=M)
    else:
        M.fill(9.0)
    copied = M.backing_file
    M[1, 1] = 9.0  # one copy per fork: the next write stays in the copy
    assert M.backing_file == copied != before
    os.write(go_w, b"x")
    os.close(go_w)
    data = b""
    while chunk := os.read(res_r, 65536):
        data += chunk
    os.close(res_r)
    os.waitpid(pid, 0)
    out = {"child": eval(data.decode())}  # noqa: S307 (our own child's repr)
    assert out["child"] == [0.0, 0.0]
    assert float(M[0, 0]) == 9.0
