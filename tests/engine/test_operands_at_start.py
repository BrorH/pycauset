"""A call works on its operands as they were when it started (catalog 865, 866).

A call that lets the GIL go used to ask the matrix it reads for its storage again. Another Python
thread that writes the matrix meanwhile, a view of it alive, replaces that storage (copy on write),
and the call read memory just freed: a crash now and then, a report every few seconds under the
sanitizers. The one adapter (`without_gil`, src/bindings/bindings_common.hpp) hands the call a view
of each operand taken before the GIL goes. Here one thread reads `b` while another writes b[1, 1],
for the calls of every family; each result must be the one of a single state of `b`.

The matrices are small and every call lets the GIL go (the watch threshold at 0), so 0.6 s holds
many calls and writes. Under AddressSanitizer with the views switched off in the adapter, 18 of the
32 tests fail; at n = 600 and the usual threshold only 2 did."""

from __future__ import annotations

import sys
import threading
import time

import pycauset as pc
from pycauset import _pycauset as native

import numpy as np
import pytest

N = 96
STATES = [float(k) for k in range(1, 8)]  # the values b[1, 1] takes
SECONDS = 0.6

_rng = np.random.default_rng(9)
A = _rng.standard_normal((N, N))
W = _rng.standard_normal((N, N))
MASK = W > 0
IDX = np.arange(0, N, 2)


def _np(x):
    return x if isinstance(x, (float, complex, np.generic, np.ndarray)) else pc.to_numpy(x)


# name: (the call on the matrix b and its fixed company, the same in NumPy)
OPS = {
    "add": (lambda b, c: b + c, lambda b, c: b + c),
    "scalar": (lambda b, c: b * 3.0 + 1.0, lambda b, c: b * 3.0 + 1.0),
    "power": (lambda b, c: b**2, lambda b, c: b**2),
    "compare": (lambda b, c: b < c, lambda b, c: b < c),
    "transpose add": (lambda b, c: b.T + c, lambda b, c: b.T + c),
    "matmul": (lambda b, c: b @ c, lambda b, c: b @ c),
    "matmul itself": (lambda b, c: b @ b, lambda b, c: b @ b),
    "matvec": (lambda b, c: b @ pc.vector(W[0]), lambda b, c: b @ W[0]),
    "vecmat": (lambda b, c: pc.vector(W[0]) @ b, lambda b, c: W[0] @ b),
    "exp": (lambda b, c: pc.exp(b), lambda b, c: np.exp(b)),
    "maximum": (lambda b, c: pc.maximum(b, c), lambda b, c: np.maximum(b, c)),
    "clip": (lambda b, c: pc.clip(b, -0.5, 0.5), lambda b, c: np.clip(b, -0.5, 0.5)),
    "where": (lambda b, c: pc.where(MASK, b, c), lambda b, c: np.where(MASK, b, c)),
    "sum": (lambda b, c: pc.sum(b), lambda b, c: np.sum(b)),
    "max axis": (lambda b, c: pc.max(b, axis=0), lambda b, c: np.max(b, axis=0)),
    "cumsum": (lambda b, c: pc.cumsum(b, axis=1), lambda b, c: np.cumsum(b, axis=1)),
    "norm": (lambda b, c: pc.norm(b), lambda b, c: np.linalg.norm(b)),
    "nonzero": (lambda b, c: pc.nonzero(b)[0], lambda b, c: np.nonzero(b)[0]),
    "astype": (lambda b, c: b.astype("float32"), lambda b, c: b.astype("float32")),
    "copy": (lambda b, c: b.copy(), lambda b, c: b),
    "to numpy": (lambda b, c: pc.to_numpy(b.T), lambda b, c: b.T),
    "flatten": (lambda b, c: b.flatten(), lambda b, c: b.ravel()),
    "flip": (lambda b, c: pc.flip(b), lambda b, c: np.flip(b)),
    "triu": (lambda b, c: pc.triu(b), lambda b, c: np.triu(b)),
    "steps": (lambda b, c: b[::1, ::-1], lambda b, c: b[:, ::-1]),
    "mask": (lambda b, c: b[MASK], lambda b, c: b[MASK]),
    "rows": (lambda b, c: b[IDX], lambda b, c: b[IDX]),
    "columns": (lambda b, c: b[:, IDX], lambda b, c: b[:, IDX]),
    "trace": (lambda b, c: b.trace(), lambda b, c: np.trace(b)),
    "solve": (lambda b, c: pc.solve(b, c), lambda b, c: np.linalg.solve(b, c)),
}


@pytest.fixture(autouse=True)
def every_call_lets_the_gil_go():
    interval = sys.getswitchinterval()
    native._set_watch_from_elements(0)
    sys.setswitchinterval(1e-5)
    try:
        yield
    finally:
        sys.setswitchinterval(interval)
        native._set_watch_from_elements(float(1 << 18))


def _race(b, call, write):
    """`call()` again and again while another thread runs `write(k)`; the last result."""
    stop, errors = threading.Event(), []

    def other():
        k = 0
        try:
            while not stop.is_set():
                view = b[3:9, 3:9]  # (alive over the write: it copies)
                write(k)
                k += 1
                del view
        except Exception as e:  # pragma: no cover - reported below
            errors.append(e)

    t = threading.Thread(target=other)
    t.start()
    try:
        end = time.monotonic() + SECONDS
        while time.monotonic() < end:
            r = call()
    finally:
        stop.set()
        t.join()
    assert not errors, errors
    return r


def _state(k):
    x = A.copy()
    x[1, 1] = STATES[k]
    return x


@pytest.mark.parametrize("op", list(OPS))
def test_a_call_reads_its_operand_as_it_was_when_it_started(op):
    f, g = OPS[op]
    b, c = pc.matrix(_state(0)), pc.matrix(W)

    def write(k):
        b[1, 1] = STATES[k % len(STATES)]

    def call():
        r = f(b, c)
        return pc.materialize(r) if isinstance(r, pc.MatrixBase) else r

    r = _np(_race(b, call, write))
    assert any(np.allclose(r, g(_state(k), W), rtol=1e-3, atol=1e-5) for k in range(len(STATES)))


@pytest.mark.parametrize("out", ["in place", "out="])
def test_a_destination_written_by_another_thread(out):
    """`b += c` and out=b while another thread writes b: the call asks its destination for the
    storage without the GIL too."""
    b, c = pc.matrix(A), pc.matrix(W)

    def call():
        if out == "in place":
            b.__iadd__(c)
        else:
            pc.add(c, c, out=b)

    def write(k):
        b[1, 1] = float(k)

    _race(b, call, write)
    call()
    np.testing.assert_array_equal(pc.to_numpy(b[2:, 2:]).shape, (N - 2, N - 2))
    if out == "out=":
        np.testing.assert_array_equal(pc.to_numpy(b), W + W)
