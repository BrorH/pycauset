"""Every engine call that does real work releases the GIL and runs watched (bug catalog 632).

A binding that forgot to (each decided for itself) held the GIL, and with it Ctrl-C and the
progress line, for the whole call: `A.copy()`, `A == B`, `v @ C`, `outer`, `flip`, `tril`, `norm`
took seconds past the memory with every other Python thread stopped (round 14's gil.py). The
audit (core/LongRun.hpp set_gil_audit) records each parallel loop, large copy and blocking step
that ran on a thread holding the GIL; with the watch threshold at 0 every binding must have let it
go. The bindings' one adapter is `watched` (src/bindings/bindings_common.hpp). A write keeps the
GIL by rule (Bindings & Dispatch.md: another thread could take a view of the storage being
written), marked `GilKept`, which the audit leaves out: `fill` here."""

from __future__ import annotations

import pycauset as pc
from pycauset import _pycauset as native

import numpy as np
import pytest

N = 800  # 640,000 elements (5 MB): the parallel loops run on the pool, copies past 4 MB


@pytest.fixture
def audit():
    native._set_watch_from_elements(0)
    native._gil_audit(True)
    try:
        yield
    finally:
        native._gil_audit(False)
        native._set_watch_from_elements(float(1 << 18))


def _operands():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((N, N))
    A, B = pc.asarray(a), pc.asarray(a.T.copy())
    v = pc.asarray(rng.standard_normal(N))
    c = pc.spacetime.MinkowskiDiamond(2).sprinkle(4000, seed=1)
    C = c.C
    C.sum()
    return A, B, v, c, C


CASES = {
    "copy": lambda A, B, v, c, C: A.copy(),
    "T.copy": lambda A, B, v, c, C: A.T.copy(),
    "compare": lambda A, B, v, c, C: A == B,
    "compare scalar": lambda A, B, v, c, C: A < 0.5,
    "vecmat": lambda A, B, v, c, C: v @ A,
    "vec @ C": lambda A, B, v, c, C: pc.asarray(np.ones(4000)) @ C,
    "links": lambda A, B, v, c, C: pc.materialize(c.links()),
    "tril": lambda A, B, v, c, C: pc.materialize(pc.tril(A)),
    "flip": lambda A, B, v, c, C: pc.materialize(pc.flip(A)),
    "outer": lambda A, B, v, c, C: pc.outer(v, v),
    "fill": lambda A, B, v, c, C: B.fill(1.0),
    "norm": lambda A, B, v, c, C: pc.norm(A),
    "sum": lambda A, B, v, c, C: A.sum(),
    "add": lambda A, B, v, c, C: pc.materialize(A + B),
    "matvec": lambda A, B, v, c, C: A @ v,
    "matmul": lambda A, B, v, c, C: A @ B,
    "gather": lambda A, B, v, c, C: A[np.arange(0, N, 2)],
    "export": lambda A, B, v, c, C: np.asarray(A),
    "astype": lambda A, B, v, c, C: pc.materialize(A.astype("float32")),
    "trace": lambda A, B, v, c, C: A.trace(),
    "dot": lambda A, B, v, c, C: v.dot(v),
    "diagonal": lambda A, B, v, c, C: pc.diagonal(A),
    "invert": lambda A, B, v, c, C: ~C,
    "vector invert": lambda A, B, v, c, C: ~(v > 0),
    "principal window": lambda A, B, v, c, C: C[100:3000, 100:3000],
    "packed window": lambda A, B, v, c, C: C[100:2000, 50:3000],
    "packed rows": lambda A, B, v, c, C: C[np.arange(0, 4000, 3)],
    "packed columns": lambda A, B, v, c, C: C[:, np.arange(0, 4000, 3)],
    "causet": lambda A, B, v, c, C: pc.causet(C),
    "save_npy bool": lambda A, B, v, c, C: pc.save_npy(C, _DIR[0] / "c.npy"),
}
_DIR = [None]  # the test's tmp_path


@pytest.mark.parametrize("case", list(CASES))
def test_engine_work_never_runs_holding_the_gil(audit, case, tmp_path):
    _DIR[0] = tmp_path
    ops = _operands()
    native._gil_audit(True)  # (clears what building the operands recorded)
    CASES[case](*ops)
    held = native._gil_audit(True)
    assert held == [], f"{case}: engine work ran holding the GIL:\n" + "\n".join(held[:5])
