"""One atlas cell in RAM at the past-memory column's side, with the worst element against NumPy.

    PYTHONPATH=python;. python repro_cell.py OP DTYPE STRUCTURE VIEW [N]     (cwd: the tree)

Prints the outcome, the error, and for an element-wise result the worst elements (got / NumPy).
"""

import sys

import numpy as np

from tests.atlas import atlas as A
from tests.atlas import past_memory as PM
from tests.atlas.atlas import Cell

op, dt, st, view = sys.argv[1:5]
n = int(sys.argv[5]) if len(sys.argv) > 5 else 64
with PM.sized(n):
    c = A.run_cell(Cell(op, dt, st, view, "ram"))
    print(f"{op}/{dt}/{st}/{view} at n = {n}: {c.outcome} {c.error!r} path {c.path} kernels {c.kernels[:4]}")
    o = A.OP_BY_NAME[op]
    import zlib

    seed = zlib.crc32("/".join((op, dt, st, view)).encode()) % 1000  # (run_cell's)
    x, a, _ = A._operand(st, dt, view, seed, o.linalg)
    y, b, _ = A._operand(st, dt, view, seed + 1, o.linalg) if o.arity == 2 else (None, None, "")
    r = o.run(x, y)
    got = np.asarray(A._materialize(r, o))
    with np.errstate(all="ignore"):
        ref = o.ref(a, b)
    ref = np.asarray(ref[0] if isinstance(ref, tuple) else ref)
    if got.shape == ref.shape and got.dtype.kind in "fc":
        rel = np.abs(got - ref) / np.maximum(np.abs(ref), 1e-300)
        rel = np.where(np.isnan(got) & np.isnan(ref), 0, rel)
        idx = np.argsort(np.nan_to_num(rel, nan=np.inf).ravel())[::-1][:6]
        print(
            f"  got {got.dtype}, NumPy {ref.dtype}; elements off by > 1e-12 rel:"
            f" {(np.nan_to_num(rel, nan=np.inf) > 1e-12).sum()} of {rel.size}"
        )
        for k in idx:
            i = np.unravel_index(k, got.shape)
            ai = a[i] if a is not None and a.shape == got.shape else None
            bi = b[i] if b is not None and getattr(b, "shape", None) == got.shape else None
            print(
                f"  at {tuple(int(t) for t in i)}: a {ai!r} b {bi!r}"
                f" -> got {got[i]!r} NumPy {ref[i]!r} rel {rel[i]:.3g}"
            )
