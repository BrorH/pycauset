"""The I/O ledger across the scorecard and causal-set routines (design ONE_PASS.md, D5/D6).

    PYTHONPATH=python python tools/io_ledger_sweep.py [--n 2000] [--causal 20000] [--only name,name]

Each routine runs once under the gate's conditions (pycauset._ledger.squeeze: the memory limit
below its operands, the explicit route wherever a walk takes it, the operands' file mappings gated
so reads through the mapping are counted too) and prints, per operand, the reads in passes of its
bytes; per storage it made, the bytes put through the shared writer and the files created. A row
is flagged where an operand is read more than once (+ slack), a result is put more than once, a
file was created with nothing put through the writer (raw writes), or a temporary was made.
Measurement only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

import pycauset as pc  # before NumPy
import numpy as np  # noqa: E402

from pycauset import _ledger as L  # noqa: E402

SLACK = 0.15


def cases(n: int, nc: int, tmp: str):
    rng = np.random.default_rng(7)
    a = rng.standard_normal((n, n))
    s = a + a.T
    k = a - a.T
    A = pc.matrix(a)
    B = pc.matrix(rng.standard_normal((n, n)))
    S = pc.symmetric(s) if hasattr(pc, "symmetric") else pc.matrix(s)
    K = pc.antisymmetric(k) if hasattr(pc, "antisymmetric") else pc.matrix(k)
    v = pc.vector(rng.standard_normal(n))
    yield "sum(A)", (lambda: pc.sum(A)), dict(A=A)
    yield "max(A)", (lambda: pc.max(A)), dict(A=A)
    yield "A @ v", (lambda: A @ v), dict(A=A)
    yield "A.T @ v", (lambda: A.T @ v), dict(A=A)
    yield "v @ A", (lambda: v @ A), dict(A=A)
    yield "A + B", (lambda: A + B), dict(A=A, B=B)
    yield "A.T + A", (lambda: A.T + A), dict(A=A)
    yield "2 * A", (lambda: 2.0 * A), dict(A=A)
    yield "A.astype(float32)", (lambda: A.astype("float32")), dict(A=A)
    yield "mean(A, axis=0)", (lambda: pc.mean(A, axis=0)), dict(A=A)
    yield "norm(A)", (lambda: pc.norm(A)), dict(A=A)
    yield "trace(A @ A)", (lambda: pc.trace(A @ A)), dict(A=A)
    yield "trace(A @ B)", (lambda: pc.trace(A @ B)), dict(A=A, B=B)
    yield "A @ B", (lambda: A @ B), dict(A=A, B=B)
    yield "S @ v", (lambda: S @ v), dict(S=S)
    yield "sum(S)", (lambda: pc.sum(S)), dict(S=S)
    yield "det(A)", (lambda: pc.det(A)), dict(A=A)
    yield "solve(A, v)", (lambda: pc.solve(A, v)), dict(A=A)
    yield "inv(A)", (lambda: pc.inv(A)), dict(A=A)
    yield "eigvalsh(S, 4)", (lambda: pc.eigvalsh(S, 4)), dict(S=S)
    yield "eigvals_skew(K, 4)", (lambda: pc.eigvals_skew(K, 4)), dict(K=K)
    path = os.path.join(tmp, "a.pycauset")
    yield "save(A)", (lambda: pc.save(A, path)), dict(A=A)
    yield "load + sum", (lambda: pc.sum(pc.load(path))), dict(A=A)
    # The causal set: its causal bits built once (saved: as the 1M run had them), then the routines.
    c = pc.spacetime.MinkowskiDiamond(2).sprinkle(nc, seed=1)
    cpath = os.path.join(tmp, "c.pycauset")
    yield "save(C)", (lambda: pc.save(c.C, cpath)), dict()
    C = pc.load(cpath)
    w = pc.vector(np.ones(nc))
    yield "stored C @ v", (lambda: C @ w), dict(C=C)
    yield "sum(stored C)", (lambda: pc.sum(C)), dict(C=C)
    yield "stored C - C.T: eigvals_skew 4", (lambda: pc.eigvals_skew(C - C.T, 4)), dict(C=C)
    yield "c.pauli_jordan(): eigvals_skew 4", (lambda: pc.eigvals_skew(c.pauli_jordan(), 4)), dict()
    yield "count_nonzero(c.L)", (lambda: pc.count_nonzero(c.L)), dict()


def flags(m: L.Measure) -> list[str]:
    out = []
    for s in m.storages:
        if s.name.startswith(("result", "temp")) is False and s.bytes and s.passes > 1 + SLACK:
            out.append(f"{s.name} read {s.passes:.2f}x")
        if s.name.startswith(("result", "temp")):
            size = s.created or s.bytes
            if size and s.put > (1 + SLACK) * size:
                out.append(f"{s.name} put {s.put / size:.2f}x")
            if s.created and not s.put:
                out.append(f"{s.name} file written raw ({s.created / 2**20:.1f} MiB, nothing through the writer)")
            if s.name.startswith("temp") and (s.created or s.put):
                out.append(f"{s.name}: {(s.created or s.put) / 2**20:.1f} MiB temporary")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--causal", type=int, default=20000)
    ap.add_argument("--only", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--no-gate", action="store_true")
    a = ap.parse_args(argv)
    only = [x.strip() for x in a.only.split(",") if x.strip()]
    rows = []
    with tempfile.TemporaryDirectory() as tmp, L.squeeze():
        for name, fn, ops in cases(a.n, a.causal, tmp):
            if only and not any(o in name for o in only):
                continue
            try:
                m = L.measure(fn, gate=not a.no_gate, **ops)
                err = ""
            except Exception as e:  # noqa: BLE001 - recorded
                m, err = None, f"{type(e).__name__}: {str(e)[:200]}"
            f = flags(m) if m else []
            print(f"== {name}" + (f"  ERROR {err}" if err else "") + ("  FLAGS: " + "; ".join(f) if f else "  ok"))
            if m:
                print(m)
            sys.stdout.flush()
            rows.append(dict(name=name, error=err, flags=f, seconds=m.seconds if m else None,
                             storages=[vars(s) for s in m.storages] if m else []))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(rows, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
