"""Line reductions (along an axis) of packed kinds, and reads of packed and transposed storage
into a dense result (the access planner: math/Access.hpp), in memory, this build against others.

    python benchmarks/packed_lines.py --n 1024 2048 4000 6000 [--against LABEL=PYTHON_DIR ...]
                                      [--ops maxS0 argA1 ...] [--rounds 4] [--repeat 25] [--threads N]

Each build (this tree's python/ as `this`, and every --against directory holding a built
`pycauset` package, e.g. an r2 worktree's python/) runs in its own process, the builds taking
turns for `--rounds` rounds; a benchmark's samples are every timed call of every round (`repeat`
a round, after one warm call), its `min` the figure to compare (the machine's noise is one-sided).
Operands: S = symmetric(b + b.T), A = antisymmetric(b - b.T), D = matrix(b) for a random float64 b
(seed 0), B = matrix(b < 0.5) (bool, bit storage), I8 = matrix(int8 of b), I8F the same in a file
(I8FTf64: its transpose into float64, a file's tall bands: math/Access.hpp bands), F and I32 the
float32 and int32 dense matrices of b (`argF0`: each_column's panels and blocks), DF = D in a file
(`argDF0`: a file's parts of 32 KB runs), C = causal_matrix(triu(b < 0.5, 1)), CF
the same in a file. Names: op,
operand, axis (`argA1`: argmax(A, axis=1); no axis: the whole matrix, `argA` argmax(A)); `addA` A + 1,
`DTcopy` D.T.copy() (results materialized: pc.materialize).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchdb  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OPS = {"sumS1": "pc.sum(S, axis=1)", "sumA0": "pc.sum(A, axis=0)", "maxS0": "pc.max(S, axis=0)",
       "maxA0": "pc.max(A, axis=0)", "maxA1": "pc.max(A, axis=1)", "minA0": "pc.min(A, axis=0)",
       "argS0": "pc.argmax(S, axis=0)", "argA0": "pc.argmax(A, axis=0)", "argA1": "pc.argmax(A, axis=1)",
       "cntA0": "pc.count_nonzero(A, axis=0)", "meanA1": "pc.mean(A, axis=1)", "varS0": "pc.var(S, axis=0)",
       "varA0": "pc.var(A, axis=0)", "varA1": "pc.var(A, axis=1)", "prodS1": "pc.prod(S, axis=1)",
       "prodA0": "pc.prod(A, axis=0)", "addA": "pc.materialize(A + 1)", "sqrtA": "pc.materialize(pc.sqrt(A))",
       "DTcopy": "pc.materialize(D.T.copy())", "DTadd": "pc.materialize(D.T + 1)", "DpDT": "pc.materialize(D + D.T)",
       "maxS1": "pc.max(S, axis=1)", "argS1": "pc.argmax(S, axis=1)", "argDT1": "pc.argmax(D.T, axis=1)",
       "argD0": "pc.argmax(D, axis=0)", "minD0": "pc.min(D, axis=0)", "maxD0": "pc.max(D, axis=0)",
       "cntD0": "pc.count_nonzero(D, axis=0)", "cntS1": "pc.count_nonzero(S, axis=1)",
       "argA": "pc.argmax(A)", "argminA": "pc.argmin(A)", "varA": "pc.var(A)", "prodA": "pc.prod(A)",
       "BTcopy": "pc.materialize(B.T.copy())", "I8Tf64": "pc.materialize(I8.T.astype(pc.float64))",
       "I8FTf64": "pc.materialize(I8F.T.astype(pc.float64))", "argF0": "pc.argmax(F, axis=0)",
       "varF0": "pc.var(F, axis=0)", "prodF0": "pc.prod(F, axis=0)", "argI0": "pc.argmax(I32, axis=0)",
       "stdI0": "pc.std(I32, axis=0)", "argFT1": "pc.argmax(F.T, axis=1)", "varD0": "pc.var(D, axis=0)",
       "varS1": "pc.var(S, axis=1)",
       "argDF0": "pc.argmax(DF, axis=0)", "varDF0": "pc.var(DF, axis=0)", "maxDF0": "pc.max(DF, axis=0)",
       "argB0": "pc.argmax(B, axis=0)", "varB0": "pc.var(B, axis=0)", "prodC0": "pc.prod(C, axis=0)",
       "argC0": "pc.argmax(C, axis=0)", "stdCT1": "pc.std(C.T, axis=1)",
       "argCF0": "pc.argmax(CF, axis=0)", "varCF0": "pc.var(CF, axis=0)"}
CHILD = r'''
import json, sys, time
import numpy as np, pycauset as pc
n, repeat = int(sys.argv[1]), int(sys.argv[2])
b = np.random.default_rng(0).random((n, n))
S, A = pc.symmetric(b + b.T), pc.antisymmetric(b - b.T)
D = pc.matrix(b)
B = pc.matrix(b < 0.5)
C = pc.causal_matrix(np.triu(b < 0.5, 1))
i8 = (b * 200 - 100).astype(np.int8)
I8 = pc.matrix(i8)
F = pc.matrix(b.astype(np.float32))
I32 = pc.matrix((b * 2000 - 1000).astype(np.int32))
nat = pc._native
margin, placement = nat._get_ram_safety_margin(), nat._set_thread_placement(0)
nat._set_ram_safety_margin(1 << 62)  # (every new object in a file: I8F)
I8F = pc.matrix(i8)
DF = pc.matrix(b)
CF = pc.causal_matrix(np.triu(b < 0.5, 1))
nat._set_ram_safety_margin(margin)
nat._set_thread_placement(placement)
out = {}
for name, expr in json.loads(sys.argv[3]).items():
    f = eval("lambda: " + expr)
    f()
    ts = []
    for _ in range(repeat):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    out[name] = ts
print(json.dumps(out))
'''


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, nargs="+", default=[1024, 2048, 4000])
    ap.add_argument("--against", nargs="*", default=[], metavar="LABEL=PYTHON_DIR")
    ap.add_argument("--ops", nargs="*", default=list(OPS))
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--repeat", type=int, default=25)
    ap.add_argument("--threads", type=int, default=0, help="the engine's threads (OMP_NUM_THREADS; 0: all)")
    benchdb.add_arguments(ap)
    a = ap.parse_args()
    builds = [("this", str(ROOT / "python"))] + [tuple(s.split("=", 1)) for s in a.against]
    ops = {k: OPS[k] for k in a.ops}
    run = benchdb.Run("packed_lines", a)
    for n in a.n:
        samples: dict = {}
        for _ in range(a.rounds):
            for label, path in builds:
                env = dict(os.environ, PYTHONPATH=path)
                if a.threads:
                    env["OMP_NUM_THREADS"] = str(a.threads)
                r = subprocess.run([sys.executable, "-c", CHILD, str(n), str(a.repeat), json.dumps(ops)],
                                   env=env, capture_output=True, text=True, check=True)
                for k, ts in json.loads(r.stdout).items():
                    samples.setdefault((label, k), []).extend(ts)
        for label, _ in builds:
            row = []
            for k in ops:
                ts = samples[(label, k)]
                run.add(k, ts, group=f"n={n}", params={"build": label, "n": n, "threads": a.threads or "all"})
                row.append(f"{k} {min(ts) * 1e3:.3f}")
            print(f"{label:>8} n={n:<5} " + " ".join(row), flush=True)
        run.save()
    path = run.save()
    if path:
        print(f"[benchdb] recorded {len(run.benchmarks)} benchmarks: {path}")


if __name__ == "__main__":
    main()
