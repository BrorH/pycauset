"""Where a new result is placed, and how long the call takes, when the room is between one and
about two results, recorded in the database.

    python benchmarks/placement.py [--repeat 5]

The entry plan claims the result's bytes; counted without the class's row padding (a bool row's
64 bytes, a packed row's 64 bits), the claim did not cover the placement and the result went to a
temporary file (PR 533: ~A of a 20,000 bool, T + T of an int8 triangle). Each case runs in a fresh
process (the limit is set after the operands are made); a row records the call's times and where
its result was placed (`in_ram`).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

# name: (n, dtype, limit MB, expression)
CASES = {
    "not_bool": (20000, "bool", 470, "~A"),
    "or_bool": (20000, "bool", 470, "A | A"),
    "add_tri_int8": (10000, "int8", 190, "T + T"),
    "add_tri_int16": (10000, "int16", 380, "T + T"),
    "cumsum_tri_f64": (10000, "float64", 1600, "pc.cumsum(T, axis=1)"),
}


def child(case: str, repeat: int) -> None:
    import pycauset as pc

    import numpy as np

    n, dt, lim, expr = CASES[case]
    rng = np.random.default_rng(0)
    if dt == "bool":
        x = rng.integers(0, 2, (n, n), dtype=np.uint8).astype(bool)
    else:
        x = rng.integers(0, 3, (n, n)).astype(dt)
    A = pc.matrix(x)
    del x
    T = pc.triu(A, 1)  # noqa: F841 (the cases' expressions name it)
    pc.set_memory_limit(lim << 20)
    samples, in_ram = [], []
    for _ in range(repeat):
        t0 = time.perf_counter()
        C = pc.materialize(eval(expr))
        samples.append(time.perf_counter() - t0)
        in_ram.append(C.backing_file == ":memory:")
        del C
    print(json.dumps({"samples": samples, "in_ram": all(in_ram)}), flush=True)


def main() -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    from benchdb import Run, add_arguments

    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*", default=list(CASES), choices=list(CASES))
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--child", help=argparse.SUPPRESS)
    args, _ = ap.parse_known_args()
    if args.child:
        child(args.child, args.repeat)
        return
    add_arguments(ap)
    args = ap.parse_args()
    rec = Run("placement", args, settings={"repeat": args.repeat})
    for case in args.cases:
        out = subprocess.run([sys.executable, __file__, "--child", case, "--repeat", str(args.repeat)],
                             stdout=subprocess.PIPE, text=True, check=True).stdout
        got = json.loads(out.strip().splitlines()[-1])
        n, dt, lim, expr = CASES[case]
        params = {"case": case, "n": n, "dtype": dt, "limit_mb": lim, "expr": expr, "in_ram": got["in_ram"]}
        rec.add(case, got["samples"], group="placement", params=params)
        med = sorted(got["samples"])[len(got["samples"]) // 2]
        print(json.dumps({**params, "median_ms": round(med * 1e3, 1)}), flush=True)
    rec.save()


if __name__ == "__main__":
    main()
