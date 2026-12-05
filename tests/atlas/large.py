"""The atlas's correctness check at large sizes.

    python -m tests.atlas.large [op ...] [--n2 N] [--n3 N] [--storage ram|file]

The atlas (tests/atlas/test_atlas.py) checks every operation x dtype x structure x view
against NumPy on 16 x 16 operands, and the timing pass (tests/atlas/timing.py) runs the same
cells at n = 1024 / 384 without looking at the values. This pass closes the gap between them:
the timing pass's operands, the atlas's value and dtype check. At these sizes the kernels'
parallel loops, tiles, SIMD remainders and BLAS thresholds are all in use, which 16 x 16
operands never reach.

Default sizes are not powers of two (1030 for O(n^2) operations, 386 for O(n^3)): a tile or
vector remainder is part of every cell. Writes review/atlas/large.json (scratch) and prints
every cell that is wrong, raises where NumPy does not, or is a harness error. Exit status 1
when any cell is wrong. Not part of the default gate (about 20 minutes); run it before a
release and after a change to a kernel.
"""
from __future__ import annotations

import collections
import json
import os
import sys
import time
import warnings
import zlib

import pycauset as pc  # before NumPy

import numpy as np  # noqa: E402

from tests.atlas import atlas as A  # noqa: E402
from tests.atlas import timing as T  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "review", "atlas")


def _exact_int_inputs(arrays, dtype, linalg):
    """atlas._arith_inputs, with int64 in place of Python ints for integer references: an
    object-dtype matrix product at n = 386 takes ten seconds a cell. Exact here: the operands
    are 1..4 (or 0 / 1), so no reference reaches 2^63."""
    out = _arith_inputs(arrays, dtype, linalg)
    return [x.astype(np.int64) if x.dtype == object else x for x in out]


_arith_inputs = A._arith_inputs


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    def take(flag, default):
        if flag in argv:
            i = argv.index(flag)
            value = argv[i + 1]
            del argv[i:i + 2]
            return value
        return default

    n2, n3 = int(take("--n2", 1030)), int(take("--n3", 386))
    storage = take("--storage", "ram")
    only = set(argv)
    cells = [c for c in A.enumerate_cells(storages=(storage,))
             if c.view in T.VIEWS and not c.dtype2 and not c.structure2
             and (not only or c.op in only)
             and not (c.view == "conj" and A.kind(c.dtype) != "c")]
    pc._native._set_derived_cache(False)
    A._arith_inputs = _exact_int_inputs
    operand = A._operand
    rows, counts, t0 = [], collections.Counter(), time.time()
    try:
        for i, c in enumerate(cells):
            op = A.OP_BY_NAME[c.op]
            n = n2 if op.o_n2 else n3
            outer = c.op == "outer"
            A._operand = lambda s, d, v, seed, linalg, n=n, outer=outer: T._operand(s, d, v, seed, n, linalg, outer)
            seed = zlib.crc32("/".join((c.op, c.dtype, c.structure)).encode()) % 1000
            pc._native._set_lazy(True)
            threshold = pc.get_memory_threshold()
            try:
                if storage == "file":
                    pc.set_memory_threshold(1024)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        A._run_cell(c, op, seed, A.VIEWS[c.view][0])
                    except Exception as e:  # noqa: BLE001 - reported below, never silent
                        c.outcome, c.error = "harness", f"{type(e).__name__}: {str(e)[:200]}"
            finally:
                if storage == "file":
                    pc.set_memory_threshold(threshold if threshold is not None else 8 * 1024**3)
            counts[c.outcome] += 1
            rows.append(dict(key=c.key(), n=n, outcome=c.outcome, error=c.error, result_dtype=c.result_dtype,
                             numpy_dtype=c.numpy_dtype, seconds=round(c.seconds, 4)))
            if c.outcome in ("wrong", "harness", "unsupported"):
                print(f"{c.outcome.upper():11} {c.key()} n={n}: {c.error}", flush=True)
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{len(cells)} {time.time() - t0:.0f}s {dict(counts)}", flush=True)
    finally:
        A._operand, A._arith_inputs = operand, _arith_inputs
        A.N, A.W = 16, 14
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"large_{storage}.json"), "w") as f:
        json.dump(rows, f)
    print(f"{len(rows)} cells at n = {n2} / {n3} ({storage}): {dict(counts)} in {time.time() - t0:.0f}s")
    return 1 if counts["wrong"] or counts["harness"] else 0


if __name__ == "__main__":
    sys.exit(main())
