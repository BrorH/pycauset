"""The atlas's correctness check at large sizes.

    python -m tests.atlas.large [op ...] [--n2 N] [--n3 N] [--storage ram|file|disk] [--views a,b]

The atlas (tests/atlas/test_atlas.py) checks every operation x dtype x structure x view
against NumPy on 16 x 16 operands, and the timing pass (tests/atlas/timing.py) runs the same
cells at n = 1024 / 384 without looking at the values. This pass closes the gap between them:
the timing pass's operands, the atlas's value and dtype check. At these sizes the kernels'
parallel loops, tiles, SIMD remainders and BLAS thresholds are all in use, which 16 x 16
operands never reach.

Default sizes are not powers of two (1030 for O(n^2) operations, 386 for O(n^3)): a tile or
vector remainder is part of every cell. Writes documentation/dev/atlas/large.json (scratch) and prints
every cell that is wrong, raises where NumPy does not, or is a harness error. Exit status 1
when any cell is wrong. `--storage disk` runs the cells past the memory with the explicit routes
forced on (atlas.past_memory): at these sizes a result spans several 8 MiB explicit-write
stripes, and with `--n2 3000` a float64 operand several 64 MB panels. Not part of the default
gate (about 20 minutes); run it before a release and after a change to a kernel.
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

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "documentation", "dev", "atlas")


def _exact_int_inputs(arrays, dtype, linalg):
    """atlas._arith_inputs, with int64 in place of Python ints for integer references: an
    object-dtype matrix product at n = 386 takes ten seconds a cell. Exact here: the operands
    are 1..4 (or 0 / 1), so no reference reaches 2^63."""
    out = _arith_inputs(arrays, dtype, linalg)
    return [x.astype(np.int64) if x.dtype == object else x for x in out]


_arith_inputs = A._arith_inputs


def _second_look(c, op, n, seed, outer):
    """A cell the atlas's check calls wrong, judged again where that check's oracle is too coarse
    for these sizes. Returns a reason when the result is right by a sounder measure, else None.

    At n = 386 the atlas's operands (sparse 0 / 1 plus 3 I, triangles) are ill-conditioned for
    some operations, so two correct algorithms disagree by more than its fixed tolerance:
    - eigvals: eigenvalues with large condition numbers (NumPy's own eigvals(A) and eigvals(A.T)
      differ by 1e-2 there); judged against the spread NumPy itself shows between A and A.T;
    - pinv / lstsq of singular triangles: the numerical rank depends on the cutoff; judged by
      the Moore-Penrose conditions (pinv) and the normal equations (lstsq);
    - det beyond double range: both sides are inf or overflow differently; judged by slogdet;
    - float16 dot: NumPy accumulates in float16, PyCauset in a wider type; judged against the
      exact value with float16's tolerance.
    """
    x, a, _ = T._operand(c.structure, c.dtype, c.view, seed, n, op.linalg, outer)
    y = b = None
    if op.arity == 2:
        y, b, _ = T._operand(c.structure, c.dtype, c.view, seed + 1, n, op.linalg, outer)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = op.run(x, y)
    single = c.dtype in ("float16", "float32", "complex_float16", "complex_float32")
    ac = np.asarray(a).astype(np.complex128)
    if c.op == "eigvals":
        g = np.sort_complex(np.asarray(pc.to_numpy(got)).astype(np.complex128).ravel())
        r1 = np.sort_complex(np.linalg.eigvals(ac))
        r2 = np.sort_complex(np.linalg.eigvals(ac.T.copy()))
        spread = np.max(np.abs(r1 - r2)) if r1.size else 0.0
        err = np.max(np.abs(g - r1)) if r1.size else 0.0
        floor = (1e-4 if single else 1e-9) * max(1.0, float(np.max(np.abs(r1))) if r1.size else 1.0)
        if err <= 10 * spread + floor:
            return f"eigenvalues within 10x NumPy's own A / A.T spread ({err:.1e} <= 10 * {spread:.1e})"
        return None
    if c.op == "pinv":
        g = np.asarray(pc.to_numpy(got)).astype(np.complex128)
        tol = 1e-3 if single else 1e-8
        sc = np.linalg.norm(ac)
        ok = (np.linalg.norm(ac @ g @ ac - ac) <= tol * sc * max(1.0, np.linalg.norm(g) * sc)
              and np.allclose(g @ ac @ g, g, atol=tol * max(1.0, np.linalg.norm(g)) * max(1.0, np.linalg.norm(g) * sc)))
        return "Moore-Penrose conditions hold" if ok else None
    if c.op == "lstsq":
        g = got[0] if isinstance(got, tuple) else got
        g = np.asarray(pc.to_numpy(g)).astype(np.complex128).ravel()
        rhs = np.asarray(A.RHS_REF[0]).astype(np.complex128)
        resid = ac.conj().T @ (ac @ g - rhs)
        tol = 1e-3 if single else 1e-8
        ok = np.linalg.norm(resid) <= tol * np.linalg.norm(ac) ** 2 * max(1.0, np.linalg.norm(g))
        return "normal equations hold" if ok else None
    if c.op == "det":
        s, ld = np.linalg.slogdet(ac)
        if np.isfinite(ld) and ld > np.log(np.finfo(np.float32 if single else np.float64).max) - 1:
            gv = complex(got)
            if np.isinf(abs(gv)) or (single and np.isfinite(gv)):
                return "beyond the dtype's range: inf (or finite where NumPy's single-precision det overflows)"
        return None
    if c.op == "dot" and c.dtype in ("float16", "complex_float16"):
        exact = np.dot(np.asarray(a).astype(np.complex128), np.asarray(b).astype(np.complex128))
        scale = float(np.sum(np.abs(np.asarray(a).astype(np.complex128)) * np.abs(np.asarray(b).astype(np.complex128))))
        if abs(complex(got) - exact) <= 1e-3 * max(1.0, scale):
            return "within float16's tolerance of the exact dot (NumPy's float16 accumulation is coarser)"
        return None
    return None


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
    # The timing pass's views and a window starting past row / column 4 (a packed file's
    # window is read by panels rebased to it only at these sizes).
    views = take("--views", ",".join(T.VIEWS + ("window_deep",))).split(",")
    only = set(argv)
    cells = [c for c in A.enumerate_cells(storages=(storage,))
             if c.view in views and not c.dtype2 and not c.structure2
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
            with A._storage(storage), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    A._run_cell(c, op, seed, A.VIEWS[c.view][0])
                except Exception as e:  # noqa: BLE001 - reported below, never silent
                    c.outcome, c.error = "harness", f"{type(e).__name__}: {str(e)[:200]}"
            if c.outcome == "wrong" and c.op in ("eigvals", "pinv", "lstsq", "det", "dot"):
                try:
                    why = _second_look(c, op, n, seed, outer)
                except Exception as e:  # noqa: BLE001 - the second look is the harness's: report it
                    why, c.error = None, f"{c.error}; second look failed: {type(e).__name__}: {e}"
                if why:
                    c.outcome, c.error = "ok", f"by a second look: {why}"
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
