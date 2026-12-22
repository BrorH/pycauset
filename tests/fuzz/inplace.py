"""Every element-wise call with `out=` (or as `A op= x`) against the same call without it.

    python -m tests.fuzz.inplace --cases 20000 [--seed S] [--side N]   # a run
    python -m tests.fuzz.inplace --repro S/I [--side N]                # case I of seed S

The oracle is PyCauset's own result: `f(x, y)` is computed first, then `f(x, y, out=o)` with `o` a
copy of that result, the first operand, the second operand, or (for the operators) `x op= y`.
The two must agree in values, dtype and shape; a refused call (the no-casting TypeError) must
leave its operands as they were. The operands are the atlas's (structure x dtype x view); the
second one is often made from the first (the same object, its transpose, a row, a column, a 1x1
window of it), which is where a result written while its operand is still read goes wrong.

tests/fuzz/expr.py compares values with NumPy and draws `A op= x` as one node among many; this
harness draws nothing else, and needs no NumPy semantics: it found the five in-place findings of
22 December 2026 (KNOWN) that the expression fuzz had run past.

Outcomes: ok; wrong (values, dtype or shape differ from the plain call); changed (a refused call,
or a call into a fresh output, changed an operand); raises (an error that is not a refusal).
"""
from __future__ import annotations

import argparse
import operator
import random
import sys
import warnings
from collections import Counter

import pycauset as pc  # before NumPy, as the atlas imports them

import numpy as np

from tests.atlas import atlas as A
from tests.fuzz.expr import atlas_side

DTYPES = [d for d in A.DTYPES if d != "complex_float16"]  # shelved (see fuzz.py)
VIEWS = ["plain"] * 4 + ["T", "scaled_int", "scaled_float", "conj", "H", "window0", "window1", "lazy_sum",
                         "conj_cscale", "rect_T"]
UNARY = ["abs", "sign", "sqrt", "square", "exp", "expm1", "log1p", "sin", "cos", "tanh", "arctan", "floor", "ceil",
         "trunc", "rint", "isnan", "isfinite", "signbit", "logical_not", "reciprocal", "negative", "conj", "real",
         "imag", "bitwise_not", "cbrt", "arcsinh", "nan_to_num", "angle", "fabs", "positive"]
BINARY = ["add", "subtract", "multiply", "divide", "floor_divide", "remainder", "power", "maximum", "minimum",
          "fmax", "fmin", "logical_and", "logical_or", "logical_xor", "hypot", "arctan2", "copysign", "bitwise_and",
          "bitwise_or", "bitwise_xor", "left_shift", "right_shift", "gcd", "heaviside", "equal", "not_equal", "less",
          "greater_equal", "fmod", "float_power"]
AUGMENTED = {"add": operator.iadd, "subtract": operator.isub, "multiply": operator.imul,
             "divide": operator.itruediv, "floor_divide": operator.ifloordiv, "remainder": operator.imod,
             "power": operator.ipow, "bitwise_and": operator.iand, "bitwise_or": operator.ior,
             "bitwise_xor": operator.ixor, "left_shift": operator.ilshift, "right_shift": operator.irshift}
SCALARS = [True, False, 0, 1, 2, -1, 3, 0.5, 2.0, -1.5, 1j, np.True_, np.int8(2), np.float32(0.5), np.uint64(3)]
# A refusal by design ("Differences from NumPy": `A += x` and `out=` take no casting; read-only
# classes; a function without `out=`).
REFUSALS = ("(no casting)", "read-only", "unexpected keyword", "out=", "output")
INTERNAL = "a result other than the call's was written into the destination"

# Findings that are filed and open, by signature (`signature`): not failures of
# tests/fuzz/test_writes.py. A line goes when its fix merges.
KNOWN: dict[str, str] = {
    "raises: " + INTERNAL:
        "logical_and / logical_or / logical_xor with out= and a non-bool operand, square(bool, out=), and a "
        "NumPy scalar whose dtype widens the result: an internal error, and the output is changed",
    "changed: a refused call changed a scaled operand":
        "x = M * 2 (float16 / float32); x -= an integer matrix raises the no-casting TypeError and x reads 4 * M",
    "wrong: a comparison written into its own bit operand":
        "np.less(X, C, out=C), np.not_equal(..., out=C) with a bool triangular or causal C as operand and output",
    "wrong: bool xor with a scalar written into its operand":
        "M ^= True, np.bitwise_xor(M, True, out=M), pc.logical_xor(M, True, out=M) on a bool matrix",
}
FINDINGS = ("wrong", "changed", "raises")


def _export(x) -> np.ndarray:
    return np.asarray(pc.to_numpy(x, allow_huge=True))


def _function(name: str):
    return getattr(pc, name, None) or getattr(np, name)


def _equal(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and bool(
        np.array_equal(a, b, equal_nan=True) if a.dtype.kind in "biu"
        else np.allclose(a, b, rtol=1e-6, atol=1e-30, equal_nan=True))


def _operand(rng: random.Random):
    while True:
        structure, dtype, view = rng.choice(A.STRUCTURES), rng.choice(DTYPES), rng.choice(VIEWS)
        seed = rng.randrange(50)
        if structure in ("vector", "unit_vector") and not A.VIEWS[view][2]:
            continue
        try:
            built = A.build(structure, dtype, A.reference(structure, dtype, seed), seed)
            return A.VIEWS[view][0](built), f"{structure}/{dtype}/{view}/s{seed}"
        except (A.Unavailable, OverflowError, ValueError, TypeError):
            continue


def _second(rng: random.Random, x):
    """The other operand: a scalar, the first operand or a piece of it, or another atlas operand
    of its shape."""
    r = rng.random()
    if r < 0.25:
        v = rng.choice(SCALARS)
        return v, repr(v)
    if r < 0.35:
        return x, "same object"
    if r < 0.45 and len(x.shape) == 2 and x.shape[0] == x.shape[1]:
        return x.T, "its .T"
    if r < 0.5:
        return x.copy(), "its copy"
    if r < 0.6 and len(x.shape) == 2:
        piece = rng.choice(["row", "col", "1x1", "vec"])
        try:
            y = {"row": lambda: x[0:1, :], "col": lambda: x[:, 0:1], "1x1": lambda: x[1:2, 1:2],
                 "vec": lambda: x[0]}[piece]()
            return y, "its " + piece
        except Exception:  # (a class without that window)
            pass
    for _ in range(40):
        y, name = _operand(rng)
        if y.shape == x.shape:
            return y, name
    return 2, "2"


def run_case(seed: int, index: int, side: int = 16) -> dict:
    """One call, with and without its output. {"outcome", "expr", "mode", "error", "known"}."""
    rng = random.Random(f"{seed}/{index}")
    result = {"seed": seed, "index": index, "outcome": "ok", "expr": "", "mode": "", "error": "", "sig": ""}

    def finding(outcome: str, sig: str, error: str) -> dict:
        result.update(outcome=outcome, sig=f"{outcome}: {sig}", error=error)
        return result

    with atlas_side(side), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x, x_name = _operand(rng)
        unary = rng.random() < 0.35
        name = rng.choice(UNARY if unary else BINARY)
        f = _function(name)
        if unary:
            args, y_name = (x,), ""
        else:
            y, y_name = _second(rng, x)
            args = (x, y)
        result["expr"] = f"{name}({x_name}{', ' + y_name if y_name else ''})"
        try:
            plain = f(*args)
        except Exception:  # (the plain call is the expression fuzz's to judge)
            result["outcome"] = "skipped"
            return result
        if not hasattr(plain, "shape") or isinstance(plain, (np.ndarray, np.generic)):
            result["outcome"] = "skipped"
            return result
        want = _export(plain)
        y_object = None if unary or not hasattr(args[1], "shape") or isinstance(args[1], np.generic) else args[1]

        def fits(o) -> bool:
            return type(plain) is type(o) and plain.dtype == o.dtype and plain.shape == o.shape

        modes = ["fresh"] + (["first"] if fits(x) else [])
        if y_object is not None and fits(y_object):
            modes.append("second")
        if not unary and name in AUGMENTED:
            modes.append("augmented")
        mode = result["mode"] = rng.choice(modes)
        x_before = _export(x)
        y_before = _export(y_object) if y_object is not None else None
        scaled = any(v in x_name for v in ("/scaled_", "/lazy_sum/", "/conj_cscale/"))
        try:
            if mode == "fresh":
                got = f(*args, out=plain.copy())
            elif mode == "first":
                got = f(*args, out=x)
            elif mode == "second":
                got = f(*args, out=y_object)
            else:
                got = AUGMENTED[name](x, args[1])
        except TypeError as e:
            if any(r in str(e) for r in REFUSALS):
                if not np.array_equal(_export(x), x_before, equal_nan=True):
                    return finding("changed", "a refused call changed a scaled operand" if scaled
                                   else "a refused call changed its operand", str(e)[:200])
                return result
            return finding("raises", f"TypeError: {str(e)[:120]}", str(e)[:300])
        except Exception as e:
            if INTERNAL in str(e):
                return finding("raises", INTERNAL, f"{type(e).__name__}: {e}")
            if not np.array_equal(_export(x), x_before, equal_nan=True):
                return finding("changed", "a raising call changed its operand", f"{type(e).__name__}: {str(e)[:200]}")
            if isinstance(e, (ValueError, OverflowError, NotImplementedError)):
                return result  # (a refusal with the operands intact)
            return finding("raises", f"{type(e).__name__}: {str(e)[:120]}", str(e)[:300])
        if not _equal(_export(got), want):
            g = _export(got)
            detail = (f"{int((~np.isclose(g.astype(complex), want.astype(complex), equal_nan=True)).sum())} of "
                      f"{g.size} elements differ" if g.shape == want.shape else f"shape {g.shape}, not {want.shape}")
            if g.dtype != want.dtype:
                detail += f"; dtype {g.dtype}, not {want.dtype}"
            bits = plain.dtype == "bool" and type(plain).__name__ == "TriangularMatrix"
            if mode in ("first", "second") and bits and name in ("less", "not_equal", "equal", "greater_equal"):
                sig = "a comparison written into its own bit operand"
            elif (mode in ("first", "augmented") and name in ("bitwise_xor", "logical_xor") and x.dtype == "bool"
                  and (y_object is None or y_name == "its 1x1")):
                sig = "bool xor with a scalar written into its operand"
            else:
                sig = f"{name} [{mode}]"
            return finding("wrong", sig, f"{type(plain).__name__} {plain.dtype}: {detail}")
        if mode == "fresh" and not np.array_equal(_export(x), x_before, equal_nan=True):
            return finding("changed", "a call into a fresh output changed its first operand", "")
        if (mode == "first" and y_object is not None and y_object is not x and not y_name.startswith("its")
                and not np.array_equal(_export(y_object), y_before, equal_nan=True)):
            return finding("changed", "a call into its first operand changed the second", "")
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--cases", type=int, default=5000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--side", type=int, default=16)
    p.add_argument("--repro", help="S/I: one case, printed")
    a = p.parse_args(argv)
    if a.repro:
        seed, index = map(int, a.repro.split("/"))
        print(run_case(seed, index, a.side))
        return 0
    outcomes: Counter = Counter()
    new: dict[str, list[dict]] = {}
    known: Counter = Counter()
    for index in range(a.cases):
        r = run_case(a.seed, index, a.side)
        outcomes[r["outcome"]] += 1
        if r["outcome"] in FINDINGS:
            if r["sig"] in KNOWN:
                known[r["sig"]] += 1
            else:
                new.setdefault(r["sig"], []).append(r)
    print(f"seed {a.seed}, side {a.side}: " + ", ".join(f"{k} {v}" for k, v in sorted(outcomes.items())))
    for sig, count in known.most_common():
        print(f"  known x{count}: {sig}")
    for sig, cases in new.items():
        print(f"  NEW x{len(cases)}: {sig}")
        for r in cases[:3]:
            print(f"      {r['expr']} [{r['mode']}] {r['error']}\n      python -m tests.fuzz.inplace --repro "
                  f"{r['seed']}/{r['index']} --side {a.side}")
    return 1 if new else 0


if __name__ == "__main__":
    sys.exit(main())
