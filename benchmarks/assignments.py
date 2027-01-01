"""Assignments into a dense matrix (`A[key] = value`), the in-place operators and `out=` against NumPy's: every kind of
selection (a slice, a step, a list, a permutation, a row, a column, a mask), a value or a matrix written, into a matrix,
its transpose and one whose storage another object shares.

    python benchmarks/assignments.py --n 32 500 4000
    python benchmarks/assignments.py --n 4000 --dtypes float64 --only mask
"""
from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

import pycauset as pc

import numpy as np  # noqa: E402 (after pycauset)
from benchdb import Run, add_arguments


def _time(fn, budget: float) -> list[float]:
    fn()
    out, end = [], time.perf_counter() + budget
    while time.perf_counter() < end or len(out) < 5:
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return out[:400]


def _cases(x: np.ndarray, rng) -> list[tuple[str, object, object]]:
    """(name, key, value): the value an array of the key's shape, or one element."""
    n = x.shape[0]
    half, step = slice(None, n // 2), slice(None, None, 2)
    order = rng.permutation(n)
    some, mask, one = np.sort(order[: n // 2]), rng.random((n, n)) < 0.5, x[0, 0].item()
    return [
        ("M[...] = c", ..., one), ("M[...] = V", ..., x),
        ("M[a:b, c:d] = c", (half, half), one), ("M[a:b, c:d] = V", (half, half), x[half, half]),
        ("M[::2, ::2] = c", (step, step), one), ("M[::2, ::2] = V", (step, step), x[step, step]),
        ("M[rows] = c", some, one), ("M[:, cols] = V", (slice(None), some), x[:, some]), ("M[order] = V", order, x),
        ("M[i] = c", 1, one), ("M[:, j] = v", (slice(None), 1), x[0].copy()),
        ("M[i, :] = v", (1, slice(None)), x[0].copy()),
        ("M[i, j] = c", (2, 3), one), ("M[mask] = c", mask, one), ("M[mask] = v", mask, x[mask]),
        ("M[rows, cols] = c", (some, some), one),
    ]


def _short_rows(rec: Run, budget: float) -> None:
    """Matrices of very short rows written whole into a new file, in explicit writes (the route past the memory)."""
    native = pc._native
    reads, placed = native._explicit_reads(), native._set_thread_placement(-1)
    for shape, dt in (((4_000_000, 1), "float64"), ((1, 4_000_000), "float64"), ((1_000_000, 4), "float64"),
                      ((4_000_000, 3), "bool"), ((1_000_000, 40), "int8")):
        x = np.ones(shape, dt)
        native._set_explicit_writes(2), native._set_explicit_reads(1, 0)
        native._set_thread_placement(0)  # (every new storage a file)
        try:
            v, out, end = pc.matrix(x), [], time.perf_counter() + 10 * budget
            while time.perf_counter() < end or len(out) < 5:
                m = pc.matrix(x)
                held = m.T  # (shared: the whole write goes to a new storage)
                t0 = time.perf_counter()
                m[...] = v
                out.append(time.perf_counter() - t0)
                del held
        finally:
            native._set_explicit_writes(1), native._set_explicit_reads(*reads)
            native._set_thread_placement(placed)
        rec.add("M[...] = V", out, group="assignment", impl="pycauset",
                params={"shape": list(shape), "dtype": dt, "target": "a new file, explicit writes"})
        print(f"{shape} {dt} explicit M[...] = V: {1e3 * min(out):.1f} ms")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, nargs="*", default=[32, 500, 4000])
    ap.add_argument("--dtypes", nargs="*", default=["float64", "int8", "bool"])
    ap.add_argument("--only", default="", help="the cases whose name holds this")
    ap.add_argument("--budget", type=float, default=0.1, help="seconds a case")
    ap.add_argument("--short-rows", action="store_true", help="only: matrices of very short rows into a file")
    ap.add_argument("--commit", default="", help="the commit of a build that lies outside a checkout")
    add_arguments(ap)
    args = ap.parse_args()
    package = Path(pc.__file__).resolve().parents[1]  # (an older build on PYTHONPATH: its commit is the one measured)
    head = ["git", "-C", str(package), "rev-parse", "--short=8", "HEAD"]
    rev = args.commit or subprocess.run(head, capture_output=True, text=True).stdout.strip()
    rec = Run("assignments", args, settings={"threads": pc.get_num_threads(), "measured_commit": rev or "unknown"})
    if args.short_rows:
        _short_rows(rec, args.budget)
    for n in () if args.short_rows else args.n:
        for dt in args.dtypes:
            rng = np.random.default_rng(0)
            x = rng.random((n, n)) < 0.5 if dt == "bool" else (rng.random((n, n)) * 100).astype(dt)

            def run(name, target, ours, theirs, n=n, dt=dt):
                if args.only not in name:
                    return
                params = {"n": n, "dtype": dt, "target": target}
                tp, tn = _time(ours, args.budget), _time(theirs, args.budget)
                rec.add(name, tp, group="assignment", params=params, impl="pycauset")
                rec.add(name, tn, group="assignment", params=params, impl="numpy")
                print(f"n={n} {dt} {target} {name}: {1e6 * min(tp):.1f} us, NumPy {1e6 * min(tn):.1f} us")

            for name, key, value in _cases(x, rng):
                v = pc.matrix(value) if isinstance(value, np.ndarray) and value.ndim == 2 else value
                for target in ("matrix", "transpose"):
                    m, a = (pc.matrix(x), x.copy()) if target == "matrix" else (pc.matrix(x).T, x.copy().T)
                    run(name, target, lambda m=m, v=v, key=key: m.__setitem__(key, v),
                        lambda a=a, value=value, key=key: a.__setitem__(key, value))
            m, V, a = pc.matrix(x), pc.matrix(x), x.copy()

            def ours(value, m=m):
                held = m.T  # (its storage is shared: the write goes to one of its own)
                m[...] = value
                return held

            for name, value, theirs in (("M[...] = c", x[0, 0].item(), x[0, 0].item()), ("M[...] = V", V, x)):
                run(name, "shared", lambda value=value: ours(value), lambda theirs=theirs: a.__setitem__(..., theirs))
            if dt.startswith("float"):  # (a sum of small integers may take a wider dtype: `out` refuses it)
                m, V, out = pc.matrix(x), pc.matrix(x), pc.matrix(x)
                a, o = x.copy(), x.copy()
                run("M += V", "matrix", lambda: m.__iadd__(V), lambda: a.__iadd__(x))
                run("add(M, V, out=O)", "matrix", lambda: pc.add(m, V, out=out), lambda: np.add(a, x, out=o))
    path = rec.save()
    if path:
        print(f"recorded: {path}")


if __name__ == "__main__":
    main()
