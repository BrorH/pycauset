"""Narrow matrices against square ones: the same number of values one column wide, four columns
wide, one row high and square, each call timed beside NumPy's.

    python benchmarks/narrow.py              # the red line below; exit 3 when a case is over it
    python benchmarks/narrow.py --update     # after a speedup: drop and lower the list's entries

A shared piece that is handed one row a call is right on a square matrix and works one value at a
time on a column. No list of the engine's calls shows that, and the atlas (tests/atlas) calls its
path fast; only a time does. The cases are every element-wise, reduction, scan, shape and cast
operation of the atlas's table, the products, operands in files, and turned (transposed) operands.

A case is **slow** when it takes over 5 times NumPy's time and is over 5 times worse against NumPy
than the same call on the square matrix (a call under 0.2 ms never is). The slow cases of today are
named, with their times against NumPy, in benchmarks/narrow_known.json. The run is red (exit 3) when
a case not on the list is slow, or a listed one became twice as slow as listed, both times it was
measured. An entry that is under 1.5 times twice is reported until it leaves the list (`--update`), so
the list only shrinks.

The runners of the batch benchmark are not one machine: the same commit measured up to 3.4 times
further from NumPy on one processor than on another (NumPy's own loops are what differs). So the list
holds the highest figure of three processors (AMD EPYC 7763, Intel Xeon 6975P-C and a 2.1 GHz Xeon),
with every case over 3 times on any of them; and `--update`, which sees one machine, keeps a factor of
3.4 for the others when it lowers an entry, and drops one only under 1.5 times (5 / 3.4).

The batch benchmark (.github/workflows/batch-bench.yml) runs it and records it in benchmarks/db.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KNOWN = Path(__file__).with_name("narrow_known.json")
VALUES = 1 << 18
SHAPES = {"square": (512, 512), "one_column": (VALUES, 1), "four_columns": (VALUES // 4, 4), "one_row": (1, VALUES)}
RED, LISTED, WORSE = 5.0, 3.0, 2.0
SPREAD = 3.4  # between the processors the run lands on
LEAVES = RED / SPREAD
FIXED = 2e-4  # seconds: a call's fixed cost. 262,144 values worked one at a time take longer.
Case = tuple[Callable, Callable]  # (PyCauset's call, NumPy's)
Key = tuple[str, str]  # ("group/operation/dtype", shape)


# --- judging -----------------------------------------------------------------------------------------


def ratio(times: dict[Key, tuple[float, float]], key: Key, fixed: float = FIXED) -> float:
    """How far over the line's two measures the case is: the smaller of its time against NumPy's and
    of that against the square matrix's. A call under `fixed` is 0."""
    if key not in times or (key[0], "square") not in times:
        return 0.0
    mine, numpy = times[key]
    if mine < fixed:
        return 0.0
    square, numpy_square = times[key[0], "square"]
    return min(mine / numpy, (mine / numpy) / (square / numpy_square))


def label(key: Key) -> str:
    return f"{key[0]}/{key[1]}"


def is_red(r: float, known: float | None) -> bool:
    return r > max(RED, WORSE * (known or 0.0))


# --- the cases ---------------------------------------------------------------------------------------


def cases() -> Iterator[tuple[Key, Case]]:
    """Every case, its operands alive only while it is measured (a generator: one group at a time)."""
    sys.path.insert(0, str(ROOT))
    import pycauset as pc

    import numpy as np

    from tests.atlas import atlas as A

    pc._native._set_lazy(False)
    pc._native._set_derived_cache(False)
    warnings.simplefilter("ignore")
    np.seterr(all="ignore")
    rng = np.random.default_rng(0)

    def values(shape, dtype):
        x = rng.random(shape)
        if dtype == "bool":
            return x < 0.5
        return (x * 8 + 1).astype(dtype) if dtype.startswith("int") else (x + 0.1).astype(dtype)

    ops = [o for o in A.OPS if o.matrix and o.group not in ("linalg", "io", "product")
           and o.name not in ("kron", "outer")]
    for dtype in ("float64", "bool"):
        for shape, dims in SHAPES.items():
            a, b = values(dims, dtype), values(dims, dtype)
            x, y = pc.matrix(a), pc.matrix(b)
            for o in ops:
                yield (f"table/{o.name}/{dtype}", shape), (lambda o=o: o.run(x, y), lambda o=o: o.ref(a, b))

    for dtype in ("float64", "int64", "bool"):
        for shape, (m, n) in SHAPES.items():
            a, right = values((m, n), dtype), values((n, m if m == 1 else min(n, 512)), dtype)
            v, w, one = values((n,), dtype), values((m,), dtype), np.ones((1, 1), dtype)
            x, r, pv, pw, pone = pc.matrix(a), pc.matrix(right), pc.vector(v), pc.vector(w), pc.matrix(one)
            # (a product of bool matrices counts here; in NumPy it is a logical or)
            ca, cr, cv, cw = (z.astype(np.int64) if dtype == "bool" else z for z in (a, right, v, w))
            table: dict[str, Case] = {
                "matmul": (lambda: x @ r, lambda: ca @ cr),
                "matvec": (lambda: x @ pv, lambda: ca @ cv),
                "vecmat": (lambda: pw @ x, lambda: cw @ ca),
                "trace": (lambda: pc.trace(x), lambda: np.trace(ca)),
                "kron_one": (lambda: pc.kron(x, pone), lambda: np.kron(a, one)),
                "tensordot": (lambda: pc.tensordot(x, x, 2), lambda: np.tensordot(ca, ca, 2)),
                "diff": (lambda: pc.diff(x, axis=0), lambda: np.diff(a, axis=0)),
            }
            if m >= n:
                table["gram"] = (lambda: x.T @ x, lambda: ca.T @ ca)
            for name, case in table.items():
                yield (f"product/{name}/{dtype}", shape), case

    file_ops = {
        "add": lambda z: z + 1,
        "compare": lambda z: z > 0,
        "sum": lambda z: z.sum(),
        "sum_rows": lambda z: z.sum(axis=1),
        "sum_columns": lambda z: z.sum(axis=0),
        "flatten": lambda z: z.flatten(),
        "every_other_row": lambda z: z[::2].copy(),
        "astype_float32": lambda z: z.astype("float32"),
        "transposed_copy": lambda z: z.T.copy(),
    }
    with tempfile.TemporaryDirectory(prefix="narrow_") as folder:
        for dtype in ("float64", "bool"):
            for shape, dims in SHAPES.items():
                a = values(dims, dtype)
                x = pc.matrix(a)
                own, npy = f"{folder}/{dtype}_{shape}.pycauset", f"{folder}/{dtype}_{shape}.npy"
                scratch, scratch_npy = f"{folder}/out.pycauset", f"{folder}/out.npy"
                pc.save(x, own)
                np.save(npy, a)
                f, g = pc.load(own), np.load(npy, mmap_mode="r")
                table = {
                    "save": (lambda: pc.save(x, scratch), lambda: np.save(scratch_npy, a)),
                    "load": (lambda: pc.load(own).copy(), lambda: np.load(npy)),
                    "save_npy": (lambda: pc.save_npy(x, scratch_npy), lambda: np.save(scratch_npy, a)),
                    "load_npy": (lambda: pc.load_npy(npy), lambda: np.load(npy)),
                }
                table |= {n: (lambda h=h, z=f: h(z), lambda h=h, z=g: h(z)) for n, h in file_ops.items()}
                for name, case in table.items():
                    yield (f"file/{name}/{dtype}", shape), case
                del table, case, f, g  # (Windows: no file is deleted while it is mapped)

    # The one-input steps and reductions on a turned matrix (its shape here is its storage's), in memory and from a
    # file: one stored row of it holds one to four values, or all of them.
    turned = {
        "copy": lambda z: z.T.copy(),
        "add": lambda z: z.T + 1,
        "add_itself": lambda z: z.T + z.T,
        "sqrt": lambda z: np.sqrt(z.T) if isinstance(z, np.ndarray) else pc.sqrt(z.T),
        "astype_float32": lambda z: z.T.astype("float32"),
        "sum_rows": lambda z: z.T.sum(axis=1),
        "sum_columns": lambda z: z.T.sum(axis=0),
    }
    with tempfile.TemporaryDirectory(prefix="narrow_") as folder:
        for dtype in ("float64", "int8", "bool"):
            for shape, dims in SHAPES.items():
                a = values(dims, dtype)
                x = pc.matrix(a)
                own, npy = f"{folder}/{dtype}_{shape}.pycauset", f"{folder}/{dtype}_{shape}.npy"
                pc.save(x, own)
                np.save(npy, a)
                f, g = pc.load(own), np.load(npy, mmap_mode="r")
                for where, z, ref in (("memory", x, a), ("file", f, g)):
                    for name, h in turned.items():
                        case = lambda h=h, z=z: h(z), lambda h=h, z=ref: h(z)
                        yield (f"turned_{where}/{name}/{dtype}", shape), case
                del case, f, g, z, ref  # (Windows: no file is deleted while it is mapped)


def fastest(call: Callable) -> float:
    best, start = float("inf"), time.perf_counter()
    for i in range(40):
        t = time.perf_counter()
        call()
        now = time.perf_counter()
        best = min(best, now - t)
        if (i >= 2 and now - start > 0.02) or now - start > 1:
            break
    return best


def measure(only: set[Key] | None = None) -> tuple[dict[Key, tuple[float, float]], list[str]]:
    """(PyCauset's and NumPy's fastest time of each case, the cases NumPy runs and PyCauset does not)."""
    times, broken = {}, []
    for key, (mine, numpy) in cases():
        if only is not None and key not in only:
            continue
        try:
            reference = fastest(numpy)
        except Exception:  # not defined for this dtype or shape in NumPy either
            continue
        try:
            times[key] = fastest(mine), reference
        except Exception as e:
            broken.append(f"{label(key)}: {type(e).__name__}: {str(e)[:120]}")
    return times, broken


def main() -> int:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import benchdb

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--update", action="store_true", help="drop and lower the entries of the list (never adds one)")
    ap.add_argument("--start-list", metavar="FILE", help="write every case over 3 times on this machine to FILE")
    benchdb.add_arguments(ap)
    args = ap.parse_args()
    known: dict[str, float] = json.loads(KNOWN.read_text())["cases"] if KNOWN.exists() else {}

    times, broken = measure()
    ratios = {key: ratio(times, key) for key in times if key[1] != "square"}
    red = {k for k, r in ratios.items() if is_red(r, known.get(label(k)))}
    left = {k for k in ratios if label(k) in known and ratio(times, k, 0) < LEAVES}  # (a short call too)
    if red | left:  # measured again: a busy neighbour slows a call, never twice in the same place
        again, _ = measure({(k[0], s) for k in red | left for s in (k[1], "square")})
        second = {k: ratio(again, k) for k in red | left if k in again}
        red = {k for k in red if is_red(second.get(k, 0.0), known.get(label(k)))}
        left = {k for k in left if k in again and ratio(again, k, 0) < LEAVES}

    rec = benchdb.Run("narrow", args, settings={"values": VALUES})
    for (name, shape), (mine, numpy) in times.items():
        for impl, t in (("pycauset", mine), ("numpy", numpy)):
            rec.add(name, t, group=name.split("/")[0], params={"impl": impl, "shape": shape})
    rec.save()

    over = {s: sum(1 for k, r in ratios.items() if k[1] == s and r > RED) for s in SHAPES if s != "square"}
    print(f"{len(times)} cases of {VALUES:,} values. Over {RED:g} times NumPy and the square: "
          + ", ".join(f"{s} {n}" for s, n in over.items()) + f". On the list: {len(known)}.\n")
    if red:
        print("| slow: not listed, or twice its entry | PyCauset ms | NumPy ms | times over | listed |")
        print("|---|---|---|---|---|")
        for k in sorted(red, key=lambda k: -ratios[k]):
            print(f"| {label(k)} | {times[k][0] * 1e3:.2f} | {times[k][1] * 1e3:.2f} | {ratios[k]:.1f}x | "
                  f"{known.get(label(k), '')} |")
    gone = sorted(label(k) for k in left)
    stale = sorted(set(known) - {label(k) for k in times})
    if gone:
        print(f"\n{len(gone)} entries are fast on this machine. If a change made them so, take them off the list "
              f"(--update): {', '.join(gone)}")
    if stale:
        print(f"\n{len(stale)} entries name no case that runs: {', '.join(stale)}")
    if broken:
        print(f"\n{len(broken)} cases NumPy runs and PyCauset refuses:\n" + "\n".join(broken))
    if args.start_list:
        write_list(Path(args.start_list), {label(k): r for k, r in ratios.items() if r > LISTED})
    if args.update:
        now = {label(k): max(LISTED, ratio(times, k, 0) * SPREAD) for k in ratios}
        write_list(KNOWN, {n: min(was, now[n]) for n, was in known.items() if n not in gone and n not in stale})
    return 3 if red else 0


def write_list(path: Path, entries: dict[str, float]) -> None:
    about = ("The narrow cases that are slow today, and how many times over the line's measure (benchmarks/narrow.py). "
             "Only shrinks: a case leaves with the change that makes it fast (--update).")
    path.write_text(json.dumps({"_about": about, "cases": {k: round(r, 1) for k, r in sorted(entries.items())}},
                               indent=1) + "\n")


if __name__ == "__main__":
    sys.exit(main())
