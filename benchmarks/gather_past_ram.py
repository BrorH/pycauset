"""Gathers past the memory: A[p] (selected rows), A[:, p] (selected columns) and A.T[p] (a
transposed source's tiles) of a float64 n x n matrix in a file, p a permutation (Gather.cpp,
grid_dense; written through io::write_rows), and S[p], S[:, p] of a symmetric one (read in the
access planner's pieces, its rows in any order through the shared writer: pieces_into, W2). Past
the memory each stripe is one explicit write. The bool gathers (`bool_*`): flatten, flip, the
mask B[B] and one row (`line`; of a transposed bit matrix a stored column) of a bool symmetric
matrix (a byte an element, --bool-n; the planner's pieces) and of a transposed bit matrix
(--bits-n; 64 x 64 bit blocks), their bits through the one bit sink. The closure rows (`bool_closure_*`):
flatten, flip, nonzero and the mask X[X != 0] of the int8 closure C + C.T of a causal matrix C
(--closure-n; its lower half from C^T's bits, written out once: Gather.cpp's RowSource), passes
over C's bits.

    python benchmarks/gather_past_ram.py --n 20000 --mem-limit 2G --dir /tmp/gather
    python benchmarks/gather_past_ram.py --ops bool_sym_flatten bool_bits_flip --keep /tmp/k --mem-limit 2G --dir /tmp/g

One row per operation, as benchmarks/massive.py's (its measuring and memory-limit helpers): wall
time, peak private memory growth, bytes of new files, bytes read and written, passes (read over
the operand's bytes). Each row checks 16 random rows of its result against the operand's.
Every run is recorded in the benchmark database (BENCHMARKS.md, "The database").
"""

from __future__ import annotations

import argparse
import gc
import os
import shutil
import sys
import warnings
from pathlib import Path

OPS = ["rows", "cols", "transposed", "sym_rows", "sym_cols"]
BOOL_OPS = [f"bool_{src}_{op}" for src in ("sym", "bits") for op in ("flatten", "flip", "mask", "line")] + \
    [f"bool_closure_{op}" for op in ("flatten", "flip", "nonzero", "mask")]


def main() -> int:
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    from benchdb import Run, add_arguments
    from massive import Measure, _parse_bytes, _relaunch_limited, gb

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20_000)
    ap.add_argument("--ops", nargs="*", default=OPS, help=f"of {' '.join(OPS + BOOL_OPS)}")
    ap.add_argument("--bool-n", type=int, default=80_000, help="the bool symmetric operand's side")
    ap.add_argument("--bits-n", type=int, default=150_000, help="the transposed bit matrix's side")
    ap.add_argument("--closure-n", type=int, default=60_000, help="the causal matrix's side under C + C.T")
    ap.add_argument("--keep", help="the bool operands saved here once and loaded after (build them unlimited: "
                                   "panel writes of a bit matrix past the memory are slow)")
    ap.add_argument("--mem-limit", help="run inside a memory cgroup (2G, 512M)")
    ap.add_argument("--engine-limit", help="pc.set_memory_limit (Windows, no cgroup): 24G")
    ap.add_argument("--dir", required=True, help="backing directory for the memory-mapped files")
    add_arguments(ap)
    a = ap.parse_args()
    if unknown := set(a.ops) - set(OPS) - set(BOOL_OPS):
        ap.error(f"unknown operations: {sorted(unknown)}")
    limit = _parse_bytes(a.mem_limit) if a.mem_limit else None
    if limit and os.environ.get("PYCAUSET_MASSIVE_CHILD") is None:
        status = _relaunch_limited(limit)
        if status is not None:
            return status
        print("[gather_past_ram] no memory limit could be set: running unlimited", file=sys.stderr)
        limit = None
    if os.environ.get("PYCAUSET_MASSIVE_CHILD"):
        limit = int(os.environ["PYCAUSET_MASSIVE_CHILD"])
    if procs := os.environ.get("PYCAUSET_MASSIVE_CGROUP"):
        Path(procs).write_text(str(os.getpid()))  # before pycauset reads its memory budget

    import pycauset as pc  # noqa: I001 (before NumPy)
    import numpy as np
    import psutil

    warnings.simplefilter("ignore")
    pc._native._set_derived_cache(False)
    if a.engine_limit:
        pc.set_memory_limit(_parse_bytes(a.engine_limit))
    Measure._native = pc._native
    proc = psutil.Process()
    n = a.n
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    pc.set_backing_dir(d)
    vm = psutil.virtual_memory()
    rec = Run("gather_past_ram", a, settings={"n": n, "memory_limit_bytes": limit, "ram_bytes": vm.total,
                                              "engine_limit": a.engine_limit, "bool_n": a.bool_n,
                                              "bits_n": a.bits_n, "closure_n": a.closure_n})
    print(f"n = {n:,}: {gb(8 * n * n)} GB a matrix; job memory limit {gb(limit) if limit else 'none'} GB, "
          f"RAM {gb(vm.total)} GB; {d} ({gb(shutil.disk_usage(d).free)} GB free)")
    print(f"{'operation':<12} {'seconds':>9} {'private GB':>11} {'files GB':>9} {'read GB':>9} "
          f"{'written GB':>11} {'passes':>7}  check")
    DB = 8 * n * n

    # The operand, panel by panel: (i, j) -> a hash of (i, j) (no n x n NumPy array).
    panel = max(1, (64 << 20) // (8 * n))
    cols = np.arange(n, dtype=np.uint64)

    def noise(rows, c=cols):
        h = ((rows[:, None] * np.uint64(n) + c) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)
        return h.astype(np.float64) / float(1 << 24) - 0.5

    if not set(a.ops) - set(BOOL_OPS):
        return bool_gathers(pc, np, a, rec, proc, Measure, gb)
    A = pc.zeros((n, n), dtype=pc.float64)
    for r0 in range(0, n, panel):
        A[r0:min(n, r0 + panel), :] = noise(np.arange(r0, min(n, r0 + panel), dtype=np.uint64))
    p = np.random.default_rng(2026).permutation(n)

    def sym(rows, c=cols):  # (i, j) -> the hash of (min, max): a symmetric operand
        lo, hi = np.minimum(rows[:, None], c), np.maximum(rows[:, None], c)
        h = ((lo * np.uint64(n) + hi) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)
        return h.astype(np.float64) / float(1 << 24) - 0.5

    S = None
    if {"sym_rows", "sym_cols"} & set(a.ops):  # (a symmetric file of n (n + 1) / 2 values, from a dense one)
        D = pc.zeros((n, n), dtype=pc.float64)
        for r0 in range(0, n, panel):
            D[r0:min(n, r0 + panel), :] = sym(np.arange(r0, min(n, r0 + panel), dtype=np.uint64))
        S = pc.symmetric(D)
        del D
    probe = np.random.default_rng(7).choice(n, 16, replace=False)
    expect = {
        "rows": lambda i: noise(np.array([p[i]], dtype=np.uint64))[0],
        "cols": lambda i: noise(np.array([i], dtype=np.uint64))[0][p],
        "transposed": lambda i: noise(cols, np.uint64(p[i]))[:, 0],  # (column p[i]: no n x n array)
        "sym_rows": lambda i: sym(np.array([p[i]], dtype=np.uint64))[0],
        "sym_cols": lambda i: sym(np.array([i], dtype=np.uint64))[0][p],
    }
    calls = {"rows": lambda: A[p], "cols": lambda: A[:, p], "transposed": lambda: A.T[p],
             "sym_rows": lambda: S[p], "sym_cols": lambda: S[:, p]}
    for name in a.ops:
        gc.collect()
        with Measure(proc) as m:
            r = calls[name]()
        bad = sum(not np.array_equal(np.asarray(r[int(i)]), expect[name](int(i))) for i in probe)
        result = "ok (16 rows)" if bad == 0 else f"WRONG: {bad} of 16 rows"
        passes = m.read / DB
        print(f"{name:<12} {m.seconds:9.2f} {gb(m.private):>11} {gb(m.files):>9} {gb(m.read):>9} "
              f"{gb(m.written):>11} {passes:7.2f}  {result}", flush=True)
        rec.add(name, m.seconds, group="gather", params={"n": n}, peak_private_bytes=m.private, files_bytes=m.files,
                read_bytes=m.read, written_bytes=m.written, passes=round(passes, 3), result=result)
        del r
        rec.save()  # (after each row: a later one may be killed)
    return 0


def bool_gathers(pc, np, a, rec, proc, Measure, gb) -> int:
    """The bool rows: operands built panel by panel from a hash of (min(i, j), max(i, j)) (no n x n
    NumPy array), each result's 16 random rows checked against the hash's."""
    def bits_of(rows, n, c0=0):
        c = np.arange(c0, n, dtype=np.uint64)
        lo, hi = np.minimum(rows[:, None], c), np.maximum(rows[:, None], c)
        return (((lo * np.uint64(n) + hi) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(63)).astype(bool)

    ops = [o for o in a.ops if o in BOOL_OPS]
    rng = np.random.default_rng(7)
    for src in ("sym", "bits", "closure"):
        mine = [o for o in ops if o.startswith(f"bool_{src}_")]
        if not mine:
            continue
        n = {"sym": a.bool_n, "bits": a.bits_n, "closure": a.closure_n}[src]
        panel = max(1, (64 << 20) // n)
        kept = Path(a.keep) / f"bool_{src}_{n}.pycauset" if a.keep else None
        if kept and kept.exists():
            X = pc.load(kept)
        elif src == "sym":  # (the upper rows; their mirror is the class's)
            X = pc.SymmetricMatrix(n, dtype="bool")
            for r0 in range(0, n, panel):
                r1 = min(n, r0 + panel)
                X[r0:r1, r0:] = bits_of(np.arange(r0, r1, dtype=np.uint64), n, r0)
        elif src == "closure":  # (C's strict upper rows: C + C.T is the hash off the diagonal)
            X = pc.TriangularMatrix(n, dtype="bool", has_diagonal=False)
            for r0 in range(0, n, panel):
                r1 = min(n, r0 + panel)
                X[r0:r1, r0 + 1:] = np.triu(bits_of(np.arange(r0, r1, dtype=np.uint64), n, r0 + 1))
        else:  # (a bit matrix, read through its transpose)
            B = pc.zeros((n, n), dtype="bool")
            for r0 in range(0, n, panel):
                r1 = min(n, r0 + panel)
                B[r0:r1, :] = bits_of(np.arange(r0, r1, dtype=np.uint64), n) ^ (np.arange(r0, r1)[:, None] % 3 == 0)
            X = B
        if kept and not kept.exists():
            pc.save(X, kept)
        stored = {"sym": n * (n + 1) // 2, "bits": n * n // 8, "closure": n * n // 16}[src]
        if src == "bits":
            X = X.T
        if src == "closure":
            X = X + X.T
        probe = rng.choice(n, 16, replace=False)
        # (X's rows from the hash: a row of either read past the memory is a page of every stored row)
        rows = {int(i): bits_of(np.array([i], dtype=np.uint64), n)[0] ^ (src == "bits") * (np.arange(n) % 3 == 0)
                for i in probe}
        if src == "closure":
            for i in probe:
                rows[int(i)][int(i)] = False
        print(f"bool {src}: n = {n:,}, {gb(stored)} GB stored")
        for name in mine:
            op = name.rsplit("_", 1)[1]
            gc.collect()
            with Measure(proc) as m:
                r = {"flatten": lambda m: m.flatten(), "flip": pc.flip,
                     "mask": (lambda m: m[m != 0]) if src == "closure" else (lambda m: m[m]),
                     "nonzero": pc.flatnonzero,
                     "line": lambda m: m[int(probe[0])]}[op](X)
            if op == "flatten":
                bad = sum(not np.array_equal(np.asarray(r[int(i) * n:(int(i) + 1) * n]), rows[int(i)]) for i in probe)
            elif op == "line":  # (a row of X: of C.T a stored column)
                bad = int(not np.array_equal(np.asarray(r), rows[int(probe[0])]))
            elif op == "flip":
                bad = sum(not np.array_equal(np.asarray(r[n - 1 - int(i)]), rows[int(i)][::-1]) for i in probe)
            elif op == "nonzero":  # (the flat positions of row probe[0]'s set cells)
                i = int(probe[0])
                f = np.asarray(r)
                got = f[(f >= i * n) & (f < (i + 1) * n)] - i * n
                bad = int(not np.array_equal(got, np.flatnonzero(rows[i])))
            else:
                bad = int(len(r) != int(pc.count_nonzero(X))) + int(not np.asarray(r[: 1 << 20]).all())
            result = "ok (16 rows)" if bad == 0 else f"WRONG: {bad}"
            passes = m.read / stored
            print(f"{name:<18} {m.seconds:9.2f} {gb(m.private):>11} {gb(m.files):>9} {gb(m.read):>9} "
                  f"{gb(m.written):>11} {passes:7.2f}  {result}", flush=True)
            rec.add(name, m.seconds, group="gather", params={"n": n}, peak_private_bytes=m.private, files_bytes=m.files,
                    read_bytes=m.read, written_bytes=m.written, passes=round(passes, 3), result=result)
            del r
            rec.save()
        del X
    return 0


if __name__ == "__main__":
    sys.exit(main())
