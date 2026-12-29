"""The read gate: how many times each operation reads its operands' storage (design:
documentation/dev/design/ACCESS_PLANNER.md §2).

    python -m tests.atlas.reads [op ...] [--dtypes d,d] [--structures s,s] [--views v,v] [--shard k/N]
    python -m tests.atlas.reads --merge      # the shards' rows into READS.md
    python -m tests.atlas.reads ... --against SNAPSHOT  # fail only on cells worse than SNAPSHOT (CI)
    python -m tests.atlas.reads ... --threads N         # the engine's threads (default 1, see below)
    python -m tests.atlas.reads ... --plus 37 --out DIR # every side + 37 (CI: no row a whole number of pages)

Every O(n^2) operation x structure x dtype x view of the atlas (the timing pass's views: plain,
T, scaled_float, conj) runs on operands of 2-16 MB in RAM under the engine's read gate
(core/ReadGate.hpp): the operands' pages are taken away, a fault gives one back, and only
WINDOW of them (1/8, at least 256 pages) are given back at a time. A pass in stored order
reads each page about once; a walk across the stored order (a logical row of a transposed or
packed storage read down its stored columns, the class of bug catalog 470-602) reads the same
pages again for every line. So `reads` (pages read / pages stored) is the pass count past the
memory, measured in seconds instead of a balloon run.

A cell passes at reads <= MAX_READS (1.5: FINISH_R2_WEEK.md's scorecard rule); up to FAIL_READS
it is listed as `twice` (below); past that, a cell within a budget (KNOWN or RULES: allowed reads
and a reason) is `budget`, listed with its reason in READS.md, and fails the --against check only
where the snapshot had it `ok`. Writes
documentation/dev/atlas/READS.md (the failing cells) and reads.json. Exit status 1 when a cell
reads more than FAIL_READS; a shard (`--shard`) exits 0, its merge decides. With `--against` a
committed snapshot (reads.json.gz), the exit status is 1 only for a cell whose outcome got worse
than the snapshot's (`ok` there, or new, and past FAIL_READS now; `regressions` says why a smaller
step does not count) or a cell the snapshot measured and this run could not (`unmeasured`: an
operand in a mapped file, under memory pressure; run nothing beside the gate): CI's gate, while the
access planner removes the known cells (ACCESS_PLANNER.md §4). Linux and Windows.

Threads: one by default (`--threads N`). Thread count and load move the counts: tasks walking the
stored order side by side share the window. Dense axis reductions across the stored order
(argmin_axis0 float64: 1.35 reads on 1 thread, 1.9 on 4, 4.7 on the 20 of an i9-10850K) read more
with more threads; the bit blocks of a transposed bool read (bit_words.transposed: 8 on 1 thread,
2 on 4, 1.0 on 20) read less, and more again when shards share the cores (min_axis0 of a bool
triangle: 2.0 alone on 4 threads, 8.0 beside three other processes). On one thread nearly every
count repeats from run to run, so a snapshot compares (the few that vary:
`regressions`). Compare runs on the same thread count, with no other suite beside them.

Sizes: every line across the stored order touches more pages than the window holds (one page or
more of each of 1,024-4,096 stored rows, against 256-512 pages): bits and 1 byte n = 4,096,
2 bytes 2,896, 4 bytes 2,048, 8 bytes 1,448, 16 bytes 1,024. Not seen: the OS's read-around
(a fault past the memory reads 128 KB around it, catalog 551) and the result's writes.
"""
from __future__ import annotations

import gzip
import json
import os
import sys
import tempfile
import time
import warnings
import zlib

import pycauset as pc  # before NumPy

import numpy as np  # noqa: E402 (after pycauset)

from tests.atlas import atlas as A  # noqa: E402
from tests.atlas import timing as T  # noqa: E402

T._OPERANDS_MAX = 2  # (operands of up to 64 MB, their NumPy references up to 1 GB)

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "documentation", "dev", "atlas")
WINDOW = 1 / 8  # of the stored pages given back at a time (2 MB of a 16 MB operand; at least 256)
CAP = 16  # reads after which a cell stops being counted (it fails either way)
MAX_READS = 1.5
# Between MAX_READS and FAIL_READS a cell is listed, not failed: a mirror tile's 512-element runs
# straddle two pages of a stored row, and at these sizes a band's pages (2 per stored row) do not
# fit the window, so its neighbour band reads the shared page again (A.T.copy() 2.06 here, 1.1
# passes at 17 GB where the band fits the cache; catalog 589). The planner's tiles on page
# boundaries remove the class (ACCESS_PLANNER.md §3).
FAIL_READS = 2.5
VIEWS = ("plain", "T", "scaled_float", "conj")
# One dtype per element size and per kernel route (bits, the integer, half, float and complex
# readers); the gate is about storage order, which the remaining dtypes share with these.
DTYPES = ("bool", "int8", "float16", "int32", "float32", "int64", "float64", "complex128")
SIDE = {"bool": 4096, 1: 4096, 2: 2896, 4: 2048, 8: 1448, 16: 1024}
ELEMENT = {"bool": "bool", "int8": 1, "uint8": 1, "int16": 2, "uint16": 2, "float16": 2, "int32": 4,
           "uint32": 4, "float32": 4, "int64": 8, "uint64": 8, "float64": 8,
           "complex64": 8, "complex128": 16}
# (op, structure, view[, dtype]) -> (allowed reads, reason): a documented budget (ACCESS_PLANNER.md
# §4, "Known budgets"), dtype-specific entries first; RULES below covers whole groups. The planner's
# work removes entries, it never adds one without a reason. The counts are the full gate's on one thread
# (a cell alone, after fewer other cells, reads less: the bool triangles' x @ (s T) 2.8).
_CLOSURE = (6.0, "int C + C^T times a bool vector: the closure's extremes (the product's dtype), then C x and "
                 "C^T x by popcounts, two bit passes; the one-pass closure_product sums doubles, several "
                 "times slower in RAM")
_SCALED_BITS = (5.0, "x @ (s T) of bits: the exact product's lanes of a float x scattered over T's rows "
                     "(order::product, transposed)")
KNOWN: dict[tuple, tuple[float, str]] = {
    **{(op, "c_plus_ct", view, "bool"): _CLOSURE for op in ("matvec", "vecmat") for view in ("plain", "T")},
    **{("vecmat", s, "scaled_float", "bool"): _SCALED_BITS for s in ("causal", "triangular", "strict_triangular")},
}
# The running sums (STREAM_FAMILY.md) read a symmetric-family operand's rows in bulk, its lower part a run of
# each stored row a band (2.3-6.8 here: 1-byte runs share a page between 8 bands), and the C-order
# flattening of a transposed operand by mirror tiles of its logical rows (2-16: no stored-order
# traversal keeps NumPy's sequential order of a float line). The access planner's tiles on page
# boundaries are the fix of both classes (ACCESS_PLANNER.md §3); until then these budgets.
for _op in ("cumsum", "cumprod", "nancumsum", "nancumprod"):
    for _ax in ("", "_axis0", "_axis1"):
        for _st in ("symmetric", "antisymmetric", "hermitian", "skew_hermitian"):
            for _v in ("plain", "T", "scaled_float", "conj"):
                KNOWN[(_op + _ax, _st, _v)] = (16.0 if _st == "symmetric" else 8.0,  # (7.5 at odd sides)
                                               "scan: a packed kind's rows in bulk (ACCESS_PLANNER.md §3)")
    for _st in ("dense", "triangular", "strict_triangular", "causal"):
        KNOWN[(_op, _st, "T")] = (16.0, "scan: the flattening of a transpose is not in stored order")
# Budgets by rule: (test of a cell, allowed reads, reason), the first that holds. Each is a route
# chosen for RAM speed where the storage cannot page, gated at the size where it can
# (ACCESS_PLANNER.md "Budgets").
MIRRORED = ("symmetric", "antisymmetric", "hermitian", "skew_hermitian")
RULES: list[tuple] = [
    (lambda c, out: c.op == "tensordot_crossed", CAP,
     "sum(x * y.T): the zip family's crossed pair (one operand read across its stored order), 3.2-16 "
     "reads; x * y.T alone reads the same (ACCESS_PLANNER.md, \"Known budgets: the crossed pair\")"),
    (lambda c, out: c.op.startswith("norm3_axis"), CAP,
     "norm(x, p, axis) of a generic p: AbsPower's term needs p, and the family's lanes are static "
     "(no parameter), so its columns are read by the transposed tiles (ACCESS_PLANNER.md, as above)"),
    (lambda c, out: c.structure in MIRRORED and c.dtype != "bool" and "_axis" in c.op
     and not c.op.startswith("count_nonzero"), CAP,
     "symmetric family, a line reduction below n = 6,144 (StreamFamily.hpp kMirroredRows; sums and "
     "counts read the stored rows at every size): whole logical rows, 1.2-2.7x faster in RAM than the stored "
     "rows' pass, and at most 302 MB stored, in RAM (a file takes the stored rows at every size). "
     "From 6,144, and for files: tests/engine/test_reduce_mirrored_reads.py"),
    (lambda c, out: ELEMENT[c.dtype] == 1 and _wider(out, c.dtype) and "_axis" not in c.op
     and (c.structure in MIRRORED or c.view == "T"), lambda c, out: _ram_bands(c, out) + 0.5,
     "1-byte values read across their stored order into a wider result, in RAM: bands of rows that hold at "
     "most 64 MB of the result (math/Access.hpp bands; RAM's route left as it was), each band's run of a "
     "stored row under a page, so each band reads every page (the budget is the band count, + 0.5 for the "
     "pages two bands share: 2-3 bands into float64, 4-5 into complex128). "
     "A file's bands are as tall as the runs ask: tests/engine/test_file_bands.py"),
    (lambda c, out: c.structure in ("dense", "triangular", "strict_triangular") and c.dtype != "bool"
     and c.op.split("_axis")[0] in ("argmax", "argmin", "var", "std", "prod")
     and (c.op.endswith("_axis0") and c.view != "T" or c.op.endswith("_axis1") and c.view == "T"), CAP,
     "a line reduction down the stored columns without lanes, in RAM (StreamFamily.hpp column_totals): parts "
     "of a block of rows by a 64-column panel, several panels a page, so each panel's part reads the "
     "block's pages again. Blocks of a tile's rows read them once but argmax(A, axis=0) of float32 at "
     "n = 4000 took 1.8x its time (benchmarks/db run 20261222T102137Z, argF0). A file reads the same "
     "split in parts 8-32 KB of a row wide: tests/engine/test_reduce_placement_bits.py"),
]


def _ram_bands(c, out: str) -> int:
    """The bands of an in-RAM read across the stored order into a result of dtype `out` at the cell's
    side: math/Access.hpp bands (rows of at most 64 MB of the result, at least kTile = 512, at most
    kRunBytes / element size)."""
    n = side(c.dtype)
    rows = max(512, min(max(512, (32 << 10) // ELEMENT[c.dtype]), (64 << 20) // (n * ELEMENT[out]), n))
    return -(-n // rows)


def _wider(out: str, dtype: str) -> bool:
    """Whether a result of dtype `out` has wider values than `dtype` (a same-width result's bands
    hold runs of a page or more: it reads once, so no budget may hide it)."""
    w, v = ELEMENT.get(out), ELEMENT.get(dtype)
    return isinstance(w, int) and isinstance(v, int) and w > v


def budget(c, out: str = "") -> tuple[float, str]:
    """A cell's allowed reads and the reason (MAX_READS and none for most); `out`: the result's dtype."""
    for key in ((c.op, c.structure, c.view, c.dtype), (c.op, c.structure, c.view)):  # (dtype-specific first)
        if key in KNOWN:
            return KNOWN[key]
    for test, allowed, why in RULES:
        if test(c, out):
            return (allowed(c, out) if callable(allowed) else allowed), why
    return MAX_READS, ""


def side(dtype: str) -> int:
    return SIDE[ELEMENT[dtype]]


def _bases(arity: int):
    """The stored operands behind the cell's views: the newest entries of the timing cache."""
    return [m for m, _ in list(T._OPERANDS.values())[-arity:]]


def _evaluate(r) -> None:
    """A result's work, done inside the gate: a lazy or pending result (A + A.T is a pending
    symmetric) computes when it is materialized."""
    for x in (r if isinstance(r, tuple) else (r,)):
        if isinstance(x, (pc._native.MatrixBase, pc._native.VectorBase)):
            pc._native.materialize(x)


def _inputs(op, c: A.Cell, n: int):
    """timing.cell_inputs with one seed per structure x dtype (values do not matter here: every
    operation of a structure x dtype reuses its operands from the timing cache)."""
    if c.structure == "identity":
        raise A.Unavailable("no stored values")
    seed = zlib.crc32("/".join((c.dtype, c.structure)).encode()) % 1000
    x, a, xdt = T._operand(c.structure, c.dtype, c.view, seed, n, False)
    y = T._operand(c.structure, c.dtype, c.view, seed + 1, n, False)[0] if op.arity == 2 else None
    vref = A._values(xdt if xdt in A.DTYPES else "float64", (a.shape[-1],), seed + 7)
    A.DT[0] = xdt
    A.VEC[x.dtype] = pc.vector(vref, dtype=xdt) if xdt in A.DTYPES else None
    A.VEC_REF[xdt] = vref
    rhs = np.linspace(-1, 1, a.shape[0])
    A.RHS[0], A.RHS_REF[0] = pc.vector(rhs), rhs
    return x, y


def run_cell(c: A.Cell) -> dict:
    op = A.OP_BY_NAME[c.op]
    n = side(c.dtype)
    T.N_QUADRATIC = n
    row = dict(key=c.key(), op=c.op, dtype=c.dtype, structure=c.structure, view=c.view, n=n)
    try:
        x, y = _inputs(op, c, n)
        bases = _bases(op.arity)
        A.VIEW[0] = c.view
        A.OPERAND[0], A.OPERAND[1] = x, y
        A.OPERAND_DT[0], A.OPERAND_DT[1] = A._pc_dtype_of(x), (A._pc_dtype_of(y) if y is not None else "")
    except A.Unavailable as e:
        return dict(row, outcome="unavailable", error=str(e)[:160])
    except Exception as e:  # noqa: BLE001 - a view PyCauset does not offer
        return dict(row, outcome="unavailable", error=f"{type(e).__name__}: {str(e)[:160]}")
    stored = [b for b in bases if hasattr(b, "dtype")]
    # As timing.py: value ranges remembered, as by default (an integer operation measures an
    # operand's range on its own read, once), except while max / min, the range scan, run.
    T.keep_ranges(c.op)
    t0 = time.perf_counter()
    try:
        pc._native._debug_read_gate_start(stored, WINDOW, CAP)
    except ValueError as e:  # storage the gate cannot take away (a mapped file)
        return dict(row, outcome="unmeasured", error=str(e)[:160])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = op.run(x, y)
            _evaluate(r)
        err = ""
    except Exception as e:  # noqa: BLE001 - recorded: a refusal reads nothing
        err = f"{type(e).__name__}: {str(e)[:160]}"
    finally:
        g = pc._native._debug_read_gate_stop()
    seconds = time.perf_counter() - t0
    reads = g["faults"] / max(g["stored_pages"], 1)
    allowed, why = budget(c, "" if err else A._pc_dtype_of(r))
    outcome = ("raises" if err else "ok" if reads <= MAX_READS else "twice" if reads <= FAIL_READS else
               "budget" if reads <= allowed else "reads")
    return dict(row, outcome=outcome, error=err, reads=round(reads, 3), capped=g["capped"],
                runs=g["jumps"], pages=g["stored_pages"], distinct=g["distinct"], seconds=round(seconds, 3),
                known=why)


def cells(only=(), dtypes=DTYPES, structures=None, views=VIEWS):
    out = []
    for c in A.enumerate_cells(storages=("ram",)):
        op = A.OP_BY_NAME[c.op]
        if c.dtype2 or c.structure2 or not op.o_n2 or op.linalg:
            continue
        if only and c.op not in only:
            continue
        if c.dtype not in dtypes or c.view not in views or (structures and c.structure not in structures):
            continue
        if c.structure in ("vector", "block"):  # vectors stream; grids: their leaves' cells
            continue
        if c.view == "conj" and A.kind(c.dtype) != "c":
            continue
        out.append(c)
    # Structure x dtype major: the operands are built once for all the operations.
    return sorted(out, key=lambda c: (c.structure, c.dtype, c.view, c.op))


def _save(rows: list[dict], name: str) -> None:
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(rows, f, indent=0)


_RANK = {"ok": 0, "twice": 1, "budget": 2, "reads": 3}


def regressions(rows: list[dict], snapshot_path: str) -> list[str]:
    """The cells worse than the snapshot's: one that was `ok` (or is new) and now reads past
    FAIL_READS, or one the snapshot measured that this run could not (`unmeasured`: its operand
    was put in a mapped file, which happens under memory pressure, e.g. another suite running
    beside the gate; a lost measurement would otherwise pass unseen).

    Not every step up counts: even on one thread a few counts vary between runs and with the cells
    run before them in the process (matvec of a bool triangle, transposed: 2.4, 3.0 and 4.0 on
    three runs; a cell at exactly 1.5 on either side of the line), while a pass across the stored
    order, the regression the gate is for, takes a cell from 1 to 8 or more."""
    with gzip.open(snapshot_path, "rt") as f:
        base = json.load(f)
    out = []
    for r in rows:
        was = base.get(r["key"])
        if r["outcome"] == "unmeasured" and was and was[0] in _RANK:
            out.append(f"{r['key']}: unmeasured ({r.get('error', '')}), was {was[0]} ({was[1]})")
        elif (r["outcome"] == "reads" and (was is None or was[0] == "ok")) or (r["outcome"] == "budget" and was
                                                                             and was[0] == "ok"):
            out.append(f"{r['key']}: reads ({r.get('reads')} reads), "
                       f"{'new' if was is None else f'was ok ({was[1]})'}")
    return out


def _verdict(rows: list[dict], against: str | None, worst: int) -> int:
    if against is None:
        return 1 if worst else 0
    worse = regressions(rows, against)
    for line in worse:
        print("WORSE", line)
    print(f"against {against}: {len(worse)} cells read more than in the snapshot")
    return 1 if worse else 0


def write_report(rows: list[dict]) -> None:
    # The snapshot: every measured cell's reads (key -> [outcome, reads, capped]), for diffs.
    snap = {r["key"]: [r["outcome"], r.get("reads"), r.get("capped", False)]
            for r in sorted(rows, key=lambda r: r["key"]) if r["outcome"] != "unavailable"}
    with gzip.open(os.path.join(OUT, "reads.json.gz"), "wt") as f:
        json.dump(snap, f, separators=(",", ":"))
    bad = [r for r in rows if r["outcome"] == "reads"]
    measured = [r for r in rows if r["outcome"] in ("ok", "twice", "budget", "reads")]
    lines = ["# The read gate: cells that read their storage more than once",
             "",
             "Generated by `python -m tests.atlas.reads` (design: `documentation/dev/design/ACCESS_PLANNER.md` §2).",
             f"Operands of 2-16 MB in RAM, one engine thread, a window of 1/{round(1 / WINDOW)} of their pages, "
             "reads = pages read / "
             f"pages stored (>= {CAP} stops counting). {len(measured)} cells measured, {len(bad)} above "
             f"{FAIL_READS} reads.",
             ""]
    by_family: dict[tuple, list[dict]] = {}
    for r in bad:
        by_family.setdefault((r["structure"], r["view"]), []).append(r)
    lines += ["| structure | view | cells | worst reads | ops (dtypes) |", "|---|---|---|---|---|"]
    for (s, v), rs in sorted(by_family.items(), key=lambda kv: -len(kv[1])):
        ops: dict[str, list[str]] = {}
        for r in rs:
            ops.setdefault(r["op"], []).append(r["dtype"])
        worst = max(r["reads"] for r in rs)
        desc = ", ".join(f"{o} ({len(d)})" for o, d in sorted(ops.items()))
        lines.append(f"| {s} | {v} | {len(rs)} | {'>= ' if any(r['capped'] for r in rs) else ''}{worst:.1f} | {desc} |")
    by_op: dict[str, list[dict]] = {}
    for r in bad:
        by_op.setdefault(r["op"], []).append(r)
    lines += ["", "## By operation", "", "| operation | cells | worst reads | structure / view (cells) |",
              "|---|---|---|---|"]
    for o, rs in sorted(by_op.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        groups: dict[str, int] = {}
        for r in rs:
            groups[f"{r['structure']}/{r['view']}"] = groups.get(f"{r['structure']}/{r['view']}", 0) + 1
        worst = max(r["reads"] for r in rs)
        desc = ", ".join(f"{g} ({k})" for g, k in sorted(groups.items(), key=lambda kv: -kv[1]))
        lines.append(f"| {o} | {len(rs)} | {'>= ' if any(r['capped'] for r in rs) else ''}{worst:.1f} | {desc} |")
    budgeted: dict[str, list[dict]] = {}
    for r in rows:
        if r["outcome"] == "budget":
            budgeted.setdefault(r["known"], []).append(r)
    if budgeted:
        lines += ["", "## Budgets", "", "Cells over 1.5 reads within a documented budget (`RULES`, `KNOWN`):", "",
                  "| cells | worst reads | reason |", "|---|---|---|"]
        for why, rs in sorted(budgeted.items(), key=lambda kv: -len(kv[1])):
            lines.append(f"| {len(rs)} | {max(r['reads'] for r in rs):.1f} | {why} |")
    twice = [r for r in rows if r["outcome"] == "twice"]
    lines += ["", f"{len(twice)} cells read 1.5-2.5 times (`twice`: tiled routes at these sizes, see the "
              "module's note); "
              "every cell's reads are in `reads.json.gz`."]
    with open(os.path.join(OUT, "READS.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    def take(flag, default):
        if flag in argv:
            i = argv.index(flag)
            v = argv[i + 1]
            del argv[i:i + 2]
            return v
        return default

    if not pc._native._debug_read_gate_supported():
        print("the read gate needs Linux or Windows (page protection)")
        return 2
    dtypes = tuple(take("--dtypes", ",".join(DTYPES)).split(","))
    structures = take("--structures", None)
    views = tuple(take("--views", ",".join(VIEWS)).split(","))
    shard = take("--shard", "")  # k/N: every N-th cell from the k-th (N processes side by side)
    threads = int(take("--threads", "1"))
    global SIDE, OUT
    plus = int(take("--plus", "0"))  # every side plus this (odd: no stored row a whole number of pages)
    SIDE = {k: v + plus for k, v in SIDE.items()}
    OUT = take("--out", OUT)  # the report's (and the shards') directory
    against = take("--against", None)  # a snapshot (reads.json.gz) to compare with, read before any write
    if against:
        with gzip.open(against, "rt") as f:
            snapshot = f.read()
        against = os.path.join(tempfile.mkdtemp(), "snapshot.json.gz")
        with gzip.open(against, "wt") as f:
            f.write(snapshot)
    if "--merge" in argv:  # the shards' rows into one report
        rows = []
        for name in sorted(os.listdir(OUT)):
            if name.startswith("reads_shard"):
                with open(os.path.join(OUT, name)) as f:
                    rows += json.load(f)
                os.remove(os.path.join(OUT, name))
        write_report(rows)
        bad = sum(r['outcome'] == 'reads' for r in rows)
        print(f"{len(rows)} cells, {bad} read more than allowed")
        return _verdict(rows, against, bad)
    only = set(argv)
    todo = cells(only, dtypes, structures.split(",") if structures else None, views)
    part = "reads.json"
    if shard:
        k, nshards = (int(v) for v in shard.split("/"))
        todo, part = todo[k::nshards], f"reads_shard{k}.json"
    pc._native._set_derived_cache(False)
    pc.set_num_threads(threads)
    rows, t0, worst = [], time.time(), 0
    for i, c in enumerate(todo):
        r = run_cell(c)
        rows.append(r)
        if r["outcome"] == "reads":
            worst += 1
            print(f"READS {r['reads']:7.2f}{'+' if r['capped'] else ' '} {r['key']} ({r['runs']} runs)", flush=True)
        if (i + 1) % 200 == 0:
            print(f"{i + 1}/{len(todo)} {time.time() - t0:.0f}s, {worst} over", flush=True)
            if shard:
                _save(rows, part)
    lost = sum(r["outcome"] == "unmeasured" for r in rows)
    print(f"{len(rows)} cells in {time.time() - t0:.0f}s: {worst} read more than allowed"
          + (f", {lost} unmeasured (operands in mapped files: memory pressure?)" if lost else ""))
    if shard:
        _save(rows, part)
        return 0  # the merge decides
    write_report(rows)
    return _verdict(rows, against, worst)


if __name__ == "__main__":
    sys.exit(main())
