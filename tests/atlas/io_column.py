"""The atlas's I/O column: every operation's reads and writes past the memory, measured by the
I/O ledger (include/pycauset/core/IoLedger.hpp; design documentation/dev/design/ONE_PASS.md, D5/D6).

    python -m tests.atlas.io_column [op ...] [--dtypes d,d] [--views v,v] [--shard k/N] [--threads N] [--json PATH]
    python -m tests.atlas.io_column --merge DIR [--against SNAPSHOT] [--write SNAPSHOT] [--ratchet BASE]

CI runs the column in shards, merges them and fails on any cell worse than the committed snapshot
(documentation/dev/atlas/io.json.gz: every cell's problems today) and on a snapshot holding more
problems than its base branch's (--ratchet): the known problems can only shrink. A PR that fixes
cells rewrites the snapshot (--write) and documentation/dev/atlas/IO.md, its readable form.

Every atlas cell (op x dtype x structure x view) runs with its operands in files and past the
memory (atlas.past_memory: no room, every object a file, the explicit read and write routes on),
the operands' mappings under the read gate (reads through the mapping are faults, counted), and
the ledger counting explicit reads, bytes put through the shared writer and files created. The
contract every cell is held to unless it declares more (DECLARED, with its reason):

- each operand is read at most once (reads / its bytes <= 1 + SLACK);
- every file the call makes is written once, through the shared writer (put <= (1 + SLACK) x its
  size; a file made with nothing put was written through raw pointers: the audit's W-list);
- no file is made besides its result (a temporary is a second write and a second read);
- operands are read through the stored-rows source (a read through the mapping under the gate's
  conditions bypassed it: the mapped route is the one that stalls past the memory on Windows).

A cell breaking it is a problem; the snapshot lists today's, so the gate fails on a new one and on
a known one that got worse, and the snapshot only shrinks. The operand side is
the read gate's (reads.py: a line across the stored order touches more pages than the window), so
a re-read shows. Measurement only: nothing here changes a value.
"""
from __future__ import annotations

import gzip
import json
import os
import re
import sys
import time
import warnings

import pycauset as pc  # noqa: E402
from pycauset import _ledger as L  # noqa: E402

from tests.atlas import atlas as A  # noqa: E402
from tests.atlas import reads as R  # noqa: E402
from tests.atlas import timing as T  # noqa: E402

SLACK = 0.15
SMALL = 1 << 20  # files under this are not judged (headers, scalars, vectors of a few pages)

# (op, structure, view) or op -> (allowed reads per operand, allowed temporaries, reason).
DECLARED: dict = {}

# The kinds of I/O-check breach the test suites still cause (tests/conftest.py, `_io_check`;
# core/IoLedger.hpp). A breach's kind is its line with the numbers taken out. This list may only
# shrink (tools/layers.json counts it): a fix removes its line, and a new kind fails the test that
# causes it. Rebuild it with PYCAUSET_IO_COLLECT=/tmp/kinds over the suites, then
# `python -m tests.atlas.io_column --known /tmp/kinds`.
def kind(breach: str) -> str:
    return re.sub(r"\d+(?:\.\d+)?", "#", breach)


# Rebuilt 2026-12-24 over tests/engine, tests/blockmatrix and tests/atlas (Linux). Groups, by root:
# - "made a file ... past the shared writer": results written through the mapping (imports,
#   factories, LAPACK's output copies, kron, the product's raw paths); D2 moves them onto io::Stored.
#   A fresh zero file (zeros, empty) writes nothing and needs no write: the rule will learn it.
# - "unplanned: ... placed": storage of 1 MiB or more made with no governing plan (factories,
#   imports, kron, copy); LAYER_ENFORCEMENT.md phase 2 makes the plan required.
# - "read a storage ... times": a re-read at the boundary (sum, abs, element-wise arithmetic).
KNOWN: set[str] = {
    # (CI, 2026-12-25: tests/scale and Windows, not in the first collection.)
    # finding 6: the walk's buffers join the plan's floor (ONE_READ_PATH.md, phase C)
    'io check: a walk\'s read buffers found no room: read through the mapping',
    'unplanned: transitive percolation placed # bytes with no plan',  # (r2's order layer, 2026-12-25)
    'io check: largest eigenvalues made a file of # MiB and wrote it past the shared writer',
    'io check: Cholesky decomposition made a file of # MiB and wrote it past the shared writer',
    'io check: LU decomposition made a file of # MiB and wrote it past the shared writer',
    'io check: abs read a storage of # MiB # times (declared #)',
    'io check: antisymmetric made a file of # MiB and wrote it past the shared writer',
    'io check: causal matrix made a file of # MiB and wrote it past the shared writer',
    'io check: computing a lazy result made a file of # MiB and wrote it past the shared writer',
    'io check: determinant made a file of # MiB and wrote it past the shared writer',
    'io check: eigenpairs (skew) made a file of # MiB and wrote it past the shared writer',
    'io check: eigenvalues (skew) made a file of # MiB and wrote it past the shared writer',
    'io check: eigenvalues and vectors made a file of # MiB and wrote it past the shared writer',
    'io check: eigenvalues made a file of # MiB and wrote it past the shared writer',
    'io check: element-wise arithmetic read a storage of # MiB # times (declared #)',
    'io check: export to NumPy made a file of # MiB and wrote it past the shared writer',
    'io check: hermitian made a file of # MiB and wrote it past the shared writer',
    'io check: inverse made a file of # MiB and wrote it past the shared writer',
    'io check: kron made a file of # MiB and wrote it past the shared writer',
    'io check: linear solve made a file of # MiB and wrote it past the shared writer',
    'io check: matrix (import) made a file of # MiB and wrote it past the shared writer',
    'io check: matrix product made a file of # MiB and wrote it past the shared writer',
    # (r2 6cb4ec30: a causal matrix's sum is the order layer's relation_count; on the explicit route it
    # reads the bits 1.98x against its plan's one pass: tests/engine/test_explicit_reads.py, n = 4097)
    'io check: sum read a storage of # MiB # times (declared #)',
    'io check: sum read a storage of # MiB # times (undeclared: allowed #)',
    'io check: symmetric made a file of # MiB and wrote it past the shared writer',
    'io check: triu made a file of # MiB and wrote it past the shared writer',
    'io check: vector (import) made a file of # MiB and wrote it past the shared writer',
    'io check: vector-matrix product made a file of # MiB and wrote it past the shared writer',
    'io check: empty made a file of # MiB and wrote it past the shared writer',
    'io check: zeros made a file of # MiB and wrote it past the shared writer',
    'unplanned: antisymmetric placed # bytes with no plan',
    'unplanned: array (import) placed # bytes with no plan',
    'unplanned: causal matrix placed # bytes with no plan',
    'unplanned: compute k placed # bytes with no plan',
    'unplanned: computing a lazy result placed # bytes with no plan',
    'unplanned: copy placed # bytes with no plan',
    'unplanned: diag placed # bytes with no plan',
    'unplanned: eigenvalues and vectors placed # bytes with no plan',
    'unplanned: element-wise arithmetic placed # bytes with no plan',
    'unplanned: export to NumPy placed # bytes with no plan',
    'unplanned: full placed # bytes with no plan',
    'unplanned: hermitian placed # bytes with no plan',
    'unplanned: kron placed # bytes with no plan',
    'unplanned: load placed # bytes with no plan',
    'unplanned: matrix (import) placed # bytes with no plan',
    'unplanned: matrix product placed # bytes with no plan',
    'unplanned: nonzero placed # bytes with no plan',
    'unplanned: ones placed # bytes with no plan',
    'unplanned: outer product placed # bytes with no plan',
    'unplanned: save placed # bytes with no plan',
    'unplanned: symmetric placed # bytes with no plan',
    'unplanned: triu placed # bytes with no plan',
    'unplanned: vector (import) placed # bytes with no plan',
    'unplanned: empty placed # bytes with no plan',
    'unplanned: zeros placed # bytes with no plan',
}

SNAPSHOT = "documentation/dev/atlas/io.json.gz"
REPORT = "documentation/dev/atlas/IO.md"
WORSE = 0.25  # a known problem's factor may grow this much (thread timing) before it is worse

VIEWS = ("plain", "T")
DTYPES = ("bool", "int32", "float64", "complex128")


def judge(c, m: L.Measure) -> list[str]:
    allowed, temps_ok = 1.0, 0
    for key in ((c.op, c.structure, c.view), c.op):
        if key in DECLARED:
            allowed, temps_ok, _ = DECLARED[key]
            break
    out = []
    for s in m.storages:
        if s.name.startswith("op") and s.bytes >= SMALL and s.passes > allowed + SLACK:
            out.append(f"{s.name} read {s.passes:.2f}x")
        if s.name.startswith("op") and s.bytes >= SMALL and s.mapped > SLACK * s.bytes:
            out.append(f"{s.name} read through the mapping ({s.mapped / s.bytes:.2f}x: past the stored-rows source)")
        size = s.created
        if size >= SMALL and s.put > (1 + SLACK) * size:
            out.append(f"{s.name} written {s.put / size:.2f}x")
        if size >= SMALL and s.put == 0:
            out.append(f"{s.name} written raw ({size / 2**20:.1f} MiB past the shared writer)")
    temps = [s for s in m.temps if s.created >= SMALL]
    if len(temps) > temps_ok:
        out.append(f"{len(temps)} temporary file(s), {sum(s.created for s in temps) / 2**20:.1f} MiB")
    return out


def run_cell(c) -> dict:
    op = A.OP_BY_NAME[c.op]
    n = R.side(c.dtype)
    T.N_QUADRATIC = n
    row = dict(key=c.key(), op=c.op, dtype=c.dtype, structure=c.structure, view=c.view, n=n)
    with A.past_memory():
        try:
            x, y = R._inputs(op, c, n)
            bases = R._bases(op.arity)
            A.VIEW[0] = c.view
            A.OPERAND[0], A.OPERAND[1] = x, y
        except Exception as e:  # noqa: BLE001 - a view PyCauset does not offer
            return dict(row, outcome="unavailable", error=f"{type(e).__name__}: {str(e)[:160]}")
        stored = {f"op{i}": b for i, b in enumerate(bases) if hasattr(b, "dtype")}
        T.keep_ranges(c.op)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = L.measure(lambda: op.run(x, y), window=R.WINDOW, cap=R.CAP, **stored)
        except Exception as e:  # noqa: BLE001 - a refusal reads nothing
            return dict(row, outcome="raises", error=f"{type(e).__name__}: {str(e)[:160]}")
    # The engine's own breaches for the cell (plans' declared passes, placements with no plan).
    problems = judge(c, m) + L.breaches()
    return dict(row, outcome="problem" if problems else "ok", problems=problems, seconds=round(m.seconds, 3),
                storages=[dict(vars(s)) for s in m.storages])


def cells(only=(), dtypes=DTYPES, views=VIEWS):
    return [c for c in R.cells(only, dtypes=dtypes, views=views)]


def _kinds(problems: list[str]) -> dict[str, float]:
    """A cell's problems as {kind: factor}: the text without its numbers, and its last number
    (a pass count, a write factor, MiB of a raw write or of temporaries)."""
    out = {}
    for p in problems:
        nums = re.findall(r"\d+(?:\.\d+)?", p)
        kind = re.sub(r"\d+(?:\.\d+)?", "#", p)
        out[kind] = max(out.get(kind, 0.0), float(nums[-1]) if nums else 0.0)
    return out


def snapshot_of(rows: list[dict]) -> dict[str, list[str]]:
    return {r["key"]: r["problems"] for r in rows if r["outcome"] == "problem"}


def load(path: str) -> dict[str, list[str]]:
    with gzip.open(path, "rt") as f:
        return json.load(f)


def write(path: str, snap: dict[str, list[str]]) -> None:
    with gzip.open(path, "wt") as f:
        json.dump(dict(sorted(snap.items())), f, indent=0)


def worse(rows: list[dict], snap: dict[str, list[str]]) -> list[str]:
    """Cells with a problem the snapshot does not hold, or a known one grown past WORSE."""
    out = []
    for r in rows:
        if r["outcome"] != "problem":
            continue
        known = _kinds(snap.get(r["key"], []))
        for kind, factor in _kinds(r["problems"]).items():
            if kind not in known:
                out.append(f"{r['key']}: new: {kind} ({factor:.2f})")
            elif factor > known[kind] * (1 + WORSE) + 0.05:
                out.append(f"{r['key']}: worse: {kind} {known[kind]:.2f} -> {factor:.2f}")
    return out


def report(snap: dict[str, list[str]]) -> str:
    """The snapshot readable: problems by kind, then the ops each holds."""
    by_kind: dict[str, set] = {}
    for key, problems in snap.items():
        for kind in _kinds(problems):
            by_kind.setdefault(kind.replace("op#", "op").replace("#", "N"), set()).add(key.split("/")[0])
    lines = ["# The I/O column's known problems (generated: python -m tests.atlas.io_column --merge DIR --write)", "",
             "Every atlas cell past the memory, held to one read per operand and one write per result through",
             "the shared reader and writer (tests/atlas/io_column.py). This list may only shrink (CI: --ratchet).",
             "", f"{len(snap)} cells, {sum(len(v) for v in snap.values())} problems.", ""]
    for kind, ops in sorted(by_kind.items(), key=lambda kv: -len(kv[1])):
        lines += [f"## {kind} ({len(ops)} ops)", "", ", ".join(sorted(ops)), ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    def take(flag, default):
        if flag in argv:
            i = argv.index(flag)
            v = argv[i + 1]
            del argv[i:i + 2]
            return v
        return default

    known = take("--known", "")
    if known:  # KNOWN rebuilt from a PYCAUSET_IO_COLLECT file, printed to paste in
        print("KNOWN: set[str] = {")
        for k in sorted({line.strip() for line in open(known) if line.strip()}):
            print(f"    {k!r},")
        print("}")
        return 0
    dtypes = tuple(take("--dtypes", ",".join(DTYPES)).split(","))
    views = tuple(take("--views", ",".join(VIEWS)).split(","))
    out = take("--json", "")
    shard = take("--shard", "")
    merge = take("--merge", "")
    against = take("--against", "")
    to = take("--write", "")
    ratchet = take("--ratchet", "")
    # One engine thread, as the read gate (reads.py): on several the gate's counts follow the
    # threads' timing (a band of 1.2 reads beside three other shards, 1.0 alone).
    pc.set_num_threads(int(take("--threads", "1")))
    if merge:  # the shards' rows: the verdict
        rows = []
        for name in sorted(os.listdir(merge)):
            if name.startswith("io_shard") and name.endswith(".json"):
                with open(os.path.join(merge, name)) as f:
                    rows += json.load(f)
        snap, bad = snapshot_of(rows), []
        print(f"{len(rows)} cells, {len(snap)} with problems")
        if against:
            known = load(against)
            bad = worse(rows, known)
            if bad:
                # A cell found worse is measured again, alone, twice; it fails only if every run
                # is worse (a pass count at the line moves with the runner's timing: 7 of 21,736
                # cells crossed it on CI and not here). The speed gate re-checks the same way.
                keys = {b.split(":", 1)[0] for b in bad}
                again = [c for c in cells((), DTYPES, VIEWS) if c.key() in keys]
                T._OPERANDS.clear()
                L._native._io_ledger_set_checking(True)
                L.breaches()
                for _ in range(2):
                    redo = [run_cell(c) for c in again]
                    still = {b.split(":", 1)[0] for b in worse(redo, known)}
                    again = [c for c in again if c.key() in still]
                bad = [b for b in bad if b.split(":", 1)[0] in {c.key() for c in again}]
            for b in bad:
                print(b)
            print(f"against {against}: {len(bad)} new or worse problems (each measured three times)")
        if ratchet and os.path.exists(ratchet):
            def total(path):
                return sum(len(v) for v in load(path).values())

            before, now = total(ratchet), total(against or SNAPSHOT)
            print(f"ratchet: the snapshot holds {now} problems, its base {before}")
            if now > before:
                bad.append("the snapshot grew: known problems may only shrink")
        if to:
            write(to, snap)
            with open(REPORT, "w") as f:
                f.write(report(snap))
        return 1 if bad else 0
    T._OPERANDS.clear()  # (operands made under past_memory: files)
    todo = cells(tuple(argv), dtypes, views)
    if shard:
        k, nshards = (int(v) for v in shard.split("/"))
        todo = todo[k::nshards]
        out = out or f"io_shard{k}.json"
    L._native._io_ledger_set_checking(True)
    L.breaches()  # (none from before the column)
    rows, t0 = [], time.time()
    for c in todo:
        r = run_cell(c)
        rows.append(r)
        if r["outcome"] == "problem":
            print(f"{r['key']}: " + "; ".join(r["problems"]), flush=True)
    counts = {}
    for r in rows:
        counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
    print(f"{len(rows)} cells {counts}, {time.time() - t0:.0f} s")
    if out:
        with open(out, "w") as f:
            json.dump([{k: v for k, v in r.items() if k != "storages"} for r in rows], f, indent=0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
