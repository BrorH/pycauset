"""The atlas's I/O column: every operation's reads and writes past the memory, measured by the
I/O ledger (include/pycauset/core/IoLedger.hpp; design documentation/dev/design/ONE_PASS.md, D5/D6).

    python -m tests.atlas.io_column [op ...] [--dtypes d,d] [--views v,v] [--json PATH]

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

A cell breaking it is a problem; KNOWN lists today's (each with its catalog row), so the gate
fails on a new one and on a known one that got worse, and KNOWN only shrinks. The operand side is
the read gate's (reads.py: a line across the stored order touches more pages than the window), so
a re-read shows. Measurement only: nothing here changes a value.
"""
from __future__ import annotations

import json
import sys
import time
import warnings

from pycauset import _ledger as L  # noqa: E402

from tests.atlas import atlas as A  # noqa: E402
from tests.atlas import reads as R  # noqa: E402
from tests.atlas import timing as T  # noqa: E402

SLACK = 0.15
SMALL = 1 << 20  # files under this are not judged (headers, scalars, vectors of a few pages)

# (op, structure, view) or op -> (allowed reads per operand, allowed temporaries, reason).
DECLARED: dict = {}

# Today's problems, by cell key prefix: shrink only (each fix removes its line).
KNOWN: dict[str, str] = {}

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


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    def take(flag, default):
        if flag in argv:
            i = argv.index(flag)
            v = argv[i + 1]
            del argv[i:i + 2]
            return v
        return default

    dtypes = tuple(take("--dtypes", ",".join(DTYPES)).split(","))
    views = tuple(take("--views", ",".join(VIEWS)).split(","))
    out = take("--json", "")
    T._OPERANDS.clear()  # (operands made under past_memory: files)
    L._native._io_ledger_set_checking(True)
    L.breaches()  # (none from before the column)
    rows, t0 = [], time.time()
    for c in cells(tuple(argv), dtypes, views):
        r = run_cell(c)
        rows.append(r)
        if r["outcome"] == "problem":
            print(f"{r['key']}: " + "; ".join(r["problems"]), flush=True)
    bad = [r for r in rows if r["outcome"] == "problem" and not any(r["key"].startswith(k) for k in KNOWN)]
    counts = {}
    for r in rows:
        counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
    print(f"{len(rows)} cells {counts}, {len(bad)} new problems, {time.time() - t0:.0f} s")
    if out:
        with open(out, "w") as f:
            json.dump(rows, f, indent=0)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
