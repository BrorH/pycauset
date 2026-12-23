"""The atlas's past-memory column (storage "disk"; tests/atlas/test_past_memory.py is the gate).

    python -m tests.atlas.past_memory [op ...] [--subset] [--bits]

Runs every atlas cell (op x dtype x structure x view, the dtype-pair and structure-pair cells
included) once more past the memory, at side N = 64: operands and result in files, the budget's
room 0, the explicit read and write routes on for every file (atlas.past_memory). Each cell is
checked against NumPy as the RAM cells are; a cell that is not correct runs again in RAM at the
same size, and it is a failure when the RAM cell is correct (at these sizes every working memory
is under the engine's 1 MiB floor, so nothing may be refused), a note when RAM gets it wrong too.
Prints every problem and note, writes documentation/dev/atlas/past_memory.json (scratch), exit
status 1 on any problem.

--bits: every disk cell that is correct also runs in RAM at the same size, and its result must be
the RAM result bit for bit (dtype, shape and bytes): the routes past the memory change where bytes
go, never which values are computed. A difference is a problem.
"""
from __future__ import annotations

import collections
import contextlib
import dataclasses
import json
import os
import sys
import time

from tests.atlas import atlas as A
from tests.atlas.atlas import Cell, enumerate_cells, run_cell

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "documentation", "dev", "atlas")

# The column's matrix side. At the atlas's 16 a result is 2 KB, under one 4 KiB unit, and the
# explicit writes put every byte through the mapping (RangeWriter writes whole units only). At 64
# a float64 result is 8 units with a partial first and last one (the header's offset), a window
# starts mid-unit, and the block grid's blocks are files of their own: the routes' unit loops run.
N = 64
# kron's result is n^4: at 64 it is 16.7 million elements, a file each cell (over 10 minutes for the
# CI subset). At 8 it is 4,096, the 64 x 64 of the other operations.
SIDE = {"kron": 8}

# The CI subset: every operation and structure, the views that read storage differently (stored
# order, a transposed one, a window with a stride and an offset, a vector window) on a dtype of each
# kind and width class. The rest of the column runs locally (PYCAUSET_ATLAS_FULL=1).
SUBSET_VIEWS = ("plain", "T", "window_shift", "vwindow")
SUBSET_DTYPES = ("bool", "int32", "float64", "complex_float64")


def cells(full: bool = True) -> list[Cell]:
    """The column's cells: every RAM cell as a disk cell (or the CI subset)."""
    out = []
    for c in enumerate_cells(storages=("ram",)):
        if not full and (c.view not in SUBSET_VIEWS or c.dtype not in SUBSET_DTYPES
                         or (c.dtype2 and c.dtype2 not in SUBSET_DTYPES)):
            continue
        out.append(dataclasses.replace(c, storage="disk"))
    return out


@contextlib.contextmanager
def sized(n: int = N):
    """The atlas's operands at side n (its windows two smaller, its block grid scaled)."""
    saved = A.N, A.W, A.BLOCK_ROWS, A.BLOCK_COLS
    A.N, A.W = n, n - 2
    A.BLOCK_ROWS, A.BLOCK_COLS = (0, 5 * n // 16, n), (0, 9 * n // 16, 11 * n // 16, n)
    try:
        yield
    finally:
        A.N, A.W, A.BLOCK_ROWS, A.BLOCK_COLS = saved


NOTES: list[str] = []  # cells that are not correct in RAM at the column's size either


BITS = [False]  # --bits


def check(cell: Cell) -> str | None:
    """Runs one disk cell; returns its problem, or None.

    A disk cell that is not correct is run again in RAM at the same size: the column judges the
    disk routes, so a cell the RAM routes get wrong (or refuse) at this size too is reported as
    such, apart (`same in RAM`), not as a disk failure."""
    unfilled = A.pc._native._explicit_write_unfilled_stripes()
    with sized(SIDE.get(cell.op, N)):
        run_cell(cell)
        # An explicit write that left part of a stripe unwritten (bytes never put: the file
        # keeps whatever it held there) is a disk failure even when the values happen to agree.
        if A.pc._native._explicit_write_unfilled_stripes() != unfilled:
            return f"{cell.key()}: an explicit write left a stripe unfilled ({cell.outcome})"
        if cell.outcome == "ok" and cell.path != "numpy" and BITS[0]:
            ram = run_cell(dataclasses.replace(cell, storage="ram", outcome="", error="", path="", digest=""))
            if ram.outcome == "ok" and ram.digest != cell.digest:
                return (f"{cell.key()}: BITS differ from RAM ({cell.result_dtype} {cell.result_class} vs "
                        f"{ram.result_dtype} {ram.result_class})")
            return None
        if cell.outcome in ("ok", "unavailable") and not (cell.outcome == "ok" and cell.path == "numpy"):
            return None
        if cell.outcome == "raises":  # NumPy raises too
            return None
        ram = run_cell(dataclasses.replace(cell, storage="ram", outcome="", error="", path=""))
    key = cell.key()
    if ram.outcome == cell.outcome:  # the RAM routes too: the RAM atlas's business, kept as a note
        known = A.known_tolerance(cell)
        NOTES.append(f"{key}: known tolerance in RAM too ({known})" if known else
                     f"{key}: {cell.outcome} in RAM too at n = {SIDE.get(cell.op, N)}: {cell.error}")
        return None
    if cell.outcome == "harness":
        return f"{key}: atlas harness error {cell.error}"
    if cell.outcome == "ok":
        return f"{key}: correct past the memory but through NumPy"
    if cell.outcome == "wrong":
        return f"{key}: WRONG past the memory (RAM: {ram.outcome}): {cell.error}"
    if ram.outcome == "ok":
        return f"{key}: {cell.outcome} past the memory, correct in RAM ({cell.error})"
    return None


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    subset = "--subset" in argv
    BITS[0] = "--bits" in argv
    only = {a for a in argv if not a.startswith("--")}
    todo = [c for c in cells(full=not subset) if not only or c.op in only]
    problems, counts, t0 = [], collections.Counter(), time.time()
    for i, c in enumerate(todo):
        problem = check(c)
        counts[c.outcome] += 1
        if problem:
            problems.append(problem)
            print(problem, flush=True)
        if (i + 1) % 1000 == 0:
            print(f"{i + 1}/{len(todo)} {time.time() - t0:.0f}s {dict(counts)}", file=sys.stderr, flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "past_memory.json"), "w") as f:
        json.dump({c.key(): f"{c.outcome} {c.path}".strip() for c in todo}, f, separators=(",", ":"))
    for note in NOTES:
        print("note:", note)
    print(f"{len(todo)} disk cells: {dict(counts)}, {len(problems)} problems, {time.time() - t0:.0f}s")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
