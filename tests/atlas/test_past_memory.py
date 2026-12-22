"""The atlas's past-memory column: every cell again with its operands and result in files, past
a small memory limit, with the explicit read and write routes forced on (atlas.past_memory),
checked against NumPy as the RAM cells are.

The RAM cells never take a disk route, and the `file` cells (plain view, threshold 1 KB) never
pass the memory: no explicit reads or writes, no keep_resident refusal, no panel source. This
column is where those routes get a correctness matrix (Adding Operations.md §6).

The column's operands are 64 x 64 (past_memory.N: at the atlas's 16 the explicit writes never
write a whole 4 KiB unit). A cell fails here when it is wrong, is a harness error, or raises
where the same cell in RAM, at the same size, is correct: every working memory is under the
engine's 1 MiB floor, so a refusal is a bug, not a limit. A cell the RAM routes get wrong at
this size too is a note (python -m tests.atlas.past_memory prints them), not a failure here.

CI runs a subset (SUBSET_VIEWS on SUBSET_DTYPES, every operation and structure; about a fifth
of the column). The whole column: `PYCAUSET_ATLAS_FULL=1`, or `python -m tests.atlas.past_memory`.
"""
from __future__ import annotations

import os

import pytest

from tests.atlas import past_memory as P
from tests.atlas.atlas import OPS

_CELLS = P.cells(full=os.environ.get("PYCAUSET_ATLAS_FULL") == "1")


@pytest.mark.parametrize("op", [o.name for o in OPS])
def test_past_memory_column(op):
    problems = []
    for cell in (c for c in _CELLS if c.op == op):
        problem = P.check(cell)
        if problem:
            problems.append(problem)
    assert not problems, f"{len(problems)} past-memory problems:\n" + "\n".join(problems[:40])
