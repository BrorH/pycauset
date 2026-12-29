"""The operation atlas as a test (documentation/dev/design/ATLAS.md §4).

One test per operation runs every cell of that operation (dtype x structure x view x storage,
one column and one row among the structures, plus the dtype-pair and structure-pair cells) and fails on

  * a wrong result (✗) that is not in KNOWN_GAPS (each entry names its finding) and not the last
    digits a catalog row explains on this system (atlas.known_tolerance: Windows complex powers);
  * an atlas harness error (a bug in the oracle must be fixed, not ignored);
  * a regression: a cell that was correct in the committed snapshot (documentation/dev/atlas/atlas.json.gz)
    and now raises or is wrong;
  * a correct cell computed on a generic per-element path or through NumPy (both
    counts are 0 and must stay there), unless listed in KNOWN_SLOW with its
    reason.

The written-out path (an O(n^2) copy before the operation) is reported by
`python -m tests.atlas.report`, not asserted.
"""
from __future__ import annotations

import dataclasses
import gzip
import json
import os
import sys

import pytest

from tests.atlas import atlas
from tests.atlas.atlas import NARROW, OPS, STRUCTURES, Cell, enumerate_cells, known_tolerance, run_cell

# cell key -> finding id. A fixed gap shows up as a failure here ("listed but correct"):
# remove the entry.
# Both registries are empty on purpose: they are the mechanism, filled only when a cell must be excused.
KNOWN_GAPS: dict[str, str] = {}
# cell key -> why a generic / NumPy path is acceptable there.
KNOWN_SLOW: dict[str, str] = {}

_REPORT = os.path.join(os.path.dirname(__file__), "..", "..", "documentation", "dev", "atlas", "atlas.json.gz")


def _previously_ok() -> set[str]:
    try:
        with gzip.open(_REPORT, "rt") as f:
            snapshot = json.load(f)
    except (OSError, ValueError) as exc:
        # A missing or corrupt snapshot would switch the regression check off: refuse instead.
        raise RuntimeError(f"cannot read the atlas snapshot {_REPORT}: {exc}") from exc
    return {key for key, value in snapshot.items() if value.startswith("ok")}


_CELLS = enumerate_cells(storages=("ram", "file"), structures=(*STRUCTURES, *NARROW))
_OK_BEFORE = _previously_ok()


@pytest.mark.parametrize("op", [o.name for o in OPS])
def test_operation_atlas(op):
    problems = []
    for cell in (c for c in _CELLS if c.op == op):
        run_cell(cell)
        key = cell.key()
        gap = KNOWN_GAPS.get(key)
        if known_tolerance(cell):
            continue
        if cell.outcome == "harness":
            problems.append(f"{key}: atlas harness error {cell.error}")
        elif cell.outcome == "wrong" and not gap:
            problems.append(f"{key}: WRONG {cell.error}")
        elif gap and cell.outcome == "ok":
            problems.append(f"{key}: listed as gap {gap} but correct now; remove it from KNOWN_GAPS")
        elif key in _OK_BEFORE and cell.outcome in ("unsupported", "raises", "wrong"):
            problems.append(f"{key}: regression ({cell.outcome}: {cell.error})")
        elif cell.outcome == "ok" and cell.path in ("generic", "numpy") and key not in KNOWN_SLOW:
            problems.append(f"{key}: correct but on the {cell.path} path")
    assert not problems, f"{len(problems)} atlas problems:\n" + "\n".join(problems[:40])


@pytest.mark.parametrize("off, known", [(2e-14, True), (1e-9, False), (float("inf"), False)])
def test_known_tolerance_covers_the_last_digits_only(monkeypatch, off, known):
    op = atlas.OP_BY_NAME["pow_float"]
    shifted = dataclasses.replace(op, run=lambda x, y: atlas.pc.matrix(atlas._to_np(op.run(x, y)) * (1 + off)))
    monkeypatch.setitem(atlas.OP_BY_NAME, "pow_float", shifted)
    monkeypatch.setitem(atlas.KNOWN_TOLERANCE, sys.platform, ({"pow_float"}, "a row"))
    cell = run_cell(Cell("pow_float", "complex128", "dense", "plain"))
    assert cell.outcome == "wrong" and bool(known_tolerance(cell)) is known
