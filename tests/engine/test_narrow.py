"""The red line for narrow matrices (benchmarks/narrow.py): over 5 times NumPy's time and over 5 times
worse against NumPy than the same call on a square matrix, unless named; twice its entry if named."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
import narrow  # noqa: E402

COLUMN = ("table/flatten/float64", "one_column")


def _ratio(mine, numpy, square, numpy_square):
    ms = 1e-3
    times = {COLUMN: (mine * ms, numpy * ms), (COLUMN[0], "square"): (square * ms, numpy_square * ms)}
    return narrow.ratio(times, COLUMN)


@pytest.mark.parametrize("times, known, red", [
    ((200.0, 0.5, 0.5, 0.5), None, True),      # one row a call: slow on the column alone
    ((0.6, 0.5, 0.5, 0.5), None, False),       # the control: level with NumPy
    ((200.0, 0.5, 200.0, 0.5), None, False),   # slow on every shape: not a narrow case
    ((200.0, 0.5, 0.5, 0.5), 390.0, False),    # named
    ((200.0, 0.5, 0.5, 0.5), 150.0, True),     # named, and twice as slow as its entry
    ((2.4, 0.5, 0.5, 0.5), 1.0, False),        # under the line, whatever its entry
    ((0.1, 0.001, 0.001, 0.001), None, False),  # a call's fixed cost
])
def test_the_red_line(times, known, red):
    assert narrow.is_red(_ratio(*times), known) is red


def test_a_case_without_its_square_is_not_judged():
    assert narrow.ratio({COLUMN: (200.0, 0.5)}, COLUMN) == 0.0


def test_the_list_names_narrow_shapes_over_the_lower_line():
    entries = json.loads(narrow.KNOWN.read_text())["cases"]
    assert entries and all(r >= narrow.LEAVES for r in entries.values())
    assert {name.rsplit("/", 1)[1] for name in entries} <= set(narrow.SHAPES) - {"square"}
