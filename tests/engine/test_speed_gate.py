"""The speed gate's judgement (tools/speed_gate.py): a ratio is taken only over a base count above zero.

Five batches of 27 and 28 December opened an issue for a case whose counts were -198 and -219
instructions, printed as "inf slower" (bug catalog 869)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import speed_gate  # noqa: E402


@pytest.mark.parametrize("base, new, over", [
    (1000.0, 1099.0, False),
    (1000.0, 1101.0, True),
    (1000.0, 900.0, False),
    (-198.0, -219.0, None),
    (-8083.0, 2599.0, None),
    (0.0, 5.0, None),
    (2741.0, -8332.0, None),  # (a count at or below zero in the new build measures nothing either)
    (None, 1000.0, None),     # a case added since the base run
])
def test_a_case_is_judged_only_over_a_base_above_zero(base, new, over):
    text, got = speed_gate.judge(base, new, 1.10)
    assert got is over
    assert (text == "not judged") is (over is None)
