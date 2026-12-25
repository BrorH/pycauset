"""A short run of the stress driver (tests/stress/sequences.py): two seeds, n = 300, 40 steps.

The long runs (hundreds of steps past the memory, in a memory cgroup) are run by hand:
`python -m tests.stress.sequences run 0:8 --steps 250 --n 2500 --limit 96M --cgroup 400M`."""
import sys

import pytest

from tests.stress import sequences

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")


def test_short_sequences_are_clean(tmp_path):
    out = tmp_path / "stress"
    rc = sequences.main(["run", "0:2", "--steps", "40", "--n", "300", "--limit", "16M",
                         "--step-timeout", "120", "--out", str(out), "--refusals-ok"])
    assert rc == 0, (out / "findings.md").read_text()


def test_short_big_sequences_are_clean(tmp_path):
    """The --big steps (formula-valued objects, tests/stress/big.py) at a small size."""
    out = tmp_path / "stress-big"
    rc = sequences.main(["run", "0:2", "--steps", "40", "--n", "400", "--limit", "16M", "--big",
                         "--step-timeout", "120", "--out", str(out), "--refusals-ok"])
    assert rc == 0, (out / "findings.md").read_text()
