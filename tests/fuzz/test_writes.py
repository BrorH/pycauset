"""Short, fixed runs of the two write harnesses: tests/fuzz/inplace.py (out= and `A op= x` against
the plain call) and tests/fuzz/stateful.py (objects with NumPy mirrors, checked after every step).

    PYTHONPATH=python python -m pytest tests/fuzz/test_writes.py -q

A finding that is filed and open is in inplace.KNOWN by its signature (and removed with its fix),
or stepped around in stateful.py; anything else fails."""
import pytest

from tests.fuzz import inplace, stateful

pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.mark.parametrize("start", range(0, 3000, 500))
def test_out_and_augmented_operators_match_the_plain_call(start):
    bad = []
    for index in range(start, start + 500):
        r = inplace.run_case(1, index)
        if r["outcome"] in inplace.FINDINGS and r["sig"] not in inplace.KNOWN:
            bad.append(f"{r['sig']}\n    {r['expr']} [{r['mode']}] {r['error']}\n"
                       f"    python -m tests.fuzz.inplace --repro 1/{index}")
    assert not bad, "\n".join(bad)


@pytest.mark.parametrize("start", range(0, 60, 10))
def test_objects_keep_their_values_through_writes_copies_and_files(start):
    bad = []
    for seed in range(start, start + 10):
        found = stateful.run(seed)
        if found:
            log, message = found
            bad.append(f"seed {seed}: {message[:600]}\n    last steps: " + "; ".join(log[-6:])
                       + f"\n    TAIL=100 python -m tests.fuzz.stateful {seed} {seed + 1}")
    assert not bad, "\n".join(bad)
