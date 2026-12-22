"""A short, fixed run of the expression fuzz (tests/fuzz/expr.py): 4,000 programs of seed 1.

    PYTHONPATH=python python -m pytest tests/fuzz -q

A finding that is filed and open is listed in expr.KNOWN by its signature (and removed with its
fix); anything else fails."""
import pytest

from tests.fuzz import expr


@pytest.mark.parametrize("start", range(0, 4000, 500))
def test_expression_trees(start):
    bad = []
    for index in range(start, start + 500):
        r = expr.run_case(1, index)
        if r["outcome"] in expr.FINDINGS and expr.signature(r) not in expr.KNOWN:
            bad.append(f"{expr.signature(r)}\n    {r['node'] or r['expr']}\n    {r['error']}\n"
                       f"    python -m tests.fuzz.expr --repro 1/{index}")
    assert not bad, "\n".join(bad)
