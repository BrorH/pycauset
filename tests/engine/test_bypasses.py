"""The counts that block a new way around a shared layer (tools/check_bypasses.py, tools/layers.json;
LAYER_ENFORCEMENT.md §5): each rule bites on code planted in a new file, and the table of layers
cannot hold a layer with nothing that blocks one."""
import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import check_bypasses  # noqa: E402
import check_layers  # noqa: E402

RULES = {rule.name: rule for rule in check_bypasses.RULES}


def planted(monkeypatch, rule, code):
    """The check's findings on a new file, of a kind no rule owns, that holds `code`."""
    rel = "python/pycauset/_internal/planted.py" if rule.python else "src/math/Planted.cpp"
    text = code if rule.python else check_bypasses.strip(code)
    monkeypatch.setattr(check_bypasses, "sources", lambda: iter([(rel, text, rule.python)]))
    return [e for e in check_bypasses.errors() if rel in e and e.startswith(f"{rule.name}:")]


@pytest.mark.parametrize("name", RULES)
def test_a_bypass_in_a_new_file_fails_and_the_layer_does_not(monkeypatch, name):
    rule = RULES[name]
    for code in rule.bypass:
        found = planted(monkeypatch, rule, code)
        assert found and rule.instead in found[0], code
    for code in rule.control:
        assert not planted(monkeypatch, rule, code), code


def test_a_comment_or_a_string_is_not_a_bypass(monkeypatch):
    code = '// core::Plan plan(cost);\n/* std::thread t(f); */ const char* s = "core::Plan plan(cost);";\n'
    assert not planted(monkeypatch, RULES["own_plans"], code)
    assert not planted(monkeypatch, RULES["own_threads"], code)


def test_a_rule_that_stopped_biting_fails(monkeypatch):
    broken = check_bypasses.Rule("own_plans", "", lambda code: iter(()), (), RULES["own_plans"].bypass, ("int x;",))
    monkeypatch.setattr(check_bypasses, "RULES", (broken,))
    assert any("does not count its planted bypass" in e for e in check_bypasses.rule_errors())


def test_every_layer_has_something_that_blocks_a_new_way_around_it():
    table = check_layers.table()
    assert not check_layers.table_errors(table)
    opened = copy.deepcopy(table)
    opened["run.threads"] = [{"how": "open", "bypass": "a thread of its own", "reason": "a reason that is long enough"}]
    errors = check_layers.table_errors(opened)
    assert any(e.startswith("run.threads: nothing blocks a new way around") for e in errors)
    assert any(e.startswith("own_threads: a count") for e in errors)  # (its count belongs to no layer now)
