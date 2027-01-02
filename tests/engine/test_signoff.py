"""Bror's sign-off (documentation/dev/design/SIGNOFF.md): the report `check_pr_rules.py --only signoff`
writes is empty, byte for byte, for a PR without an exception to the shared layers (bror-signoff.yml
turns that green), and names the exception otherwise (yellow until Bror signs off).

A stray newline once turned every PR yellow; the first test holds that shut."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import check_layers  # noqa: E402
import check_pr_rules  # noqa: E402

pytestmark = pytest.mark.skipif(not (ROOT / ".git").exists(), reason="needs the repository's git history")


def git(*args: str, env: dict | None = None, data: str | None = None) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True, input=data,
                          env={**os.environ, **(env or {})}).stdout.strip()


def report(base: str, head: str) -> bytes:
    return subprocess.run([sys.executable, "tools/check_pr_rules.py", base, head, "--only", "signoff"],
                          cwd=ROOT, capture_output=True, check=True).stdout


def test_no_exception_is_empty():
    assert report("HEAD", "HEAD") == b""


def planted(tmp_path, path: str, text: str, parent: str = "HEAD") -> str:
    """A commit on `parent` with `path` holding `text` (git plumbing: the worktree is not touched)."""
    blob = git("hash-object", "-w", "--stdin", data=text)
    env = {"GIT_INDEX_FILE": str(tmp_path / "index")}
    git("read-tree", "HEAD", env=env)
    git("update-index", "--add", "--cacheinfo", f"100644,{blob},{path}", env=env)
    tree = git("write-tree", env=env)
    return git("commit-tree", tree, "-p", parent, "-m", "planted exception", env={
        "GIT_AUTHOR_NAME": "test", "GIT_AUTHOR_EMAIL": "test@example.invalid",
        "GIT_COMMITTER_NAME": "test", "GIT_COMMITTER_EMAIL": "test@example.invalid"})


def test_a_legacy_list_addition_asks_for_bror(tmp_path):
    path = check_layers.legacy_lists()[0]
    text = report("HEAD", planted(tmp_path, path, git("show", f"HEAD:{path}") + '\n"src/math/Planted.cpp",\n')).decode()
    assert text.startswith("## This PR needs Bror personally")
    assert "src/math/Planted.cpp" in text


def known_list():
    """A hand-kept list of allowed breaches with entries today (a count lock's Python list): its
    path, its text, and the source lines of its first entry (a one-line entry)."""
    import ast
    counts = sorted({(f, n) for locks in check_layers.table().values() for lock in locks
                     for f, n in lock.get("counts", ()) if f.endswith(".py")})
    for path, name in counts:
        text = git("show", f"HEAD:{path}")
        for node in ast.parse(text).body:
            targets = (node.targets if isinstance(node, ast.Assign)
                       else [node.target] if isinstance(node, ast.AnnAssign) else [])
            if not any(isinstance(t, ast.Name) and t.id == name for t in targets):
                continue
            for e in getattr(node.value, "elts", []):  # (a list, set or tuple)
                if e is not None and e.lineno == e.end_lineno:
                    return path, name, text, text.splitlines()[e.lineno - 1]
    pytest.skip("no hand-kept list with entries today")


def test_a_list_left_alone_or_shortened_stays_green(tmp_path):
    path, name, text, line = known_list()
    assert report("HEAD", planted(tmp_path, path, text.replace(line + "\n", "", 1))) == b""


def test_a_swapped_entry_asks_for_bror(tmp_path):
    # One entry out, another in: the list's size is the same, its new entry still needs Bror.
    path, name, text, line = known_list()
    indent = line[:len(line) - len(line.lstrip())]
    swapped = text.replace(line, f"{indent}'planted: a breach let in',", 1)
    assert check_layers.total(swapped, path, name) == check_layers.total(text, path, name)
    out = report("HEAD", planted(tmp_path, path, swapped)).decode()
    assert "planted: a breach let in" in out


OPERATORS = "include/pycauset/core/Operators.inc"
TWO_COLUMNS = """ROW("add", Rest, Once, Zip, "")
ROW("conj", Rest, Once, Moves, "")
ROW("copy", Rest, Once, Moves, "")
ROW("eigenvalues", Core, Factor | Iterative, Library, "")
ROW("is chain", Rest, Once, Unrouted, "")
ROW("solve", Core, Factor, Library | Map, "")
ROW("volume", Rest, Once, Moves, "a space's geometry")
"""
STEPS = """ROW("add", Rest, Zip, "")
ROW("conj", Rest, NoRead, "")
ROW("copy", Rest, Copy, "")
ROW("eigenvalues", Core, Slabs(Library) | Sweeps(Library), "")
ROW("is chain", Rest, Unrouted, "")
ROW("solve", Core, Slabs(Library) | Map, "")
ROW("volume", Rest, NoRead, "a space's geometry")
"""


@pytest.mark.parametrize("change, asks", [
    (("", ""), ""),  # (the same rows in the other form)
    (('"add", Rest, Zip', '"add", Rest, Tiles(Zip)'), "reads rose from 2 to 3"),
    (("Slabs(Library) | Map", "Slabs(Library) | Sweeps(Map)"), "solve (Factor | Iterative)"),
    (('NoRead, ""', 'Unrouted, ""'), "unrouted rose from 1 to 2"),
    (('"add", Rest, Zip', '"add", Rest, Fill'), "moves rose from 2 to 3"),  # (a loop of its own could fill or copy)
    (('"add", Rest, Zip', '"add", Rest, Import | Export'), "moves rose from 2 to 3"),
    (('"add", Rest, Zip', '"add", Rest, NoRead'), "moves rose from 2 to 3"),  # (or work its values from the arguments)
    (('Rest, Zip, ""', 'Rest, Zip, "no case"'), "exempt rose from 1 to 2"),
])
def test_the_operator_tables_two_forms_count_the_same(change, asks, tmp_path):
    """A row's reads and routes as two columns, or as one of steps: a count compares across the change, and what a
    row lets through beyond the default asks for Bror in either form."""
    base = planted(tmp_path, OPERATORS, TWO_COLUMNS)
    out = report(base, planted(tmp_path, OPERATORS, STEPS.replace(*change, 1), base)).decode()
    assert asks in out if asks else out == ""


PHRASE = check_pr_rules.SIGNOFF_PHRASE


def review(i, state, body="", login="BrorH", at="h"):
    return {"id": i, "state": state, "body": body, "user": {"login": login}, "commit_id": at}


@pytest.mark.parametrize("reviews, signed", [
    ([], None),
    ([review(1, "COMMENTED", PHRASE)], 1),  # (the agents' PRs are his: he cannot approve them)
    ([review(1, "APPROVED", PHRASE)], 1),
    ([review(1, "APPROVED", "looks fine")], None),  # (an approval without the phrase is no sign-off)
    ([review(1, "COMMENTED", PHRASE, at="old")], None),  # (a new push asks again)
    ([review(1, "COMMENTED", PHRASE, login="someone")], None),
    ([review(1, "COMMENTED", PHRASE), review(2, "CHANGES_REQUESTED", "no")], None),  # (taken back)
    ([review(1, "DISMISSED", PHRASE)], None),
    ([review(1, "COMMENTED", PHRASE), review(2, "COMMENTED", "a typo on line 3")], 1),  # (a remark keeps it)
])
def test_who_signs_off(reviews, signed):
    assert check_pr_rules.signed_off(reviews, "h") == signed


def test_a_raised_bypass_count_and_a_layer_without_a_block_ask_for_bror(tmp_path):
    """A cost of a routine's own, declared by raising its count; a layer declared to need no block."""
    import json
    path = "tools/bypass_ratchet.json"
    counts = json.loads(git("show", f"HEAD:{path}"))
    counts["own_costs"]["src/math/Planted.cpp"] = 1
    out = report("HEAD", planted(tmp_path, path, json.dumps(counts))).decode()
    assert "own_costs rose" in out
    table = json.loads(git("show", "HEAD:tools/layers.json"))
    table["run.threads"] = [{"how": "none", "bypass": "none", "reason": "planted: nothing to see here at all"}]
    out = report("HEAD", planted(tmp_path, "tools/layers.json", json.dumps(table))).decode()
    assert "run.threads: declared to need no block" in out and "run.threads: a ratchet lock was removed" in out


# --- the label `layer-guards` counts only by the maintainer's hand (check_pr_rules.by_hand) ----------------


def label_event(name: str = "layer-guards", login: str = "BrorH", app: str | None = None) -> dict:
    return {"event": "labeled", "label": {"name": name}, "actor": {"login": login},
            "performed_via_github_app": {"slug": app} if app else None}


@pytest.mark.parametrize("events,counts", [
    ([], False),
    ([label_event()], True),
    ([label_event(app="claude")], False),
    ([label_event(), label_event(app="claude")], False),  # (the last one to set it)
    ([label_event(app="claude"), label_event()], True),
    ([label_event(login="someone")], False),
])
def test_the_guards_label_counts_only_by_the_maintainers_hand(events, counts):
    given = {"layer-guards", "docs-unchanged"}
    assert check_pr_rules.by_hand(given, events) == (given if counts else {"docs-unchanged"})
