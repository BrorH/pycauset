"""The per-PR rules that a diff can show and a tree cannot. Run by .github/workflows/pr-rules.yml
next to tools/check_dispatch.py; it diagnoses, it never fixes.

    python tools/check_pr_rules.py BASE_SHA HEAD_SHA --title "PR title" --labels "a,b"

Engine delta: a migration PR is one labelled `migration` or whose title says "migrat...". Its
net line delta over src/ and include/ must not be positive, unless it carries the label
`net-positive-ok` (the PR says why). Any other PR may grow the engine by at most GROWTH lines
net without that label. Growth itself is fine (a growing engine grows); the question past
GROWTH is whether the new code is a second copy of something the engine already has, or a case
that a general piece should cover: the description names the shared piece it extends (or why
none fits), the old copies it moved onto it, and carries the label. Every PR's delta is printed.

Documentation with the code: a PR that adds a file under src/ or include/, or grows them by more
than DOCS_AT lines net, also changes a page under documentation/ (Architecture.md, a design
note, an API page), unless it carries the label `docs-unchanged` (nothing a reader relies on
changed).

The layers' guards (documentation/dev/design/LAYER_ENFORCEMENT.md §6), judged from the diff alone
(the table and the lists are read as data at both commits; nothing of the PR is run, so
.github/workflows/layer-guards.yml runs this part from the base branch's copy: `--only layers`):
* a PR that changes a guard file (check_layers.GUARDS: the keys, the planted cases, the table of
  locks, the checks themselves) carries the label `layer-guards`;
* an **exception** (a file added to a key's legacy list, a bypass count of tools/layers.json that
  rises in total or is removed, a new shared layer with an open lock, a lock of an existing layer
  opened or removed, a layer declared to need no block, a door that lost its mark, a place on the
  compiler's list that no longer waits by its status alone) is never red and never green:
  `--only signoff` lists the PR's exceptions, and
  .github/workflows/bror-signoff.yml holds the required status "Bror's sign-off" at pending
  (yellow) until Bror himself signs off in a review at its head commit (SIGNOFF.md). Without an exception
  that status is green. A bypass that is not declared this way does not compile, or fails a check.
The `layer-guards` label is the maintainer's to give: a thread asks for it with its reason. It counts
only when the maintainer set it by hand (by_hand): an agent acts under his account, but through the
Claude GitHub App, which GitHub writes in the label's event (`performed_via_github_app`). The workflows
save the PR's events and name the file in PYCAUSET_LABEL_EVENTS; with no events the label does not count.

Benchmark database (BENCHMARKS.md, "The database"):
* it is append-only: a PR adds run files under benchmarks/db/, never changes or removes one;
* every added run file is a valid run (benchdb.validate: its name, place and fields);
* a PR that changes measured numbers (BENCHMARKS.md, documentation/dev/atlas/TIMING*.md) adds
  the runs they come from, unless it carries the label `no-benchmark-run` (a wording change);
* every benchmark script records its runs: each benchmarks/*.py (but benchdb.py and the guard),
  tests/atlas/timing.py and tools/speed_gate.py goes through benchdb (`Run(...)` and `.save()`)."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmarks"))
import benchdb  # noqa: E402
import check_doors  # noqa: E402
import check_layers  # noqa: E402

ENGINE = ("src", "include")
EXCEPTION = "net-positive-ok"
GROWTH = 150  # net engine lines a PR may add without saying why (18 of the ~125 engine PRs of 19-22 Dec were above it)
DOCS_AT = 60  # net engine lines past which a PR carries its documentation
NO_DOCS = "docs-unchanged"
DB = "benchmarks/db"
NUMBERS = ("BENCHMARKS.md", "documentation/dev/atlas/TIMING")  # files whose numbers come from runs
NO_RUN = "no-benchmark-run"
RECORDERS = ("tests/atlas/timing.py", "tools/speed_gate.py")  # besides benchmarks/*.py
GUARDS_LABEL = "layer-guards"  # (counts only when the maintainer set it by hand)
MAINTAINER = "BrorH"
SIGNOFF_PHRASE = "I sign off on these exceptions"  # (an approving review by the maintainer at the head commit, with it)
LAYERS_TABLE = "tools/layers.json"


def by_hand(labels: set[str], events: list[dict]) -> set[str]:
    """`labels` without `layer-guards` when the maintainer did not set it by hand: the last event that
    set it is his and went through no GitHub App (an agent's goes through Claude's)."""
    last = next((e for e in reversed(events) if e.get("event") == "labeled" and e["label"]["name"] == GUARDS_LABEL), {})
    hand = (last.get("actor") or {}).get("login") == MAINTAINER and not last.get("performed_via_github_app")
    return labels if hand else labels - {GUARDS_LABEL}


def delta(base: str, head: str) -> tuple[int, int]:
    out = subprocess.run(["git", "diff", "--numstat", f"{base}...{head}", "--", *ENGINE],
                         capture_output=True, text=True, check=True).stdout
    added = removed = 0
    for line in out.splitlines():
        a, r, _ = line.split("\t", 2)
        if a != "-":  # binary files
            added, removed = added + int(a), removed + int(r)
    return added, removed


def benchmark_rules(base: str, head: str, labels: set[str]) -> list[str]:
    out = subprocess.run(["git", "diff", "--name-status", "--no-renames", f"{base}...{head}"],
                         capture_output=True, text=True, check=True).stdout
    changes = [line.split("\t", 1) for line in out.splitlines()]
    bad = []
    added = []
    for status, path in changes:
        if path.startswith(DB + "/"):
            if status == "A":
                added.append(path)
            else:
                bad.append(f"{path}: the benchmark database is append-only (status {status}); add a new run instead")
    for path in added:
        bad += benchdb.validate(Path(path))
    numbers = [p for _, p in changes if p.startswith(NUMBERS)]
    if numbers and not added and NO_RUN not in labels:
        bad.append(f"{', '.join(numbers)} changed but no run was added under {DB}/: commit the runs the numbers "
                   f"come from (the scripts record them), or label the PR `{NO_RUN}` if no number changed")
    scripts = [p for p in sorted(Path("benchmarks").glob("*.py")) if p.name not in ("benchdb.py", "guard.py")]
    scripts += [Path(p) for p in RECORDERS]
    for p in scripts:
        text = p.read_text(encoding="utf-8")
        if "benchdb" not in text or "Run(" not in text or ".save()" not in text:
            bad.append(f"{p}: a benchmark script records its runs through benchmarks/benchdb.py (Run(...), .save())")
    print(f"benchmark database: {len(added)} run(s) added" + "".join(f"\n  {b}" for b in bad))
    return bad


def docs_rule(base: str, head: str, net: int, labels: set[str]) -> list[str]:
    out = subprocess.run(["git", "diff", "--name-status", "--no-renames", f"{base}...{head}"],
                         capture_output=True, text=True, check=True).stdout
    changes = [line.split("\t", 1) for line in out.splitlines()]
    new = [p for st, p in changes if st == "A" and p.startswith(tuple(e + "/" for e in ENGINE))]
    if not new and net <= DOCS_AT:
        return []
    if any(p.startswith("documentation/") for _, p in changes) or NO_DOCS in labels:
        return []
    why = f"adds {', '.join(new)}" if new else f"grows src + include by {net:+d} lines"
    return [f"this PR {why} but changes no page under documentation/: say where the new code sits "
            f"(Architecture.md, its design note, its API page), or label the PR `{NO_DOCS}` if nothing a reader "
            f"relies on changed"]


def _at(sha: str, path: str) -> str | None:
    """`path` as it is at commit `sha` (None: not there)."""
    r = subprocess.run(["git", "show", f"{sha}:{path}"], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def _table_at(sha: str) -> dict[str, list[dict]]:
    text = _at(sha, LAYERS_TABLE)
    return {k: v for k, v in json.loads(text).items() if not k.startswith("_")} if text else {}




def _count_at(shas: tuple[str, str], path: str) -> tuple[str | None, str | None]:
    """The count file `path` at both commits. In the compiler's list a function that moved to another file with
    all its uses is followed first (check_doors.follow_moves), so a move is no rise."""
    was, now = (_at(sha, path) for sha in shas)
    if path == check_layers.DOORS and was is not None and now is not None:
        old, new = check_doors.parse(was), check_doors.parse(now)
        was = check_doors.write(check_doors.follow_moves(old, new))
    return was, now


def marks_removed(old: dict[str, str], new: dict[str, str]) -> list[str]:
    """The doors whose mark (PYCAUSET_DOOR, core/Doors.hpp) went while the door stayed: `old` and `new` are the
    engine's files. A declaration that stands there unmarked, or a name that lost its last mark and is still called."""
    mark = re.compile(r"PYCAUSET_DOOR\((\w+)\)\s*")
    def doors(files: dict[str, str]) -> dict[tuple[str, str], list[tuple[str, str]]]:
        found: dict[tuple[str, str], list[tuple[str, str]]] = {}
        for file, text in files.items():
            for line in text.splitlines():
                if (m := mark.search(line)) and not line.lstrip().startswith(("//", "#")):
                    plain = mark.sub("", line).strip()
                    found.setdefault((m[1], check_doors.door_name(re.sub(r"\s*[:={;].*", "", plain.split("(")[0]))),
                                     []).append((file, plain))
        return found

    was, now, out = doors(old), doors(new), []
    for (kind, name), places in sorted(was.items()):
        for file, plain in places:
            if any(line.strip() == plain for line in new.get(file, "").splitlines()):
                out.append(f"{file}: {name} is no longer marked as a door ({kind}): its uses leave the compiler's list")
        if (kind, name) not in now and any(re.search(rf"\b{name}\s*[(<]", text) for text in new.values()):
            out.append(f"{name}: no declaration is marked as a door ({kind}) any more, and it is still used")
    return out


def called_settled(old: tuple[str | None, str | None], new: tuple[str | None, str | None]) -> list[str]:
    """The places that the PR says wait for nothing (`stays`, `held`) and that did not say so before: a list that
    empties by a new word is not work done. `old` and `new`: (the compiler's list, the hand-kept rows)."""
    out = []
    readers = ((check_layers.DOORS, lambda text: check_doors.settled(check_doors.parse(text))),
               (check_layers.DOORS_BY_HAND, check_doors.settled_by_hand))
    for (path, read), was, now in zip(readers, old, new):
        if was is None:
            continue
        if now is None:
            out.append(f"{path}: the file is gone, and with it what waits")
            continue
        before = read(was)
        out += [f"{path}: {at}: {n} place(s) said to wait for nothing (stays / held), it was {before.get(at, 0)}: "
                "work that is called settled, not done" for at, n in sorted(read(now).items()) if n > before.get(at, 0)]
    return out


def _engine_at(sha: str) -> dict[str, str]:
    files = subprocess.run(["git", "grep", "-lE", "[(]", sha, "--", *ENGINE], capture_output=True,
                           text=True).stdout.splitlines()
    names = [f.split(":", 1)[1] for f in files]
    blob = subprocess.run(["git", "cat-file", "--batch"], input="".join(f"{sha}:{f}\n" for f in names).encode(),
                          capture_output=True).stdout
    out, at = {}, 0
    for f in names:
        end = blob.index(b"\n", at)
        n = int(blob[at:end].split()[2])
        out[f] = blob[end + 1:end + 1 + n].decode(errors="replace")
        at = end + 2 + n
    return out


def layer_rules(base: str, head: str, labels: set[str]) -> tuple[list[str], list[str]]:
    """(the guard rules broken: red; the PR's exceptions to the shared layers: Bror's sign-off)"""
    merge_base = subprocess.run(["git", "merge-base", base, head], capture_output=True, text=True,
                                check=True).stdout.strip()
    out = subprocess.run(["git", "diff", "--name-only", "--no-renames", f"{merge_base}", head],
                         capture_output=True, text=True, check=True).stdout
    changed = out.splitlines()
    msgs = []
    if _at(base, "tools/check_layers.py") is None:
        print("layer guards: the base branch has none yet (they arrive with this PR)")
        return msgs, []
    guards = [p for p in changed if any(p.startswith(g) if g.endswith("/") else p == g for g in check_layers.GUARDS)]
    if guards and GUARDS_LABEL not in labels:
        msgs.append(f"this PR changes the layers' guards ({', '.join(guards)}): they change only with the label "
                    f"`{GUARDS_LABEL}`, which the maintainer sets by hand (one an agent sets does not "
                    f"count; LAYER_ENFORCEMENT.md, Guarding the guards). Say in "
                    f"the description what changes and why, and ask for it")
    old, new = _table_at(merge_base), _table_at(head)
    grew = []
    count = lambda locks, how: sum(1 for lock in locks if lock.get("how") == how)  # noqa: E731
    for key, locks in new.items():
        if old and key not in old and count(locks, "open"):
            grew.append(f"{key}: a new shared layer with an open lock: a layer arrives locked "
                        f"(Adding Shared Layers.md)")
        if key in old and count(locks, "open") > count(old[key], "open"):
            grew.append(f"{key}: a lock was opened")
        if old and count(locks, "none") > count(old.get(key, []), "none"):
            grew.append(f"{key}: declared to need no block")
        for how in ("key", "ratchet"):
            if key in old and count(locks, how) < count(old[key], how):
                grew.append(f"{key}: a {how} lock was removed")
    for key in old:
        if key not in new:
            grew.append(f"{key}: the layer left tools/layers.json")
    for path in sorted(set(check_layers.legacy_lists(old)) | set(check_layers.legacy_lists(new))):
        was, now = _at(merge_base, path), _at(head, path)
        if was is None:
            continue  # (a new key's list: the guards label covers its PR)
        added = sorted(set(check_layers.quoted(now or "")) - set(check_layers.quoted(was)))
        if added:
            grew.append(f"{path}: {', '.join(added)} added: a legacy list only shrinks (move the code onto the layer)")
    counts = sorted({(f, n) for t in (old, new) for locks in t.values() for lock in locks
                     for f, n in lock.get("counts", ())})
    for path, name in counts:
        texts = _count_at((merge_base, head), path)
        was, now = (None if text is None else check_layers.total(text, path, name) for text in texts)
        if was is not None and now is None:
            grew.append(f"{path}: the count {name} is gone (it was {was})")
        if was is not None and now is not None and now > was:
            grew.append(f"{path}: {name} rose from {was} to {now}: a bypass count only goes down")
            continue
        old_e, new_e = (None if text is None else check_layers.entries(text, path, name) for text in texts)
        added = sorted(k for k, n in (new_e or {}).items() if old_e is not None and n > old_e.get(k, 0))
        if added:  # (the count did not rise, but an entry is new: one taken out, another let in)
            grew.append(f"{path}: {name} gains {', '.join(added)}: a new entry in a list that only shrinks")
    lists = (_count_at((merge_base, head), path) for path in (check_layers.DOORS, check_layers.DOORS_BY_HAND))
    grew += called_settled(*zip(*lists))
    if any(p.startswith(ENGINE) for p in changed):
        grew += marks_removed(_engine_at(merge_base), _engine_at(head))
    floors = sorted({(f, n) for t in (old, new) for locks in t.values() for lock in locks
                     for f, n in lock.get("floors", ())})
    for path, name in floors:
        was, now = (None if (text := _at(sha, path)) is None else check_layers.members(text, path, name)
                    for sha in (merge_base, head))
        if was is not None and now is not None and was - now:
            grew.append(f"{path}: {', '.join(sorted(was - now))} left the set {name}: it only grows")
    return msgs, grew


SIGNOFF_TEXT = """\
## This PR needs Bror personally

This PR makes an **exception to the shared layers**: it lets code go around them.
An agent cannot approve this, and neither can a thread or the coordinator. Only Bror can.

**Why the rule exists.** The shared layers decide memory, disk reads and writes and working
memory in one place. Every operation that decided these things itself was a source of the memory
and disk faults of December 2026: reads repeated many times over, gigabytes of scratch no plan
knew about, and results written twice. An exception route is sometimes right. But if agents may
take it on their own, it becomes the easy way out for every new operation, and the faults come
back. So each exception waits for a human decision.

**What it lets around the layers** (from tools/check_pr_rules.py):

{items}

**What to do, Bror:** read the PR's description. It must say why this code cannot use the
layer. If you accept the exception, open "Files changed", then "Review changes" (or "Submit
review"), write "{phrase}" in the box and submit it. "Comment" is fine: GitHub does not let
you approve a PR that is opened under your own account, as the agents' PRs are. The sign-off holds
for this commit only: a new push asks again. If you do not accept it, ask for the code to be moved
onto the layer.

(documentation/dev/design/SIGNOFF.md has the details.)"""


SIGNOFF_BY = "BrorH"


def signed_off(reviews: list[dict], head: str) -> int | None:
    """The review (its id) that signs off on the PR at `head`, from the API's list of reviews, or None.
    Bror's last review at `head` that says the phrase or takes a side decides: the phrase, in a
    review he approved or commented (a PR opened under his account cannot be approved by him, so a
    comment review counts), signs; a later "request changes" or a dismissal undoes it."""
    mine = [r for r in reviews if (r.get("user") or {}).get("login") == SIGNOFF_BY and r.get("commit_id") == head]
    deciding = [r for r in mine if SIGNOFF_PHRASE in (r.get("body") or "")
                or r.get("state") in ("APPROVED", "CHANGES_REQUESTED", "DISMISSED")]
    if not deciding:
        return None
    last = deciding[-1]
    ok = last.get("state") in ("APPROVED", "COMMENTED") and SIGNOFF_PHRASE in (last.get("body") or "")
    return last["id"] if ok else None


def signoff_report(grew: list[str]) -> str:
    return SIGNOFF_TEXT.format(items="\n".join(f"- {g}" for g in grew), phrase=SIGNOFF_PHRASE)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("head")
    ap.add_argument("--title", default="")
    ap.add_argument("--labels", default="")
    ap.add_argument("--only", default="", choices=("", "layers", "signoff"))
    args = ap.parse_args()
    labels = {s.strip() for s in args.labels.split(",") if s.strip()}
    events = os.environ.get("PYCAUSET_LABEL_EVENTS")
    given, labels = labels, by_hand(labels, json.loads(Path(events).read_text()) if events else [])
    if given - labels:
        print(f"the label `{GUARDS_LABEL}` does not count: {MAINTAINER} did not set it by hand")
    layers, grew = layer_rules(args.base, args.head, labels)
    if args.only == "signoff":  # (the report for Bror, empty when there is no exception; exit 0 either way)
        print(signoff_report(grew) if grew else "", end="")  # (empty means empty: the workflow tests it)
        return 0
    print("\n".join(layers) if layers else "layers' guards: unchanged, or changed with their labels")
    if grew:
        print("exceptions to the shared layers (not red: they wait for Bror's sign-off, bror-signoff.yml):\n  "
              + "\n  ".join(grew))
    if args.only == "layers":
        return 1 if layers else 0
    added, removed = delta(args.base, args.head)
    net = added - removed
    print(f"src + include: +{added} -{removed}, net {net:+d}")
    rc = 1 if benchmark_rules(args.base, args.head, labels) or layers else 0
    for msg in docs_rule(args.base, args.head, net, labels):
        print(msg)
        rc = 1
    migration = "migration" in labels or re.search(r"\bmigrat", args.title, re.I)
    limit = 0 if migration else GROWTH
    if net <= limit:
        return rc
    if EXCEPTION in labels:
        print(f"engine grows by {net:+d} lines, allowed by the `{EXCEPTION}` label (the description says why)")
        return rc
    if migration:
        print(f"migration PR with a net-positive engine delta ({net:+d}): a migration deletes the code it "
              f"replaces. Delete more, or label the PR `{EXCEPTION}` and say why in its description.")
    else:
        print(f"the engine grows by {net:+d} lines (more than {GROWTH}). Growth is fine; second copies are not. Say in "
              f"the description which shared piece this extends (or why none fits, and why this is the general form, "
              f"not a case of one), which old copies moved onto it, and label the PR `{EXCEPTION}`.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
