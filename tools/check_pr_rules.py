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

Benchmark database (BENCHMARKS.md, "The database"):
* it is append-only: a PR adds run files under benchmarks/db/, never changes or removes one;
* every added run file is a valid run (benchdb.validate: its name, place and fields);
* a PR that changes measured numbers (BENCHMARKS.md, documentation/dev/atlas/TIMING*.md) adds
  the runs they come from, unless it carries the label `no-benchmark-run` (a wording change);
* every benchmark script records its runs: each benchmarks/*.py (but benchdb.py and the guard),
  tests/atlas/timing.py and tools/speed_gate.py goes through benchdb (`Run(...)` and `.save()`)."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmarks"))
import benchdb  # noqa: E402

ENGINE = ("src", "include")
EXCEPTION = "net-positive-ok"
GROWTH = 150  # net engine lines a PR may add without saying why (18 of the ~125 engine PRs of 19-22 Dec were above it)
DOCS_AT = 60  # net engine lines past which a PR carries its documentation
NO_DOCS = "docs-unchanged"
DB = "benchmarks/db"
NUMBERS = ("BENCHMARKS.md", "documentation/dev/atlas/TIMING")  # files whose numbers come from runs
NO_RUN = "no-benchmark-run"
RECORDERS = ("tests/atlas/timing.py", "tools/speed_gate.py")  # besides benchmarks/*.py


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("head")
    ap.add_argument("--title", default="")
    ap.add_argument("--labels", default="")
    args = ap.parse_args()
    labels = {s.strip() for s in args.labels.split(",") if s.strip()}
    added, removed = delta(args.base, args.head)
    net = added - removed
    print(f"src + include: +{added} -{removed}, net {net:+d}")
    rc = 1 if benchmark_rules(args.base, args.head, labels) else 0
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
