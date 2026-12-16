"""The per-PR rule that a diff can show and a tree cannot: an engine migration PR removes more
code than it adds (R2, operator layer). Run by .github/workflows/pr-rules.yml next to
tools/check_dispatch.py; it diagnoses, it never fixes.

    python tools/check_pr_rules.py BASE_SHA HEAD_SHA --title "PR title" --labels "a,b"

A migration PR is one labelled `migration` or whose title says "migrat...". Its net line delta
over src/ and include/ must not be positive, unless it carries the label `net-positive-ok` (the
PR says why). Every PR's delta is printed."""

import argparse
import re
import subprocess
import sys

ENGINE = ("src", "include")
EXCEPTION = "net-positive-ok"


def delta(base: str, head: str) -> tuple[int, int]:
    out = subprocess.run(["git", "diff", "--numstat", f"{base}...{head}", "--", *ENGINE],
                         capture_output=True, text=True, check=True).stdout
    added = removed = 0
    for line in out.splitlines():
        a, r, _ = line.split("\t", 2)
        if a != "-":  # binary files
            added, removed = added + int(a), removed + int(r)
    return added, removed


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
    migration = "migration" in labels or re.search(r"\bmigrat", args.title, re.I)
    if not migration or net <= 0:
        return 0
    if EXCEPTION in labels:
        print(f"net-positive migration PR, allowed by the `{EXCEPTION}` label")
        return 0
    print(f"migration PR with a net-positive engine delta ({net:+d}): a migration deletes the code it "
          f"replaces. Delete more, or label the PR `{EXCEPTION}` and say why in its description.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
