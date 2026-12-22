"""Report the documentation habits Documentation Protocol section 4 rules out, page by page.

    python tools/check_docs_style.py            # README and every page of the site
    python tools/check_docs_style.py PAGE ...   # some pages

Mechanical checks only (the judgement calls are the protocol's): printing a class name, words
that go stale, print-and-comment examples, `@` in examples, em and en dashes, and PyCauset names
in running text without a link to their page. Exit 1 when anything is found.
"""
from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
STALE = re.compile(r"\b(this release|currently|at the moment|recently|for now|as of now)\b", re.I)
PRINT_COMMENT = re.compile(r"^\s*print\(.*\)\s*#")
TYPE_NAME = re.compile(r"type\([^)]*\)\.__name__")
MATMUL = re.compile(r"\w\s@\s\w")
DASH = re.compile("[–—]")
# `pc.name` or `pycauset.name` in backticks, not already the text of a link
# Our working notes: who decided what and when, the review records, release codenames.
INTERNAL = re.compile(r"\b(maintainer|[Cc]atalog \d+|BUG_CATALOG\.md|documentation/dev/|R1\.md|R2\.md|NEXT\.md|LOG\.md|"
                      r"[Ss]ession \d+|Release 1|R1|R2)\b")
# On the developer pages (internals, project) pointers to design files are fine; names, dates
# of decisions and record numbers are not.
PERSONAL = re.compile(r"\b(maintainer|[Cc]atalog \d+|[Ss]ession \d+)\b")
UNLINKED = re.compile(r"(?<!\[)`(?:pc|pycauset)\.[A-Za-z_][\w.]*(?:\([^`]*\))?`(?!\]\()")


def pages(args: list[str]) -> list[pathlib.Path]:
    if args:
        return [pathlib.Path(a).resolve() for a in args]
    # documentation/dev/ holds the working records (plans, the bug catalog, design records): not on
    # the site, and they name decisions and record numbers by design.
    dev = ROOT / "documentation" / "dev"
    return [ROOT / "README.md",
            *sorted(p for p in (ROOT / "documentation").rglob("*.md") if dev not in p.parents)]


def check(page: pathlib.Path) -> list[str]:
    found = []
    in_code = False
    rel = page.relative_to(ROOT).as_posix()
    user_page = not rel.startswith(("documentation/internals/", "documentation/project/"))
    protocol = rel.endswith("Documentation Protocol.md")  # (it names the patterns it rules out)
    for n, line in enumerate(page.read_text(encoding="utf-8").splitlines(), 1):
        if line.lstrip().startswith("```"):
            in_code = not in_code
            continue
        where = f"{page.relative_to(ROOT)}:{n}"
        if DASH.search(line):
            found.append(f"{where}: an em or en dash")
        m = (INTERNAL if user_page else PERSONAL).search(line)
        if m and not protocol:
            found.append(f"{where}: internal reference '{m.group(0)}'")
        if TYPE_NAME.search(line):
            found.append(f"{where}: prints a class name")
        if in_code:
            if PRINT_COMMENT.match(line):
                found.append(f"{where}: print-and-comment (use a pycon session)")
            if MATMUL.search(line.split("#")[0]):
                found.append(f"{where}: `@` in an example (use .dot)")
            continue
        if STALE.search(line):
            found.append(f"{where}: stale-prone word '{STALE.search(line).group(0)}'")
        for m in UNLINKED.finditer(line):
            found.append(f"{where}: {m.group(0)} without a link")
    return found


def main() -> int:
    found = [f for p in pages(sys.argv[1:]) for f in check(p)]
    print("\n".join(found) if found else "clean")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
