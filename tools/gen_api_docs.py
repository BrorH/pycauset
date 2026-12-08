"""Generate the API pages of the public functions from their docstrings (PLAN 5.2).

The docstring is the one source: NumPy style (a summary, then `Parameters`, `Returns`,
`Raises`, `Notes`, `Examples`, `See Also` sections, each a title underlined with dashes). This
writes `documentation/docs/functions/pycauset.<name>.md` for every public function whose
docstring has sections, with the signature taken from the function itself. The Parameters must
name exactly the signature's parameters (``**kwargs`` aside), or the page is refused.

    PYTHONPATH=python python tools/gen_api_docs.py          # write the pages
    PYTHONPATH=python python tools/gen_api_docs.py --check  # exit 1 if a page is out of date

`tests/engine/test_api_docs.py` runs the check; `test_doc_snippets.py` runs the examples.
"""
from __future__ import annotations

import inspect
import pathlib
import re
import sys
import textwrap

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAGES = ROOT / "documentation" / "docs" / "functions"
MARKER = "<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->"
SECTIONS = ("Parameters", "Returns", "Raises", "Notes", "Examples", "See Also")


def split_sections(doc: str) -> tuple[str, dict[str, str]]:
    """(summary, {section: body}) of a NumPy-style docstring."""
    lines = doc.splitlines()
    heads = [i for i in range(len(lines) - 1)
             if lines[i].strip() in SECTIONS and re.fullmatch(r"-{3,}", lines[i + 1].strip())]
    summary = "\n".join(lines[: heads[0]] if heads else lines).strip()
    sections: dict[str, str] = {}
    for k, i in enumerate(heads):
        end = heads[k + 1] if k + 1 < len(heads) else len(lines)
        sections[lines[i].strip()] = textwrap.dedent("\n".join(lines[i + 2: end])).strip("\n")
    return summary, sections


def entries(body: str) -> list[tuple[str, str]]:
    """`name : type` (or `type`) lines, each followed by its indented description."""
    out: list[tuple[str, list[str]]] = []
    for line in body.splitlines():
        if line and not line[0].isspace():
            out.append((line.strip(), []))
        elif out:
            out[-1][1].append(line.strip())
    return [(head, " ".join(x for x in desc if x)) for head, desc in out]


def _default(v: object) -> str:
    if type(v).__name__ == "object":  # the keyword sentinels NumPy calls <no value>
        return "<no value>"
    return repr(v)


def signature(name: str, fn: object) -> tuple[str, list[str]]:
    """`pycauset.name(a, b=1, *, c=None)` without annotations, and the parameter names."""
    sig = inspect.signature(fn)
    parts, names, star = [], [], False
    for p in sig.parameters.values():
        if p.kind is p.VAR_POSITIONAL:
            parts.append(f"*{p.name}")
            star = True
            continue
        if p.kind is p.VAR_KEYWORD:
            parts.append(f"**{p.name}")
            continue
        if p.kind is p.KEYWORD_ONLY and not star:
            parts.append("*")
            star = True
        parts.append(p.name if p.default is p.empty else f"{p.name}={_default(p.default)}")
        names.append(p.name)
    return f"pycauset.{name}({', '.join(parts)})", names


# The docs' wiki-link plugin reads `[[...]]` as a link even inside code: nested lists are
# written `[ [1, 2], [3, 4] ]` (a link starts with a folder of the documentation).
_LINK = re.compile(r"\[\[(docs|guides|internals|project|dev)/")


def render(name: str, fn: object) -> str:
    doc = inspect.getdoc(fn) or ""
    for m in re.finditer(r"\[\[", doc):
        if not _LINK.match(doc, m.start()):
            raise ValueError(f"pycauset.{name}: `[[` that is not a link (write nested lists as `[ [`)")
    summary, sec = split_sections(doc)
    sig, names = signature(name, fn)
    documented = [h.split(":")[0].strip() for h, _ in entries(sec.get("Parameters", ""))]
    if documented != names:
        raise ValueError(f"pycauset.{name}: Parameters {documented} do not match the signature {names}")
    # Front matter first: the search ranks a function's own page above the pages mentioning it,
    # so its exact name and Enter open it.
    out = ["---", "search:", "  boost: 10", "---", MARKER, f"# pycauset.{name}", "", "```python", sig, "```", "",
           summary, ""]
    for title in ("Parameters", "Returns", "Raises"):
        if title not in sec:
            continue
        out += [f"## {title}", ""]
        for head, desc in entries(sec[title]):
            if ":" in head and not head.startswith("[["):
                what, kind = (x.strip() for x in head.split(":", 1))
                item = f"* **{what}** (*{kind}*)"
            else:
                item = f"* **{head}**"
            out.append(f"{item}: {desc}" if desc else item)
        out.append("")
    if "Notes" in sec:
        out += ["## Notes", "", sec["Notes"], ""]
    if "Examples" in sec:
        out += ["## Examples", "", "```python", sec["Examples"], "```", ""]
    if "See Also" in sec:
        out += ["## See also", ""]
        for head, desc in entries(sec["See Also"]):
            # `name : what it is` (NumPy's form), or a ready link to a guide ([[guides/...|...]]).
            if not head.startswith("[[") and ":" in head:
                head, inline = (x.strip() for x in head.split(":", 1))
                desc = f"{inline} {desc}".strip()
            link = head if head.startswith("[[") else f"[[docs/functions/pycauset.{head}.md|pycauset.{head}]]"
            out.append(f"* {link}: {desc}" if desc else f"* {link}")
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def documented_functions() -> dict[str, object]:
    """Public functions whose docstring has NumPy sections (the migrated ones)."""
    import pycauset as pc

    out = {}
    # __all__, and the functions with a page that stay out of `import *` (max, min: builtins).
    paged = {p.stem.split(".", 1)[1] for p in PAGES.glob("pycauset.*.md")}
    for name in sorted(set(pc.__all__) | paged):
        fn = getattr(pc, name, None)
        if not inspect.isfunction(fn) or not fn.__module__.startswith("pycauset."):
            continue
        _, sec = split_sections(inspect.getdoc(fn) or "")
        if sec:
            out[name] = fn
    return out


def main(check: bool) -> int:
    stale = []
    for name, fn in documented_functions().items():
        page = PAGES / f"pycauset.{name}.md"
        text = render(name, fn)
        if page.exists() and page.read_text(encoding="utf-8") == text:
            continue
        stale.append(page.name)
        if not check:
            page.write_text(text, encoding="utf-8")
    if check and stale:
        print("out of date (run tools/gen_api_docs.py):", ", ".join(stale))
        return 1
    if not check:
        print(f"wrote {len(stale)} page(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main("--check" in sys.argv))
