"""The function pages are generated from the docstrings (PLAN 5.2; tools/gen_api_docs.py)."""
from __future__ import annotations

import importlib.util
import inspect
import pathlib

import pycauset as pc

ROOT = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("gen_api_docs", ROOT / "tools" / "gen_api_docs.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

# Public Python functions whose docstring is not NumPy-style (their pages hand-written): none.
# A new function must come with a NumPy-style docstring.
NOT_YET: set[str] = set()


def test_generated_pages_are_up_to_date():
    assert gen.main(check=True) == 0


def test_every_public_function_has_a_numpy_style_docstring_or_is_listed():
    paged = {p.stem.split(".", 1)[1] for p in gen.PAGES.glob("pycauset.*.md")}
    python_functions = {n for n in set(pc.__all__) | paged if inspect.isfunction(getattr(pc, n, None))
                        and getattr(pc, n).__module__.startswith("pycauset.")}
    assert python_functions - set(gen.documented_functions()) == NOT_YET


def _class_pages():
    root = ROOT / "documentation" / "docs" / "classes"
    for page in sorted(root.rglob("pycauset.*.md")):
        name = page.stem.split(".")[-1]
        cls = getattr(pc, name, None) or getattr(pc.spacetime, name, None)
        if isinstance(cls, type):
            yield page, cls


def test_class_pages_name_every_public_member():
    # The class pages are prose (the engine classes' docstrings live in the bindings), so this
    # keeps them from drifting: a base class's page names every public member, another class's
    # page every member it adds to its bases (session 11, PLAN 5.2).
    import re

    gaps = {}
    for page, cls in _class_pages():
        text = page.read_text(encoding="utf-8")
        if cls.__name__ in ("MatrixBase", "VectorBase"):
            members = {n for n in dir(cls) if not n.startswith("_")}
        else:
            members = {n for n in vars(cls) if not n.startswith("_")}
            for base in cls.__mro__[1:]:
                members -= set(vars(base))
        missing = sorted(n for n in members if not re.search(r"\b" + re.escape(n) + r"\b", text))
        if missing:
            gaps[page.name] = missing
    assert not gaps, gaps
