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

# Public functions whose docstring is not NumPy-style yet (their pages are hand-written). The
# migration removes names from here; a new function must come with a NumPy-style docstring.
NOT_YET = {
    "cholesky", "cond", "det", "determinant", "eig", "eig_skew", "eigh", "eigvals",
    "eigvals_arnoldi", "eigvals_skew", "eigvalsh", "inv", "lstsq", "lu", "matrix_rank", "pinv",
    "qr", "rank", "slogdet", "solve", "solve_triangular", "svd", "svdvals",
}


def test_generated_pages_are_up_to_date():
    assert gen.main(check=True) == 0


def test_every_public_function_has_a_numpy_style_docstring_or_is_listed():
    paged = {p.stem.split(".", 1)[1] for p in gen.PAGES.glob("pycauset.*.md")}
    python_functions = {n for n in set(pc.__all__) | paged if inspect.isfunction(getattr(pc, n, None))
                        and getattr(pc, n).__module__.startswith("pycauset.")}
    assert python_functions - set(gen.documented_functions()) == NOT_YET
