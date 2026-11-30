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
    "add", "antisymmetric", "asarray", "bitwise_and", "bitwise_nand", "bitwise_nor", "bitwise_not",
    "bitwise_or", "bitwise_xnor", "bitwise_xor", "causal_matrix", "causet", "cholesky", "compute_k",
    "cond", "convert_file", "cross", "det", "determinant", "diag", "diagonal", "divide", "dot", "eig",
    "eig_skew", "eigh", "eigvals", "eigvals_arnoldi", "eigvals_skew", "eigvalsh", "empty", "hermitian",
    "identity", "inv", "invert", "load", "load_npy", "load_npz", "lstsq", "lu", "materialize", "matmul",
    "matrix", "matrix_power", "matrix_rank", "multiply", "norm", "ones", "outer", "pinv",
    "plot_causal_matrix", "plot_embedding", "plot_hasse", "qr", "rank", "save", "save_npy", "save_npz",
    "set_export_max_bytes", "show", "slogdet", "solve", "solve_triangular", "subtract", "sum", "svd",
    "svdvals", "symmetric", "to_numpy", "trace", "vecdot", "vector", "zeros",
}


def test_generated_pages_are_up_to_date():
    assert gen.main(check=True) == 0


def test_every_public_function_has_a_numpy_style_docstring_or_is_listed():
    python_functions = {n for n in pc.__all__ if inspect.isfunction(getattr(pc, n, None))
                        and getattr(pc, n).__module__.startswith("pycauset.")}
    assert python_functions - set(gen.documented_functions()) == NOT_YET
