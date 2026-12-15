"""The names progress lines give operations (core/LongRun.hpp: the bar of a long call).

Every public function of the package, every public method of a causal set and the heavy matrix
methods run inside `_native._Operation(name)`, so the engine's progress line says what is running
("pycauset eigenvalues [#####-----] ..."). The outermost name stays: `pc.eigvalsh` calling
`pc.matrix` inside is "eigenvalues". Operators (`@`, `+`, comparisons, exports to NumPy) are
named in the bindings.
"""
from __future__ import annotations

import functools
import inspect
from typing import Any

# A readable name where the function's own is not one.
LABELS = {
    "eigvalsh": "eigenvalues",
    "eigvals": "eigenvalues",
    "eigh": "eigenvalues and vectors",
    "eig": "eigenvalues and vectors",
    "eigvals_skew": "eigenvalues (skew)",
    "eig_skew": "eigenpairs (skew)",
    "eigvals_arnoldi": "largest eigenvalues",
    "svd": "singular value decomp.",
    "svdvals": "singular values",
    "det": "determinant",
    "determinant": "determinant",
    "slogdet": "log-determinant",
    "inv": "inverse",
    "invert": "inverse",
    "solve": "linear solve",
    "solve_triangular": "triangular solve",
    "lstsq": "least squares",
    "pinv": "pseudo-inverse",
    "qr": "QR decomposition",
    "lu": "LU decomposition",
    "cholesky": "Cholesky decomposition",
    "matrix_rank": "matrix rank",
    "rank": "matrix rank",
    "cond": "condition number",
    "norm": "norm",
    "matmul": "matrix product",
    "matrix_power": "matrix power",
    "outer": "outer product",
    "dot": "dot product",
    "vecdot": "dot product",
    "causet": "sprinkling",
    "causal_matrix": "causal matrix",
    "pauli_jordan": "Pauli-Jordan matrix",
    "save": "save",
    "load": "load",
    "save_npy": "save", "save_npz": "save", "load_npy": "load", "load_npz": "load",
    "convert_file": "file conversion",
    "to_numpy": "export to NumPy",
    "materialize": "computing a lazy result",
    "matrix": "matrix (import)",
    "vector": "vector (import)",
    "array": "array (import)",
    "asarray": "array (import)",
    "astype": "type conversion",
    "tolist": "export to a list",
    "links": "links",
    "longest_chain": "longest chain",
    "layers": "layers",
}

# Settings and small queries: not operations.
_SKIP_PREFIXES = ("set_", "get_")
_SKIP = {"last_io_trace", "clear_io_traces", "debug_mode", "show"}


def label(name: str) -> str:
    return LABELS.get(name, name.replace("_", " "))


def named(fn: Any, name: str, operation: Any) -> Any:
    """`fn` run inside `operation(name)`."""
    if getattr(fn, "__pycauset_named__", False):
        return fn

    scope = operation(name)  # one per function: its scopes are the calling thread's

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with scope:
            return fn(*args, **kwargs)

    try:  # the stub generator reads `__signature__`, not `__wrapped__`
        wrapper.__signature__ = inspect.signature(fn)  # type: ignore[attr-defined]
    except (TypeError, ValueError):
        pass
    wrapper.__pycauset_named__ = True  # type: ignore[attr-defined]
    return wrapper


def install(namespace: dict, names: list[str], native: Any, causal_set: Any, method_classes: tuple) -> None:
    operation = native._Operation
    for name in names:
        fn = namespace.get(name)
        if not inspect.isfunction(fn) or name.startswith(_SKIP_PREFIXES) or name in _SKIP:
            continue
        namespace[name] = named(fn, label(name), operation)
    for name, fn in list(vars(causal_set).items()):
        if name.startswith("_") or not inspect.isfunction(fn):
            continue
        setattr(causal_set, name, named(fn, label(name), operation))
    for cls in method_classes:
        for name in ("sum", "mean", "max", "min", "any", "all", "astype", "copy", "dot", "tolist"):
            fn = cls.__dict__.get(name)
            if inspect.isfunction(fn):
                setattr(cls, name, named(fn, label(name), operation))
