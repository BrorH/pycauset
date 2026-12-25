"""The names progress lines give operations (core/LongRun.hpp: the bar of a long call).

Every public function of the package, every public method of a causal set and the heavy matrix
methods run between `_native._operation_enter(name)` and `_operation_exit()`, so the engine's
progress line says what is running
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
    "expm": "matrix exponential",
    "sqrtm": "matrix square root",
    "logm": "matrix logarithm",
    "invert": "inverse",
    "solve": "linear solve",
    "solve_triangular": "triangular solve",
    "lstsq": "least squares",
    "pinv": "pseudo-inverse",
    "qr": "QR decomposition",
    "lu": "LU decomposition",
    "lu_factor": "LU decomposition",
    "lu_solve": "linear solve",
    "cho_factor": "Cholesky decomposition",
    "cho_solve": "linear solve",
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
    "causet": "causal set",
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


def named(fn: Any, name: str, native: Any) -> Any:
    """`fn` run under the operation name `name`."""
    if getattr(fn, "__pycauset_named__", False):
        return fn

    enter, leave = native._operation_enter, native._operation_exit
    cname = name.encode()  # (kept alive here: the engine holds a pointer to it while fn runs)

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        enter(cname)
        try:
            return fn(*args, **kwargs)
        finally:
            leave()

    try:  # the stub generator reads `__signature__`, not `__wrapped__`
        wrapper.__signature__ = inspect.signature(fn)  # type: ignore[attr-defined]
    except (TypeError, ValueError):
        pass
    wrapper.__pycauset_named__ = True  # type: ignore[attr-defined]
    return wrapper


def install(namespace: dict, names: list[str], native: Any, method_owners: tuple, method_classes: tuple,
            modules: tuple = ()) -> None:
    """Names every public function of `namespace` (`names`) and of each module in `modules`
    (pc.synthetic), every public method of the classes in `method_owners` (CausalSet, the spaces'
    classes: sprinkle), and the heavy matrix methods of `method_classes`."""
    for name in names:
        fn = namespace.get(name)
        if not inspect.isfunction(fn) or name.startswith(_SKIP_PREFIXES) or name in _SKIP:
            continue
        namespace[name] = named(fn, label(name), native)
    for module in modules:
        for name, fn in list(vars(module).items()):
            if not name.startswith("_") and inspect.isfunction(fn) and fn.__module__ == module.__name__:
                setattr(module, name, named(fn, label(name), native))
    for owner in method_owners:
        for name, fn in list(vars(owner).items()):
            if name.startswith("_") or not inspect.isfunction(fn):
                continue
            setattr(owner, name, named(fn, label(name), native))
    for cls in method_classes:
        for name in ("sum", "prod", "cumsum", "cumprod", "mean", "std", "var", "argmax", "argmin", "ptp", "max", "min",
                     "any", "all", "astype", "copy", "dot", "tolist", "nonzero"):
            fn = cls.__dict__.get(name)
            if inspect.isfunction(fn):
                setattr(cls, name, named(fn, label(name), native))
