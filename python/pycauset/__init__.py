"""PyCauset: NumPy for causal sets. This module is the facade: it sets the OpenBLAS
environment before the engine loads, then re-exports the public API, which lives in
`_internal/api/` (settings, construct, compute, io, methods, plots)."""
from __future__ import annotations

try:
    from ._version import version as __version__
except ImportError:
    __version__ = "unknown"

import os as _os

# Thread pools: PyCauset's own (core/ParallelUtils.hpp), its OpenBLAS and NumPy's own bundled
# OpenBLAS share the cores (the engine uses no OpenMP). By default OpenBLAS spins ~2^28 cycles
# after a call, starving whichever pool runs next: a 1M-element dot took 1-4 ms instead of 0.1,
# NumPy's own matmul ran 1.7x slower next to us. OpenBLAS reads the timeout once
# when it loads, so it is set before the native module is imported (NumPy's OpenBLAS may already
# be loaded and keep its setting). A user value wins.
import sys as _sys

# NumPy imported first, with no timeout set: its OpenBLAS threads already spin after every call
# and PyCauset's BLAS operations next to them ran up to 50x slower (norm of 1024 x 1024: 32 ms
# instead of 0.6 ms). Nothing can be changed in NumPy's library now. The Performance
# Guide says how to avoid it; there is no import-time warning (it broke `-W error` for the usual
# import order). `_numpy_imported_first` records the case for diagnostics.
_numpy_imported_first = "numpy" in _sys.modules and "OPENBLAS_THREAD_TIMEOUT" not in _os.environ
# 2^18 cycles (~0.1 ms): long enough to keep threads awake between the many small BLAS calls
# inside one LAPACK factorization (at 2^4, qr / eigh / svd ran 2x slower), far shorter
# than the default 2^28 (~0.1 s) whose spinning starved the other pool (8 ms -> 28 ms).
_os.environ.setdefault("OPENBLAS_THREAD_TIMEOUT", "18")

from ._internal import context as _context
from ._internal.api import methods as _methods
from ._internal.api import settings as _settings
from ._internal.api.compute import (  # noqa: A004 (NumPy's names: sum, max, min)
    add,
    bitwise_and,
    bitwise_nand,
    bitwise_nor,
    bitwise_not,
    bitwise_or,
    bitwise_xnor,
    bitwise_xor,
    cholesky,
    compute_k,
    cond,
    cross,
    determinant,
    divide,
    dot,
    eig,
    eig_skew,
    eigh,
    eigvals,
    eigvals_arnoldi,
    eigvals_skew,
    eigvalsh,
    inv,
    invert,
    lstsq,
    lu,
    materialize,
    matmul,
    matrix_power,
    matrix_rank,
    max,
    min,
    multiply,
    norm,
    outer,
    pinv,
    qr,
    slogdet,
    solve,
    solve_triangular,
    subtract,
    sum,
    svd,
    svdvals,
    trace,
    vecdot,
)
from ._internal.api.construct import (
    antisymmetric,
    array,
    asarray,
    causal_matrix,
    causet,
    diag,
    diagonal,
    empty,
    hermitian,
    identity,
    matrix,
    ones,
    pauli_jordan,
    symmetric,
    vector,
    zeros,
)
from ._internal.api.io import (
    convert_file,
    load,
    load_npy,
    load_npz,
    save,
    save_npy,
    save_npz,
    set_export_max_bytes,
    to_numpy,
)
from ._internal.api.plots import plot, plot_causal_matrix, plot_embedding, plot_hasse, show
from ._internal.api.settings import (
    clear_io_traces,
    get_bool_print,
    get_memory_pool,
    get_memory_reserve,
    get_memory_threshold,
    last_io_trace,
    set_backing_dir,
    set_bool_print,
    set_io_trace,
    set_memory_pool,
    set_memory_reserve,
    set_memory_threshold,
    set_num_threads,
    set_progress,
)
from ._internal.api.settings import storage_root as _storage_root  # noqa: F401 (tests, diagnostics)
from ._internal.thunks import StaleThunkError as StaleThunkError
from ._internal.warnings import (
    PyCausetDTypeWarning as PyCausetDTypeWarning,
)
from ._internal.warnings import (
    PyCausetOverflowRiskWarning as PyCausetOverflowRiskWarning,
)
from ._internal.warnings import (
    PyCausetPerformanceWarning as PyCausetPerformanceWarning,
)
from ._internal.warnings import (
    PyCausetStorageWarning as PyCausetStorageWarning,
)
from ._internal.warnings import (
    PyCausetWarning as PyCausetWarning,
)

_native = _context.native

# Causal sets (R1: sprinkling into the Minkowski diamond, the order methods, synthetic
# orders). Fields, plots and the rest of the spacetime library are parked in
# experimental/physics.
from . import spacetime as spacetime  # noqa: E402
from . import synthetic as synthetic  # noqa: E402
from .causet import CausalSet  # noqa: E402

# Public dtype tokens (NumPy's names): the constructors take them, and a matrix's `.dtype`
# compares equal to them (and to NumPy's own dtypes). `int_` is NumPy's (int64; PyCauset's
# default for Python ints is int32); `uint` and `float_` meant something else than
# NumPy's (`float_` is gone from NumPy 2) and are gone.
int8 = "int8"
int16 = "int16"
int32 = "int32"
int64 = "int64"
int_ = "int64"
uint8 = "uint8"
uint16 = "uint16"
uint32 = "uint32"
uint64 = "uint64"
float16 = "float16"
float32 = "float32"
float64 = "float64"
bool_ = "bool"
bit = "bit"

# Complex float dtype tokens (Phase 3)
complex_float16 = "complex_float16"
complex_float32 = "complex_float32"
complex_float64 = "complex_float64"
complex64 = "complex_float32"
complex128 = "complex_float64"


# When True, pycauset prints one line to stderr per matmul, inverse, solve, save and load, and
# per change of the memory threshold or backing directory (_internal/debug.py, debug_mode.md).
debug_mode: bool = False

DenseMatrix = _native.DenseMatrix
TriangularMatrix = _native.TriangularMatrix
DiagonalMatrix = _native.DiagonalMatrix
IdentityMatrix = _native.IdentityMatrix
SymmetricMatrix = _native.SymmetricMatrix
AntiSymmetricMatrix = _native.AntiSymmetricMatrix
HermitianMatrix = _native.HermitianMatrix
SkewHermitianMatrix = _native.SkewHermitianMatrix
DenseVector = _native.DenseVector
UnitVector = _native.UnitVector

_settings.init()
_methods.install()


# Alias for IdentityMatrix
I = _native.IdentityMatrix  # noqa: E741 (public identity alias, NumPy convention)

# NumPy-compatible aliases: np.linalg.det -> det, np.linalg.matrix_rank -> rank shorthand.
det = determinant
rank = matrix_rank

def __getattr__(name):
    if name == "bool":
        return "bool"
    try:
        return getattr(_native, name)
    except AttributeError:
        # (The message named the private module, pycauset._pycauset.)
        raise AttributeError(f"module 'pycauset' has no attribute {name!r}") from None


def __dir__():
    # dir() lists a module's globals; the native names reached through __getattr__ above
    # (set_num_threads, get_num_threads, MatrixBase, VectorBase, ...) were missing from it, and
    # so from tab completion, although __all__ names them.
    # (Without the module's own imports: `annotations` (the __future__ feature) and `os` were
    # listed as if public; VERIFY 191.)
    return sorted((set(globals()) | set(__all__)) - {"annotations"})


# Native symbols that are internal machinery, not public API. They stay reachable
# as `pycauset.<name>` (via __getattr__) but are excluded from `__all__` so
# `from pycauset import *` does not surface implementation details.
_INTERNAL_NATIVE_EXPORTS = frozenset(
    {
        # Memory / I/O machinery.
        "MemoryGovernor",
        # Native storage plumbing (public API is set_backing_dir / save / load).
        "set_storage_root",
    }
)

__all__ = [
    name for name in dir(_native)
    if not name.startswith("_")
    and name not in _INTERNAL_NATIVE_EXPORTS
]

# Add pure-Python facade symbols (and any optional native symbols) to __all__.
# IMPORTANT: Only include names that actually resolve; otherwise
# `from pycauset import *` can fail if a symbol is not exported by the native module.
_extra_exports = [
    "plot_embedding",
    "plot",
    "plot_hasse",
    "plot_causal_matrix",
    "show",
    "causet",
    "pauli_jordan",
    "CausalSet",
    "spacetime",
    "synthetic",
    "save",
    "load",
    "to_numpy",
    "set_export_max_bytes",
    "set_backing_dir",
    "get_memory_threshold",
    "set_memory_threshold",
    "last_io_trace",
    "clear_io_traces",
    "set_io_trace",
    "set_memory_pool",
    "get_memory_pool",
    "set_memory_reserve",
    "set_progress",
    "set_bool_print",
    "get_bool_print",
    "get_memory_reserve",
    "matrix",
    "vector",
    "zeros",
    "ones",
    "empty",
    "load_npy",
    "load_npz",
    "save_npy",
    "save_npz",
    "convert_file",
    "causal_matrix",
    "DenseMatrix",
    "TriangularMatrix",
    "DiagonalMatrix",
    "IdentityMatrix",
    "SymmetricMatrix",
    "AntiSymmetricMatrix",
    "HermitianMatrix",
    "SkewHermitianMatrix",
    "DenseVector",
    "UnitVector",
    "matmul",
    "dot",
    "array",
    "asarray",
    "add",
    "subtract",
    "multiply",
    "divide",
    "norm",
    "compute_k",
    "bitwise_not",
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
    "bitwise_nand",
    "bitwise_nor",
    "bitwise_xnor",
    "inv",
    "invert",
    "solve",
    "lstsq",
    "slogdet",
    "cond",
    "eigh",
    "eigvalsh",
    "solve_triangular",
    "lu",
    "cholesky",
    "svd",
    "pinv",
    "trace",
    "determinant",
    "det",
    "svdvals",
    "matrix_rank",
    "rank",
    "matrix_power",
    "outer",
    "cross",
    "vecdot",
    "eig",
    "eigvals",
    "eigvals_skew",
    "eig_skew",
    "eigvals_arnoldi",
    "identity",
    "diag",
    "diagonal",
    "symmetric",
    "antisymmetric",
    "hermitian",
    "I",
    "MemoryHint",
    "AccessPattern",
    "debug_mode",
    "StaleThunkError",
]

for _name in _extra_exports:
    if _name in __all__:
        continue
    # pc.bool resolves via module __getattr__ (a module global named bool would
    # shadow the builtin), so it is recognized explicitly here.
    if _name in globals() or _name == "bool" or getattr(_native, _name, None) is not None:
        __all__.append(_name)

# Every public function, causal-set method and heavy matrix method names its operation for the
# progress line of long calls (operation_names.py; pycauset.set_progress turns the line off).
from ._internal import operation_names as _operation_names  # noqa: E402

_operation_names.install(globals(), [n for n in globals() if not n.startswith("_")], _native, CausalSet,
                         (_native.MatrixBase, _native.VectorBase))
