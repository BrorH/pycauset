"""PyCauset: NumPy for causal sets. This module is the facade: it sets the OpenBLAS
environment before the engine loads, then re-exports the public API, which lives in
`_internal/api/` (settings, construct, compute, io, methods, plots)."""
from __future__ import annotations

try:
    from ._version import __version__
except ImportError:
    __version__ = "unknown"

import os as _os

# Thread pools: PyCauset's own (core/ParallelUtils.hpp), its OpenBLAS and NumPy's own bundled
# OpenBLAS share the cores (the engine uses no OpenMP). By default OpenBLAS spins ~2^28 cycles
# after a call, starving whichever pool runs next: a 1M-element dot took 1-4 ms instead of 0.1,
# NumPy's own matmul ran 1.7x slower next to us. OpenBLAS reads the timeout once, when it
# loads: set here for the libraries loaded after this line, and when the engine loads it gives
# the same value to every OpenBLAS already loaded (NumPy's, imported first: its threads spun
# after every NumPy call and PyCauset's calls next to them ran up to 50x slower; compute/cpu/
# BlasSpin.cpp). So the import order does not matter. A user value wins.
# 2^18 cycles (~0.1 ms): long enough to keep threads awake between the many small BLAS calls
# inside one LAPACK factorization (at 2^4, qr / eigh / svd ran 2x slower), far shorter
# than the default 2^28 (~0.1 s) whose spinning starved the other pool (8 ms -> 28 ms).
_os.environ.setdefault("OPENBLAS_THREAD_TIMEOUT", "18")

from ._internal import context as _context
from ._internal.api import methods as _methods
from ._internal.api import settings as _settings
from ._internal.api.arithmetic import (
    add,
    bitwise_and,
    bitwise_nand,
    bitwise_nor,
    bitwise_not,
    bitwise_or,
    bitwise_xnor,
    bitwise_xor,
    compute_k,
    cross,
    diff,
    divide,
    dot,
    inner,
    invert,
    kron,
    materialize,
    matmul,
    multi_dot,
    multiply,
    outer,
    subtract,
    tensordot,
    vecdot,
)
from ._internal.api.binary import (
    arctan2,
    copysign,
    float_power,
    floor_divide,
    fmax,
    fmin,
    fmod,
    gcd,
    heaviside,
    hypot,
    lcm,
    ldexp,
    left_shift,
    logaddexp,
    logaddexp2,
    logical_and,
    logical_or,
    logical_xor,
    maximum,
    minimum,
    mod,
    nextafter,
    power,
    remainder,
    right_shift,
)
from ._internal.api.binary import (
    divmod_ as divmod,  # noqa: A004 (NumPy's name)
)
from ._internal.api.build import build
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
    natural_labelling,
    ones,
    pauli_jordan,
    symmetric,
    vector,
    zeros,
)
from ._internal.api.eigen import (
    eig,
    eig_skew,
    eigh,
    eigvals,
    eigvals_arnoldi,
    eigvals_skew,
    eigvalsh,
)
from ._internal.api.elementwise import (
    angle,
    around,
    clip,
    conj,
    conjugate,
    imag,
    nan_to_num,
    real,
    round,  # noqa: A004 (NumPy's name)
)
from ._internal.api.indexing import argwhere, flatnonzero, nonzero, where
from ._internal.api.io import (
    convert_file,
    info,
    load,
    load_npy,
    load_npz,
    save,
    save_npy,
    save_npz,
    set_export_max_bytes,
    to_numpy,
)
from ._internal.api.linalg import (
    cho_factor,
    cho_solve,
    cholesky,
    cond,
    determinant,
    expm,
    inv,
    logm,
    lstsq,
    lu,
    lu_factor,
    lu_solve,
    matrix_power,
    matrix_rank,
    pinv,
    qr,
    slogdet,
    solve,
    solve_triangular,
    sqrtm,
    svd,
    svdvals,
)
from ._internal.api.plots import plot, plot_causal_matrix, plot_embedding, plot_hasse, show
from ._internal.api.reductions import (  # noqa: A004 (NumPy's names: sum, max, min)
    argmax,
    argmin,
    count_nonzero,
    cumprod,
    cumsum,
    max,
    mean,
    min,
    nancumprod,
    nancumsum,
    nanmax,
    nanmean,
    nanmin,
    nansum,
    norm,
    prod,
    ptp,
    std,
    sum,
    trace,
    var,
)
from ._internal.api.settings import (
    clear_io_traces,
    get_bool_print,
    get_memory_limit,
    get_memory_pool,
    get_memory_reserve,
    last_io_trace,
    set_backing_dir,
    set_bool_print,
    set_io_trace,
    set_memory_limit,
    set_memory_pool,
    set_memory_reserve,
    set_num_threads,
    set_order_route,
    set_progress,
)
from ._internal.api.settings import storage_root as _storage_root  # noqa: F401 (tests, diagnostics)
from ._internal.api.shapes import (
    arange,
    block,
    concatenate,
    eye,
    flip,
    fliplr,
    flipud,
    full,
    hstack,
    linspace,
    ravel,
    reshape,
    tri,
    tril,
    triu,
    vstack,
)
from ._internal.api.ufuncs import (  # noqa: A004 (NumPy's name: abs)
    abs,
    absolute,
    arccos,
    arccosh,
    arcsin,
    arcsinh,
    arctan,
    arctanh,
    cbrt,
    ceil,
    cos,
    cosh,
    deg2rad,
    degrees,
    exp,
    exp2,
    expm1,
    fabs,
    floor,
    iscomplex,
    isfinite,
    isinf,
    isnan,
    isneginf,
    isposinf,
    isreal,
    log,
    log1p,
    log2,
    log10,
    logical_not,
    rad2deg,
    radians,
    reciprocal,
    rint,
    sign,
    signbit,
    sin,
    sinh,
    sqrt,
    square,
    tan,
    tanh,
    trunc,
)
from ._internal.warnings import (
    PyCausetDTypeWarning as PyCausetDTypeWarning,
)
from ._internal.warnings import (
    PyCausetLinAlgWarning as PyCausetLinAlgWarning,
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

# Complex float dtype tokens
complex_float16 = "complex_float16"
complex_float32 = "complex_float32"
complex_float64 = "complex_float64"
complex64 = "complex_float32"
complex128 = "complex_float64"


# `pc.debug_mode = True`: one line to stderr per call of pc.matmul, pc.inv, pc.solve, save and
# load (not for operators such as A @ B), per change of the memory limit or backing directory
# (_internal/debug.py, debug_mode.md), and the engine's own decisions as it makes them: the
# routine each call chose, an object placed in a file instead of RAM (DebugTrace.hpp's events).
# A property of the module, so that setting it switches the engine's events too.
import sys as _sys  # noqa: E402

from ._internal.debug import PycausetModule as _PycausetModule  # noqa: E402

_sys.modules[__name__].__class__ = _PycausetModule

BlockMatrix = _native.BlockMatrix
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
    if name == "vis":  # the plots' module, imported on first use (it imports plotly)
        import importlib

        return importlib.import_module(".vis", __name__)
    try:
        return getattr(_native, name)
    except AttributeError:
        raise AttributeError(f"module 'pycauset' has no attribute {name!r}") from None


def __dir__():
    # dir() lists a module's globals plus __all__: the native names reached through __getattr__
    # above (set_num_threads, get_num_threads, MatrixBase, VectorBase, ...) are in __all__, so
    # they show in tab completion. `annotations` (the __future__ feature) is not public.
    return sorted((set(globals()) | set(__all__)) - {"annotations"})


# The public names, one list: `from pycauset import *` takes these. The dtype tokens and the
# warning classes stay out (documentation/internals/Public API Contract.md).
__all__ = [
    "AntiSymmetricMatrix", "BlockMatrix", "DenseMatrix", "DenseVector", "DiagonalMatrix", "HermitianMatrix",
    "IdentityMatrix", "MatrixBase", "SkewHermitianMatrix", "SymmetricMatrix", "TriangularMatrix", "UnitVector",
    "VectorBase", "cholesky", "cross", "eig", "eig_skew", "eigh", "eigvals", "eigvals_arnoldi", "eigvals_skew",
    "eigvalsh", "get_memory_limit", "get_num_threads", "lstsq", "lu", "lu_factor", "lu_solve", "cho_factor",
    "cho_solve", "materialize", "matrix_rank", "max", "min", "norm", "outer", "kron", "inner", "tensordot",
    "multi_dot", "diff", "pinv", "qr", "prod", "mean", "std",
    "var", "ptp", "argmax", "argmin", "count_nonzero", "nansum", "cumsum", "cumprod", "nancumsum",
    "nancumprod", "nanmax", "nanmin", "nanmean", "set_memory_limit",
    "set_num_threads", "solve", "sum", "svd", "plot_embedding", "plot", "plot_hasse", "plot_causal_matrix", "show",
    "build", "causet", "pauli_jordan", "CausalSet", "spacetime", "synthetic", "save", "load", "info", "to_numpy",
    "set_export_max_bytes", "set_backing_dir", "last_io_trace", "clear_io_traces", "set_io_trace", "set_order_route",
    "set_memory_pool", "get_memory_pool", "set_memory_reserve", "set_progress", "set_bool_print", "get_bool_print",
    "get_memory_reserve", "matrix", "vector", "zeros", "ones", "empty", "load_npy", "load_npz", "save_npy", "save_npz",
    "convert_file", "causal_matrix", "natural_labelling", "matmul", "dot", "array", "asarray", "add", "subtract",
    "multiply", "divide", "compute_k", "bitwise_not", "bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_nand",
    "bitwise_nor", "bitwise_xnor", "inv", "expm", "sqrtm", "logm", "invert", "slogdet", "cond", "solve_triangular",
    "trace", "determinant", "det", "svdvals", "rank", "matrix_power", "vecdot", "identity", "diag", "diagonal",
    "symmetric", "antisymmetric", "hermitian", "I", "debug_mode", "abs", "absolute", "sign", "sqrt", "cbrt", "square",
    "exp", "exp2", "expm1", "log", "log2", "log10", "log1p", "sin", "cos", "tan", "arcsin", "arccos", "arctan", "sinh",
    "cosh", "tanh", "arcsinh", "arccosh", "arctanh", "floor", "ceil", "trunc", "rint", "isnan", "isinf", "isfinite",
    "reshape", "ravel", "triu", "tril", "tri", "eye", "full", "arange", "linspace", "flip", "flipud", "fliplr",
    "concatenate", "hstack", "vstack", "block", "signbit", "isposinf", "isneginf", "logical_not", "isreal", "iscomplex",
    "floor_divide", "remainder", "mod", "fmod", "left_shift", "right_shift", "power", "divmod", "float_power",
    "maximum", "minimum", "fmax", "fmin", "gcd", "lcm", "logical_and", "logical_or", "logical_xor", "hypot", "arctan2",
    "copysign", "logaddexp", "logaddexp2", "heaviside", "nextafter", "ldexp", "reciprocal", "fabs", "deg2rad",
    "rad2deg", "radians", "degrees", "round", "around", "clip", "nan_to_num", "angle", "real", "imag", "conjugate",
    "conj", "nonzero", "argwhere", "flatnonzero", "where",
]

# Every public function, causal-set method and heavy matrix method names its operation for the
# progress line of long calls (operation_names.py; pycauset.set_progress turns the line off).
from ._internal import operation_names as _operation_names  # noqa: E402

_operation_names.install(globals(), [n for n in globals() if not n.startswith("_")], _native, CausalSet,
                         (_native.MatrixBase, _native.VectorBase))
