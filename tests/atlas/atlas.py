"""Operation atlas: every operation x dtype x structure x view, checked and classified.

Design: documentation/dev/design/ATLAS.md. One *cell* is (operation, dtype, structure, view, storage).
For each cell the atlas builds the operand(s) in PyCauset and the same logical values in NumPy,
runs the operation in both, and records

  * outcome: ok | wrong | unsupported (PyCauset raises, NumPy does not) | raises (both raise)
             | unavailable (the operand cannot be built: no such structure for this dtype)
  * path:    fast | written-out | generic | numpy | -  (classified from instrumentation, not
             tagged by hand: kernel trace log, virtual accessor counter, NumPy export counter)
  * the kernels that ran, accessor calls, result dtype vs NumPy's.

Value rules (PyCauset differs from NumPy on purpose in places):
  * values are compared using PyCauset's result dtype for the arithmetic (bit + bit counts into
    int32, integer wraparound in the result dtype), at a tolerance set by that dtype;
  * a result *kind* below NumPy's (float result returned as integer, complex as real) is wrong:
    it loses values. A kind above NumPy's (bool -> int32) is a recorded difference, not an error.

Run `python -m tests.atlas.atlas` (from the repo root) to regenerate documentation/dev/atlas/; the gate test
(tests/atlas/test_atlas.py) runs the correctness part and checks it against KNOWN_GAPS.
"""
from __future__ import annotations

import contextlib
import itertools
import os
import platform
import tempfile
import time
import warnings
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field

import pycauset as pc  # before NumPy: one quiet BLAS thread policy (F-096)

# The atlas checks how each operation computes (values and kernel paths), so the derived-value
# cache is off here; tests/engine/test_derived_cache.py covers the cache.
pc._native._set_derived_cache(False)
from pycauset._internal import export_guard  # noqa: E402 (after pycauset and its set-up)

import numpy as np  # noqa: E402 (after pycauset and its set-up)

from tests import value_bounds  # noqa: E402

N = 16  # matrix side; even (antisymmetric inverses), > the accessor threshold's square root
W = N - 2  # window side

DTYPES = ["bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
          "float16", "float32", "float64", "complex_float16", "complex_float32", "complex_float64"]
NP_DTYPE = {"bool": np.bool_, "complex_float16": np.complex64, "complex_float32": np.complex64,
            "complex_float64": np.complex128}
KIND_ORDER = {"b": 0, "u": 1, "i": 1, "f": 2, "c": 3}
TOL = {"float16": 4e-3, "complex_float16": 4e-3, "float32": 2e-5, "complex_float32": 2e-5}
LINALG_TOL = {"float16": 5e-2, "complex_float16": 5e-2, "float32": 2e-3, "complex_float32": 2e-3}


def np_dtype(d: str):
    return NP_DTYPE.get(d, getattr(np, d, None))


def kind(d: str) -> str:
    if d.startswith("complex"):
        return "c"
    return np.dtype(np_dtype(d)).kind


def is_int(d: str) -> bool:
    return kind(d) in "iub"


# --------------------------------------------------------------------------- operands

STRUCTURES = ["dense", "triangular", "strict_triangular", "diagonal", "identity", "symmetric",
              "antisymmetric", "hermitian", "skew_hermitian", "causal", "c_plus_ct", "block", "vector", "unit_vector"]
# A block matrix's grid: uneven partitions, so element-wise pairs with another grid or matrix refine.
BLOCK_ROWS, BLOCK_COLS = (0, 5, N), (0, 9, 11, N)


class Unavailable(Exception):
    """The operand cannot be built (structure x dtype not offered)."""


def _values(dtype: str, shape, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if dtype == "bool":
        return rng.integers(0, 2, size=shape).astype(bool)
    if is_int(dtype):
        return rng.integers(1, 5, size=shape).astype(np_dtype(dtype))
    re = np.round(rng.uniform(-1, 1, size=shape) * 8) / 8 + 0.0  # exact in float16; no -0.0
    if kind(dtype) == "c":
        im = np.round(rng.uniform(-1, 1, size=shape) * 8) / 8 + 0.0
        return (re + 1j * im).astype(np_dtype(dtype))
    return re.astype(np_dtype(dtype))


def _dominant(a: np.ndarray, dtype: str) -> np.ndarray:
    """Add n on the diagonal: invertible and well conditioned (linear algebra cells)."""
    if dtype == "bool":
        return a | np.eye(a.shape[0], dtype=bool)
    return (a + np.eye(a.shape[0], dtype=a.dtype) * a.dtype.type(a.shape[0])).astype(a.dtype)


def reference(structure: str, dtype: str, seed: int) -> np.ndarray:
    a = _values(dtype, (N, N), seed)
    if structure in ("dense", "block"):
        return _dominant(a, dtype)
    if structure == "triangular":
        return np.triu(_dominant(a, dtype))
    if structure in ("strict_triangular", "causal"):
        return np.triu(a, 1)
    if structure == "diagonal":
        return np.diag(np.diag(_dominant(a, dtype)))
    if structure == "identity":
        return np.eye(N, dtype=np_dtype(dtype))
    if structure == "symmetric":
        u = np.triu(_dominant(a, dtype))
        return u + np.triu(u, 1).T
    if structure == "antisymmetric":
        u = np.triu(a, 1)
        with np.errstate(over="ignore"):
            # A[j,i] = -A[i,j] as IEEE negation (-0.0 below a stored 0.0, as the engine reads it)
            if dtype == "bool":
                return u ^ u.T
            out = (-u).T.copy()
            iu = np.triu_indices(N)
            out[iu] = u[iu]
            return out
    if structure in ("hermitian", "skew_hermitian"):
        # A = A^H (real diagonal) or A = -A^H (imaginary diagonal); real dtypes: not offered.
        u = np.triu(_dominant(a, dtype))
        if kind(dtype) != "c":
            return u + np.triu(u, 1).T
        d = np.diag(u)
        u = u - np.diag(d) + np.diag(d.real if structure == "hermitian" else 1j * d.imag).astype(u.dtype)
        # A[j,i] = conj(A[i,j]) / -conj(A[i,j]) by placement, with IEEE negation (a stored 0
        # reads as -0 below the diagonal of a skew-Hermitian matrix, as the engine reads it).
        mirror = np.conj(u.T) if structure == "hermitian" else np.negative(np.conj(u.T))
        out = mirror.copy()
        iu = np.triu_indices(N)
        out[iu] = u[iu]
        return out.astype(u.dtype)
    if structure == "c_plus_ct":
        u = np.triu(a, 1)
        return u | u.T if dtype == "bool" else u + u.T
    if structure == "vector":
        return _values(dtype, (N,), seed)
    if structure == "unit_vector":
        v = np.zeros(N, dtype=np_dtype(dtype))
        v[seed % N] = 1
        return v
    raise ValueError(structure)


def build(structure: str, dtype: str, ref: np.ndarray, seed: int):
    """The PyCauset object holding `ref`, built through the public constructors."""
    try:
        if structure == "dense":
            return pc.matrix(ref, dtype=dtype)
        if structure == "block":
            # Each block its own matrix; one held transposed (a leaf with a view of its own).
            grid = [[pc.matrix(ref[r0:r1, c0:c1], dtype=dtype) for c0, c1 in zip(BLOCK_COLS, BLOCK_COLS[1:])]
                    for r0, r1 in zip(BLOCK_ROWS, BLOCK_ROWS[1:])]
            grid[1][0] = pc.matrix(np.ascontiguousarray(ref[BLOCK_ROWS[1]:, :BLOCK_COLS[1]].T), dtype=dtype).T
            return pc.BlockMatrix(grid)
        if structure == "vector":
            return pc.vector(ref, dtype=dtype)
        if structure == "unit_vector":
            return pc.UnitVector(N, seed % N, dtype=dtype)
        if structure == "identity":
            return pc.IdentityMatrix(N, dtype=dtype)
        if structure in ("triangular", "strict_triangular"):
            m = pc.TriangularMatrix(N, dtype=dtype, has_diagonal=structure == "triangular")
            lo = 0 if structure == "triangular" else 1
            for i in range(N):
                for j in range(i + lo, N):
                    if ref[i, j]:
                        m[i, j] = ref[i, j].item()
            return m
        if structure == "causal":
            if dtype != "bool":
                raise Unavailable("causal matrices are bit matrices")
            return pc.causal_matrix(ref)
        if structure == "c_plus_ct":
            if dtype != "bool":
                raise Unavailable("C + C^T is built from a bit causal matrix")
            c = pc.causal_matrix(np.triu(ref, 1))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return c + c.T  # PyCauset counts: int32 values, same as `ref` here for 0/1 data
        cls = {"diagonal": pc.DiagonalMatrix, "symmetric": pc.SymmetricMatrix,
               "antisymmetric": pc.AntiSymmetricMatrix, "hermitian": pc.HermitianMatrix,
               "skew_hermitian": pc.SkewHermitianMatrix}[structure]
        m = cls(N, dtype=dtype)
        for i in range(N):
            for j in range(i if structure != "antisymmetric" else i + 1, N):
                if structure == "diagonal" and i != j:
                    continue
                if ref[i, j]:
                    m[i, j] = ref[i, j].item()
        return m
    except Unavailable:
        raise
    except Exception as e:  # constructor refuses the dtype
        raise Unavailable(f"{type(e).__name__}: {e}") from None


# view name -> (pycauset, numpy, applies-to-vectors)
VIEWS: dict[str, tuple[Callable, Callable, bool]] = {
    "plain": (lambda m: m, lambda a: a, True),
    "T": (lambda m: m.T, lambda a: a.T, True),
    "scaled_int": (lambda m: m * 2, None, True),  # numpy side computed with PyCauset's dtype
    "scaled_float": (lambda m: m * 2.5, None, True),
    "conj": (lambda m: m.conj(), lambda a: np.conj(a) if np.iscomplexobj(a) else a, True),
    "H": (lambda m: m.H, lambda a: (np.conj(a) if np.iscomplexobj(a) else a).T, True),
    "window0": (lambda m: m[0:W, 0:W], lambda a: a[0:W, 0:W], False),
    "window1": (lambda m: m[1:W + 1, 1:W + 1], lambda a: a[1:W + 1, 1:W + 1], False),
    "window_shift": (lambda m: m[0:W, 2:W + 2], lambda a: a[0:W, 2:W + 2], False),
    "vwindow": (lambda m: m[1:W + 1], lambda a: a[1:W + 1], None),  # vectors only
    "lazy_sum": (lambda m: m + m, None, True),
    # Two flags at once: conjugation and a complex factor (conj(raw * s) vs conj(raw) * s was
    # wrong in one reader, F-086). Real dtypes become complex here.
    "conj_cscale": (lambda m: m.conj() * 2j, lambda a: np.conj(a) * 2j, True),
    # Non-square: a rectangular window, transposed, then scaled (window offsets and the
    # transposed shape were dropped or swapped by hand-built view copies, F-097).
    "rect_T": (lambda m: m[1:W + 1, 0:W - 3].T, lambda a: a[1:W + 1, 0:W - 3].T, False),
    "rect_T_scaled": (lambda m: m[0:W - 2, 1:W + 1].T * 2.5, None, False),
}
LINALG_VIEWS = {
    "plain",
    "T",
    "scaled_int",
    "scaled_float",
    "conj",
    "H",
    "window0",
    "window1",
    "lazy_sum",
    "conj_cscale",
}


def view_reference(view: str, a: np.ndarray, pc_dtype: str) -> np.ndarray:
    """NumPy values of the view; scaled/lazy views take the dtype PyCauset gives them."""
    if VIEWS[view][1] is not None:
        return VIEWS[view][1](a)
    wide = np.complex128 if kind(pc_dtype) == "c" else (np.float64 if kind(pc_dtype) == "f" else object)
    x = a.astype(wide) if wide is not object else a.astype(object)  # exact Python ints (uint64 too)
    out = {"scaled_int": lambda: x * 2, "scaled_float": lambda: x * 2.5, "lazy_sum": lambda: x + x,
           "rect_T_scaled": lambda: x[0:W - 2, 1:W + 1].T * 2.5}[view]()
    return _cast(out, pc_dtype)


def _cast(x, dtype: str) -> np.ndarray:
    """Cast to dtype with integer wraparound (as PyCauset's integer kernels do)."""
    x = np.asarray(x)
    if dtype == "bool":
        return x.astype(bool)
    if dtype == "complex_float16":  # held as complex64 in NumPy: round each part to float16, as stored
        with np.errstate(over="ignore"):
            return (x.real.astype(np.float16).astype(np.complex64)
                    + 1j * x.imag.astype(np.float16).astype(np.complex64)).astype(np.complex64)
    if not is_int(dtype):
        return x.astype(np_dtype(dtype))
    info = np.iinfo(np_dtype(dtype))
    span = int(info.max) - int(info.min) + 1

    def wrap(v):
        v = int(np.real(v)) if not isinstance(v, int) else v  # int() truncates toward zero
        return (v - int(info.min)) % span + int(info.min)

    out = np.frompyfunc(wrap, 1, 1)(x.astype(object))
    return np.asarray(out, dtype=np_dtype(dtype)).reshape(x.shape)


# --------------------------------------------------------------------------- operations

@dataclass
class Op:
    name: str
    group: str
    run: Callable  # (x, y) -> result (PyCauset)
    ref: Callable  # (a, b) -> result (NumPy, on arrays in the arithmetic dtype)
    arity: int = 1
    matrix: bool = True
    vector: bool = False
    linalg: bool = False  # floats in the arithmetic, well-conditioned operands, LINALG_VIEWS
    o_n2: bool = True  # O(n^2): a write-out is a cost worth flagging
    exact_dtype: bool = False  # result dtype must equal the resolver's (binary element-wise)
    resolver: str = ""
    # values | own (NumPy on the operands as they are) | ulp | wide (double precision) | sorted | invariant | index
    compare: str = "values"
    ints_ok: bool = True
    bool_ok: bool = True
    # Element access by definition (x[i, j] in a loop): one accessor call per requested element
    # is the operation itself, O(1) each, not a generic path. Up to `per_element` accesses per
    # row of the operand classify as fast.
    per_element: int = 0
    # Optional exact expectations (the casts use both). `dtype`: (operand dtype) -> the result's
    # dtype. `cls`: (operand, its NumPy values) -> the result's class name, or a tuple of names
    # where the documentation leaves the class open.
    dtype: Callable | None = None
    cls: Callable | None = None
    # The second operand is only a truth value (where's condition): it takes no part in the
    # result's dtype and is never read as a number by the reference.
    condition2: bool = False


def _svals(x):
    return np.linalg.svd(np.asarray(x, dtype=np.complex128), compute_uv=False)


# --------------------------------------------------------------------------- matrix functions
# References for pc.expm / sqrtm / logm: scipy.linalg where it is installed, else NumPy: expm by
# a Taylor series with scaling and squaring, sqrtm / logm by eigendecomposition (the atlas's
# operands are well conditioned; an eigenvalue within rounding of the real axis is put on it, so
# the principal branch is the one PyCauset's real-axis rule takes).
try:
    import scipy.linalg as _scipy_linalg
except ImportError:  # pragma: no cover (the CI image has no SciPy)
    _scipy_linalg = None


def _expm_ref(a):
    if _scipy_linalg is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return _scipy_linalg.expm(a)
    a = np.asarray(a)
    norm = np.abs(a).sum(axis=0).max() if a.size else 0.0
    s = max(0, int(np.ceil(np.log2(norm))) + 1) if norm > 0 else 0
    x = a / 2.0**s
    out, term = np.eye(a.shape[0], dtype=x.dtype), np.eye(a.shape[0], dtype=x.dtype)
    for k in range(1, 30):
        term = term @ x / k
        out = out + term
    for _ in range(s):
        out = out @ out
    return out


def _triangular_sqrt(t):
    """The principal square root of an upper triangle (Bjorck-Hammarling's recurrence)."""
    n = t.shape[0]
    u = np.zeros_like(t, dtype=np.complex128)
    for j in range(n):
        u[j, j] = np.sqrt(complex(t[j, j]))
        for i in range(j - 1, -1, -1):
            u[i, j] = (t[i, j] - u[i, i + 1:j] @ u[i + 1:j, j]) / (u[i, i] + u[j, j])
    return u


def _triangular_log(t):
    """The principal logarithm of an upper triangle: square roots until it is near I, then the
    series of log(I + X), times 2^k."""
    x, k = t.astype(np.complex128), 0
    while np.abs(x - np.eye(len(x))).sum(axis=0).max() > 0.2 and k < 60:
        x, k = _triangular_sqrt(x), k + 1
    x = x - np.eye(len(x))
    out, power = np.zeros_like(x), np.eye(len(x), dtype=x.dtype)
    for j in range(1, 80):
        power = power @ x
        out = out + (-1) ** (j + 1) * power / j
    return out * 2.0**k


def _spectral_ref(a, f, name):
    if _scipy_linalg is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return getattr(_scipy_linalg, name)(a)
    a = np.asarray(a)
    tri = _triangular_sqrt if name == "sqrtm" else _triangular_log
    if np.array_equal(a, np.triu(a)):
        r = tri(a)
    elif np.array_equal(a, np.tril(a)):
        r = tri(a.T).T
    else:
        w, v = np.linalg.eig(a)
        w = np.where(np.abs(w.imag) <= 1e-9 * np.maximum(np.abs(w), 1e-300), w.real + 0j, w)
        r = v @ np.diag(f(w.astype(np.complex128))) @ np.linalg.inv(v)
    w = np.linalg.eigvals(a)
    if not np.iscomplexobj(a) and not ((np.abs(w.imag) <= 1e-9 * np.abs(w)) & (w.real < 0)).any():
        r = r.real
    return r


def _sqrtm_ref(a):
    return _spectral_ref(a, np.sqrt, "sqrtm")


def _logm_ref(a):
    return _spectral_ref(np.asarray(a).astype(np.complex128 if np.iscomplexobj(a) else np.float64), np.log, "logm")


# --------------------------------------------------------------------------- casts
#
# `astype` is one operation per target dtype (astype_<target>), so every source dtype x target
# dtype x structure x view is a cell: the conversion paths differ by target (bit packing, integer
# truncation, the real part of a complex value, the half-precision formats) and by the operand's
# class, and one grid per target shows which pair fails. `copy` and `materialize` are the
# same-dtype conversions. The atlas operands hold small values, so two more operations cast 64
# times the operand into int8 and uint8: integer wraparound, and for an antisymmetric operand the
# value -128, which that class refuses.
#
# The reference is NumPy's `astype` of the view's own values (compare="cast": exact equality, the
# atlas values survive every cast without rounding), the result dtype is the target, and the
# result class is `_cast_class` below.
#
# `pack_as_<structure>` is the engine's structure conversion (`pc._native._pack_as`, internal:
# the constructors, `copy` and the structure-keeping casts go through it), one operation per
# target structure; its reference is `_pack_ref`.

_X86 = platform.machine().lower() in ("amd64", "x86_64", "x86", "i386", "i686")
SCALE = 64
SCALED_DT: list = [""]  # the dtype PyCauset gives `x * SCALE` (set by _astype_scaled, read by the reference)


def _np_astype(a, target: str) -> np.ndarray:
    """NumPy's a.astype(target): unsafe casting, as PyCauset's astype (complex to real keeps the
    real part, float to integer truncates toward zero, to bool is `a != 0`)."""
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # NumPy's ComplexWarning
        out = np.asarray(a).astype(np_dtype(target))
        if target == "complex_float16":  # no NumPy dtype: complex64 holding half-precision parts
            half = np.empty(out.shape, np.complex64)
            half.real, half.imag = out.real.astype(np.float16), out.imag.astype(np.float16)
            out = half
    return out


def _astype_scaled(x, target: str):
    y = x * SCALE
    SCALED_DT[0] = _pc_dtype_of(y)
    return y.astype(target)


def _scaled_values(a) -> np.ndarray:
    """NumPy values of `x * SCALE`, in the dtype PyCauset gave it."""
    ydt = SCALED_DT[0]
    wide = np.complex128 if kind(ydt) == "c" else (np.float64 if kind(ydt) == "f" else None)
    x = a.astype(wide) if wide is not None else a.astype(np.int64).astype(object)
    return _cast(x * SCALE, ydt)


def _cast_class(x, ref: np.ndarray, target: str):
    """The class `x.astype(target)` has: the operand's, where that class holds the result.

    documentation/docs/classes: matrix/pycauset.MatrixBase.md (astype), AntiSymmetricMatrix.md,
    HermitianMatrix.md, IdentityMatrix.md, vector/pycauset.UnitVector.md. Not written there and
    taken from the engine (the reasoning of the documented cases): `A != 0` of an antisymmetric or
    skew-Hermitian matrix is a SymmetricMatrix, and the real part of a skew-Hermitian matrix
    follows the antisymmetric rules."""
    name = type(x).__name__
    k = kind(target)
    if name == "UnitVector":
        return "DenseVector"
    if name == "IdentityMatrix":  # "depending on the dtypes and the shape": either, never dense here
        return ("IdentityMatrix", "DiagonalMatrix")
    if name == "HermitianMatrix":
        return name if k == "c" else "SymmetricMatrix"
    if name == "SkewHermitianMatrix" and k == "c":
        return name
    if name in ("AntiSymmetricMatrix", "SkewHermitianMatrix"):
        if k == "b":
            return "SymmetricMatrix"
        if k == "u":  # no unsigned antisymmetric class
            return "DenseMatrix"
        if k == "i" and ref.size and int(ref.min()) == int(np.iinfo(ref.dtype).min):
            return "DenseMatrix"  # the most negative value has no negative in the dtype
        return "AntiSymmetricMatrix"
    return name


def _copy_class(x, a):
    name = type(x).__name__
    return "DenseVector" if name == "UnitVector" else name


def _materialize_class(x, a):
    """The same class; a lazy identity (`I.T`, `2 * I`) may be stored as a DiagonalMatrix."""
    name = type(x).__name__
    return ("IdentityMatrix", "DiagonalMatrix") if name == "IdentityMatrix" else name


# target name -> (structure, has_diagonal, class) of `_pack_as`
PACK_TARGETS = {
    "dense": ("dense", False, "DenseMatrix"),
    "triangular": ("triangular", True, "TriangularMatrix"),
    "strict_triangular": ("triangular", False, "TriangularMatrix"),
    "diagonal": ("diagonal", False, "DiagonalMatrix"),
    "symmetric": ("symmetric", False, "SymmetricMatrix"),
    "antisymmetric": ("antisymmetric", False, "AntiSymmetricMatrix"),
    "hermitian": ("hermitian", False, "HermitianMatrix"),
    "skew_hermitian": ("skew_hermitian", False, "SkewHermitianMatrix"),
}


def _pack_ref(a: np.ndarray, target: str) -> np.ndarray:
    """The matrix of `target` structure whose stored region is `a`'s: the upper triangle (the
    diagonal for a diagonal matrix), the rest implied by the structure. Raises where the engine
    must: a non-square operand, a dtype the structure is not offered for, a diagonal an
    antisymmetric matrix cannot have, and of a Hermitian (skew-Hermitian) diagonal only the real
    (imaginary) part is kept."""
    if target == "dense":
        return a
    if a.shape[0] != a.shape[1]:
        raise ValueError("the structure needs a square matrix")
    if DT[0] in DTYPES:  # the operand's own dtype (C + C^T holds int8 counts; its reference is bool)
        a = a.astype(np_dtype(DT[0]))
    k = a.dtype.kind
    if target == "triangular":
        return np.triu(a)
    if target == "strict_triangular":
        return np.triu(a, 1)
    if target == "diagonal":
        return np.diag(np.diag(a))
    upper, strict = np.triu(a), np.triu(a, 1)
    if target == "symmetric":
        return upper | strict.T if k == "b" else upper + strict.T
    if target == "antisymmetric":
        if k in "bu":
            raise ValueError("no antisymmetric matrix of an unsigned or bool dtype")
        if np.diag(a).any():
            raise ValueError("the diagonal of an antisymmetric matrix is zero")
        if k == "i" and (strict == np.iinfo(a.dtype).min).any():
            raise OverflowError("the negative of this value does not fit the dtype")
        return strict - strict.T
    if k != "c":
        raise ValueError("Hermitian and skew-Hermitian matrices need a complex dtype")
    d = np.diag(a)
    if target == "hermitian":
        return strict + np.conj(strict).T + np.diag(d.real).astype(a.dtype)
    return strict - np.conj(strict).T + np.diag(1j * d.imag).astype(a.dtype)


def _pack_ops() -> list[Op]:
    ops = []
    for name, (structure, has_diagonal, cls) in PACK_TARGETS.items():
        ops.append(Op(f"pack_as_{name}", "cast",
                      lambda x, y, s=structure, hd=has_diagonal: pc._native._pack_as(x, s, hd),
                      lambda a, b, name=name: _pack_ref(a, name), compare="cast",
                      dtype=lambda xdt: xdt, cls=lambda x, a, cls=cls: cls))
    return ops


def _square_class(name: str):
    """The class of triu / tril with k = 0 (or the strict k): a triangle of a square matrix."""
    return lambda x, a: name if a.ndim == 2 and a.shape[0] == a.shape[1] else "DenseMatrix"


def _shape_ops() -> list[Op]:
    """Shapes and joins (shapes.py): exact copies of the view's values, in its dtype."""
    def as_held(a):  # a transposed vector is the 1 x n matrix to NumPy (NumPy's a.T of 1-D is 1-D)
        x = OPERAND[0]
        return a.reshape(1, -1) if a.ndim == 1 and isinstance(x, pc.VectorBase) and x.is_transposed() else a

    def op(name, run, ref, vector=True, cls=None):
        return Op(name, "shape", run, lambda a, b: ref(as_held(a), b), vector=vector, compare="cast",
                  dtype=lambda xdt: xdt, cls=cls)

    def one_d(x):  # NumPy's ndim of the operand as PyCauset holds it (a transposed vector is 1 x n)
        return isinstance(x, pc.VectorBase) and not x.is_transposed()

    tri = _square_class("TriangularMatrix")
    same = lambda x, a: "DenseVector" if isinstance(x, pc.VectorBase) else "DenseMatrix"  # noqa: E731 (orientation kept)
    grid = lambda x, a: "DenseVector" if one_d(x) else "BlockMatrix"  # noqa: E731
    return [
        op("reshape", lambda x, y: pc.reshape(x, (2, -1)), lambda a, b: np.reshape(a, (2, -1)),
           cls=lambda x, a: "DenseMatrix"),
        op("ravel", lambda x, y: pc.ravel(x), lambda a, b: np.ravel(a), vector=False),
        op("flatten", lambda x, y: x.flatten(), lambda a, b: a.flatten()),
        op("triu", lambda x, y: pc.triu(x), lambda a, b: np.triu(a), vector=False, cls=tri),
        op("triu_strict", lambda x, y: pc.triu(x, 1), lambda a, b: np.triu(a, 1), vector=False, cls=tri),
        op("triu_k", lambda x, y: pc.triu(x, -2), lambda a, b: np.triu(a, -2), vector=False,
           cls=lambda x, a: "DenseMatrix"),
        op("tril", lambda x, y: pc.tril(x), lambda a, b: np.tril(a), vector=False, cls=tri),
        op("tril_strict", lambda x, y: pc.tril(x, -1), lambda a, b: np.tril(a, -1), vector=False, cls=tri),
        op("tril_k", lambda x, y: pc.tril(x, 3), lambda a, b: np.tril(a, 3), vector=False,
           cls=lambda x, a: "DenseMatrix"),
        op("flip", lambda x, y: pc.flip(x), lambda a, b: np.flip(a), cls=same),
        op("flipud", lambda x, y: pc.flipud(x), lambda a, b: np.flipud(a), cls=same),
        op("fliplr", lambda x, y: pc.fliplr(x), lambda a, b: np.fliplr(a), cls=same),
        op("concatenate", lambda x, y: pc.concatenate([x, x]), lambda a, b: np.concatenate([a, a]), cls=grid),
        op("hstack", lambda x, y: pc.hstack([x, x]), lambda a, b: np.hstack([a, a]), cls=grid),
        op("vstack", lambda x, y: pc.vstack([x, x]), lambda a, b: np.vstack([a, a]),
           cls=lambda x, a: "BlockMatrix"),
        op("block", lambda x, y: pc.block([[x, x], [x, x]]), lambda a, b: np.block([[a, a], [a, a]]),
           cls=lambda x, a: "BlockMatrix"),
    ]


def _astype_ops() -> list[Op]:
    ops = []
    for t in DTYPES:
        ops.append(Op(f"astype_{t}", "cast", lambda x, y, t=t: x.astype(t), lambda a, b, t=t: _np_astype(a, t),
                      vector=True, compare="cast", dtype=lambda xdt, t=t: t,
                      cls=lambda x, a, t=t: _cast_class(x, _np_astype(a, t), t)))
    for t in ("int8", "uint8"):
        ops.append(Op(f"astype_wrap_{t}", "cast", lambda x, y, t=t: _astype_scaled(x, t),
                      lambda a, b, t=t: _np_astype(_scaled_values(a), t), vector=True, compare="cast",
                      dtype=lambda xdt, t=t: t,
                      cls=lambda x, a, t=t: _cast_class(x, _np_astype(_scaled_values(a), t), t)))
    return ops


# --------------------------------------------------------------------------- math functions
#
# The map family's functions (`ufuncs.FUNCTIONS`: exp, sqrt, abs, isnan, ...) and powers by a
# scalar, one operation each. compare="ulp": NumPy's ufunc on the view's own values in their own
# dtype is the oracle. The result dtype is NumPy's (complex_float16, which NumPy computes as
# complex64, keeps its precision; an integer result is wider than NumPy's only where an exact
# value needs it: PyCauset does not wrap); floats within 4 units in the last place of NumPy's
# (exp, log, sin, ... come from the platform's C library: OPERATOR_LAYER.md §7), nan and inf
# where NumPy has them; integers and bools exact. The class follows the function's algebra
# (`_math_class`).

def _pc_name(np_dtype_name: str) -> str:
    return {"complex64": "complex_float32", "complex128": "complex_float64"}.get(np_dtype_name, np_dtype_name)


def _ulp_close(got: np.ndarray, ref: np.ndarray, low_precision: bool, factor=1.0) -> bool:
    """Within 4 * factor units in the last place of ref (factor: a scalar or one per element);
    nan where ref is nan, an infinite part where ref has it. low_precision: ref rounded to
    complex32's parts first (overflow to inf included)."""
    gg = got.astype(np.complex128)
    rr = ref.astype(np.complex128)
    base = np.float16 if low_precision else (ref.real.dtype if ref.dtype.kind == "c" else ref.dtype)
    if low_precision:
        with np.errstate(all="ignore"):
            parts = np.empty(rr.shape, np.complex128)
            parts.real = rr.real.astype(np.float16)
            parts.imag = rr.imag.astype(np.float16)
            rr = parts
    nan_g = np.isnan(gg.real) | np.isnan(gg.imag)
    nan_r = np.isnan(rr.real) | np.isnan(rr.imag)
    if not np.array_equal(nan_g, nan_r):
        return False
    inf_r = ~np.isfinite(rr) & ~nan_r
    # An infinite part matches exactly; the other part of such an element only has to be finite
    # where NumPy's is (its value is the rounding noise of a part past the range). Where the
    # factor widens the tolerance (an ill-conditioned element), a part whose noise overflowed in
    # one result and not the other is accepted when the element overflowed in both.
    loose = np.broadcast_to(np.asarray(factor) > 1, rr.shape)[inf_r]
    g_inf = ~np.isfinite(gg[inf_r])
    if not (g_inf | ~loose).all():
        return False
    for part in (np.real, np.imag):
        gp, rp = part(gg[inf_r]), part(rr[inf_r])
        strict = np.isinf(rp) & ~(loose & np.isfinite(gp))
        if not np.array_equal(gp[strict], rp[strict]):
            return False
        if not (np.isfinite(gp) | ~np.isfinite(rp) | loose).all():
            return False
    fin = np.isfinite(rr)
    g, r = gg[fin], rr[fin]
    k = np.broadcast_to(factor, rr.shape)[fin]

    def spacing(v):
        with np.errstate(all="ignore"):  # |z| past the dtype's range: its largest spacing
            return np.spacing(np.minimum(np.abs(v), np.finfo(base).max).astype(base)).astype(np.float64)

    scale = spacing(np.abs(r)) if ref.dtype.kind == "c" else 0.0
    tol_re = 4 * k * np.maximum(np.maximum(spacing(r.real), scale), np.finfo(base).smallest_subnormal)
    tol_im = 4 * k * np.maximum(np.maximum(spacing(r.imag), scale), np.finfo(base).smallest_subnormal)
    return bool((np.abs(g.real - r.real) <= tol_re).all() and (np.abs(g.imag - r.imag) <= tol_im).all())


def _ulp_check(op: Op, cell: Cell, got, xdt: str) -> bool:
    """compare="ulp" (the comment above _pc_name). The operand is its values as PyCauset exports
    them (the view's values are the `export` operation's question; a sign of zero NumPy's
    reference of the view computes otherwise moves a value across a branch cut)."""
    own = _to_np(OPERAND[0])
    own2 = _to_np(OPERAND[1]) if op.arity == 2 else None
    exact = None
    if (own2 is not None and not op.condition2 and {own.dtype.kind, own2.dtype.kind} == {"i", "u"}
            and np.uint64 in (own.dtype, own2.dtype)):
        with np.errstate(all="ignore"):
            exact = np.asarray(op.ref(own.astype(np.int64), own2.astype(np.int64)))
    if exact is not None and exact.dtype.kind in "iu":
        # Signed with uint64: NumPy's float64 (or no loop) is no integer answer; PyCauset takes
        # the values (int64 where both fit it, as for `+`; DType System.md §5.1): the exact ones.
        # (A function with a float or bool loop, hypot or logical_and, is NumPy's.)
        if cell.result_dtype != "int64":
            cell.error = f"dtype {cell.result_dtype}, the values' int64"
            return False
        got = _held_shape(got, exact)
        return got.shape == exact.shape and bool(np.array_equal(got, exact))
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = np.asarray(op.ref(own, own2))
        # NumPy's single-precision loops are not all within an ulp (its complex64 power is off by
        # several): a result within 4 ulp of the double-precision value rounded once also passes.
        wide = None
        if ref.dtype.kind in "fc" and ref.dtype.itemsize < (16 if ref.dtype.kind == "c" else 8):
            def widen(v):
                if v is None or v.dtype.kind not in "fc":
                    return v
                return v.astype(np.complex128 if v.dtype.kind == "c" else np.float64)
            wide = np.asarray(op.ref(widen(own), widen(own2)))
    got = _held_shape(got, ref)
    if got.shape != ref.shape:
        cell.error = f"shape {got.shape}, NumPy {ref.shape}"
        return False
    want = _pc_name(str(ref.dtype))
    have = cell.result_dtype
    if (op.arity == 2 and not op.condition2 and ref.dtype.kind in "fc" and op.name != "float_power"
            and not (is_int(xdt) and is_int(OPERAND_DT[1]))
            and ref.dtype == np.result_type(np.dtype(np_dtype(xdt)), np.dtype(np_dtype(OPERAND_DT[1])))):
        # A float result of the operands' promotion: PyCauset's (float32 with float64 stays float32,
        # complex32 is kept; DType System.md), and NumPy's value rounded once to it. (A function's
        # own loop is NumPy's: hypot of two int8 is float16, float_power float64 always.)
        want = pc._debug_resolve_promotion("mul" if op.name in ("power", "pow_matrix") else "add",
                                           xdt, OPERAND_DT[1])["result_dtype"]
        if ref.dtype.itemsize > np.dtype(np_dtype(want)).itemsize:
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # The work is done at the result's precision (the wider operand is read rounded
                # to it): NumPy's ufunc on the operands in that dtype is a reference too, so an
                # ill-conditioned element (logaddexp near 0) is judged by its own precision.
                wide = ref
                ref = np.asarray(op.ref(own.astype(np_dtype(want)), own2.astype(np_dtype(want))))
    elif xdt == "complex_float16":
        # NumPy computes complex32 as complex64; PyCauset keeps complex32
        want = {"complex_float32": "complex_float16", "float32": "float16"}.get(want, want)
    if ref.dtype.kind in "iu" and have in DTYPES and kind(have) in "iu" and have != want:
        # Value bounds (DType System.md §2, §5.1): the exact values, in a wider dtype only where
        # NumPy's would wrap; a Python int with a bool operand takes part as int8 (rule 6), so
        # there the dtype is the one the values need, not NumPy's int64.
        with np.errstate(all="ignore"):
            if op.arity == 2:  # (the atlas's integers are small: int64 holds the exact values)
                wide_int = [v.astype(np.uint64 if v.dtype == np.uint64 else np.int64) for v in (own, own2)]
                if op.condition2:
                    wide_int[1] = own2
                exact = np.asarray(op.ref(*wide_int), dtype=object)
                # the bounds are the operands' ranges: every pair of their values counts (their
                # distinct values: every pair of elements is n^2 x n^2, 8 TiB at n = 1030)
                needed = np.asarray(op.ref(np.unique(wide_int[0]).reshape(-1, 1),
                                           np.unique(wide_int[1]).reshape(1, -1)))
            elif op.group == "binary":  # a Python int operand: division by zero is 0 here
                exact = np.asarray(op.ref(own.astype(np.int64), None), dtype=object)
                needed = exact
            else:
                exact = np.asarray(op.ref(own.astype(object), None), dtype=object)
                needed = exact
        info = np.iinfo(np_dtype(want))
        fits = all(info.min <= int(v) <= info.max for v in np.ravel(needed))
        if fits and not (xdt == "bool" and np.dtype(np_dtype(have)).itemsize < info.bits // 8):
            cell.error = f"dtype {have}, NumPy {want} (the values fit it)"
            return False
        ref, want = exact.astype(np_dtype(have)), have
    if have != want:
        cell.error = f"dtype {have}, NumPy {want}"
        return False
    if ref.dtype.kind in "biu":
        return bool(np.array_equal(got, ref))
    half = have in ("float16", "complex_float16") and "complex_float16" in (xdt, OPERAND_DT[1] if op.arity == 2 else "")
    if _ulp_close(got, ref, half):
        return True
    if wide is not None and wide.dtype.kind == ref.dtype.kind:
        with np.errstate(all="ignore"):
            wide = wide.astype(ref.dtype)
        # element by element: each within reach of NumPy's value or of the rounded wide one
        g, r, w = got.reshape(-1, 1), ref.reshape(-1, 1), wide.reshape(-1, 1)
        return all(_ulp_close(g[i], r[i], half) or _ulp_close(g[i], w[i], half) for i in range(len(g)))
    return False


def _math_class(keeps_zero: bool):
    """The class of f(x): a plain or scaled triangle (causal bits too) or diagonal keeps its class
    where f(0) = 0 and gives a dense result otherwise. Elsewhere the class is left open here
    (tests/engine/test_elementwise_math.py: the symmetric family's parities)."""
    def cls(x, a):
        name = type(x).__name__
        if VIEW[0] not in ("plain", "scaled_float") or name not in ("TriangularMatrix", "DiagonalMatrix"):
            return None
        return name if keeps_zero else "DenseMatrix"
    return cls


def _pair_class(keeps_zero: bool):
    """_math_class for f(x, y) of two operands: where both are of one class (a structure pair is
    left open here: the structure rule's own tests)."""
    one = _math_class(keeps_zero)

    def cls(x, a):
        return one(x, a) if type(OPERAND[1]) is type(x) else None
    return cls


def _int_reciprocal(a, b):
    """NumPy's reciprocal, but 0 for an integer 0 (NumPy casts 1.0 / 0 to the integer type: INT_MIN
    for int32 and int64 on x86, 0 for the narrower ones; PyCauset gives 0, as for x // 0)."""
    r = np.reciprocal(a)
    return np.where(a == 0, 0, r).astype(r.dtype) if a.dtype.kind in "iu" else r


_REFS = {"reciprocal": _int_reciprocal}


def _math_ops() -> list[Op]:
    from pycauset._internal.api import ufuncs

    ops = [Op(name, "math", lambda x, y, f=getattr(pc, name): f(x),
              _REFS.get(name, lambda a, b, f=getattr(np, name): f(a)), vector=True, compare="ulp",
              cls=_math_class(keeps) if name != "square" else None)
           for name, (_, keeps) in ufuncs.FUNCTIONS.items()]
    # x ** k by NumPy's operator (x * x for 2, sqrt for 0.5), the ufunc np.power, and k ** x.
    ops += [
        Op("pow_int", "math", lambda x, y: x ** 3, lambda a, b: a ** 3, vector=True, compare="ulp",
           cls=_math_class(True)),
        Op("pow_square", "math", lambda x, y: x ** 2, lambda a, b: a ** 2, vector=True, compare="ulp",
           cls=_math_class(True)),
        Op("pow_half", "math", lambda x, y: x ** 0.5, lambda a, b: a ** 0.5, vector=True, compare="ulp",
           cls=_math_class(True)),
        Op("pow_float", "math", lambda x, y: x ** 1.5, lambda a, b: a ** 1.5, vector=True, compare="ulp",
           cls=_math_class(True)),
        Op("np_power", "math", lambda x, y: np.power(x, 0.5), lambda a, b: np.power(a, 0.5), vector=True,
           compare="ulp", cls=_math_class(True)),
        Op("rpow", "math", lambda x, y: 2 ** x, lambda a, b: 2 ** a, vector=True, compare="ulp",
           cls=_math_class(False)),
        Op("rpow_float", "math", lambda x, y: 0.5 ** x, lambda a, b: 0.5 ** a, vector=True, compare="ulp",
           cls=_math_class(False)),
    ]
    # Functions of two operands (BinaryFunctions.hpp): both matrices, and a scalar on either side.
    # A shift keeps zeros (0 << k is 0): a triangle or diagonal keeps its class; the divisions only
    # for integers, so their class is left open here.
    two = [("floor_divide", np.floor_divide, None), ("remainder", np.remainder, None), ("fmod", np.fmod, None),
           ("left_shift", np.left_shift, _pair_class(True)), ("right_shift", np.right_shift, _pair_class(True)),
           ("power", np.power, None),
           # B4: zeros kept where f(0, 0) = 0 (a triangle or diagonal with itself; f(D, D) of a
           # function without f(0, 0) = 0 is symmetric, so left open)
           ("float_power", np.float_power, None), ("maximum", np.maximum, _pair_class(True)),
           ("minimum", np.minimum, _pair_class(True)), ("fmax", np.fmax, _pair_class(True)),
           ("fmin", np.fmin, _pair_class(True)), ("gcd", np.gcd, _pair_class(True)),
           ("lcm", np.lcm, _pair_class(True)), ("logical_and", np.logical_and, None),
           ("logical_or", np.logical_or, None), ("logical_xor", np.logical_xor, None),
           ("hypot", np.hypot, _pair_class(True)), ("arctan2", np.arctan2, _pair_class(True)),
           ("copysign", np.copysign, _pair_class(True)), ("logaddexp", np.logaddexp, None),
           ("logaddexp2", np.logaddexp2, None), ("heaviside", np.heaviside, _pair_class(True)),
           ("nextafter", np.nextafter, _pair_class(True)), ("ldexp", np.ldexp, _pair_class(True))]
    ops += [Op(name, "binary", lambda x, y, f=getattr(pc, name): f(x, y), lambda a, b, f=f: f(a, b), 2, vector=True,
               compare="ulp", cls=cls) for name, f, cls in two]
    ops += [
        Op("floordiv_scalar", "binary", lambda x, y: x // 3, lambda a, b: a // 3, vector=True, compare="ulp"),
        Op("rfloordiv_scalar", "binary", lambda x, y: 7 // x, lambda a, b: 7 // a, vector=True, compare="ulp"),
        Op("mod_scalar", "binary", lambda x, y: x % 3, lambda a, b: a % 3, vector=True, compare="ulp"),
        Op("rmod_scalar", "binary", lambda x, y: 7.5 % x, lambda a, b: 7.5 % a, vector=True, compare="ulp"),
        Op("lshift_scalar", "binary", lambda x, y: x << 2, lambda a, b: a << 2, vector=True, compare="ulp",
           cls=_math_class(True)),
        Op("rshift_scalar", "binary", lambda x, y: x >> 1, lambda a, b: a >> 1, vector=True, compare="ulp",
           cls=_math_class(True)),
        Op("pow_matrix", "binary", lambda x, y: x ** y, lambda a, b: a ** b, 2, vector=True, compare="ulp"),
        Op("maximum_scalar", "binary", lambda x, y: pc.maximum(x, 0.5), lambda a, b: np.maximum(a, 0.5), vector=True,
           compare="ulp"),
        Op("fmin_scalar", "binary", lambda x, y: pc.fmin(2, x), lambda a, b: np.fmin(2, a), vector=True, compare="ulp"),
        Op("logical_or_scalar", "binary", lambda x, y: pc.logical_or(x, 0), lambda a, b: np.logical_or(a, 0),
           vector=True, compare="ulp"),
        Op("arctan2_scalar", "binary", lambda x, y: pc.arctan2(1.0, x), lambda a, b: np.arctan2(1.0, a), vector=True,
           compare="ulp"),
        Op("heaviside_scalar", "binary", lambda x, y: pc.heaviside(x, 0.5), lambda a, b: np.heaviside(a, 0.5),
           vector=True, compare="ulp"),
        Op("ldexp_scalar", "binary", lambda x, y: pc.ldexp(x, 3), lambda a, b: np.ldexp(a, 3), vector=True,
           compare="ulp", cls=_math_class(True)),
        # B5: functions with parameters (math/ElementwiseMath.hpp), parts and the conjugate
        Op("round", "math", lambda x, y: pc.round(x), lambda a, b: np.round(a), vector=True, compare="ulp",
           cls=_math_class(True)),
        Op("round_2", "math", lambda x, y: np.round(x, 2), lambda a, b: np.round(a, 2), vector=True, compare="ulp",
           cls=_math_class(True)),
        Op("round_neg", "math", lambda x, y: x.round(-1), lambda a, b: np.round(a, -1), vector=True, compare="ulp",
           cls=_math_class(True)),
        Op("clip", "math", lambda x, y: np.clip(x, 0, 2), lambda a, b: np.clip(a, 0, 2), vector=True, compare="ulp",
           cls=_math_class(True)),
        Op("clip_float", "math", lambda x, y: pc.clip(x, -0.5, 2.5), lambda a, b: np.clip(a, -0.5, 2.5), vector=True,
           compare="ulp", cls=_math_class(True)),
        Op("clip_low", "math", lambda x, y: x.clip(1), lambda a, b: np.clip(a, 1, None), vector=True, compare="ulp",
           cls=_math_class(False)),
        Op("nan_to_num", "math", lambda x, y: pc.nan_to_num(x), lambda a, b: np.nan_to_num(a), vector=True,
           compare="ulp", cls=_math_class(True)),
        Op("angle", "math", lambda x, y: pc.angle(x), lambda a, b: np.angle(a), vector=True, compare="ulp",
           cls=_math_class(True)),
        Op("angle_deg", "math", lambda x, y: pc.angle(x, deg=True), lambda a, b: np.angle(a, deg=True), vector=True,
           compare="ulp", cls=_math_class(True)),
        Op("real", "math", lambda x, y: np.real(x), lambda a, b: np.real(a), vector=True, compare="ulp",
           cls=_math_class(True)),
        Op("imag", "math", lambda x, y: x.imag, lambda a, b: np.imag(a), vector=True, compare="ulp"),
        Op("conjugate", "math", lambda x, y: np.conjugate(x), lambda a, b: np.conjugate(a), vector=True,
           compare="ulp"),
        Op("gcd_scalar", "binary", lambda x, y: pc.gcd(x, 6), lambda a, b: np.gcd(a, 6), vector=True, compare="ulp",
           cls=_math_class(False)),
        # B9: functions of three operands (Select.cpp): y's truth value picking x or y, a causal
        # condition picking between two scalars, clip with a matrix bound
        Op("where", "binary", lambda x, y: pc.where(y, x, y), lambda a, b: np.where(b, a, b), 2, vector=True,
           compare="ulp"),
        Op("where_scalars", "binary", lambda x, y: pc.where(x, 2.5, 0.0), lambda a, b: np.where(a, 2.5, 0.0),
           vector=True, compare="ulp"),
        Op("where_scalar", "binary", lambda x, y: pc.where(y, x, 1), lambda a, b: np.where(b, a, 1), 2, vector=True,
           compare="ulp", condition2=True),
        Op("clip_matrix", "binary", lambda x, y: pc.clip(x, y, 3), lambda a, b: np.clip(a, b, 3), 2, vector=True,
           compare="ulp"),
        Op("clip_matrix_hi", "binary", lambda x, y: pc.clip(x, 0, y), lambda a, b: np.clip(a, 0, b), 2, vector=True,
           compare="ulp"),
    ]
    return ops


# B7: every reduction along each axis (a vector of NumPy's dtype). Positions, counts, extremes and
# truth values on the operand's own values (compare="own": NumPy's nan, complex order and dtype).
# Matrices only: a transposed vector is (1, n) here and 1-D in the reference (tests/engine covers
# the vector forms).
_AXIS_REDUCTIONS = [  # (name, pc, np, compare)
    ("sum", pc.sum, np.sum, "values"), ("mean", pc.mean, np.mean, "values"), ("prod", pc.prod, np.prod, "values"),
    ("max", pc.max, np.max, "own"), ("min", pc.min, np.min, "own"), ("ptp", pc.ptp, np.ptp, "own"),
    ("any", lambda x, axis: x.any(axis=axis), np.any, "own"), ("all", lambda x, axis: x.all(axis=axis), np.all, "own"),
    ("argmax", pc.argmax, np.argmax, "own"), ("argmin", pc.argmin, np.argmin, "own"),
    ("count_nonzero", pc.count_nonzero, np.count_nonzero, "own"), ("var", pc.var, np.var, "values"),
    ("std", pc.std, np.std, "values"), ("nansum", pc.nansum, np.nansum, "values"),
    ("nanmax", pc.nanmax, np.nanmax, "own"), ("nanmin", pc.nanmin, np.nanmin, "own"),
    ("nanmean", pc.nanmean, np.nanmean, "values"),
    ("norm", pc.norm, np.linalg.norm, "values"),
    ("norm1", lambda x, axis: pc.norm(x, 1, axis=axis), lambda a, axis: np.linalg.norm(a, 1, axis=axis), "values"),
    ("norm_inf", lambda x, axis: pc.norm(x, np.inf, axis=axis), lambda a, axis: np.linalg.norm(a, np.inf, axis=axis),
     "values"),
    ("norm3", lambda x, axis: pc.norm(x, 3, axis=axis), lambda a, axis: np.linalg.norm(a, 3, axis=axis), "values"),
]


def _axis_ops() -> list[Op]:
    return [Op(f"{name}_axis{ax}", "reduction", lambda x, y, f=f, ax=ax: f(x, axis=ax),
               lambda a, b, g=g, ax=ax: g(a, axis=ax), compare=compare)
            for name, f, g, compare in _AXIS_REDUCTIONS for ax in (0, 1)]


# The scan family (SCAN_FAMILY.md): running sums and products along each axis and in C order.
_SCANS = [("cumsum", pc.cumsum, np.cumsum), ("cumprod", pc.cumprod, np.cumprod),
          ("nancumsum", pc.nancumsum, np.nancumsum), ("nancumprod", pc.nancumprod, np.nancumprod)]


def _scan_ops() -> list[Op]:
    return [Op(f"{name}_axis{ax}" if ax is not None else name, "scan", lambda x, y, f=f, ax=ax: f(x, axis=ax),
               lambda a, b, g=g, ax=ax: g(a, axis=ax), vector=ax is None)
            for name, f, g in _SCANS for ax in (0, 1, None)]


def _scan_defined(name: str, a, got, ref, result: str):
    """got and ref where a scan's answer is defined: a line's positions from the one where its running
    value (in complex128) leaves the result dtype's range, with room for one more step's partial
    products, are set to 0 in both (inf or nan there depends on intermediate rounding, as the
    float16 overflow threshold in _close)."""
    if result not in DTYPES or is_int(result):
        return got, ref
    base, _, ax = name.partition("_axis")
    axis = int(ax) if ax else None
    x = np.asarray(a).astype(np.complex128)
    if base.startswith("nan"):
        x = np.where(np.isnan(x), 0 if base == "nancumsum" else 1, x)
    with np.errstate(all="ignore"):
        wide = (np.cumsum if base.endswith("sum") else np.cumprod)(x, axis=axis)
        part = {"float16": np.float16, "complex_float16": np.float16, "float32": np.float32,
                "complex_float32": np.float32}.get(result, np.float64)
        top = float(np.finfo(part).max) / (2 * max(1.0, float(np.nanmax(np.abs(x))) if x.size else 1.0))
        out = ~np.isfinite(wide) | (np.abs(wide.real) > top) | (np.abs(wide.imag) > top)
    out = np.logical_or.accumulate(out.reshape(-1) if axis is None else out, axis=0 if axis is None else axis)
    got, ref = _held_shape(got, ref), np.asarray(ref)
    if out.size != ref.size or not out.any() or got.shape != ref.shape:
        return got, ref
    out = out.reshape(ref.shape)
    return np.where(out, 0, got), np.where(out, 0, ref)


def _scan_reference(name: str, a, result: str):
    """NumPy's scan `name` (cumsum_axis0, nancumprod, ...) of a, every prefix rounded to the result
    dtype as it is stored (NumPy's float16 does so; complex32, which NumPy lacks, the same way): a
    product chain that passes the half range and comes back is inf there, not the wide answer."""
    base, _, ax = name.partition("_axis")
    axis = int(ax) if ax else None
    x = np.asarray(a)
    if base.startswith("nan"):
        x = np.where(np.isnan(x), 0 if base == "nancumsum" else 1, x)
    if axis is None:
        x = x.reshape(1, -1)
    elif axis == 0:
        x = x.T
    step = np.add if base.endswith("sum") else np.multiply

    def held(v):
        if result == "complex_float16":
            return v.real.astype(np.float16).astype(np.float32) + 1j * v.imag.astype(np.float16).astype(np.float32)
        return v.astype(np_dtype(result))

    out = np.empty(x.shape, dtype=np.result_type(x.dtype, np.complex64 if result.startswith("complex") else x.dtype))
    with np.errstate(all="ignore"):
        r = held(x[:, 0])
        out[:, 0] = r
        for k in range(1, x.shape[1]):
            r = held(step(r, x[:, k]))
            out[:, k] = r
    if axis is None:
        return out.reshape(-1)
    return out.T if axis == 0 else out


OPS: list[Op] = [
    # element-wise, matrix (+) matrix (same dtype, structure, view; a second seed)
    Op("add", "elementwise", lambda x, y: x + y, lambda a, b: a + b, 2, vector=True, exact_dtype=True, resolver="add"),
    Op(
        "sub",
        "elementwise",
        lambda x, y: x - y,
        lambda a, b: a - b,
        2,
        vector=True,
        exact_dtype=True,
        resolver="subtract",
    ),
    Op(
        "mul",
        "elementwise",
        lambda x, y: x * y,
        lambda a, b: a * b,
        2,
        vector=True,
        exact_dtype=True,
        resolver="elementwise_multiply",
    ),
    Op(
        "div",
        "elementwise",
        lambda x, y: x / y,
        lambda a, b: a / b,
        2,
        vector=True,
        exact_dtype=True,
        resolver="divide",
    ),
    Op("neg", "elementwise", lambda x, y: -x, lambda a, b: -a, vector=True, bool_ok=False),
    Op("add_scalar", "elementwise", lambda x, y: x + 3, lambda a, b: a + 3, vector=True),
    Op("radd_scalar", "elementwise", lambda x, y: 3 + x, lambda a, b: 3 + a, vector=True),
    Op("rsub_scalar", "elementwise", lambda x, y: 3 - x, lambda a, b: 3 - a, vector=True),
    Op("mul_scalar_float", "elementwise", lambda x, y: x * 0.5, lambda a, b: a * 0.5, vector=True),
    Op("div_scalar", "elementwise", lambda x, y: x / 2, lambda a, b: a / 2, vector=True),
    Op("rdiv_scalar", "elementwise", lambda x, y: 2 / x, lambda a, b: 2 / a, vector=True),
    Op("mul_scalar_complex", "elementwise", lambda x, y: x * 1j, lambda a, b: a * 1j, vector=True),
    Op("and", "bitwise", lambda x, y: x & y, lambda a, b: a & b, 2, ints_ok=False),
    Op("or", "bitwise", lambda x, y: x | y, lambda a, b: a | b, 2, ints_ok=False),
    Op("xor", "bitwise", lambda x, y: x ^ y, lambda a, b: a ^ b, 2, ints_ok=False),
    Op("invert", "bitwise", lambda x, y: ~x, lambda a, b: ~a, ints_ok=False),
    # comparisons (review F-128): a bool result for every dtype, structure and view
    Op("eq", "compare", lambda x, y: x == y, lambda a, b: a == b, 2, vector=True),
    Op("lt", "compare", lambda x, y: x < y, lambda a, b: a < b, 2, vector=True),
    Op("ge_scalar", "compare", lambda x, y: x >= 1, lambda a, b: a >= 1, vector=True),
    # reductions
    Op("sum", "reduction", lambda x, y: pc.sum(x), lambda a, b: np.sum(a), vector=True),
    Op("trace", "reduction", lambda x, y: pc.trace(x), lambda a, b: np.trace(a)),
    Op("max", "reduction", lambda x, y: pc.max(x), lambda a, b: np.max(a), vector=True),
    Op("min", "reduction", lambda x, y: pc.min(x), lambda a, b: np.min(a), vector=True),
    Op("diagonal", "reduction", lambda x, y: pc.diagonal(x, 1), lambda a, b: np.diagonal(a, 1).copy()),
    Op("norm", "reduction", lambda x, y: pc.norm(x), lambda a, b: np.linalg.norm(a), vector=True),
    # B6: whole-matrix reductions (positions and counts on the operand's own values)
    # (A whole product is a double / complex128 number, as sum: compared at that precision, not
    # past a single-precision input's range.)
    Op("prod", "reduction", lambda x, y: pc.prod(x), lambda a, b: np.prod(a), vector=True, compare="wide"),
    Op("count_nonzero", "reduction", lambda x, y: pc.count_nonzero(x), lambda a, b: np.count_nonzero(a), vector=True,
       compare="own"),
    Op("ptp", "reduction", lambda x, y: pc.ptp(x), lambda a, b: np.ptp(a), vector=True, compare="own"),
    Op("mean", "reduction", lambda x, y: pc.mean(x), lambda a, b: np.mean(a), vector=True),
    Op("var", "reduction", lambda x, y: pc.var(x), lambda a, b: np.var(a), vector=True),
    Op("std_ddof1", "reduction", lambda x, y: pc.std(x, ddof=1), lambda a, b: np.std(a, ddof=1), vector=True),
    Op("argmax", "reduction", lambda x, y: pc.argmax(x), lambda a, b: np.argmax(a), vector=True, compare="own"),
    Op("argmin", "reduction", lambda x, y: pc.argmin(x), lambda a, b: np.argmin(a), vector=True, compare="own"),
    Op("nansum", "reduction", lambda x, y: pc.nansum(x), lambda a, b: np.nansum(a), vector=True),
    Op("nanmax", "reduction", lambda x, y: pc.nanmax(x), lambda a, b: np.nanmax(a), vector=True, compare="own"),
    Op("nanmin", "reduction", lambda x, y: pc.nanmin(x), lambda a, b: np.nanmin(a), vector=True, compare="own"),
    Op("nanmean", "reduction", lambda x, y: pc.nanmean(x), lambda a, b: np.nanmean(a), vector=True),
    *_axis_ops(),
    *_scan_ops(),
    # The T view: a row times a column, v.T . w (a row times a row raises, as NumPy's).
    Op("dot", "reduction", lambda x, y: pc.dot(x, y.T if isinstance(y, pc.VectorBase) and y.is_transposed() else y),
       lambda a, b: np.dot(a, b), 2, matrix=False, vector=True),
    # products
    Op("matmul", "product", lambda x, y: x @ y, lambda a, b: a @ b, 2, o_n2=False, exact_dtype=True, resolver="matmul"),
    Op("matvec", "product", lambda x, y: x @ VEC[x.dtype], lambda a, b: a @ VEC_REF[DT[0]], 1),
    Op("vecmat", "product", lambda x, y: VEC[x.dtype] @ x, lambda a, b: VEC_REF[DT[0]] @ a, 1),
    Op("outer", "product", lambda x, y: pc.outer(x, y), lambda a, b: np.outer(a, b), 2, matrix=False, vector=True),
    # An n^4 result: kron of two matrices, of two vectors (a vector), as NumPy's.
    Op("kron", "product", lambda x, y: pc.kron(x, y), lambda a, b: np.kron(a, b), 2, vector=True, o_n2=False),
    Op("inner", "product", lambda x, y: pc.inner(x, y), lambda a, b: np.inner(a, b), 2, vector=True, o_n2=False),
    # One summed axis through the transposed views (a.T @ b), both summed (sum(a * b.T)).
    Op("tensordot_00", "product", lambda x, y: pc.tensordot(x, y, axes=([0], [0])),
       lambda a, b: np.tensordot(a, b, axes=([0], [0])), 2, o_n2=False),
    Op("tensordot_crossed", "reduction", lambda x, y: pc.tensordot(x, y, axes=([0, 1], [1, 0])),
       lambda a, b: np.tensordot(a, b, axes=([0, 1], [1, 0])), 2),
    Op("multi_dot", "product", lambda x, y: pc.multi_dot([x, y, x]), lambda a, b: np.linalg.multi_dot([a, b, a]), 2,
       o_n2=False),
    # linear algebra
    Op("inv", "linalg", lambda x, y: pc.inv(x), lambda a, b: np.linalg.inv(a), linalg=True, o_n2=False),
    Op(
        "solve",
        "linalg",
        lambda x, y: pc.solve(x, RHS[0]),
        lambda a, b: np.linalg.solve(a, RHS_REF[0]),
        linalg=True,
        o_n2=False,
    ),
    Op("det", "linalg", lambda x, y: pc.determinant(x), lambda a, b: np.linalg.det(a), linalg=True, o_n2=False),
    Op(
        "slogdet",
        "linalg",
        lambda x, y: pc.slogdet(x),
        lambda a, b: np.linalg.slogdet(a),
        linalg=True,
        o_n2=False,
        compare="slogdet",
    ),
    Op(
        "eigvals",
        "linalg",
        lambda x, y: pc.eigvals(x),
        lambda a, b: np.linalg.eigvals(a),
        linalg=True,
        o_n2=False,
        compare="sorted",
    ),
    # Checked by residual (compare="eig"); the reference is what the timing pass measures.
    Op("eig", "linalg", lambda x, y: pc.eig(x), lambda a, b: np.linalg.eig(a), linalg=True, o_n2=False, compare="eig"),
    Op(
        "eigh",
        "linalg",
        lambda x, y: pc.eigh(x),
        lambda a, b: np.linalg.eigh(a),
        linalg=True,
        o_n2=False,
        compare="eig",
    ),
    Op(
        "eigvalsh",
        "linalg",
        lambda x, y: pc.eigvalsh(x),
        lambda a, b: np.linalg.eigvalsh(a),
        linalg=True,
        o_n2=False,
        compare="sorted",
    ),
    Op(
        "svdvals",
        "linalg",
        lambda x, y: pc.svdvals(x),
        lambda a, b: _svals(a),
        linalg=True,
        o_n2=False,
        compare="sorted",
    ),
    Op("qr", "linalg", lambda x, y: pc.qr(x), lambda a, b: np.linalg.qr(a), linalg=True, o_n2=False, compare="qr"),
    Op("lu", "linalg", lambda x, y: pc.lu(x), lambda a, b: None, linalg=True, o_n2=False, compare="lu"),
    Op(
        "cholesky",
        "linalg",
        lambda x, y: pc.cholesky(x),
        lambda a, b: np.linalg.cholesky(a),
        linalg=True,
        o_n2=False,
        compare="cholesky",
    ),
    Op("pinv", "linalg", lambda x, y: pc.pinv(x), lambda a, b: np.linalg.pinv(a), linalg=True, o_n2=False),
    # matrix functions (math/MatrixFunctions.cpp)
    Op("expm", "linalg", lambda x, y: pc.expm(x), lambda a, b: _expm_ref(a), linalg=True, o_n2=False),
    Op("sqrtm", "linalg", lambda x, y: pc.sqrtm(x), lambda a, b: _sqrtm_ref(a), linalg=True, o_n2=False),
    Op("logm", "linalg", lambda x, y: pc.logm(x), lambda a, b: _logm_ref(a), linalg=True, o_n2=False),
    Op(
        "matrix_power",
        "linalg",
        lambda x, y: pc.matrix_power(x, 3),
        lambda a, b: np.linalg.matrix_power(a, 3),
        o_n2=False,
    ),
    Op(
        "lstsq",
        "linalg",
        lambda x, y: pc.lstsq(x, RHS[0]),
        lambda a, b: np.linalg.lstsq(a, RHS_REF[0], rcond=None)[0],
        linalg=True,
        o_n2=False,
        compare="first",
    ),
    # construction, conversion, indexing, persistence
    Op("export", "io", lambda x, y: x, lambda a, b: a, vector=True),
    Op(
        "getitem",
        "io",
        lambda x, y: [x[i, (i * 5) % x.shape[1]] for i in range(x.shape[0])],
        lambda a, b: [a[i, (i * 5) % a.shape[1]] for i in range(a.shape[0])],
        per_element=1,
    ),
    # index results (math/Gather.hpp index_positions): compare="index", exact int64 positions
    Op("nonzero", "index", lambda x, y: pc.nonzero(x), lambda a, b: np.nonzero(a), vector=True, compare="index"),
    Op("argwhere", "index", lambda x, y: pc.argwhere(x), lambda a, b: np.argwhere(a), vector=True, compare="index"),
    Op("flatnonzero", "index", lambda x, y: pc.flatnonzero(x), lambda a, b: np.flatnonzero(a), vector=True,
       compare="index"),
    Op("where1", "index", lambda x, y: pc.where(x), lambda a, b: np.where(a), vector=True, compare="index"),
    # A[mask] with a mask of the operand's own class and view (a bool operand is its own mask)
    Op("mask_getitem", "index", lambda x, y: x[_mask_of(x)], lambda a, b: a[a != 0], vector=True, compare="own"),
    Op("save_load", "io", lambda x, y: _save_load(x), lambda a, b: a, vector=True),
    # casts (the comment above _np_astype)
    *_astype_ops(),
    Op("copy", "cast", lambda x, y: x.copy(), lambda a, b: a, vector=True, compare="cast",
       dtype=lambda xdt: xdt, cls=_copy_class),
    Op("materialize", "cast", lambda x, y: pc.materialize(x), lambda a, b: a, vector=True, compare="cast",
       dtype=lambda xdt: xdt, cls=_materialize_class),
    *_pack_ops(),
    *_shape_ops(),
    *_math_ops(),
]
OP_BY_NAME = {o.name: o for o in OPS}

# per-cell operands for matvec/solve (set by run_cell; the lambdas above read them)
VEC: dict = {}
VEC_REF: dict = {}
DT: list = [""]
VIEW: list = [""]  # the cell's view (read by _math_class)
OPERAND: list = [None, None]  # the cell's operands (read by _ulp_check)
# The cell's first operand is a transposed vector: PyCauset holds `v.T` as 1 x n, NumPy's `v.T` is
# `v` (Differences from NumPy.md). The one shape a result may differ by, and only here (_held_shape).
TRANSPOSED_VECTOR: list = [False]


def _held_shape(got, ref) -> np.ndarray:
    """`got` as an array, compared by its own shape: a result that NumPy has as (n,) and PyCauset
    as (1, n) or (n, 1) is wrong, not reshaped. The one exception is a transposed vector's (1, n)
    for NumPy's (n,), which is PyCauset's documented `v.T` (TRANSPOSED_VECTOR)."""
    got = np.asarray(got)
    ref_shape = np.shape(ref)
    if TRANSPOSED_VECTOR[0] and got.shape == (1,) + tuple(ref_shape) and len(ref_shape) == 1:
        return got.reshape(ref_shape)
    return got
OPERAND_DT: list = ["", ""]
RHS: list = [None]
RHS_REF: list = [None]


def _mask_of(x):
    """x itself when bool (its class and view are the mask's), else x != 0."""
    return x if str(x.dtype) == "bool" else x != 0


def _index_equal(got, ref) -> bool:
    """Index results exactly: int64, NumPy's positions in NumPy's order. A transposed vector is a
    (1, n) row in PyCauset (NumPy's .T of a 1-D array is itself): its row axis is all zeros."""
    got = got if isinstance(got, tuple) else (got,)
    ref = ref if isinstance(ref, tuple) else (ref,)
    got = tuple(np.asarray(g) for g in got)
    ref = tuple(np.asarray(r) for r in ref)
    if len(got) == 2 and len(ref) == 1 and not got[0].any():  # nonzero of a (1, n) row
        got = got[1:]
    if len(got) == 1 and len(ref) == 1 and got[0].ndim == 2 and ref[0].ndim == 2 and got[0].shape[1] == 2 \
            and ref[0].shape[1] == 1:  # argwhere of a (1, n) row
        if got[0][:, 0].any():
            return False
        got = (got[0][:, 1:],)
    return len(got) == len(ref) and all(
        g.dtype == np.int64 and g.shape == r.shape and np.array_equal(g, r) for g, r in zip(got, ref))


def _save_load(x):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.pycauset")
        pc.save(x, p)
        y = pc.load(p)
        out = _to_np(y)
        with contextlib.suppress(Exception):
            y.close()
        return out


# --------------------------------------------------------------------------- one cell

@dataclass
class Cell:
    op: str
    dtype: str
    structure: str
    view: str
    storage: str = "ram"
    dtype2: str = ""  # second operand dtype (dtype-pair cells)
    structure2: str = ""  # second operand structure (structure-pair cells)
    outcome: str = ""
    path: str = ""
    kernels: list = field(default_factory=list)
    accesses: int = 0
    exports: int = 0
    result_dtype: str = ""
    result_class: str = ""
    numpy_dtype: str = ""
    error: str = ""
    seconds: float = 0.0

    def key(self) -> str:
        parts = [self.op, self.dtype + (f"x{self.dtype2}" if self.dtype2 else ""),
                 self.structure + (f"x{self.structure2}" if self.structure2 else ""), self.view, self.storage]
        return "/".join(parts)


def _to_np(r):
    """Export a result without counting it as a NumPy fallback of the operation."""
    if isinstance(r, (np.ndarray, np.generic, bool, int, float, complex)):
        return np.asarray(r)
    out = np.asarray(pc.to_numpy(r, allow_huge=True))
    export_guard.export_count -= 1
    return out


def _pc_dtype_of(r) -> str:
    d = getattr(r, "dtype", None)
    if d is not None and not isinstance(r, np.ndarray):
        return str(d)
    if isinstance(r, bool):
        return "bool"
    if isinstance(r, int):
        return "int"  # exact (sums, traces, dot products of integers): compared without wraparound
    if isinstance(r, float):
        return "float64"
    if isinstance(r, complex):
        return "complex_float64"
    if isinstance(r, np.ndarray):
        return {"complex64": "complex_float32", "complex128": "complex_float64"}.get(str(r.dtype), str(r.dtype))
    return type(r).__name__


def _scalar_precision(r, got_dtype: str, *operand_dtypes: str) -> str:
    """The dtype a Python float or complex result is compared in: its operands' precision.

    A scalar comes back as a Python number whatever it was computed in (a float16 dot product is
    a float16 value), so float64's tolerance would ask more than the operands hold."""
    dts = [d for d in operand_dtypes if d]
    if not isinstance(r, (float, complex)) or isinstance(r, np.generic) or not dts or any(
            d not in DTYPES or is_int(d) for d in dts):  # an integer operand widens (NumPy: to 64 bits)
        return got_dtype
    bits = max(16 if d.endswith("16") else 32 if d.endswith("32") else 64 for d in dts)
    return f"complex_float{bits}" if isinstance(r, complex) else f"float{bits}"


def _close(got: np.ndarray, ref: np.ndarray, dtype: str, linalg: bool) -> bool:
    got = np.asarray(got)
    ref = np.asarray(ref)
    if not is_int(dtype) and dtype in DTYPES and (kind(dtype) == "c" or not np.iscomplexobj(ref)):
        with np.errstate(over="ignore", invalid="ignore"):
            ref = ref.astype(np_dtype(dtype))  # the result dtype's range: past it is inf, as there
    got = _held_shape(got, ref)
    if got.shape != ref.shape:
        return False
    if is_int(dtype) and not linalg:
        return (
            np.array_equal(got.astype(object), ref.astype(object))
            if dtype != "bool"
            else np.array_equal(got.astype(bool), ref.astype(bool))
        )
    tol = (LINALG_TOL if linalg else TOL).get(dtype, 1e-8 if linalg else 1e-12)
    # Real and imaginary parts as separate values: an infinite part does not excuse the other.
    g, r = (np.stack([x.real, x.imag]) for x in (got.astype(np.complex128), ref.astype(np.complex128)))
    if dtype in ("float16", "complex_float16"):  # the result dtype overflows at 65504 (inf), as NumPy's
        # Entries near the overflow threshold have no well-defined float16 answer (intermediate
        # rounding decides whether they overflow): skip them.
        near = (np.abs(r) > 32752).any(axis=0)  # the whole value, both parts
        g, r = np.where(near, 0, g), np.where(near, 0, r)
    special = ~np.isfinite(r) | ~np.isfinite(g)
    if special.any():
        # A complex value with a nan part is nan, whatever its other part (C99 leaves the sign of
        # inf in sin(nan + inf j) open; 2 / 0j is inf + nan j in NumPy).
        nan_g, nan_r = np.isnan(g).any(axis=0), np.isnan(r).any(axis=0)
        same = (nan_g & nan_r) | (g == r)
        if not np.all(same[special]):
            return False
        g, r = np.where(special, 0, g), np.where(special, 0, r)
    scale = max(1.0, float(np.max(np.abs(r))) if r.size else 1.0)
    return bool(
        np.all(np.abs(g - r) <= tol * scale + tol * np.abs(r))
        or np.allclose(g, r, rtol=tol, atol=tol * scale, equal_nan=True)
    )


_SINGLE = ("float16", "float32", "complex_float16", "complex_float32")


def _arith_inputs(arrays, dtype: str, linalg: bool):
    """Reference inputs: exact Python ints for integer results, else wide floats/complex.

    Complex inputs stay complex even when the result is real (norm, abs)."""
    if linalg and dtype in _SINGLE:
        # NumPy computes linear algebra in single precision for single-precision input (float16
        # is cast to float32, as PyCauset does): that is the oracle, not a float64 answer.
        cplx = kind(dtype) == "c" or any(np.iscomplexobj(x) for x in arrays)
        return [np.asarray(x).astype(np.complex64 if cplx else np.float32) for x in arrays]
    if any(np.iscomplexobj(x) for x in arrays):
        return [np.asarray(x).astype(np.complex128) for x in arrays]
    if linalg or not is_int(dtype):
        return [np.asarray(x).astype(np.complex128 if kind(dtype) == "c" else np.float64) for x in arrays]
    if dtype == "bool":
        return [np.asarray(x).astype(bool) for x in arrays]
    return [np.asarray(x).astype(object) for x in arrays]  # exact Python ints (uint64 past 2^63 too)


def _match_spectra(got, ref, dtype: str) -> bool:
    """Same multiset of (complex) values up to tolerance, by greedy nearest matching."""
    got = _held_shape(got, ref)
    if got.shape != np.shape(ref):
        return False
    g = list(got.astype(np.complex128).ravel())
    r = np.asarray(ref).astype(np.complex128).ravel()
    tol = LINALG_TOL.get(dtype, 1e-8) * max(1.0, float(np.max(np.abs(r))) if r.size else 1.0)
    for v in r:
        k = int(np.argmin([abs(v - w) for w in g]))
        if abs(v - g[k]) > tol:
            return False
        g.pop(k)
    return True


# The memory limit of the past-memory cells (storage "disk"): far below what the process holds
# (Python, NumPy and the engine's pools, ~100 MB), so the budget's room is 0 and every route that
# asks it (placement, read_by_panels, the explicit writes' "past the memory") takes its disk
# branch. The machine's available figure is overridden to the same: the limit does not cap a
# file's clean pages (keep_resident), a full machine does. The engine's 1 MiB floor
# (MemoryBudget.hpp kSmallBytes) still lets the atlas's small working memories through: the cells
# test the routes, not refusals.
PAST_MEMORY_LIMIT = 8 << 20


@contextlib.contextmanager
def past_memory():
    """Storage "disk": the cell runs past the memory, with every disk route forced on.

    Every object goes to a file (the thread's placement request 0), the budget has no room (a
    memory limit below what the process holds, and the machine's available figure as low), and
    the explicit routes run for every file of any size: reads through the read handle
    (_set_explicit_reads(2, 0)), fresh results written by explicit writes
    (_set_explicit_writes(2)). Restored on exit, whatever happens inside."""
    native = pc._native
    threshold = native._set_thread_placement(0)
    limit = native._memory_limit()
    reads = native._explicit_reads()
    native._set_memory_limit(PAST_MEMORY_LIMIT)
    native._set_available_override(PAST_MEMORY_LIMIT)
    native._set_explicit_reads(2, 0)
    native._set_explicit_writes(2)
    try:
        yield
    finally:
        native._set_explicit_writes(1)
        native._set_explicit_reads(*reads)
        native._set_available_override(0)
        native._set_memory_limit(limit)
        native._set_thread_placement(threshold)


@contextlib.contextmanager
def _storage(storage: str):
    if storage == "disk":
        with past_memory():
            yield
        return
    threshold = pc._native._set_thread_placement(1024 if storage == "file" else -1)
    try:
        yield
    finally:
        pc._native._set_thread_placement(threshold)


def run_cell(cell: Cell) -> Cell:
    op = OP_BY_NAME[cell.op]
    # Stable across processes (str hash() is randomised per process: runs were not reproducible).
    seed = zlib.crc32("/".join((cell.op, cell.dtype, cell.structure, cell.view)).encode()) % 1000
    view_fn = VIEWS[cell.view][0]
    with _storage(cell.storage), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return _run_cell(cell, op, seed, view_fn)
        except Exception as e:  # a bug in the atlas itself: visible, never silent
            cell.outcome, cell.error = "harness", f"{type(e).__name__}: {str(e)[:200]}"
            return cell


def _operand(structure, dtype, view, seed, linalg):
    for attempt in range(25):
        a = reference(structure, dtype, seed + 1000 * attempt)
        m = build(structure, dtype, a, seed)
        v = VIEWS[view][0](m)
        vdt = _pc_dtype_of(v)
        x = view_reference(view, a, vdt)
        # Linear algebra on a numerically singular input has no well-defined answer (det,
        # slogdet, inv are rounding noise there): draw again. Random 0/1 matrices often are.
        if not linalg or x.ndim != 2 or np.linalg.cond(x.astype(np.complex128)) < 1e8:
            return v, x, vdt
    return v, x, vdt


def _run_cell(cell: Cell, op: Op, seed: int, view_fn) -> Cell:
    s2 = cell.structure2 or cell.structure
    d2 = cell.dtype2 or cell.dtype
    try:
        x, a, xdt = _operand(cell.structure, cell.dtype, cell.view, seed, op.linalg)
        y, b, ydt = (_operand(s2, d2, cell.view, seed + 1, op.linalg) if op.arity == 2 else (None, None, ""))
    except Unavailable as e:
        cell.outcome, cell.error = "unavailable", str(e)[:200]
        return cell
    except Exception as e:  # a view PyCauset does not offer (e.g. slicing a structure)
        cell.outcome, cell.error = "unavailable", f"view: {type(e).__name__}: {str(e)[:160]}"
        return cell

    # side operands for matvec / solve, in the operand's dtype
    DT[0] = xdt
    VIEW[0] = cell.view
    OPERAND[0], OPERAND[1] = x, y
    TRANSPOSED_VECTOR[0] = any(isinstance(o, pc.VectorBase) and o.is_transposed() for o in (x, y))
    OPERAND_DT[0], OPERAND_DT[1] = xdt, ydt
    vref = _values(xdt if xdt in DTYPES else "float64", (a.shape[-1],), seed + 7)
    try:
        VEC[x.dtype] = pc.vector(vref, dtype=xdt) if xdt in DTYPES else None
    except Exception:
        VEC[x.dtype] = None
    VEC_REF[xdt] = vref
    rhs = np.linspace(-1, 1, a.shape[0])
    RHS[0], RHS_REF[0] = pc.vector(rhs), rhs

    # PyCauset
    export_guard_before = export_guard.export_count
    pc._native._debug_kernel_log_start()
    pc._native._debug_access_count_start()
    t0 = time.perf_counter()
    err = None
    try:
        r = op.run(x, y)
        cell.result_class = type(r).__name__
        # A lazy closure's work happens when it is evaluated: evaluate it inside the window.
        # Exporting the result to NumPy is the `export` operation's cost, not this one's.
        if isinstance(r, pc._native.MatrixBase) and pc._native._debug_is_closure(r):
            r = pc._native.materialize(r)
        if op.name == "export":  # the export is this operation
            got_dtype, got = _pc_dtype_of(r), _materialize(r, op)
    except Exception as e:
        err = e
    cell.seconds = time.perf_counter() - t0
    cell.accesses = int(pc._native._debug_access_count_stop())
    cell.kernels = list(dict.fromkeys(pc._native._debug_kernel_log_stop()))
    cell.exports = export_guard.export_count - export_guard_before
    if err is None and op.name != "export":
        try:
            got_dtype = _pc_dtype_of(r)
            got = _materialize(r, op)
        except Exception as e:
            err = e

    # NumPy natural dtype (for the kind rule) and the reference values in PyCauset's dtype
    np_err = None
    with np.errstate(all="ignore"):
        try:
            nat = op.ref(*( [a] if op.arity == 1 else [a, b]))
            if isinstance(nat, tuple):
                nat = nat[1] if op.compare == "slogdet" else nat[0]
            cell.numpy_dtype = str(np.asarray(nat).dtype) if nat is not None else ""
        except Exception as e:
            np_err = e

    if err is not None:
        cell.error = f"{type(err).__name__}: {str(err)[:200]}"
        cell.outcome = "raises" if np_err is not None or _numpy_rejects(op, cell) else "unsupported"
        cell.path = "-"
        return cell
    cell.result_dtype = got_dtype
    arith = _scalar_precision(r, got_dtype, xdt, ydt) if got_dtype in DTYPES else xdt
    try:
        ok = _check(op, cell, got, a, b, arith, xdt, ydt)
    except Exception as e:
        ok = False
        cell.error = f"check: {type(e).__name__}: {str(e)[:160]}"
    if ok and op.exact_dtype and not cell.structure2:
        try:
            promised = pc._debug_resolve_promotion(op.resolver, xdt, ydt)["result_dtype"]
            promised = value_bounds.bounded_dtype(op.name, promised, a, b, xdt, ydt)
            if op.name == "matmul" and _path_counts(x, y):  # C @ C: counts <= n - 2
                promised = value_bounds.smallest_signed(max(a.shape[0] - 2, 0))
            if promised != got_dtype:
                ok, cell.error = False, f"dtype {got_dtype}, resolver promised {promised}"
        except Exception:
            pass
    if ok and op.dtype is not None and got_dtype != op.dtype(xdt):
        ok, cell.error = False, f"dtype {got_dtype}, expected {op.dtype(xdt)}"
    if ok and op.cls is not None:
        expected = op.cls(x, a)
        if expected is not None and cell.result_class not in ((expected,) if isinstance(expected, str) else expected):
            ok, cell.error = False, f"class {cell.result_class}, expected {expected}"
    if ok and cell.numpy_dtype and got_dtype in DTYPES:
        nk = np.dtype(cell.numpy_dtype).kind
        if KIND_ORDER.get(kind(got_dtype), 0) < KIND_ORDER.get(nk, 0) and not (
            nk == "f" and op.group == "reduction" and op.name == "norm"
        ) and not (value_bounds.is_mixed64(xdt, ydt) and kind(got_dtype) in "iu"):  # exact, F-035b
            ok, cell.error = False, f"result kind {got_dtype} below NumPy's {cell.numpy_dtype}"
    cell.outcome = "ok" if ok else "wrong"
    cell.path = classify(cell, op)
    return cell


def _path_counts(x, y) -> bool:
    """Both operands strict upper bool triangles (the path-count kernel's contract)."""
    def strict(m):
        return (isinstance(m, pc.TriangularMatrix) and str(m.dtype) == "bool" and not m.is_transposed()
                and not m.has_diagonal)
    return strict(x) and strict(y)


def _numpy_rejects(op: Op, cell: Cell) -> bool:
    """Cells NumPy itself has no meaning for: raising is the right answer."""
    if op.group == "bitwise" and kind(cell.dtype) in "fc":
        return True
    if op.name in ("eigvalsh", "eigh", "cholesky") and not _hermitian_input(cell.structure, cell.dtype):
        return True  # not Hermitian/positive definite: no defined answer
    if op.name in ("power", "pow_matrix") and cell.error.startswith("OverflowError"):
        return True  # an integer power past 64 bits: NumPy wraps, PyCauset raises (Value Bounds)
    return False


def _materialize(r, op: Op):
    if isinstance(r, tuple):
        return tuple(_to_np(t) if not isinstance(t, (int, float, complex)) else t for t in r)
    if isinstance(r, list):  # Python ints as they are (uint64 past 2^63 would become float64)
        return np.asarray(r, dtype=object if all(isinstance(v, int) for v in r) else None)
    return _to_np(r)


def _check(op: Op, cell: Cell, got, a, b, arith: str, xdt: str, ydt: str) -> bool:
    if op.compare == "ulp":
        return _ulp_check(op, cell, got, xdt)
    if op.compare == "qr":
        q, r_ = got
        return _close(q @ r_, a.astype(np.complex128), arith, True)
    if op.compare == "eig":  # A v = v diag(w): residual relative to |A|
        w, v = (np.asarray(t).astype(np.complex128) for t in got)
        ac = a.astype(np.complex128)
        if op.name == "eigh":  # the Hermitian matrix the lower triangle defines (LAPACK, NumPy)
            low = np.tril(ac, -1)
            ac = low + low.conj().T + np.diag(ac.diagonal().real)
        return _close(ac @ v, v * w, arith, True)
    if op.compare == "lu":
        p, l, u = got
        recon = (np.asarray(l) @ np.asarray(u))[np.asarray(p)]  # A = L[p] @ U
        return _close(recon, a.astype(np.complex128), arith, True)
    if op.compare == "cholesky":
        l = np.asarray(got).astype(np.complex128)
        return _close(l @ l.conj().T, a.astype(np.complex128), arith, True)
    if op.compare == "slogdet":
        s, ld = got
        rs, rld = np.linalg.slogdet(_arith_inputs([a], xdt, True)[0])
        tol_dt = xdt if xdt in _SINGLE else "float64"
        return _close(np.asarray(ld), np.asarray(rld), tol_dt, True) and _close(
            np.asarray(s), np.asarray(rs), tol_dt, True
        )
    if op.compare == "index":
        return _index_equal(got, op.ref(a, None))
    if op.compare == "first":
        got = got[0] if isinstance(got, tuple) else got
    if op.compare == "cast":  # NumPy's cast of the view's own values, exactly
        ref = np.asarray(op.ref(a, None))
        got = _held_shape(got, ref)
        if got.shape != ref.shape:
            return False
        if not _X86 and is_int(arith) and arith != "bool":
            # A float outside the integer dtype's range: platform dependent in NumPy; PyCauset
            # matches it on x86 (Differences from NumPy.md). Elsewhere those elements are skipped.
            src = _scaled_values(a) if op.name.startswith("astype_wrap") else a
            if src.dtype.kind in "fc":
                whole = np.trunc(src.real.astype(np.float64)).reshape(ref.shape)
                info = np.iinfo(ref.dtype)
                keep = (whole >= float(info.min)) & (whole <= float(info.max))
                got, ref = got[keep], ref[keep]
        return bool(np.array_equal(got, ref, equal_nan=True))
    if op.group == "compare" or op.compare == "own":
        # On the operands' own values, in NumPy's own dtypes: a bool result is not the arithmetic
        # dtype, and an element-wise function promises NumPy's result dtype.
        if op.compare == "own" and xdt in DTYPES:
            # The operand as PyCauset holds it (C + C^T counts, a scaled view's dtype); exact
            # integers where value bounds gave another integer result (ValueBounds.hpp).
            exact = kind(arith) in "iu" and kind(xdt) in "iu" and arith != xdt
            a = a.astype(object if exact else np_dtype(xdt))
        with np.errstate(all="ignore"):
            ref = np.asarray(op.ref(a, b))
        if op.compare == "own" and ref.dtype == object:
            ref = _cast(ref, arith)
        return _close(got, ref, "bool" if op.group == "compare" else arith, False)
    inputs = _arith_inputs([a] if op.arity == 1 or b is None else [a, b], arith if not op.linalg else xdt, op.linalg)
    if op.name in ("matvec", "vecmat"):
        inputs = [inputs[0]]
    with np.errstate(all="ignore"):
        if op.group == "scan" and cell.result_dtype in ("float16", "complex_float16"):
            ref = _scan_reference(op.name, inputs[0], cell.result_dtype)
        else:
            ref = op.ref(*(inputs + [None] * (2 - len(inputs))))
    if isinstance(ref, tuple):
        ref = ref[0]
    ref = _materialize(ref, op) if isinstance(ref, list) else np.asarray(ref)
    if op.group == "scan":
        got, ref = _scan_defined(op.name, inputs[0], got, ref, cell.result_dtype)
    if op.compare == "sorted":
        return _match_spectra(got, ref, xdt if xdt in DTYPES else arith)
    if op.compare == "wide" and arith in DTYPES and not is_int(arith):
        arith = "complex_float64" if kind(arith) == "c" else "float64"  # (double precision, not the input's)
    if cell.result_dtype == "int":
        pass  # an exact Python int: NumPy's wraparound is the difference documented
    elif is_int(arith) and not op.linalg and op.group != "linalg":
        ref = _cast(ref, arith)
    elif op.group == "linalg" and is_int(arith):
        ref = _cast(ref, arith)
    # Linear algebra on single-precision input is computed in single precision (NumPy and
    # PyCauset alike), whatever the result's dtype (det returns a Python float).
    return _close(got, ref, xdt if op.linalg and xdt in _SINGLE else arith, op.linalg)


def classify(cell: Cell, op: Op) -> str:
    if cell.exports > 0:
        return "numpy"
    # Per-element accessor use is the generic path, also for O(n^3) operations: a virtual-call
    # conversion costs ~100x a BLAS flop and dominates the kernel up to n in the thousands
    # (measured by the timing pass, tests/atlas/timing.py). The threshold is one call per
    # element of a row (N), not a fixed count: a 16-element vector op makes 32 calls, which a
    # fixed threshold of 64 classified as fast.
    if cell.accesses >= N and not (op.per_element and cell.accesses <= op.per_element * N):
        return "generic"
    if "write_out" in cell.kernels:
        return "written-out" if op.o_n2 else "fast"
    return "fast"


# --------------------------------------------------------------------------- enumeration

def _hermitian_input(structure: str, dtype: str) -> bool:
    """Is every matrix of this structure Hermitian? (A complex symmetric matrix is not.)"""
    if structure == "hermitian":
        return True
    return structure in ("symmetric", "diagonal", "identity") and (kind(dtype) != "c" or structure == "identity")


def applicable(op: Op, dtype: str, structure: str, view: str) -> bool:
    is_vec = structure in ("vector", "unit_vector")
    if is_vec and not op.vector:
        return False
    if not is_vec and not op.matrix:
        return False
    if view == "vwindow" and not is_vec:
        return False
    if is_vec and VIEWS[view][2] is False:
        return False
    if op.linalg and view not in LINALG_VIEWS:
        return False
    if op.name == "dot" and view not in ("plain", "conj", "T"):
        return False
    if op.name in ("eigvalsh", "eigh", "cholesky") and not _hermitian_input(structure, dtype):
        return False  # defined for Hermitian input only (NumPy reads one triangle and trusts it)
    if op.name == "cholesky" and view == "lazy_sum" and dtype == "bool":
        return False
    if op.name in ("sqrtm", "logm") and structure in ("strict_triangular", "causal"):
        return False  # nilpotent: no square root, no logarithm (logm raises, sqrtm warns: inf / nan)
    if op.name in ("sqrtm", "logm") and view == "conj_cscale" and structure in ("antisymmetric", "skew_hermitian"):
        # 2j * conj(A) is Hermitian with negative eigenvalues, on the branch cut: a dense Schur
        # form gives them imaginary parts of either sign at rounding level (SciPy alike)
        return False
    return True


# The groups whose two-operand operations get the mixed-dtype and mixed-structure cells.
PAIRED_GROUPS = ("binary", "elementwise", "bitwise", "compare", "product")


def enumerate_cells(storages=("ram",)) -> list[Cell]:
    cells = []
    for op in OPS:
        for structure in STRUCTURES:
            for dtype in DTYPES:
                for view in VIEWS:
                    if applicable(op, dtype, structure, view):
                        for st in storages:
                            if st == "file" and view != "plain":  # (the disk cells take every view)
                                continue
                            cells.append(Cell(op.name, dtype, structure, view, st))
    # Every two-operand matrix operation (arity 2, PAIRED_GROUPS) on every dtype pair (dense, plain)
    # and every structure pair (float64, plain): derived from the operation, not listed by name, so a
    # new two-operand operation gets its mixed cells without an edit here (a name list missed most
    # of them until 2026-12-21).
    paired = [op for op in OPS if op.arity == 2 and op.matrix and op.group in PAIRED_GROUPS]
    for op in paired:
        for d1, d2 in itertools.product(DTYPES, DTYPES):
            if d1 != d2:
                cells.append(Cell(op.name, d1, "dense", "plain", dtype2=d2))
    mats = [s for s in STRUCTURES if s not in ("vector", "unit_vector", "causal", "c_plus_ct")]
    for op in paired:
        for s1, s2 in itertools.product(mats, mats):
            if s1 != s2:
                cells.append(Cell(op.name, "float64", s1, "plain", structure2=s2))
    return cells


SYMBOL = {("ok", "fast"): "✓", ("ok", "written-out"): "◐", ("ok", "generic"): "○", ("ok", "numpy"): "N",
          "wrong": "✗", "unsupported": "—", "raises": "·", "unavailable": " "}


def symbol(c: Cell) -> str:
    if c.outcome == "ok":
        return SYMBOL[("ok", c.path)]
    return SYMBOL[c.outcome]


if __name__ == "__main__":  # pragma: no cover - report generation
    from tests.atlas.report import main

    main()
