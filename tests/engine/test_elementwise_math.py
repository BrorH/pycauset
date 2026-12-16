"""Element-wise math functions (np.exp(M), pc.sqrt(M), abs(M), ...): every function x dtype x
structure x view of the atlas's operands against NumPy on the same logical values.

Values: exact for integer and bool results, within 4 units in the last place of NumPy's for
floats (exp, log, sin, ... come from the platform's C library: OPERATOR_LAYER.md §7), nan and inf
where NumPy has them. Dtypes: NumPy's (complex_float16, which NumPy lacks, keeps its precision;
abs and square of integers widen past their dtype instead of wrapping). Classes: kept by the
function's algebra (math/ElementwiseMath.cpp)."""

import sys
import warnings

import pycauset as pc
from pycauset._internal.api import ufuncs as _ufuncs  # noqa: E402

import numpy as np
import pytest

from tests.atlas import atlas as A

FNS = list(_ufuncs.FUNCTIONS)
STRUCTURES = [s for s in A.STRUCTURES if s not in ("vector", "unit_vector")]
VIEWS = [v for v in A.VIEWS if v != "vwindow"]
NP_NAME = {"complex_float32": "complex64", "complex_float64": "complex128", "complex_float16": "complex32"}


def _expected_dtype(fn, xdt, ref, got_dt):
    exp_dt = str(ref.dtype)
    if xdt == "complex_float16":  # NumPy computes complex32 as complex64; PyCauset keeps complex32
        return {"complex64": "complex32", "float32": "float16"}.get(exp_dt, exp_dt)
    return exp_dt


def _ulp_close(got, ref, low_precision, factor=1.0):
    """Within 4 * factor units in the last place of ref (factor: a scalar or one per element)."""
    gg = got.astype(np.complex128)
    rr = ref.astype(np.complex128)
    base = np.float16 if low_precision else (ref.real.dtype if ref.dtype.kind == "c" else ref.dtype)
    if low_precision:  # the reference rounded to complex32's parts (overflow to inf included)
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


def _expected_class(fn, structure, view, got):
    """The class a structured operand keeps under fn (None: any)."""
    keeps_zero = _ufuncs.FUNCTIONS[fn][1]
    if view.startswith(("window", "rect")) or structure in ("dense", "c_plus_ct"):
        return None
    if structure in ("triangular", "strict_triangular", "causal", "diagonal") and view in ("plain", "scaled_float"):
        if fn in ("isnan", "isinf", "isfinite", "square"):
            return None
        want = {"diagonal": "DiagonalMatrix"}.get(structure, "TriangularMatrix")
        return want if keeps_zero else "DenseMatrix"
    return None


@pytest.mark.parametrize("fn", FNS)
def test_function_matches_numpy_in_every_cell(fn):
    failures = []
    for st in STRUCTURES:
        for dt in A.DTYPES:
            for view in VIEWS:
                try:
                    x, _, xdt = A._operand(st, dt, view, 7, False)
                except Exception:
                    continue  # not offered (structure x dtype x view)
                a = np.asarray(x)  # the logical values, as PyCauset's export gives them
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        ref = getattr(np, fn)(a)
                    except TypeError:
                        ref = None
                    try:
                        got = getattr(pc, fn)(x)
                    except TypeError:
                        got = None
                cell = (st, dt, view)
                if (ref is None) != (got is None):
                    failures.append((cell, "raises" if got is None else "answers where NumPy raises"))
                    continue
                if ref is None:
                    continue
                g = np.asarray(got)
                gdt = NP_NAME.get(A._pc_dtype_of(got), A._pc_dtype_of(got))
                want = _expected_dtype(fn, xdt, ref, gdt)
                int_result = ref.dtype.kind in "iu" and gdt != "complex32" and np.dtype(gdt).kind in "iu"
                if int_result and np.dtype(gdt).itemsize > ref.dtype.itemsize:
                    # value bounds: abs / square of integers widen instead of wrapping
                    exact = np.abs(a.astype(object)) if fn == "absolute" else a.astype(object) ** 2
                    ref, want = exact.astype(np.dtype(gdt)), gdt
                if gdt != want:
                    failures.append((cell, f"dtype {gdt}, NumPy {want}"))
                    continue
                if ref.dtype.kind in "biu":
                    ok = np.array_equal(g, ref)
                else:
                    half = A._pc_dtype_of(got) in ("float16", "complex_float16") and xdt == "complex_float16"
                    ok = _ulp_close(g, ref, half)
                if not ok:
                    failures.append((cell, "values"))
                    continue
                cls = _expected_class(fn, st, view, got)
                if cls is not None and type(got).__name__ != cls:
                    failures.append((cell, f"class {type(got).__name__}, expected {cls}"))
    assert not failures, failures[:20]


def test_numpy_ufuncs_and_abs_reach_the_engine():
    M = pc.matrix(np.array([[1.0, -4.0], [9.0, 16.0]]))
    assert isinstance(np.exp(M), pc.DenseMatrix)
    assert isinstance(abs(M), pc.DenseMatrix)
    assert np.array_equal(np.asarray(abs(M)), np.abs(np.asarray(M)))
    v = pc.vector([1.0, 4.0])
    assert isinstance(np.sqrt(v), pc.VectorBase)
    assert np.array_equal(np.asarray(np.sqrt(v)), [1.0, 2.0])
    # ufuncs that are operators answer as the operators; others are refused (no silent export)
    arr = np.ones((2, 2))
    assert isinstance(arr + M, pc.DenseMatrix)
    assert isinstance(arr < M, pc.MatrixBase)
    with pytest.raises(TypeError):
        np.fmod(M, M)
    with pytest.raises(TypeError):
        np.exp(M, out=np.empty((2, 2)))


def test_structure_follows_the_function():
    c = pc.causet(n=40, spacetime=pc.spacetime.MinkowskiDiamond(2), seed=1)
    C = c.C
    assert type(np.sqrt(C)).__name__ == "TriangularMatrix"
    assert type(np.exp(C)).__name__ == "DenseMatrix"
    iD = pc.materialize(c.pauli_jordan())  # antisymmetric
    assert type(np.sin(iD)).__name__ == type(iD).__name__
    assert type(np.cos(iD)).__name__ == "SymmetricMatrix"
    assert type(abs(iD)).__name__ == "SymmetricMatrix" and abs(iD).dtype == "float64"
    L = C.T  # a lower triangle keeps its class through the transpose
    assert type(np.sin(L)).__name__ == "TriangularMatrix"
    assert np.array_equal(np.asarray(np.sin(L)), np.sin(np.asarray(L)))


def test_abs_of_the_most_negative_integer_widens():
    M = pc.matrix(np.array([[-128, 3], [1, 2]], dtype=np.int8))
    r = abs(M)
    assert r.dtype == "int16" and np.array_equal(np.asarray(r), [[128, 3], [1, 2]])


def test_isinf_of_a_complex_value_with_a_nan_part():
    # NumPy: a complex value is infinite when either part is (nan + inf j too); a finite value
    # whose modulus overflows is not (found by the nightly fuzz run).
    inf, nan = np.inf, np.nan
    a = np.array([[complex(nan, inf), complex(inf, nan), complex(nan, 1)],
                  [complex(1e308, 1e308), complex(nan, nan), complex(-inf, 0)],
                  [0, complex(1, -inf), 1]])
    for x, ref in ((pc.matrix(a), a), (pc.matrix(a).T, a.T), (pc.vector(a[0]), a[0])):
        got = np.asarray(pc.isinf(x))
        assert got.dtype == bool and np.array_equal(got, np.isinf(ref))


def _special_grid():
    parts = [0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, np.nan]
    return np.array([[complex(re, im) for im in parts] for re in parts])


def _same_complex(got, ref):
    """Both parts equal, nan where NumPy's is nan (either part of a complex nan)."""
    got, ref = np.asarray(got), np.asarray(ref)
    nan = np.isnan(got) & np.isnan(ref)
    return bool(np.all(nan | ((got.real == ref.real) | np.isclose(got.real, ref.real))
                       & ((got.imag == ref.imag) | np.isclose(got.imag, ref.imag))))


def test_complex_sign_and_scalar_power_at_infinities():
    # NumPy's sign: an infinite part gives its sign alone; a modulus past the range is no
    # overflow. s ** z multiplies z by log(s) as C99 does (an infinite factor stays infinite).
    # Found by the nightly fuzz run.
    a = _special_grid()
    M = pc.matrix(a)
    with np.errstate(all="ignore"):
        assert _same_complex(pc.sign(M), np.sign(a))
        big = np.array([[1e308 + 1e308j, 3 + 4j]])
        assert _same_complex(pc.sign(pc.matrix(big)), np.sign(big))
        # NumPy's own s ** z differs by platform there: glibc's cpow on Linux (C99's product,
        # which PyCauset follows everywhere); on Windows NumPy's own fallback answers otherwise.
        if sys.platform.startswith("linux"):
            for s in (2, -3, 0.5, 1j):
                assert _same_complex(s ** M, s ** a), s
