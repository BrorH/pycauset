"""Element-wise power (M ** s, s ** M, np.power with a scalar): every exponent x dtype x
structure x view of the atlas's operands against NumPy on the same logical values.

Values: exact for integer results (value bounds: the dtype widens where a value needs it, and a
result past 64 bits raises OverflowError, where NumPy wraps); within 4 units in the last place of
NumPy's for floats (the C library's pow, NumPy's complex power). Dtypes: NumPy's, with
PyCauset's scalar rules (the same as for `M * s`: a NumPy float scalar does not widen a matrix,
complex32 stays complex32), and a Python int with a bool matrix gives int8 on both sides.
Classes: kept by the map's algebra (math/ElementwiseMath.cpp)."""

import warnings

import pycauset as pc

import numpy as np
import pytest

from tests.atlas import atlas as A
from tests.atlas.atlas import _ulp_close

STRUCTURES = [s for s in A.STRUCTURES if s not in ("vector", "unit_vector")]
VIEWS = [v for v in A.VIEWS if v != "vwindow"]
NP_NAME = {"complex_float32": "complex64", "complex_float64": "complex128", "complex_float16": "complex32"}

EXPONENTS = [2, 3, 0, -1, 0.5, -2.0, 1j, 1.5 - 0.5j, np.float32(2), True]
BASES = [2, 3, -2, 0.5, 1.5 - 0.5j, np.float32(2)]


def _cases():
    for e in EXPONENTS:
        yield e, False
    for b in BASES:
        yield b, True


def _pow(x, s, reflected):
    return s**x if reflected else x**s


def _exact(a, s, reflected):
    o = a.astype(object)
    return [int(v) for v in np.ravel(s**o if reflected else o**s)]


def _condition(a, s, reflected, ref):
    """1, or for a complex power past NumPy's integer loop, 1 + |e log z|: exp(e log z) carries
    the rounding of e log z relative to its size, and NumPy's own value differs between platforms
    by as much (glibc's cpow, NumPy's fallback, single precision on Linux)."""
    if ref.dtype.kind != "c":
        return 1.0
    e, z = (a, complex(s)) if reflected else (complex(s), a)
    e = np.asarray(e, np.complex128)
    if not reflected and e.imag == 0 and e.real == np.trunc(e.real) and abs(e.real) < 100:
        return 1.0  # repeated products, as NumPy
    with np.errstate(all="ignore"):
        k = 1.0 + np.abs(e * np.log(np.asarray(z, np.complex128)))
    return np.where(np.isfinite(k), k, 1.0)


@pytest.mark.parametrize(("s", "reflected"), list(_cases()), ids=lambda v: repr(v))
def test_power_matches_numpy_in_every_cell(s, reflected):
    failures = []
    for st in STRUCTURES:
        for dt in A.DTYPES:
            for view in VIEWS:
                try:
                    x, _, xdt = A._operand(st, dt, view, 7, False)
                except Exception:
                    continue  # not offered (structure x dtype x view)
                a = np.asarray(x)  # the logical values, as PyCauset's export gives them
                cell = (st, dt, view)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        got = _pow(x, s, reflected)
                    except (ValueError, OverflowError) as e:
                        got = e
                    try:
                        ref = np.power(s, a) if reflected else np.power(a, s)
                    except (ValueError, OverflowError) as e:
                        ref = e
                if isinstance(got, Exception):
                    if isinstance(ref, Exception):
                        continue
                    # PyCauset does not wrap: an integer result past 64 bits raises
                    exact = _exact(a, s, reflected) if a.dtype.kind in "biu" else None
                    if not (isinstance(got, OverflowError) and exact and max(map(abs, exact)) >= 2**63):
                        failures.append((cell, f"raises {got!r}"))
                    continue
                g = np.asarray(got)
                gdt = A._pc_dtype_of(got)
                if gdt.startswith(("int", "uint")):
                    if not (isinstance(ref, Exception) or ref.dtype.kind in "biu"):
                        failures.append((cell, f"dtype {gdt}, NumPy {ref.dtype}"))
                    elif [int(v) for v in np.ravel(g)] != _exact(a, s, reflected):
                        failures.append((cell, "values"))
                    continue
                if isinstance(ref, Exception):
                    failures.append((cell, f"answers where NumPy raises {ref!r}"))
                    continue
                # Float / complex: the dtype `*` gives with this scalar (PyCauset's scalar rules).
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    want = A._pc_dtype_of(s * x if reflected else x * s)
                if want == "bool":
                    want = "int8"
                if gdt != want:
                    failures.append((cell, f"dtype {gdt}, expected {want}"))
                    continue
                half = gdt == "complex_float16"
                target = np.dtype(NP_NAME.get(gdt, gdt).replace("complex32", "complex64"))
                if target != ref.dtype:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        t = a.astype(target)
                        ref = np.power(target.type(s), t) if reflected else np.power(t, target.type(s))
                ok = _ulp_close(g, ref, half, _condition(a, s, reflected, ref))
                if not ok:
                    failures.append((cell, "values"))
    assert not failures, failures[:20]


def test_integer_powers_are_exact_and_widen_only_where_needed():
    M = pc.matrix(np.array([[1, -3], [4, 2]], dtype=np.int8))
    r = M**3
    assert r.dtype == "int8" and np.array_equal(np.asarray(r), [[1, -27], [64, 8]])
    r = M**5  # 4 ** 5 = 1024 does not fit int8: NumPy wraps, PyCauset widens
    assert r.dtype == "int16" and np.array_equal(np.asarray(r), [[1, -243], [1024, 32]])
    assert (M**0).dtype == "int8" and np.array_equal(np.asarray(M**0), np.ones((2, 2)))
    with pytest.raises(ValueError, match="negative integer powers"):
        M**-1
    big = pc.matrix(np.array([[3, 2]], dtype=np.int64))
    with pytest.raises(OverflowError):
        big**41  # 3 ** 41 is past 64 bits
    U = pc.matrix(np.array([[2, 3]], dtype=np.uint8))
    assert (U**2).dtype == "uint8" and np.array_equal(np.asarray(2**U), [[4, 8]])
    B = pc.matrix(np.array([[True, False]]))
    assert (B**2).dtype == "int8" and (2**B).dtype == "int8"
    assert np.array_equal(np.asarray(2**B), [[2, 1]])
    with pytest.raises(ValueError, match="negative integer powers"):
        2 ** pc.matrix(np.array([[1, -1]], dtype=np.int16))


def test_numpy_power_and_vectors():
    A_ = np.array([[1.0, 4.0], [9.0, 0.25]])
    M = pc.matrix(A_)
    assert isinstance(np.power(M, 0.5), pc.DenseMatrix)
    assert np.allclose(np.asarray(np.power(M, 0.5)), np.sqrt(A_))
    assert np.allclose(np.asarray(np.power(2.0, M)), 2.0**A_)
    assert np.allclose(np.asarray(M ** np.array(2.0)), A_**2)  # a 0-d array is a scalar
    v = pc.vector([1.0, 2.0, 3.0])
    assert isinstance(v**2, pc.VectorBase)
    assert np.array_equal(np.asarray(v**2), [1.0, 4.0, 9.0])
    assert np.array_equal(np.asarray(2**v), [2.0, 4.0, 8.0])
    assert np.allclose(np.asarray(M**M), A_**A_)  # two matrices: the binary power
    with pytest.raises(TypeError):
        pow(M, 2, 5)


def test_structure_follows_the_exponent():
    c = pc.causet(n=40, spacetime=pc.spacetime.MinkowskiDiamond(2), seed=1)
    C = c.C
    assert type(C**2).__name__ == "TriangularMatrix"
    assert type(C**0).__name__ == "DenseMatrix"  # 0 ** 0 is 1
    assert type(2**C).__name__ == "DenseMatrix"
    iD = pc.materialize(c.pauli_jordan())  # antisymmetric
    assert type(iD**3).__name__ == type(iD).__name__
    assert type(iD**2).__name__ == "SymmetricMatrix"
    assert type(iD**0.5).__name__ == "DenseMatrix"
    S = pc.materialize(iD**2)
    assert type(2.0**S).__name__ == "SymmetricMatrix"
    L = C.T  # a lower triangle keeps its class through the transpose
    assert type(L**2).__name__ == "TriangularMatrix"
    assert np.array_equal(np.asarray(L**2), np.asarray(L) ** 2)
    D = pc.diag([1.0, -2.0, 3.0])
    assert type(D**2).__name__ == "DiagonalMatrix"
    assert type(pc.identity(3) ** 2).__name__ == "DiagonalMatrix"
