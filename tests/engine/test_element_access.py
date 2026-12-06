"""Element access and iteration: `M[i, j]`, `M[i, j] = x`, `v[i]`, `v[i] = x`, `for x in v`.

Each matrix and vector class reads and writes one element through CPython slots
(src/bindings/fast_subscript.hpp) instead of pybind11's call; every other key, and any call the
slots do not take, goes to the bound `__getitem__` / `__setitem__`, the one definition of
indexing. `type(x).__getitem__(x, key)` calls the bound method itself: the oracle here, next to
NumPy's values.
"""
from __future__ import annotations

import enum
import os
import timeit
import warnings

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import to_np

N = 7

DTYPES = ["bool", "int8", "int16", "int32", "int64", "float32", "float64", "complex_float32", "complex_float64"]
SPOT_DTYPES = ["uint8", "uint64", "float16", "complex_float16"]


class Ix(enum.IntEnum):
    TWO = 2


def same_scalar(a, b):
    """The same Python type and the same value bit for bit (-0.0, nan, complex parts)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        return np.float64(a).tobytes() == np.float64(b).tobytes()
    if isinstance(a, complex):
        return np.complex128(a).tobytes() == np.complex128(b).tobytes()
    return a == b


def outcome(call):
    """A comparable record of what `call()` did: its value (a scalar, or an exported object's
    class, dtype and bytes) or its exception's type and message."""
    try:
        r = call()
    except Exception as e:  # noqa: BLE001 (both routes must raise the same)
        return ("raised", type(e), str(e))
    if isinstance(r, (bool, int, float, complex)):
        return ("value", type(r), np.asarray(r).tobytes() if isinstance(r, (float, complex)) else r)
    return ("object", type(r), str(r.dtype), to_np(r).tobytes(), to_np(r).shape)


def values(dt, rng, shape):
    if dt == "bool":
        return rng.random(shape) < 0.5
    if dt.startswith(("int", "uint")):
        return rng.integers(-4 if dt.startswith("int") else 0, 9, shape)
    if dt.startswith("complex"):
        return (rng.integers(-16, 16, shape) + 1j * rng.integers(-16, 16, shape)) / 8
    return rng.integers(-32, 32, shape) / 8


def causal(seed=5):
    rng = np.random.default_rng(seed)
    return pc.causal_matrix(np.triu(rng.random((N, N)) < 0.5, 1))


def filled(cls, dtype, fill, **kw):
    m = cls(N, dtype=dtype, **kw)
    for i in range(N):
        for j in range(i, N):
            v = fill(i, j)
            if v is not None:
                m[i, j] = v
    return m


def dense(dt, seed=3):
    return pc.matrix(values(dt, np.random.default_rng(seed), (N, N)), dtype=dt)


# name -> a function making a fresh object (writes need one each).
MATRICES = {f"dense {dt}": (lambda dt=dt: dense(dt)) for dt in DTYPES + SPOT_DTYPES}
MATRICES.update({
    "causal": causal,
    "causal.T": lambda: causal().T,
    "C + C.T": lambda: causal() + causal().T,
    "C - C.T": lambda: causal() - causal().T,
    "0.5j (C - C.T)": lambda: 0.5j * (causal() - causal().T),
    "2 C": lambda: 2 * causal(),
    "triangular": lambda: filled(pc.TriangularMatrix, "float64", lambda i, j: (i - j) / 4 + 0.5, has_diagonal=True),
    "triangular strict int32": lambda: filled(pc.TriangularMatrix, "int32", lambda i, j: None if i == j else i * N - j),
    "triangular.T": lambda: filled(pc.TriangularMatrix, "float64", lambda i, j: i + 2 * j, has_diagonal=True).T,
    "symmetric": lambda: filled(pc.SymmetricMatrix, "float64", lambda i, j: i - j / 2),
    "symmetric int32": lambda: filled(pc.SymmetricMatrix, "int32", lambda i, j: i * j - 3),
    "antisymmetric": lambda: filled(pc.AntiSymmetricMatrix, "float64", lambda i, j: None if i == j else i + j / 4),
    "hermitian": lambda: filled(pc.HermitianMatrix, "complex_float64",
                                lambda i, j: complex(i, 0 if i == j else j - i / 2)),
    "skew-hermitian": lambda: filled(pc.SkewHermitianMatrix, "complex_float64",
                                     lambda i, j: complex(0 if i == j else i - j, j / 4)),
    "diagonal int32": lambda: _diagonal("int32"),
    "diagonal complex": lambda: _diagonal("complex_float64"),
    "identity": lambda: pc.IdentityMatrix(N),
    "identity int16 * 3": lambda: pc.IdentityMatrix(N, dtype="int16") * 3,
    "identity * 1j": lambda: pc.IdentityMatrix(N) * 1j,
    # views
    "T": lambda: dense("float64").T,
    "* 2.5": lambda: dense("float64") * 2.5,
    "* -1": lambda: dense("float64") * -1,
    "* 1j": lambda: dense("float64") * 1j,
    "* inf": lambda: dense("float64") * np.inf,
    "* nan": lambda: dense("float64") * np.nan,
    "int * 3": lambda: dense("int16") * 3,
    "int * -1": lambda: dense("int32") * -1,
    "conj": lambda: dense("complex_float64").conj(),
    "H": lambda: dense("complex_float64").H,
    "conj * 2j": lambda: dense("complex_float64").conj() * 2j,
    "window": lambda: dense("float64")[1:6, 2:7],
    "window step": lambda: dense("int32")[::2, 1::3],
    "rect window .T * 2.5": lambda: dense("float64")[0:5, 1:7].T * 2.5,
    "symmetric * -1.5": lambda: filled(pc.SymmetricMatrix, "float64", lambda i, j: i - j / 2) * -1.5,
    "triangular * inf": lambda: filled(pc.TriangularMatrix, "float64", lambda i, j: (i - j) / 4 + 0.5,
                                       has_diagonal=True) * np.inf,
    "lazy sum": lambda: dense("float64") + dense("float64", seed=4),
})


def _diagonal(dt):
    d = pc.DiagonalMatrix(N, dtype=dt)
    for i in range(N):
        d[i, i] = i - 3
    return d


def make(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MATRICES[name]()


GOOD_KEYS = [(0, 0), (1, 2), (-1, -1), (-7, 3), (6, 0), (2, -5), (np.int64(2), 3), (2, np.uint8(4)),
             (np.int32(-2), np.int64(-3)), (np.uint64(1), np.int16(0))]
BAD_KEYS = [(7, 0), (0, -8), (-8, 0), (10**30, 0), (0, -10**30), (True, 0), (0, False), (np.bool_(True), 0),
            (1.5, 2), (np.float64(1.0), 2), ("1", 0), (None, 0), (0, None), (..., 0), (0, ...), (Ellipsis,), (0,),
            (0, 1, 2), (), (np.array(1), 2), (1, np.array(2)), (np.array([1]), 2), ([0, 1], 2), (slice(0, 2), 1),
            (Ix.TWO, 1), (1, Ix.TWO), 1.5, True, "0", np.array(1), np.int64(1), 1, -1, ..., None, [0, 1],
            slice(1, 3)]


@pytest.mark.parametrize("name", list(MATRICES))
def test_matrix_reads_match_the_bound_getitem_and_numpy(name):
    m = make(name)
    ref = to_np(m)
    bound = type(m).__getitem__
    r, c = m.shape
    for key in GOOD_KEYS:
        if not (-r <= int(key[0]) < r and -c <= int(key[1]) < c):
            continue
        got, want = m[key], bound(m, key)
        assert same_scalar(got, want), (name, key, got, want)
        expected = ref[int(key[0]), int(key[1])].item()
        assert type(got) is type(expected), (name, key, got, expected)
        assert got == expected or (got != got and expected != expected), (name, key, got, expected)
    for key in BAD_KEYS:
        assert outcome(lambda: m[key]) == outcome(lambda: bound(m, key)), (name, key)
    with pytest.raises(IndexError):
        m[r, 0]
    with pytest.raises(IndexError):
        m[0, -c - 1]


def test_matrix_element_values_against_numpy():
    """Every element of each class read through the slot equals NumPy's value of the same
    logical matrix (built independently of the export where the view is simple)."""
    a = values("float64", np.random.default_rng(3), (N, N))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cases = [(dense("float64"), a), (dense("float64").T, a.T), (dense("float64") * 2.5, a * 2.5),
                 (dense("float64") * np.inf, a * np.inf), (dense("float64") * np.nan, a * np.nan),
                 (dense("float64") * 1j, a * 1j), (dense("float64")[1:6, 2:7], a[1:6, 2:7])]
        cb = np.triu(np.random.default_rng(5).random((N, N)) < 0.5, 1)
        cases += [(causal(), cb), (causal() + causal().T, cb.astype(np.int64) + cb.T),
                  (0.5j * (causal() - causal().T), 0.5j * (cb.astype(np.int64) - cb.T))]
    for m, ref in cases:
        for i in range(-N, ref.shape[0]):
            for j in range(-N, ref.shape[1]):
                if -ref.shape[0] <= i and -ref.shape[1] <= j:
                    got, want = m[i, j], ref[i, j]
                    assert got == want or (got != got and want != want), (i, j, got, want)


WRITE_VALUES = {
    "bool": [True, 0, 2.5, None, np.bool_(False)],
    "int": [3, np.int8(-2), 7.9, True, -1, 2**40, "5", 1.5j, None, "x"],
    "float": [1.5, -0.0, 3, np.float32(0.25), "2.5", np.inf, None, 1j, "x", [1.0]],
    "complex": [1 + 2j, 2.0, np.complex64(1j), -0.0, "1+2j", None, "x", np.array([1.0, 2.0])],
}


def write_values(dtype):
    dtype = str(dtype)
    if dtype == "bool":
        return WRITE_VALUES["bool"]
    if dtype.startswith("complex"):
        return WRITE_VALUES["complex"]
    if dtype.startswith("float"):
        return WRITE_VALUES["float"]
    return WRITE_VALUES["int"]


def write_outcome(name, key, value, route):
    """m[key] = value through the slot or the bound __setitem__: the outcome, the matrix after it,
    and whether the object it was made from (for a view or a copy) kept its values."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = make(name)
        try:
            if route == "slot":
                m[key] = value
            else:
                type(m).__setitem__(m, key, value)
        except Exception as e:  # noqa: BLE001
            return ("raised", type(e), str(e), to_np(m).tobytes())
        return ("ok", to_np(m).tobytes(), str(m.dtype), type(m))


WRITE_KEYS = [(1, 2), (-1, -1), (3, 3), (np.int64(4), 0), (0, np.int32(6)), (2, 1), (7, 0), (True, 1), (Ix.TWO, 1),
              (0,), (None, 0)]


@pytest.mark.parametrize("name", list(MATRICES))
def test_matrix_writes_match_the_bound_setitem(name):
    for key in WRITE_KEYS:
        for value in write_values(make(name).dtype):
            slot, bound = (write_outcome(name, key, value, route) for route in ("slot", "bound"))
            assert slot == bound, (name, key, value, slot, bound)


def test_writes_into_views_and_copies_leave_the_original():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = pc.matrix(np.arange(9.0).reshape(3, 3))
        before = to_np(a).copy()
        for derived in (a * 2.0, a * -1, a.T, a.copy(), a * np.inf, a.conj()):
            derived[0, 1] = 5.0
            assert derived[0, 1] == 5.0
            np.testing.assert_array_equal(to_np(a), before)
        b = a * 2.0
        b[0, 1] = 5.0
        assert b[1, 1] == 8.0 and b[2, 0] == 12.0  # the factor folded into the rest
        t = a.T
        t[0, 2] = -1.0
        assert t[0, 2] == -1.0 and t[2, 0] == 2.0
        c = pc.matrix((np.arange(9) + 1j * np.arange(9)).reshape(3, 3))
        h = c.H
        h[0, 1] = 1 + 1j
        assert h[0, 1] == 1 + 1j and h[1, 0] == 1 - 1j and c[1, 0] == 3 + 3j
        assert h[2, 1] == 5 - 5j  # conj(c[1, 2])
        k = causal()
        kb = to_np(k).copy()
        s = k + k.T  # a closure: materialised on the first write
        s[0, 1] = 7
        assert s[0, 1] == 7 and s[1, 0] == 7  # a symmetric class: both halves
        np.testing.assert_array_equal(to_np(k), kb)
        v = pc.vector(np.arange(4.0))
        for derived in (v * 3.0, v.copy(), v * 1j):
            derived[1] = -2.0
            assert derived[1] == -2.0
            np.testing.assert_array_equal(to_np(v), np.arange(4.0))
    with pytest.raises(TypeError, match="read-only"):
        pc.IdentityMatrix(3)[0, 0] = 1.0
    with pytest.raises(TypeError, match="read-only"):
        (pc.IdentityMatrix(3) * 2)[1, 1] = 2.0
    with pytest.raises(TypeError, match="read-only"):
        pc.UnitVector(3, 1)[1] = 2.0
    with pytest.raises(AttributeError):
        del a[0, 0]
    with pytest.raises(AttributeError):
        del v[0]


def test_writes_to_file_backed_matrices(force_disk, tmp_path):
    rng = np.random.default_rng(1)
    ref = rng.random((40, 40))
    m = pc.matrix(ref)
    assert m.backing_file
    m[3, 7] = 2.5
    ref[3, 7] = 2.5
    assert m[3, 7] == 2.5 and m[-1, -2] == ref[-1, -2]
    pc.save(m, tmp_path / "m.pycauset")
    loaded = pc.load(tmp_path / "m.pycauset")
    assert loaded[3, 7] == 2.5
    loaded[0, 0] = -1.0
    assert loaded[0, 0] == -1.0 and m[0, 0] == ref[0, 0]
    np.testing.assert_array_equal(to_np(m), ref)


# ---------------------------------------------------------------- vectors

def vector(dt, seed=4, n=9):
    return pc.vector(values(dt, np.random.default_rng(seed), n), dtype=dt)


VECTORS = {f"vector {dt}": (lambda dt=dt: vector(dt)) for dt in DTYPES + SPOT_DTYPES}
VECTORS.update({
    "v * 2.5": lambda: vector("float64") * 2.5,
    "v * -1": lambda: vector("float64") * -1,
    "v * 1j": lambda: vector("float64") * 1j,
    "v * inf": lambda: vector("float64") * np.inf,
    "v * nan": lambda: vector("float64") * np.nan,
    "int v * 3": lambda: vector("int32") * 3,
    "conj": lambda: vector("complex_float64").conj(),
    "v.T": lambda: vector("float64").T,
    "v[2:7]": lambda: vector("float64")[2:7],
    "unit": lambda: pc.UnitVector(9, 4),
    "unit int8": lambda: pc.UnitVector(9, 2, dtype="int8"),
    "unit bool": lambda: pc.UnitVector(9, 1, dtype="bool"),
    "unit * 2.5": lambda: pc.UnitVector(9, 3) * 2.5,
})

VECTOR_KEYS = [0, 3, -1, -9, 8, np.int64(5), np.int32(-2), np.uint8(1), Ix.TWO, 9, -10, 10**30, True, 1.0, "0",
               None, (0, 1), (0,), (), (Ellipsis,), (..., 2), slice(1, 3), [0, 2], np.array(1), np.array([1, 2])]


def make_vector(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return VECTORS[name]()


@pytest.mark.parametrize("name", list(VECTORS))
def test_vector_access_matches_the_bound_methods_and_numpy(name):
    v = make_vector(name)
    ref = to_np(v)
    bound = type(v).__getitem__
    for key in VECTOR_KEYS:
        assert outcome(lambda: v[key]) == outcome(lambda: bound(v, key)), (name, key)
    if ref.ndim == 1:
        for i in range(-len(ref), len(ref)):
            got, want = v[i], ref[i].item()
            assert type(got) is type(want) and (got == want or (got != got and want != want)), (name, i, got, want)
    for key in [0, -1, np.int64(2), 8, 9, True, Ix.TWO, (0,), (0, 1)]:
        for value in write_values(v.dtype):
            res = []
            for route in ("slot", "bound"):
                w = make_vector(name)
                try:
                    if route == "slot":
                        w[key] = value
                    else:
                        type(w).__setitem__(w, key, value)
                    res.append(("ok", to_np(w).tobytes()))
                except Exception as e:  # noqa: BLE001
                    res.append((type(e), str(e)))
            assert res[0] == res[1], (name, key, value, res)


@pytest.mark.parametrize("name", list(VECTORS))
def test_vector_iteration_matches_numpy(name):
    v = make_vector(name)
    ref = to_np(v)
    if ref.ndim == 2:  # a transposed vector is a (1, n) row: one row
        rows = list(v)
        assert len(rows) == 1
        np.testing.assert_array_equal(to_np(rows[0]), ref[0])
        return
    want = [x.item() for x in ref]
    got = list(v)
    assert len(got) == len(want)
    for a, b in zip(got, want):
        assert type(a) is type(b) and (a == b or (a != a and b != b)), (name, got, want)
    assert [k for k, _ in enumerate(v)] == list(range(len(ref)))
    for (k, x), y in zip(enumerate(v), want):
        assert x == y or (x != x and y != y)
    assert all(same_scalar(x, y) for x, y in zip(v, list(v)))
    assert [x for x, _ in zip(v, range(3))] == got[:3] or name.endswith("nan")
    assert sum(1 for _ in v) == len(ref)


@pytest.mark.parametrize("name", ["dense float64", "dense int32", "dense bool", "causal", "C + C.T", "symmetric",
                                  "diagonal int32", "identity", "T", "* 2.5", "conj", "window", "lazy sum"])
def test_matrix_row_iteration_matches_numpy(name):
    m = make(name)
    ref = to_np(m)
    rows = list(m)
    assert len(rows) == ref.shape[0]
    for row, want in zip(rows, ref):
        np.testing.assert_array_equal(to_np(row), want)
    for k, row in enumerate(m):
        np.testing.assert_array_equal(to_np(row), ref[k])
        np.testing.assert_array_equal(to_np(m[k]), ref[k])
        np.testing.assert_array_equal(to_np(m[k - ref.shape[0]]), ref[k])


def test_python_subclasses_use_their_own_methods():
    """A Python subclass of a bound class reads through its own (or the inherited bound) method."""

    class Mine(pc.DenseMatrix):
        pass

    class Doubled(pc.DenseMatrix):
        def __getitem__(self, key):
            return 2 * super().__getitem__(key)

        def __setitem__(self, key, value):
            super().__setitem__(key, value + 1)

    class MyVector(pc.DenseVector):
        def __getitem__(self, key):
            return -super().__getitem__(key)

    m, d = Mine(3), Doubled(3)
    m[1, 2] = 4.0
    d[1, 2] = 4.0
    assert m[1, 2] == 4.0 and d[1, 2] == 10.0 and m[0, 0] == 0.0 and d[0, 0] == 0.0
    with pytest.raises(IndexError):
        m[3, 0]
    w = MyVector(3)
    w[1] = 2.0
    assert w[1] == -2.0 and list(w) == [-0.0, -2.0, -0.0]


@pytest.mark.timed
@pytest.mark.skipif("ASAN_OPTIONS" in os.environ,
                    reason="a speed ratio against NumPy says nothing in a sanitized build (every call is instrumented)")
def test_element_access_is_near_numpy():
    """One element read or written, and a vector iterated, within 2.5x NumPy's time (they were
    10-20x through pybind11's call, and an empty NumPy array built by the mask check on every
    key)."""
    rng = np.random.default_rng(0)
    a = rng.random((500, 500))
    ai = rng.integers(0, 100, (500, 500)).astype(np.int32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        C = pc.causal_matrix(np.triu(rng.random((500, 500)) < 0.5, 1))
        S = C + C.T
    g = {"A": pc.matrix(a), "a": a, "I": pc.matrix(ai), "ai": ai, "C": C, "cb": to_np(C), "S": S, "sb": to_np(S),
         "v": pc.vector(a[0]), "x": a[0].copy(), "vi": pc.vector(ai[0]), "xi": ai[0].copy()}

    def per_call(stmt, number):
        return min(timeit.repeat(stmt, globals=g, number=number, repeat=7)) / number

    cases = [("A[3, 7]", "a[3, 7]"), ("I[3, 7]", "ai[3, 7]"), ("C[3, 400]", "cb[3, 400]"),
             ("S[3, 400]", "sb[3, 400]"), ("A[3, 7] = 1.5", "a[3, 7] = 1.5"), ("I[3, 7] = 5", "ai[3, 7] = 5"),
             ("v[3]", "x[3]"), ("v[3] = 1.5", "x[3] = 1.5"), ("vi[3]", "xi[3]")]
    slow = []
    for ours, numpy_ in cases:
        t_pc, t_np = per_call(ours, 20000), per_call(numpy_, 20000)
        if t_pc > 2.5 * t_np + 0.02e-6:
            slow.append((ours, t_pc * 1e6, t_np * 1e6))
    for ours, numpy_ in [("for _ in v: pass", "for _ in x: pass"), ("list(vi)", "list(xi)")]:
        t_pc, t_np = per_call(ours, 200) / 500, per_call(numpy_, 200) / 500
        if t_pc > 2.5 * t_np + 0.02e-6:
            slow.append((ours, t_pc * 1e6, t_np * 1e6))
    assert not slow, slow
