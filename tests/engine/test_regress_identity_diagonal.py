"""Regression tests of identity, diagonal and unit-vector operands."""
from __future__ import annotations

import operator
import warnings

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import to_np


def test_transpose_pair_with_nonfinite_diagonal_stays_dense():
    a = np.eye(4)
    a[2, 2] = np.inf
    m = pc.matrix(a)
    d = m - m.T
    assert type(d) is pc.DenseMatrix  # inf - inf = nan on the diagonal
    np.testing.assert_array_equal(to_np(d), a - a.T)


def test_unit_vector_dot_is_exact_and_keeps_numpy_nan_rules():
    """dot with a unit vector reads u_k y_k plus the 0 * y_i terms only for inf / NaN (it read
    every element of both through the virtual accessor, 0.05x NumPy). Integer dtypes give an
    exact int, as every other integer dot (they returned a float)."""
    n = 1000
    y = np.arange(n, dtype=np.int64) * 3 - 7
    u = pc.UnitVector(n, 5, dtype="int64")
    got = u.dot(pc.vector(y))
    assert type(got) is int and got == int(y[5])
    assert (u * 3).dot(pc.vector(y)) == 3 * int(y[5])
    for i, v in [(5, np.inf), (7, np.inf), (7, np.nan), (5, -np.inf)]:
        yf = np.ones(n)
        yf[i] = v
        with np.errstate(all="ignore"):
            want = np.dot(np.asarray(pc.UnitVector(n, 5)), yf)
        got = pc.UnitVector(n, 5).dot(pc.vector(yf))
        assert (np.isnan(got) and np.isnan(want)) or got == want, (i, v, got, want)


def test_antisymmetric_diagonal_reads_plus_zero_in_bulk_reads():
    """A materialized `anti * -1.0` stores 0 * -1 = -0.0 on the diagonal; the logical diagonal
    is +0.0 (F-078), so 1 / A is +inf there. The bulk reader must not pass the stored sign."""
    x = np.array([[0, 1.0, 2], [-1, 0, 3], [-2, -3, 0]])
    a = pc.antisymmetric(x) * -1.0
    d = pc.matrix(np.ones((3, 3)))
    with np.errstate(divide="ignore"):
        got = np.asarray(d / a)
    assert np.all(np.diag(got) == np.inf)
    assert np.all(np.diag(np.asarray(1.0 / a)) == np.inf)


def test_unit_vector_pairs_dot_exactly():
    """Two unit vectors: one product or none, in the right type (int for integers)."""
    n = 1000
    for dt in ("float64", "int16", "complex_float64"):
        u, v, w = pc.UnitVector(n, 5, dtype=dt), pc.UnitVector(n, 5, dtype=dt), pc.UnitVector(n, 7, dtype=dt)
        assert u.dot(v) == np.dot(np.asarray(u), np.asarray(v))
        assert u.dot(w) == 0
    assert type(pc.UnitVector(n, 1, dtype="int32").dot(pc.UnitVector(n, 1, dtype="int32"))) is int
    assert (pc.UnitVector(n, 1, dtype="int32") * 3).dot(pc.UnitVector(n, 1, dtype="int32") * -2) == -6


def test_3_8_C4_diagonal_of_a_vector_builds_no_square_array():
    """Review 3.8 C-4: pc.diag(1-D) built an n x n NumPy array (122 MiB for n = 4000)."""
    import tracemalloc

    v = np.arange(1.0, 4001.0)
    tracemalloc.start()
    d = pc.diag(v)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 1 << 20
    assert isinstance(d, pc.DiagonalMatrix) and d.shape == (4000, 4000)
    assert d[3999, 3999] == 4000.0 and d[0, 1] == 0.0
    assert pc.diag([1, 2, 3]).dtype == "int32"  # Python ints are int32 (F-103)
    assert pc.diag(pc.vector([1 + 2j, 3j])).dtype == "complex_float64"


def test_3_2_C10_antisymmetric_diagonal_is_plus_zero_documented():
    """Review 3.2 C-10 (decided: documented, not changed): A.T and -A share one
    representation (factor -1), so the diagonal is +0.0 for both; NumPy's -a has -0.0. Every
    other value matches NumPy."""
    k = np.array([[0.0, 2.0, -1.0], [-2.0, 0.0, 4.0], [1.0, -4.0, 0.0]])
    A = pc.antisymmetric(k)
    for got, want in ((A, k), (A.T, k.T), (-A, -k), (A * -1.0, k * -1.0)):
        g = np.asarray(got)
        np.testing.assert_array_equal(g, want)
        assert not np.signbit(np.diag(g)).any()
        assert got[1, 1] == 0.0 and not np.signbit(got[1, 1])


def test_L1_integer_scale_views_on_diagonals_and_vectors(tmp_path):
    """Integer `k * A` was a view for dense / triangular / symmetric storage but a copy
    for diagonal matrices and integer (and complex_float16) vectors. Now a view everywhere (where
    the values fit the dtype: value bounds; int8 * 100 of these values widens)."""
    V = pc._native._storage_version
    lazy = pc._native._get_lazy()  # PYCAUSET_LAZY=0 copies; the values are checked either way
    d = np.array([1, -2, 3, 40], dtype=np.int8)
    D = pc.diag(d)
    D3 = D * 3
    assert (V(D3) == V(D)) == lazy and D3.dtype == "int8"
    ref = np.diag(d).astype(np.int64) * 3
    np.testing.assert_array_equal(np.asarray(D3), ref)
    assert D3[3, 3] == ref[3, 3]
    np.testing.assert_array_equal(np.asarray(D3 + D), ref + np.diag(d))  # int16: 160 leaves int8
    ones = np.ones((4, 4), np.int8)
    np.testing.assert_array_equal(np.asarray(D3 @ pc.matrix(ones)), ref @ ones)
    assert pc.sum(D3) == ref.sum()
    assert (D * 100).dtype == "int16" and pc.sum(D * 100) == int(np.diag(d).astype(np.int64).sum() * 100)
    v = pc.vector(d)
    v3 = v * 3
    assert (V(v3) == V(v)) == lazy and v3.dtype == "int8"
    np.testing.assert_array_equal(np.asarray(v3), d.astype(np.int64) * 3)
    assert v3[3] == 120
    np.testing.assert_array_equal(np.asarray(v3[[0, 3]]), [3, 120])  # a gather
    np.testing.assert_array_equal(np.asarray(v3[1:3]), [-6, 9])
    u = pc.vector(np.array([1, -2, 3], np.int8)) * 3  # an integer view in a product that fits int8
    assert int(np.asarray(pc.dot(u, pc.vector(np.ones(3, np.int8))))) == 6
    assert pc.dot(v3, v) == 3 + 12 + 27 + 4800  # exact in a wider dtype (NumPy wraps)
    assert pc.norm(v3) == pytest.approx(np.linalg.norm(d.astype(float) * 3))
    np.testing.assert_array_equal(np.asarray(-v), -d)
    w = v * 3
    w[0] = 7  # a write folds the factor into fresh storage; v is unchanged
    np.testing.assert_array_equal(np.asarray(w), [7, -6, 9, 120])
    np.testing.assert_array_equal(np.asarray(v), d)
    c = pc.vector(np.array([1 + 1j, 2], np.complex64), dtype="complex_float16")
    assert V(c * 2) == V(c)  # float / complex factors are views in both modes
    np.testing.assert_array_equal(np.asarray(c * 2), np.array([2 + 2j, 4], np.complex64))
    pc.save(D3, tmp_path / "d.pycauset")
    np.testing.assert_array_equal(np.asarray(pc.load(tmp_path / "d.pycauset")), ref)


def test_diagonal_times_triangular_is_triangular():
    """D @ T and T @ D (D diagonal, T triangular or causal) were dense products;
    they are the triangle of T's orientation and diagonal flag, with NumPy's values and dtype."""
    rng = np.random.default_rng(9)
    n = 7
    for dt in (np.int8, np.int32, np.float32, np.float64, np.complex128):
        d = (rng.integers(-3, 4, n)).astype(dt)
        D = pc.diag(d)
        for hd in (True, False):
            t = np.triu(rng.integers(-3, 4, (n, n)), 0 if hd else 1).astype(dt)
            T = pc._native._pack_as(pc.matrix(t), "triangular", hd)
            nd = np.diag(d)
            for x, y, xa, ya in ((D, T, nd, t), (T, D, t, nd), (D, T.T, nd, t.T), (T.T, D, t.T, nd)):
                r = x @ y
                ref = xa @ ya
                assert type(r) is pc.TriangularMatrix, (dt, hd)
                assert np.asarray(r).dtype == ref.dtype
                np.testing.assert_array_equal(np.asarray(r), ref)
    c = pc.causal_matrix(np.triu(rng.random((n, n)) < 0.5, 1))
    dd = pc.diag(np.arange(1, n + 1, dtype=np.int32))
    r = dd @ c
    assert type(r) is pc.TriangularMatrix and r.dtype == "int32"
    np.testing.assert_array_equal(np.asarray(r), np.diag(np.arange(1, n + 1)) @ np.asarray(c).astype(np.int32))
    big = pc.diag(np.full(n, 100, np.int8))
    tt = pc._native._pack_as(pc.matrix(np.triu(np.full((n, n), 100, np.int8))), "triangular", True)
    r = big @ tt  # entries leave int8 (value bounds; NumPy wraps): the bound 7 x 100 x 100 is int32
    assert type(r) is pc.TriangularMatrix and r.dtype == "int32"
    np.testing.assert_array_equal(np.asarray(r), np.diag(np.full(n, 100)) @ np.triu(np.full((n, n), 100)))


def test_principal_windows_keep_the_structure():
    """A principal window of a structured matrix (the same
    rows and columns, a positive step) was a dense copy; it has the source's structure (a causal
    matrix's is the sub-causet). Other windows stay dense; values are NumPy's either way."""
    b = np.triu(np.arange(1, 37).reshape(6, 6) % 5 + 1)
    c = pc.causal_matrix(6, seed=3)
    sources = {
        "triangular": (pc._native._pack_as(pc.matrix(b.astype(float)), "triangular", True), pc.TriangularMatrix),
        "symmetric": (pc._native._pack_as(pc.matrix((b + b.T).astype(float)), "symmetric"), pc.SymmetricMatrix),
        "antisymmetric": (pc._native._pack_as(pc.matrix((b - b.T).astype(float)), "antisymmetric"),
                          pc.AntiSymmetricMatrix),
        "diagonal": (pc.diag(pc.diagonal(pc.matrix(b, dtype="int32"))), pc.DiagonalMatrix),
        "identity": (2 * pc.IdentityMatrix(6), pc.IdentityMatrix),
        "causal": (c, pc.TriangularMatrix),
        "closure": (c - c.T, pc.AntiSymmetricMatrix),
    }
    for name, (m, cls) in sources.items():
        a = to_np(m)
        for key in ((slice(1, 4), slice(1, 4)), (slice(None), slice(None)), (slice(0, 6, 2), slice(0, 6, 2))):
            r = m[key]
            assert type(r) is cls and r.dtype == m.dtype, (name, key, type(r))
            np.testing.assert_array_equal(to_np(r), a[key], err_msg=name)
        for key in ((slice(0, 3), slice(3, 6)), (slice(0, 4, 2), slice(0, 4, 1)), (slice(4, 1, -1), slice(4, 1, -1))):
            r = m[key]
            assert type(r) is pc.DenseMatrix, (name, key)
            np.testing.assert_array_equal(to_np(r), a[key], err_msg=name)
    sub = c[2:5, 2:5]
    assert sub.dtype == "bool" and not sub.has_diagonal  # the sub-causet is a causal matrix
    low = sources["triangular"][0].T
    assert type(low[1:4, 1:4]) is pc.DenseMatrix  # a lower triangle's window


@pytest.mark.parametrize("lazy", [True, False])
def test_integer_identity_scalar_ops_keep_the_structure(lazy):
    # `pc.identity(n, dtype="int32") * 2` was a dense n x n matrix (float identities
    # were factor views). Now k * I is the identity's factor view with lazy evaluation on or off,
    # and other zero-preserving ops (* 0.5, / 2) give the diagonal of n values.
    before = pc._native._get_lazy()
    pc._native._set_lazy(lazy)
    try:
        for dt in ("int8", "int32", "int64", "uint16"):
            eye, ref = pc.identity(6, dtype=dt), np.eye(6, dtype=dt)
            k = 3 if dt.startswith("u") else -3
            for r, e, cls in ((eye * 2, ref * 2, "IdentityMatrix"), (eye * k, ref * k, "IdentityMatrix"),
                              ((eye * 2) * 5, ref * 10, "IdentityMatrix"), (eye * 0.5, ref * 0.5, "DiagonalMatrix"),
                              (eye / 4, ref / 4, "DiagonalMatrix"), (eye + 1, ref + 1, "DenseMatrix")):
                assert type(r).__name__ == cls, (dt, cls, type(r).__name__)
                np.testing.assert_allclose(to_np(r), e)
            if not dt.startswith("u"):
                assert type(-eye).__name__ == "IdentityMatrix"
                np.testing.assert_array_equal(to_np(-eye), -ref)
        big = pc.identity(1 << 40, dtype="int32") * 2  # O(1): no n x n storage
        assert big[5, 5] == 2 and big[5, 6] == 0
    finally:
        pc._native._set_lazy(before)


def test_diag_and_diagonal_follow_numpy():
    # Maintainer decision: pc.diagonal(A, offset) extracts the diagonal as a vector,
    # as np.diagonal; pc.diag(v) builds the DiagonalMatrix from a 1-D input and extracts from a
    # 2-D one, as np.diag. pc.diagonal(v) used to build the matrix.
    rng = np.random.default_rng(12)
    pack = pc._native._pack_as
    for dt in ("bool", "int8", "int32", "int64", "uint16", "uint64", "float16", "float32", "float64",
               "complex_float32", "complex_float64"):
        npdt = {"complex_float32": np.complex64, "complex_float64": np.complex128}.get(dt, dt)
        x = rng.integers(-5, 6, (6, 6))
        if dt == "bool":
            x = x > 0
        elif dt.startswith("u"):
            x = np.abs(x)
        x = x.astype(npdt)
        if dt == "int64":
            x[2, 2] = 2**61 + 1  # exact beyond 2^53 (and x 2 fits int64)
        if dt.startswith("complex"):
            x = x + 1j * rng.integers(-3, 4, (6, 6)).astype(npdt)
        sym = (x | x.T) if dt == "bool" else x + x.T
        cases = [(pc.matrix(x), x), (pc.matrix(x).T, x.T), (pc.matrix(x)[1:5, 0:6], x[1:5, 0:6]),
                 (pack(pc.matrix(np.triu(x)), "triangular", True), np.triu(x)),
                 (pack(pc.matrix(sym), "symmetric", False), sym)]
        if dt not in ("bool",) and not dt.startswith("u"):
            cases.append((pc.matrix(x) * 2, x * np.asarray(2).astype(npdt)))
            anti = x - x.T
            cases.append((pack(pc.matrix(anti), "antisymmetric", False), anti))
        tri = pack(pc.matrix(np.triu(x)), "triangular", True)
        cases.append((tri[1:5, 1:5], np.triu(x)[1:5, 1:5]))  # a structured window
        for m, a in cases:
            for off in (0, 1, -1, 2, -3, 5, -5, 6, -7):
                r = pc.diagonal(m, off)
                e = np.diagonal(a, off)
                assert str(r.dtype) == dt, (dt, r.dtype)
                np.testing.assert_array_equal(to_np(r), e, err_msg=f"{dt} {off}")
            np.testing.assert_array_equal(to_np(m.diagonal()), np.diagonal(a))
            np.testing.assert_array_equal(to_np(pc.diag(m)), np.diag(a))
            np.testing.assert_array_equal(to_np(pc.diagonal(m, 0, 1, 0)), np.diagonal(a, 0, 1, 0))
            np.testing.assert_array_equal(to_np(np.diagonal(m)), np.diagonal(a))  # NumPy calls the method
    c = pc.causal_matrix(5, seed=1)
    np.testing.assert_array_equal(to_np(pc.diagonal(c, 1)), np.diagonal(to_np(c), 1))
    np.testing.assert_array_equal(to_np(pc.diagonal(c + c.T)), np.zeros(5))
    np.testing.assert_array_equal(to_np(pc.diagonal(2 * pc.identity(4, dtype="int32"))), [2, 2, 2, 2])
    d = pc.diag([1, 2, 3])
    assert type(d).__name__ == "DiagonalMatrix" and d.dtype == "int32"
    np.testing.assert_array_equal(to_np(pc.diag(pc.vector([1.0, 2.0]))), np.diag([1.0, 2.0]))
    np.testing.assert_array_equal(to_np(pc.diag([[1, 2], [3, 4]], 1)), [2])
    with pytest.raises(ValueError):
        pc.diagonal(pc.vector([1.0, 2.0]))
    with pytest.raises(TypeError):
        pc.diag([1, 2], 1)
    with pytest.raises(ValueError):
        pc.diagonal(pc.matrix(np.eye(2)), 0, 1, 1)


@pytest.mark.parametrize("n", [70, 1000])
def test_bool_symmetric_and_diagonal_paths(n):
    # The comparability matrix S = C | C.T (bool
    # symmetric, a byte per stored element) went through the general product for S @ x (2.7 ms
    # at n = 1024; now packed into bits, 0.4) and the n^2 row reader for max / min (1.1 ms; now
    # its stored bytes); bool diagonals were read as n^2 elements for D + E, D == E (6.6 / 3.2
    # ms; now O(n)); v @ S of a float32 symmetric S took the general product (now the packed
    # single-precision kernel).
    rng = np.random.default_rng(10)
    c = np.triu(rng.random((n, n)) < 0.3, 1)
    S = pc.causal_matrix(c) | pc.causal_matrix(c).T
    s = c | c.T
    x = rng.random(n) < 0.5
    X = pc.vector(x)
    assert np.array_equal(np.asarray(S @ X), s.astype(np.int64) @ x)
    assert np.array_equal(np.asarray(X @ S), x.astype(np.int64) @ s)
    assert (pc.max(S), pc.min(S)) == (s.max(), s.min())
    full = pc.causal_matrix(np.triu(np.ones((n, n), bool), 1))
    assert pc.min(full | full.T) == 0 and pc.max(full | full.T) == 1  # the diagonal is False
    D, E = pc.DiagonalMatrix(n, dtype="bool"), pc.DiagonalMatrix(n, dtype="bool")
    d, e = rng.random(n) < 0.5, rng.random(n) < 0.5
    for i in range(n):
        D[i, i], E[i, i] = bool(d[i]), bool(e[i])
    dd, ee = np.diag(d), np.diag(e)
    r = D + E
    assert type(r) is pc.DiagonalMatrix and np.array_equal(np.asarray(r), dd.astype(np.int64) + ee)
    for got, want in ((D == E, dd == ee), (D < E, dd < ee), (D != E, dd != ee)):
        assert np.array_equal(np.asarray(got), want)
    f = np.triu(rng.random((n, n))).astype(np.float32)
    F = pc.matrix(f) + pc.matrix(f).T
    v = rng.random(n).astype(np.float32)
    np.testing.assert_allclose(np.asarray(pc.vector(v) @ F), v @ (f + f.T), rtol=1e-4)


@pytest.mark.parametrize("dt", ["float32", "float64"])
def test_symmetric_family_to_dense_in_one_pass(dt):
    # A symmetric / antisymmetric float matrix written out dense (a product's operand)
    # went through a wide copy and a narrowing one; now its stored rows in one pass when it has
    # no view. Values (the antisymmetric diagonal +0, F-078) and products against NumPy.
    from tests.atlas import atlas as A

    old = A.N
    try:
        for n in (1, 5, 70):
            A.N = n
            for st in ("symmetric", "antisymmetric"):
                X = A.build(st, dt, A.reference(st, dt, 6), 6)
                x = np.asarray(X)
                d = np.asarray(X.copy())
                assert np.array_equal(d, x) and not np.signbit(np.diag(d)).any() if st == "antisymmetric" else True
                np.testing.assert_allclose(np.asarray(X @ X), x.astype(np.float64) @ x, rtol=1e-5, atol=1e-6)
                np.testing.assert_allclose(np.asarray(X @ pc.matrix(x)), x.astype(np.float64) @ x, rtol=1e-5, atol=1e-6)
    finally:
        A.N = old


def test_identity_and_diagonal_fill_paths():
    # diagonal-class operands with a dense result are one fill plus the diagonal
    # (I + 3, k - D, ~I: 1-1.3 ms at n = 1024 for int8, NumPy 0.05); norm(I * s) is O(1); a
    # complex32 identity matvec is the product's scaling rule. Against NumPy, views included.
    n = 37
    d = np.arange(n) % 7 - 3
    for dt in ("int8", "uint8", "int32", "float32", "complex128"):
        I = pc.IdentityMatrix(n, dtype=dt)
        D = pc.diag(np.abs(d).astype(dt) if dt == "uint8" else d.astype(dt))
        for M in (I, I.T, D, D.T, D * 2):
            m = np.asarray(M)
            with np.errstate(over="ignore"):
                for f in (lambda x: x + 3, lambda x: 3 - x, lambda x: x - 1, lambda x: x * 2 + 1):
                    got, want = np.asarray(f(M)), f(m.astype(np.complex128 if dt == "complex128" else np.int64
                                                       if dt != "float32" else np.float64))
                    np.testing.assert_allclose(got.astype(want.dtype), want, rtol=1e-6)
            if dt in ("int8", "uint8", "int32"):
                np.testing.assert_array_equal(np.asarray(~M), ~m)
        assert np.isclose(pc.norm(I * 3), np.linalg.norm(np.asarray(I * 3)))
    R = pc.IdentityMatrix(5, 3, dtype="int16")
    np.testing.assert_array_equal(np.asarray(R + 2), np.eye(5, 3, dtype=np.int16) + 2)
    np.testing.assert_array_equal(np.asarray(~R), ~np.eye(5, 3, dtype=np.int16))
    v = pc.vector((np.arange(n) + 1j).astype(np.complex64), dtype="complex_float16")
    I16 = pc.IdentityMatrix(n, dtype="complex_float16")
    for M, s in ((I16, 1), (I16 * 2, 2)):
        got = M @ v
        assert got.dtype == "complex_float16"
        np.testing.assert_allclose(np.asarray(got), np.asarray(v) * s, rtol=1e-3)


def test_unit_vector_dot_by_proxy():
    # Dot of two unit vectors with a float / complex result is the dot of length-3
    # one-hot proxies (the same products, the rest exact zeros): 2^20 elements were written out
    # first. Same values and dtypes as the dense copies; integer results keep the general path.
    n = 5000
    for dt in ("float32", "float64", "complex64", "complex128", "int16"):
        for ka, kb in ((7, 7), (7, 4000)):
            for fa, fb in ((lambda u: u, lambda u: u), (lambda u: u * 2.5, lambda u: u * -3)) + (
                    ((lambda u: u.conj() * (1 + 2j), lambda u: u * 1j),) if dt.startswith("complex") else ()):
                U, W = fa(pc.UnitVector(n, ka, dtype=dt)), fb(pc.UnitVector(n, kb, dtype=dt))
                got = pc.dot(U, W)
                want = pc.dot(pc.vector(np.asarray(U)), pc.vector(np.asarray(W)))
                assert got == want and type(got) is type(want), (dt, ka, kb, got, want)


def test_half_scalar_ops_on_views_and_diagonal_classes():
    # float16 / complex32 scalar ops read a dense operand's view (factor, conj, transpose) from
    # its storage in spans, and a diagonal / identity operand is a fill plus its diagonal (the
    # structural zero's viewed value read by the row reader, signed zero included).
    rng = np.random.default_rng(21)
    n = 37
    z = (rng.standard_normal((n, n + 2)) + 1j * rng.standard_normal((n, n + 2))).astype(np.complex64)
    A = pc.matrix(z).astype("complex_float16")
    F = pc.matrix(z.real.copy()).astype("float16")
    v = pc.vector(z[0]).astype("complex_float16")
    D = pc.DiagonalMatrix(n, dtype="complex_float16")
    for i in range(n):
        D[i, i] = complex(z[i, i])
    Df = pc.DiagonalMatrix(n, dtype="float16")
    for i in range(n):
        Df[i, i] = float(z[i, i].real)
    Id = pc.IdentityMatrix(n, dtype="complex_float16")
    ops = (lambda X: X + 3, lambda X: X - (1 - 2j), lambda X: (2 + 1j) - X, lambda X: X * (0.5 - 1j))
    real_ops = (lambda X: X + 3, lambda X: X - 1.5, lambda X: 2 - X, lambda X: X * -0.5)
    for M, opset in ((A, ops), (v, ops), (D, ops), (Id, ops), (F, real_ops), (Df, real_ops)):
        views = [M, M * 2.5, M.T, M.T * -1.5]
        if M.dtype == "complex_float16":
            views += [M.conj(), M.conj() * (1 + 1j)]
        for X in views:
            x = np.asarray(X).astype(np.complex128)
            for f in opset:
                got = f(X)
                assert got.dtype == X.dtype
                want = f(x)
                np.testing.assert_allclose(np.asarray(got).astype(np.complex128), want, rtol=2e-3,
                                           atol=2e-3 * (np.abs(want).max() + 1))
    neg = pc.IdentityMatrix(4, dtype="float16") * -2.0
    r = np.asarray(neg * 1.0)
    assert np.signbit(r[0, 1]) == np.signbit(np.float16(-2.0) * np.float16(0.0))


def test_copy_of_a_packed_class_copies_its_storage():
    # A.copy() of a plain triangle / symmetric / diagonal matrix copies its packed
    # storage (it was written out dense and packed again); the copy is independent.
    rng = np.random.default_rng(69)
    n = 40
    a = rng.integers(-9, 9, (n, n)).astype(np.int16)
    cases = [pc._native._pack_as(pc.matrix(np.triu(a)), "triangular", True),
             pc._native._pack_as(pc.matrix(np.triu(a, 1)), "triangular", False),
             pc._native._pack_as(pc.matrix(np.triu(a) + np.triu(a, 1).T), "symmetric", False),
             pc._native._pack_as(pc.matrix(np.triu(a, 1) - np.triu(a, 1).T), "antisymmetric", False),
             pc.diag(pc.vector(a[0]))]
    for M in cases:
        before = np.asarray(M).copy()
        K = M.copy()
        assert type(K) is type(M)
        np.testing.assert_array_equal(np.asarray(K), before)
        K[0, 1] = 77 if not isinstance(M, pc.DiagonalMatrix) else 0
        if isinstance(M, pc.DiagonalMatrix):
            K[0, 0] = 77
        np.testing.assert_array_equal(np.asarray(M), before)


@pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "float16"])
def test_structural_zeros_times_a_nonfinite_scalar_are_zero(dtype):
    # Maintainer decision 1: a structural zero times anything is 0 in every result.
    # A triangle / diagonal times a complex or integer-promoted non-finite scalar computes a
    # dense result; its empty part was 0 * inf = nan (T * (inf + 1j), int32 T * inf). Stored
    # values, stored zeros included, are NumPy's.
    rng = np.random.default_rng(71)
    n = 5
    a = np.triu(rng.random((n, n)) + 1)
    a[0, 3] = 0.0  # a stored zero
    T = pc.TriangularMatrix(n, dtype=dtype, has_diagonal=True)
    pc._native._debug_fill(T, a.astype(np.complex128))
    D = pc.DiagonalMatrix(n, dtype=dtype)
    pc._native._debug_fill(D, np.diag(np.diag(a)).astype(np.complex128))
    t = a.astype(dtype)
    d = np.diag(np.diag(a)).astype(dtype)
    cases = [(T, t, np.triu(np.ones((n, n), bool))), (T.T, t.T, np.tril(np.ones((n, n), bool))),
             (D, d, np.eye(n, dtype=bool)), (D.T, d, np.eye(n, dtype=bool))]
    for s in (complex(np.inf, 1), complex(np.nan, 0), complex(-np.inf, 0), np.inf, np.nan):
        for M, x, stored in cases:
            with np.errstate(invalid="ignore", over="ignore"):
                want = np.where(stored, x * s, 0)
            got = np.asarray(M * s)
            np.testing.assert_array_equal(got, want.astype(got.dtype))
            np.testing.assert_array_equal(np.asarray(s * M), got)


@pytest.mark.parametrize("dtype", ["bool", "int8", "int32", "float64", "complex_float64"])
def test_unit_vector_operations_on_transposed_and_paired_operands(dtype):
    # u.T + w.T wrote both unit vectors out (the shortcut wanted its proxy result transposed, which
    # a proxy never is), and u == w had no shortcut (both wrote 2^20 elements: 0.3-0.5x NumPy).
    # The shortcuts give what the dense vectors give, shape included.
    n = 100
    np_dt = to_np(pc.vector([0], dtype=dtype)).dtype
    ops = [operator.eq, operator.ne, operator.lt, operator.ge, operator.add, operator.mul]
    if dtype != "bool":
        ops += [operator.sub]
    for ka, kb in ((3, 70), (5, 5)):
        a, b = np.zeros(n, dtype=np_dt), np.zeros(n, dtype=np_dt)
        a[ka] = b[kb] = 1
        u, w = pc.UnitVector(n, ka, dtype=dtype), pc.UnitVector(n, kb, dtype=dtype)
        dense_u, dense_w = pc.vector(a, dtype=dtype), pc.vector(b, dtype=dtype)
        for x, y, dx, dy in ((u, w, dense_u, dense_w), (u.T, w.T, dense_u.T, dense_w.T)):
            for f in ops:
                got, want = f(x, y), f(dx, dy)
                assert got.shape == want.shape and got.dtype == want.dtype, (f, got.shape, want.shape)
                np.testing.assert_array_equal(to_np(got), to_np(want))
                if dtype != "bool" or f in (operator.eq, operator.ne, operator.lt, operator.ge):
                    np.testing.assert_array_equal(to_np(got).ravel(), f(a, b))  # (bool + bool counts)
            unary = [lambda v: v + 2, lambda v: 3 * v] + ([lambda v: -v, lambda v: 3 - v] if dtype != "bool" else [])
            for g in unary:
                got, want = g(x), g(dx)
                assert got.shape == want.shape and got.dtype == want.dtype
                np.testing.assert_array_equal(to_np(got), to_np(want))


@pytest.mark.parametrize("dtype", ["bool", "int32", "float32", "float64", "complex_float32", "complex_float64",
                                   "float16", "complex_float16"])
@pytest.mark.parametrize("cls", ["triangular", "strict", "symmetric", "antisymmetric", "hermitian", "diagonal"])
def test_diagonals_of_packed_matrices_under_views(cls, dtype):
    # diagonal(A, k) of a packed triangle or half off the main diagonal read each element through
    # get() and the view rule one call at a time (complex symmetric under a view: 0.2x NumPy);
    # it now reads the packed rows and applies the rule over the span. Every offset, every view.
    n = 7
    rng = np.random.default_rng(3)
    np_dt = to_np(pc.vector([0], dtype=dtype)).dtype
    if (cls == "hermitian" and np_dt.kind != "c") or (cls == "antisymmetric" and dtype == "bool"):
        pytest.skip("not offered for the dtype")
    a = rng.integers(-5, 6, (n, n)).astype(np_dt)
    if np_dt.kind == "c":
        a = a + 1j * rng.integers(-5, 6, (n, n)).astype(np_dt)
    if cls == "triangular":
        ref, m = np.triu(a), pc.TriangularMatrix(n, dtype=dtype, has_diagonal=True)
    elif cls == "strict":
        ref, m = np.triu(a, 1), pc.TriangularMatrix(n, dtype=dtype, has_diagonal=False)
    elif cls == "symmetric":
        ref, m = np.triu(a) + np.triu(a, 1).T, pc.SymmetricMatrix(n, dtype=dtype)
    elif cls == "antisymmetric":
        ref, m = np.triu(a, 1) - np.triu(a, 1).T, pc.AntiSymmetricMatrix(n, dtype=dtype)
    elif cls == "hermitian":
        u = np.triu(a, 1) + np.diag(np.diag(a).real).astype(np_dt)
        ref, m = u + np.triu(u, 1).conj().T, pc.HermitianMatrix(n, dtype=dtype)
    else:
        ref, m = np.diag(np.diag(a)), pc.DiagonalMatrix(n, dtype=dtype)
    for i in range(n):
        for j in range(n):
            stored = (i == j) if cls == "diagonal" else (j > i if cls in ("strict", "antisymmetric") else j >= i)
            if stored and ref[i, j]:
                m[i, j] = ref[i, j].item()
    views = [(m, ref), (m.T, ref.T), (m.conj(), ref.conj()), (m.H, ref.conj().T), (m * 2.5, None), (m.T * 3, None)]
    if dtype != "bool":
        views.append((-m, -ref))
    if np_dt.kind == "c":
        views.append((m.conj() * 2j, ref.conj() * 2j))
    for view, want in views:
        dense = to_np(view)
        if want is not None:
            np.testing.assert_array_equal(dense, want.astype(dense.dtype))
        for k in range(-(n - 1), n):
            got = pc.diagonal(view, k)
            assert got.dtype == view.dtype
            np.testing.assert_array_equal(to_np(got), np.diagonal(dense, k))


@pytest.mark.parametrize("dtype", ["int8", "int16", "int32", "int64", "uint8"])
def test_dot_of_integer_unit_vectors_keeps_the_full_length_dtype(dtype):
    # dot(u, w) of two integer unit vectors wrote both out (2^20 elements: 1.8 ms, NumPy 0.4); it
    # is now the dot of length-3 proxies, with the dtype the full length gives (an integer dot's
    # dtype depends on the length: int8 at 2^20 is int32) and its value.
    n = 1 << 12
    for ka, kb in ((3, 70), (5, 5)):
        u, w = pc.UnitVector(n, ka, dtype=dtype), pc.UnitVector(n, kb, dtype=dtype)
        du, dw = pc.vector(to_np(u), dtype=dtype), pc.vector(to_np(w), dtype=dtype)
        for x, y, dx, dy in ((u, w, du, dw), (u * 3, w * 2, du * 3, dw * 2), (u.T, w, du.T, dw)):
            got, want = pc.dot(x, y), pc.dot(dx, dy)
            assert got == want and type(got) is type(want), (got, want, type(got), type(want))
            assert np.asarray(got).dtype == np.asarray(want).dtype


@pytest.mark.parametrize("dtype", [np.float32, np.complex64, np.complex128, np.int16, np.bool_])
def test_identity_diagonals_are_one_value(dtype):
    # The diagonal of an identity was read element by element through get() and the view rule
    # (complex64 under conj at n = 1024: 14 us, NumPy 3.7): it is one value along any diagonal.
    # Every view and offset against NumPy; under an infinite factor the zeros off the main
    # diagonal stay 0.
    n = 37
    eye, e = pc.IdentityMatrix(n, dtype=dtype), np.eye(n, dtype=dtype)
    views = [(eye, e), (eye.T, e.T), (eye.conj(), e.conj())]
    if dtype is not np.bool_:
        views += [(3 * eye, dtype(3) * e), (-eye, -e)]
    if np.issubdtype(dtype, np.complexfloating):
        views.append(((1 - 2j) * eye.conj(), dtype(1 - 2j) * e.conj()))
    for X, x in views:
        for k in (0, 1, -2, n - 1, n, -n):
            got = to_np(pc.diagonal(X, k))
            assert got.dtype == x.dtype
            np.testing.assert_array_equal(got, np.diagonal(x, k), err_msg=f"offset {k}")
        assert complex(pc.trace(X)) == complex(np.trace(x))
    if dtype is np.float32:
        scaled = float("inf") * eye
        assert np.all(to_np(pc.diagonal(scaled, 1)) == 0) and np.all(np.isinf(to_np(pc.diagonal(scaled))))


@pytest.mark.filterwarnings("ignore:pycauset add")  # documented: C + C.T counts its bits
def test_bit_diagonals_are_read_by_table_at_every_offset():
    # A diagonal of bit storage, or of a view over causal bits, picked each element's value with
    # a select on its bit: a branch, mispredicted on random bits (diagonal(2.5 * C, 1) at
    # n = 1024: 7.4 us; 4.1 on equal bits; NumPy 3.7). The value comes from a two-entry table
    # and the tests that are the same along a diagonal are made once. Random bits, every class
    # and view, every offset, against NumPy.
    n = 70
    rng = np.random.default_rng(43)
    bits = rng.random((n, n)) < 0.5
    up, strict = np.triu(bits), np.triu(bits, 1)
    T = pc.TriangularMatrix(n, dtype=bool, has_diagonal=True)
    S = pc.TriangularMatrix(n, dtype=bool, has_diagonal=False)
    for i, j in zip(*np.nonzero(up)):
        T[int(i), int(j)] = True
        if i != j:
            S[int(i), int(j)] = True
    D, C = pc.matrix(bits), pc.causal_matrix(strict)
    si = strict.astype(np.int64)
    views = [(T, up), (T.T, up.T), (S, strict), (S.T, strict.T), (D, bits), (D.T, bits.T), (2.5 * T, 2.5 * up),
             (2.5 * T.T, 2.5 * up.T), (2.5 * S, 2.5 * strict), (3 * S, 3 * si), (2.5 * C, 2.5 * strict),
             ((2.5 * C).T, 2.5 * strict.T), (-3 * C, -3 * si), (C + C.T, si + si.T),
             (0.5 * (C + C.T), 0.5 * (si + si.T))]
    for q, (X, x) in enumerate(views):
        for k in range(-(n - 1), n):
            got = to_np(pc.diagonal(X, k))
            np.testing.assert_array_equal(got, np.diagonal(x, k), err_msg=f"view {q} offset {k}")
        assert to_np(pc.diagonal(X)).dtype == to_np(X).dtype, f"view {q}"


def test_complex64_diagonals_are_read_as_complex64():
    # A complex64 matrix's diagonal was read into complex128 and narrowed again, the values under
    # a view through a second buffer (1.5 us of a 5 us diagonal at n = 1024: 0.5x NumPy for the
    # packed classes under a view). The reader writes complex64 into the result and applies the
    # rule there: each value still goes through the view rule in complex128 and is rounded once,
    # so it is the element the export gives, bit for bit. Every class, view and offset.
    n = 37
    rng = np.random.default_rng(47)
    base = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))).astype(np.complex64)
    up, strict = np.triu(base), np.triu(base, 1)
    refs = [(pc.TriangularMatrix, {"has_diagonal": True}, up), (pc.TriangularMatrix, {"has_diagonal": False}, strict),
            (pc.SymmetricMatrix, {}, up + strict.T), (pc.AntiSymmetricMatrix, {}, strict - strict.T),
            (pc.HermitianMatrix, {}, strict + strict.conj().T + np.diag(up.diagonal().real)),
            (pc.SkewHermitianMatrix, {}, strict - strict.conj().T + 1j * np.diag(up.diagonal().imag)),
            (pc.DiagonalMatrix, {}, np.diag(up.diagonal()))]
    mats = [(pc.matrix(base), base)]
    for cls, kwargs, ref in refs:
        ref = ref.astype(np.complex64)
        m = cls(n, dtype=np.complex64, **kwargs)
        for i, j in zip(*np.nonzero(np.triu(ref))):
            m[int(i), int(j)] = ref[i, j].item()
        mats.append((m, ref))
    for m, ref in mats:
        np.testing.assert_array_equal(to_np(m), ref)
        for q, X in enumerate([m, m.T, m.conj(), m.H, 2.5 * m, 0.1 * m, (1 - 2j) * m.conj(), (0.3 + 0.7j) * m.T]):
            whole = to_np(X)
            assert whole.dtype == np.complex64
            for k in (0, 1, -1, 2, -5, n - 1, -(n - 1), n):
                got = to_np(pc.diagonal(X, k))
                assert got.dtype == np.complex64
                np.testing.assert_array_equal(got, np.diagonal(whole, k),
                                              err_msg=f"{type(m).__name__} view {q} offset {k}")
            assert pc.trace(X) == pytest.approx(complex(np.trace(whole.astype(np.complex128))), rel=1e-5, abs=1e-5)


def test_bool_identity_scalar_ops_keep_a_diagonal():
    # A bool identity under a scalar op that keeps zeros (I * 2.5, I / 2, I * (1 + 2j)) was
    # written out dense, 8 n^2 bytes, where the integer and float identities give a diagonal of n
    # values (the rule listed every dtype but bool); eigvals of it was then a dense solve
    # (1.3 ms at n = 384, NumPy 0.69). Classes and values; an op that fills the zeros is dense.
    n = 9
    eye, e = pc.IdentityMatrix(n, dtype=bool), np.eye(n, dtype=bool)
    for q, (f, dt) in enumerate([(lambda m: m * 2.5, np.float64), (lambda m: 2.5 * m.T, np.float64),
                                 (lambda m: m / 2, np.float64), (lambda m: m * (1 + 2j), np.complex128),
                                 (lambda m: m * 0.0, np.float64)]):
        got = f(eye)
        assert isinstance(got, pc.DiagonalMatrix), (q, type(got).__name__)
        assert to_np(got).dtype == dt, q
        np.testing.assert_array_equal(to_np(got), f(e), err_msg=f"op {q}")
    assert pc.eigvals(eye * 2.5).dtype == "complex_float64"
    assert pc._debug_last_kernel_trace() == "eigvals.diagonal"
    np.testing.assert_array_equal(to_np(pc.eigvals(eye * 2.5)).ravel(), np.full(n, 2.5 + 0j))
    filled = eye + 1.5
    assert isinstance(filled, pc.DenseMatrix)
    np.testing.assert_array_equal(to_np(filled), e + 1.5)


@pytest.mark.parametrize("shape", [(2, 3), (3, 2), (1, 4), (4, 1)])
@pytest.mark.parametrize("dtype", ["bool", "int32", "uint8", "float16", "float64", "complex_float64"])
def test_a_rectangular_identity_keeps_its_shape_under_scalar_operations(shape, dtype):
    # k * I, I / k, -I, astype and the comparisons of a rectangular IdentityMatrix gave a square
    # DiagonalMatrix of order `rows` (IdentityMatrix(2, 3) * 0.5 had shape (2, 2)): the scalar
    # kernel's diagonal branch built a DiagonalMatrix, which is always n x n.
    ident = pc.IdentityMatrix(*shape, dtype=dtype)
    eye = np.eye(*shape, dtype={"complex_float64": "complex128"}.get(dtype, dtype))
    cases = [
        ("I * 0.5", lambda m: m * 0.5), ("2 * I", lambda m: 2 * m), ("I * 1j", lambda m: m * 1j),
        ("I / 2", lambda m: m / 2), ("I / 3", lambda m: m / 3), ("I * 0", lambda m: m * 0),
        ("I + 1", lambda m: m + 1), ("I == 1", lambda m: m == 1), ("I < 1", lambda m: m < 1),
        ("float32", lambda m: m.astype("float32")), ("int64", lambda m: m.astype("int64")),
        ("bool", lambda m: m.astype("bool")),
    ]
    if dtype not in ("bool", "uint8"):  # (-bool raises as in NumPy; -uint8 widens where NumPy wraps)
        cases.append(("-I", lambda m: -m))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, f in cases:
            got, want = to_np(f(ident)), f(eye)
            assert got.shape == want.shape, (name, got.shape)
            np.testing.assert_allclose(got, want, err_msg=name)
    # A square identity still keeps the O(n) class.
    assert type(pc.IdentityMatrix(3, 3, dtype="int32") * 0.5) is pc.DiagonalMatrix


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_hermitian_accepts_a_diagonal_real_within_rounding(dtype):
    # pc.hermitian(G @ G.conj().T) raised "Diagonal of a Hermitian matrix must be real": the
    # product's diagonal has imaginary parts of rounding size, the off-diagonal check had a
    # tolerance and the diagonal none.
    rng = np.random.default_rng(1)
    g = (rng.standard_normal((40, 40)) + 1j * rng.standard_normal((40, 40))).astype(dtype)
    h = g @ g.conj().T
    h[3, 3] += 1e-6j * abs(h[3, 3])  # within the default rtol
    m = pc.hermitian(h)
    assert type(m).__name__ == "HermitianMatrix"
    got = to_np(m)
    assert np.all(got.diagonal().imag == 0)
    want = np.triu(h, 1) + np.triu(h, 1).conj().T + np.diag(h.diagonal().real)
    np.testing.assert_array_equal(got, want.astype(dtype))
    bad = h.copy()
    bad[5, 5] += 1j * abs(bad[5, 5])
    with pytest.raises(ValueError, match="not Hermitian"):
        pc.hermitian(bad)
    s = pc._native._pack_as(pc.matrix(1j * h), "skew_hermitian") if hasattr(pc._native, "_pack_as") else None
    assert s is None or np.all(to_np(s).diagonal().real == 0)


@pytest.mark.filterwarnings("ignore::pycauset.PyCausetDTypeWarning")
def test_antisymmetric_times_symmetric_of_two_dtypes_keeps_a_zero_diagonal():
    # A * S (antisymmetric times symmetric) is antisymmetric, its diagonal a structural zero.
    # With two different float or complex dtypes and inf or nan on S's diagonal it raised
    # "Diagonal of an antisymmetric matrix must be zero" (0 * inf = nan written through set());
    # one dtype gave the zero.
    pairs = (("float32", "float64"), ("float64", "float32"), ("float16", "float64"), ("float64", "float64"),
             ("complex64", "complex128"), ("float64", "complex128"), ("complex128", "complex128"))
    for adt, sdt in pairs:
        for d in (np.inf, np.nan):
            A = pc.AntiSymmetricMatrix(3, dtype=adt)
            A[0, 1] = 1.0
            A[1, 2] = -2.0
            S = pc.SymmetricMatrix(3, dtype=sdt)
            S[0, 0] = d
            S[0, 1] = 2.0
            S[1, 2] = 0.5
            S[2, 2] = 3.0
            with np.errstate(invalid="ignore"):
                want = to_np(A).astype(np.complex128) * to_np(S).astype(np.complex128)
            np.fill_diagonal(want, 0.0)
            for R in (A * S, S * A):
                assert isinstance(R, pc.AntiSymmetricMatrix), (adt, sdt)
                np.testing.assert_array_equal(to_np(R).astype(np.complex128), want, err_msg=f"{adt} {sdt} {d}")


def test_copy_of_a_bool_identity_and_unit_vector_keeps_bool():
    # copy() of a bool identity was `I * 1`: a DiagonalMatrix of int8 (a dense int8 matrix for a
    # rectangular one; a bool unit vector's copy an int8 vector).
    for shape in (3, (2, 3)):
        identity = pc.identity(shape, dtype="bool")
        c = identity.copy()
        assert type(c) is type(identity) and str(c.dtype) == "bool"
        assert to_np(c).tolist() == to_np(identity).tolist()
    u = pc.UnitVector(4, 1, dtype="bool")
    assert str(u.copy().dtype) == "bool" and to_np(u.copy()).tolist() == [False, True, False, False]


def test_diagonal_offsets_are_integers():
    # int() read "1" as 1, 1.7 as 1 and -0.5 as 0.
    M = pc.matrix(np.arange(9.0).reshape(3, 3))
    for bad in ("1", 1.7, -0.5, None):
        with pytest.raises(TypeError):
            pc.diagonal(M, bad)
        with pytest.raises(TypeError):
            M.diagonal(bad)
    with pytest.raises(OverflowError):
        M.diagonal(2**70)
    assert list(M.diagonal(np.int64(1))) == [1.0, 5.0] and list(pc.diagonal(M, True)) == [1.0, 5.0]


def test_tester_h_antisymmetric_from_triangular_diagonal_and_seed_and_size_checks():
    """AntiSymmetricMatrix.from_triangular dropped a non-zero diagonal (now ValueError,
    as pc.antisymmetric); 147: transitive_percolation took a bool or float seed, causet a bool n."""
    import pytest
    u = np.triu(np.arange(1.0, 10.0).reshape(3, 3))
    tri = pc.TriangularMatrix(3, has_diagonal=True)
    for i in range(3):
        for j in range(i, 3):
            tri[i, j] = u[i, j]
    with pytest.raises(ValueError, match="zero"):
        pc.AntiSymmetricMatrix.from_triangular(tri)
    for i in range(3):
        tri[i, i] = 0.0
    a = pc.AntiSymmetricMatrix.from_triangular(tri)
    u = np.triu(u, 1)
    np.testing.assert_array_equal(np.asarray(a), u - u.T)
    for seed in (True, 1.5):
        with pytest.raises(TypeError, match="seed"):
            pc.synthetic.transitive_percolation(0.5, 4, seed=seed)
    with pytest.raises(TypeError, match="bool"):
        pc.causet(n=True)


@pytest.mark.parametrize("make", [lambda: pc.zeros((2**61,)), lambda: pc.zeros((2**60, 2)),
                                  lambda: pc.DiagonalMatrix(2**61), lambda: pc.zeros((2**32, 2**32), dtype="int8")])
def test_a_shape_past_two_to_the_63_bytes_is_refused(make):
    """The byte count wrapped past 2**64: pc.zeros((2**61,)) was accepted with no
    storage; reads were garbage and a write crashed. NumPy's ValueError now."""
    with pytest.raises(ValueError, match="too big"):
        make()


def test_a_scaled_hermitian_with_inf_on_the_diagonal_reads_one_way_by_every_route():
    # The scalar and packed element-wise kernels and the bulk sum multiplied the
    # diagonal as a complex product (inf + nan i; 0 * inf = nan) where the export applies the
    # Hermitian rule (real diagonal; a zero part of the factor gives a zero part).
    a = np.array([[np.inf, 1 + 1j, 0], [1 - 1j, 2, 0], [0, 0, 1]])
    with np.errstate(all="ignore"):
        for H in (pc.hermitian(a), pc.hermitian(a.astype(np.complex64))):
            for k in (2.0, 0.0, -1.5):
                V = k * H
                E = np.asarray(V)
                for R in (V + 0, V.copy(), pc.materialize(V), 2 + V - 2):
                    np.testing.assert_array_equal(np.asarray(R), E)
                np.testing.assert_array_equal(np.asarray(V + V), E + E)
                assert V.sum() == E.sum() or (np.isnan(V.sum()) and np.isnan(E.sum()))


def test_an_integer_identity_product_follows_the_value_bounds():
    # (2^40 I) @ (2^40 I) of int64 was an int64 identity of factor 2^80 (INT64_MIN).
    V = 2**40 * pc.identity(2, dtype="int64")
    with pytest.raises(OverflowError):
        V @ V
    W = 100 * pc.identity(2, dtype="int8")
    P = W @ W
    assert P.dtype == "int16" and np.asarray(P).tolist() == [[10000, 0], [0, 10000]]
    assert (pc.identity(3, dtype="int32") @ pc.identity(3, dtype="int32")).dtype == "int32"


def test_an_antisymmetric_matrix_times_inf_or_nan_keeps_a_zero_diagonal_whatever_its_dtype():
    # An integer antisymmetric (C - C.T included) times inf or nan became dense with
    # a nan diagonal; a real one times complex(inf, 0) too. The class page promises a 0 diagonal.
    C = pc.causal_matrix(np.array([[0, 1, 1], [0, 0, 1], [0, 0, 0]], bool))
    A = pc.AntiSymmetricMatrix(3, dtype="int32")
    A[0, 1], A[1, 2] = 1, -2
    F = pc.AntiSymmetricMatrix(3, dtype="float64")
    F[0, 2] = 1.5
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for X in (C - C.T, A, A.astype("int8"), F):
            for k in (np.inf, -np.inf, np.nan, np.float32(np.inf), complex(np.inf, 0)):
                for R in (X * k, k * X):
                    assert np.all(np.asarray(R).diagonal() == 0), (X, k)


def test_value_bounds_of_a_closure_with_a_nan_diagonal_are_none():
    # (C + C.T) * inf holds nan on its diagonal (0 * inf); its bounds were (inf, inf).
    C = pc.causal_matrix(np.triu(np.ones((3, 3), bool), 1))
    with np.errstate(all="ignore"):
        for k in (np.inf, -np.inf):
            R = (C + C.T) * k
            assert np.isnan(np.asarray(R)).any()
            assert R.value_bounds is None
            assert np.isnan(pc.max(R)) and np.isnan(pc.min(R))


@pytest.mark.parametrize("dt", ["complex128", "complex64"])
def test_a_hermitian_diagonal_times_zero_follows_the_stored_value_rule(dt):
    # A structural zero times anything is 0, a stored value
    # follows NumPy. A Hermitian diagonal's real part is stored: inf * 0 is nan, as `H * nan` and
    # `M * 0` of every other class; its imaginary part is the structural zero (24b). It read 0.
    H = pc.HermitianMatrix(2, dt)
    H[0, 0] = np.inf
    H[0, 1] = 1 + 1j
    S = pc.SkewHermitianMatrix(2, dt)
    S[0, 0] = complex(0, np.inf)
    with np.errstate(all="ignore"):
        for k in (0, 0.0, -0.0, False):
            V = H * k
            for z in (np.asarray(V)[0, 0], V[0, 0], np.asarray(V.copy())[0, 0], np.asarray(pc.diagonal(V))[0]):
                assert np.isnan(z.real) and z.imag == 0, (k, z)
            assert np.asarray(V)[1, 1] == 0 and np.asarray(V)[0, 1] == 0
            W = k * S
            for z in (np.asarray(W)[0, 0], W[0, 0]):
                assert z.real == 0 and np.isnan(z.imag), (k, z)


def test_a_symmetric_closures_zero_diagonal_is_a_stored_value_in_products():
    # (C + C.T) * T was a strict triangle (0 on the diagonal) where NumPy's 0 * inf is
    # nan: the resolver read the closure's packed triangle (no diagonal stored) as a structural
    # zero there. C + C.T's diagonal holds values (R1.md §8: a stored value follows NumPy); C - C.T's
    # is the antisymmetric structural zero.
    n = 5
    C = pc.causal_matrix(np.triu(np.random.default_rng(214).random((n, n)) < 0.5, 1))
    T = pc.TriangularMatrix(n, dtype="float64", has_diagonal=True)
    for i in range(n):
        T[i, i] = np.inf
    T[0, n - 1] = -np.inf
    ET = np.asarray(T)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for S in (C + C.T, (C + C.T) * 1.0, (C + C.T).copy()):
            got = np.asarray(S * T)
            np.testing.assert_array_equal(got, np.asarray(S).astype(float) * ET)
            np.testing.assert_array_equal(np.asarray(T * S), got)
        A = C - C.T
        want = np.asarray(A).astype(float) * ET
        np.fill_diagonal(want, 0.0)
        np.testing.assert_array_equal(np.asarray(A * T), want)


def test_round16_products_with_inf_skip_structural_zeros_and_keep_inf_times_inf():
    # A matrix-vector term inf x inf was nan (the matrix's stored inf met the
    # vector's zeroed entry): diag([inf, 1]) @ [inf, 1], (2 * M) @ v. 230: an inf factor view of a
    # structured matrix entered products dense: (inf * D) @ (inf * D), matrix_power(inf * T, k).
    # 231: float32 packed classes under an inf factor applied it after the sum. 232: element-wise,
    # a strict triangle's diagonal against a diagonal holding inf / nan, and upper * lower.
    inf, nan = np.inf, np.nan
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # 229
        D = pc.diag(pc.vector([inf, 1.0]))
        v = pc.vector([inf, 1.0])
        assert np.array_equal(np.asarray(D @ v), [inf, 1.0]) and np.array_equal(np.asarray(v @ D), [inf, 1.0])
        M = pc.matrix(np.array([[inf, 1.0], [1.0, 1.0]]))
        assert np.array_equal(np.asarray((2 * M) @ v), [inf, inf])
        assert np.array_equal(np.asarray((-M) @ v), [-inf, -inf])
        assert np.array_equal(np.asarray(M @ (2 * v)), [inf, inf])
        S = pc.symmetric(np.array([[inf, 1.0], [1.0, 1.0]]))
        assert np.array_equal(np.asarray(S @ v), [inf, inf]) and np.array_equal(np.asarray(v @ S), [inf, inf])
        # 230
        D2 = pc.diag(pc.vector([1.0, -2.0]))
        R = (inf * D2) @ (inf * D2)
        assert type(R) is pc.DiagonalMatrix and np.array_equal(np.asarray(R), [[inf, 0.0], [0.0, inf]])
        assert np.array_equal(np.asarray(pc.matrix_power(inf * D2, 3)), [[inf, 0.0], [0.0, -inf]])
        T = pc.TriangularMatrix(2, dtype="float64", has_diagonal=False)
        T[0, 1] = 1.0
        R = (inf * T) @ (inf * T)
        assert type(R) is pc.TriangularMatrix and np.array_equal(np.asarray(R), np.zeros((2, 2)))
        Xi = pc.matrix(np.array([[1.0, 2.0], [inf, 4.0]]))
        assert np.array_equal(np.asarray((inf * pc.diag(pc.vector([1.0, 2.0]))) @ Xi), [[inf, inf], [inf, inf]])
        assert np.array_equal(np.asarray((inf * pc.identity(2)) @ Xi), [[inf, inf], [inf, inf]])
        # 231
        for dt in ("float32", "float64"):
            U = pc.TriangularMatrix(2, dtype=dt, has_diagonal=True)
            U[0, 0], U[0, 1], U[1, 1] = 1, -1, 1
            w = pc.vector([1.0, 2.0])
            np.testing.assert_array_equal(np.asarray((inf * U) @ w), [nan, inf])
            np.testing.assert_array_equal(np.asarray(w @ (inf * U)), [inf, nan])
            Sy = pc.symmetric(np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=dt))
            np.testing.assert_array_equal(np.asarray((inf * Sy) @ w), [nan, nan])
        # 232
        T3 = pc.TriangularMatrix(2, dtype="float64", has_diagonal=False)
        T3[0, 1] = 3.0
        C = pc.causal_matrix(np.array([[False, True], [False, False]]))
        for X in (T3, C):
            for Y in (pc.diag(pc.vector([inf, nan])), nan * pc.identity(2)):
                assert np.array_equal(np.asarray(X * Y), np.zeros((2, 2))), (type(X), type(Y))
                assert np.array_equal(np.asarray(Y * X), np.zeros((2, 2)))
        U = pc.TriangularMatrix(2, dtype="float64", has_diagonal=True)
        U[0, 0], U[0, 1], U[1, 1] = inf, inf, nan
        assert np.array_equal(np.asarray(U * T3.T), np.zeros((2, 2)))
        Xd = pc.matrix(np.array([[inf, 1.0], [2.0, nan]]))
        np.testing.assert_array_equal(np.asarray(T3 * Xd), [[0.0, 3.0], [0.0, 0.0]])


def test_a_scaled_rectangular_identity_keeps_its_structural_zeros():
    # (identity([2, 3]) * inf) @ X counted the identity's zeros (nan where X's inf met
    # them; a finite factor against a subnormal too), matrix @ vector and vector @ matrix as well.
    # 238: sum(axis) / mean(axis) of such a view were nan everywhere. 245: a rectangular integer
    # identity times a dtype-changing scalar was dense.
    inf = np.inf
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X = pc.identity([2, 3]) * inf
        assert np.array_equal(np.asarray(X @ pc.matrix(np.array([[1.0], [1.0], [inf]]))).ravel(), [inf, inf])
        assert np.array_equal(np.asarray(X @ pc.vector([1.0, 1.0, inf])), [inf, inf])
        assert np.array_equal(np.asarray(pc.matrix(np.array([[1.0, inf, 1.0]])) @ (pc.identity([3, 2]) * inf)),
                              [[inf, inf]])
        assert np.array_equal(np.asarray(pc.vector([1.0, inf, 1.0]) @ (pc.identity([3, 2]) * inf)), [inf, inf])
        sub = pc.matrix(np.array([[1.0], [1e-310], [1.0], [inf]]))
        assert np.array_equal(np.asarray((pc.identity([1, 4]) * 0.5) @ sub), [[0.5]])
        assert np.array_equal(np.asarray(pc.sum(X, axis=0)), [inf, inf, 0.0])
        assert np.array_equal(np.asarray(pc.sum(X, axis=1)), [inf, inf])
        np.testing.assert_array_equal(np.asarray(X.mean(axis=0)), np.asarray(X).mean(axis=0))
        for dt in ("int8", "int32", "bool"):
            R = pc.identity([2, 3], dtype=dt) * 0.5
            assert type(R) is pc.IdentityMatrix and np.array_equal(np.asarray(R), [[0.5, 0, 0], [0, 0.5, 0]]), dt
            Z = R * pc.matrix(np.full((2, 3), inf))
            assert np.array_equal(np.asarray(Z), [[inf, 0, 0], [0, inf, 0]]), dt
        assert type(pc.identity(3, dtype="int8") * 0.5) is pc.DiagonalMatrix


@pytest.mark.filterwarnings("ignore::pycauset.PyCausetDTypeWarning")
def test_a_complex_diagonal_keeps_its_class_under_a_narrowing_scalar_and_division():
    # np.float32(2) * a complex128 DiagonalMatrix / IdentityMatrix (complex64 by the
    # narrower-precision rule) was a DenseMatrix, as were scaled or conjugated complex128
    # triangles and symmetric matrices; and a complex diagonal or identity divided by a scalar
    # (any complex dtype: Smith's division is not a view). The values are the dense route's.
    n = 5
    rng = np.random.default_rng(8)
    D = pc.DiagonalMatrix(n, dtype="complex128")
    T = pc.TriangularMatrix(n, dtype="complex128", has_diagonal=True)
    S = pc.SymmetricMatrix(n, dtype="complex128")
    for i in range(n):
        D[i, i] = complex(*rng.standard_normal(2))
        for j in range(i, n):
            T[i, j] = complex(*rng.standard_normal(2))
            S[i, j] = complex(*rng.standard_normal(2))
    I = pc.IdentityMatrix(n, dtype="complex128")
    cases = [
        (lambda: np.float32(2) * D, pc.DiagonalMatrix), (lambda: np.complex64(1j) * D, pc.DiagonalMatrix),
        (lambda: np.float32(2) * I, pc.IdentityMatrix), (lambda: (2 * D) * np.float32(3), pc.DiagonalMatrix),
        (lambda: D.conj() * np.float32(3), pc.DiagonalMatrix), (lambda: (2 * T) * np.float32(3), pc.TriangularMatrix),
        (lambda: S.conj() * np.float32(3), pc.SymmetricMatrix), (lambda: D / 3, pc.DiagonalMatrix),
        (lambda: I / 3, pc.DiagonalMatrix), (lambda: (2 * D) / 3, pc.DiagonalMatrix),
        (lambda: D.conj() / np.float32(3), pc.DiagonalMatrix), (lambda: (2 * I) / 3, pc.DiagonalMatrix),
    ]
    for f, cls in cases:
        r = f()
        assert isinstance(r, cls), (type(r).__name__, cls.__name__)
    # The same values, bit for bit, as the operand written out dense.
    for X in (D, 2 * D, D.conj(), I, 2 * I, 2 * T, S.conj()):
        W = pc.matrix(pc.to_numpy(X))
        for s in (np.float32(3), np.float32(0.1), np.complex64(1j)):
            for op in (lambda a, b: a * b, lambda a, b: a / b):
                np.testing.assert_array_equal(pc.to_numpy(op(X, s)), pc.to_numpy(op(W, s)))
        np.testing.assert_array_equal(pc.to_numpy(X / 3), pc.to_numpy(W / 3))


def test_a_conjugated_unit_vector_reads_numpys_signed_zeros():
    # u.conj() keeps the UnitVector class and read +0.0 imaginary parts at its
    # zeros; NumPy's conjugate of a stored 0 is 0 - 0j (the matrix classes' views agree).
    import math
    u = pc.UnitVector(4, 1, "complex128")
    expected = np.conj(np.eye(4, dtype=np.complex128)[1])
    c = u.conj()
    got = pc.to_numpy(c)
    assert np.array_equal(np.signbit(got.imag), np.signbit(expected.imag))
    assert [math.copysign(1.0, c[i].imag) for i in range(4)] == [
        math.copysign(1.0, x) for x in expected.imag
    ]
    assert np.array_equal(pc.to_numpy(c.conj()), np.eye(4, dtype=np.complex128)[1])
    assert not np.signbit(pc.to_numpy(c.conj()).imag).any()
    for got, want in ((c.copy(), expected), (-c, -expected), (c + u, expected + np.eye(4)[1])):
        g = pc.to_numpy(got)
        assert np.array_equal(np.signbit(g.real), np.signbit(want.real))
        assert np.array_equal(np.signbit(g.imag), np.signbit(want.imag))


def test_a_scaled_float16_identity_keeps_its_structural_zeros_in_a_product():
    # (identity(2, "float16") * 2) @ B16 with inf in B had nan off the diagonal (the
    # rounding guard wrote the identity out dense); float32 and factor -1 gave 2 * B, the identity
    # rule (a scaling, B * s: its zeros are structural). s is the identity's value as it reads,
    # rounded to float16.
    b = np.array([[np.inf, 1], [2, 3]], dtype=np.float16)
    B = pc.matrix(b)
    with np.errstate(all="ignore"):
        for s in (2.0, 0.1, -3.0):
            I = pc.identity(2, "float16") * s
            want = pc.to_numpy(B * float(pc.to_numpy(I)[0, 0]))
            assert not np.isnan(want).any()
            assert np.array_equal(pc.to_numpy(I @ B), want, equal_nan=True), s
            assert np.array_equal(pc.to_numpy(B @ I), want, equal_nan=True), s


@pytest.mark.parametrize("dt", ["float32", "complex_float32"])
@pytest.mark.parametrize("vdt", [np.int32, np.int64])
def test_a_scaled_single_precision_identity_multiplies_by_its_rounded_value(dt, vdt):
    # (1/3) I of float32 reads 0.3333333432674408 by every route; its products with
    # a wider operand used the unrounded factor: int32 [3, 3] @ it gave 1.0 where NumPy on the
    # exports gives 1.0000000298023224. A DiagonalMatrix was right.
    V = (1 / 3) * pc.identity(2, dtype=dt)
    x = pc.vector(np.array([3, 3], vdt))
    e, xe = to_np(V), np.array([3, 3], vdt)
    np.testing.assert_array_equal(to_np(x.T @ V).ravel(), xe @ e)
    np.testing.assert_array_equal(to_np(V @ x), e @ xe)


@pytest.mark.parametrize("diag", [-np.inf, np.inf, np.nan])
def test_a_hermitian_divided_by_a_scalar_reads_its_diagonal_alike_by_every_route(diag):
    # 24b: a Hermitian diagonal's imaginary part is a structural zero under any real factor. H / 2
    # (a new stored matrix: complex division made -inf + nan i) read -inf + 0i through V[1, 1] and
    # -inf + nan i through the export, V[1], tolist and sum.
    H = pc.hermitian([[1, 2 + 1j], [2 - 1j, diag]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for V in (H / 2, H / -3, H * 0.5):
            want = V[1, 1]
            assert want.imag == 0.0
            for got in (to_np(V)[1, 1], to_np(V[1])[1], V.tolist()[1][1]):
                np.testing.assert_array_equal(got, want)
            assert pc.sum(V).imag == 0.0


def test_a_scaled_rectangular_identity_keeps_the_pairs_result_dtype():
    # int64 @ (2 * identity((2, 3), float32)) is float64 as NumPy's on the exports; moving the
    # factor onto the int64 operand made it float64, and float64 with float32 is float32: the
    # product came out float32, 2147483648 for 2147483650.
    a = pc.matrix(np.array([[2**30 + 1, 7]]))
    for dt in ("float32", "complex_float32"):
        I = 2 * pc.identity((2, 3), dtype=dt)
        got, want = to_np(a @ I), np.array([[2**30 + 1, 7]]) @ to_np(I)
        assert got.dtype == want.dtype, dt
        np.testing.assert_array_equal(got, want)


def test_a_scaled_identity_scales_a_narrower_float_operand_in_the_results_precision():
    # (3 I) @ x of float16 moved the factor onto x in float16 (711.5 * 3 = 2134.5
    # rounded to 2134) though the result is float64; NumPy 2134.5. Rectangular identities and
    # matrices too, and (A9) a scaled float16 identity times int8 keeps NumPy's float16.
    x = np.array([711.5, 1], np.float16)
    v = pc.vector(x)
    for I, In in ((pc.identity(2) * 3.0, np.eye(2) * 3.0), (pc.identity((3, 2)) * 3.0, np.eye(3, 2) * 3.0)):
        np.testing.assert_array_equal(to_np(I @ v), In @ x)
        np.testing.assert_array_equal(to_np(I @ pc.matrix(x.reshape(2, 1))), In @ x.reshape(2, 1))
    np.testing.assert_array_equal(to_np(v @ (pc.identity(2) * 3.0)), x @ (np.eye(2) * 3.0))
    r = pc.identity((5, 3), dtype="float16") * 2.0 @ pc.matrix(np.ones((3, 2), np.int8))
    assert r.dtype == "float16"
    np.testing.assert_array_equal(to_np(r), (np.eye(5, 3, dtype=np.float16) * 2) @ np.ones((3, 2), np.int8))


def test_a_scaled_rectangular_identity_times_a_vector_has_numpys_dtype_and_values():
    # X @ (3 I) of int32 x and a float32 identity was float32 (NumPy float64,
    # 16777217 * 3 exact); an int16 -I times a uint64 vector raised "no integer dtype holds
    # both" though the values fit int64.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x = np.array([16777217, 1, 2], dtype=np.int32)
        r = pc.vector(x) @ (3 * pc.identity((3, 2), dtype="float32"))
        ref = x @ (3 * np.eye(3, 2, dtype=np.float32))
        assert r.dtype == "float64"
        np.testing.assert_array_equal(to_np(r), ref)
        u = np.array([1, 2, 3, 4], dtype=np.uint64)
        r = (-pc.identity((3, 4), dtype="int16")) @ pc.vector(u)
        assert r.dtype == "int64"
        np.testing.assert_array_equal(to_np(r), [-1, -2, -3])
        r = pc.vector(u[:3]) @ (-pc.identity((3, 4), dtype="int16"))
        np.testing.assert_array_equal(to_np(r), [-1, -2, -3, 0])
        r = (3 * pc.identity((3, 4), dtype="uint64")) @ pc.vector(np.array([1, -2, 3, 4], dtype=np.int8))
        np.testing.assert_array_equal(to_np(r), [3, -6, 9])


def test_a_scaled_identity_with_a_signed_dtype_times_uint64_takes_the_value_bounds():
    # (2 * identity((2, 3), int16)) @ uint64 raised the dtype rule's ValueError where
    # the values fit int64.
    u = np.arange(1, 7, dtype=np.uint64).reshape(3, 2)
    r = (2 * pc.identity((2, 3), dtype="int16")) @ pc.matrix(u)
    np.testing.assert_array_equal(to_np(r), 2 * u[:2].astype(np.int64))
    r = pc.matrix(u.T) @ (-2 * pc.identity((3, 2), dtype="int16"))
    np.testing.assert_array_equal(to_np(r), -2 * u.T[:, :2].astype(np.int64))


@pytest.mark.parametrize("value", [2**62, -(2**62) - 1, 2**63 - 1])
def test_a_bool_identity_or_diagonal_times_a_large_int64_vector_is_exact(value):
    # Bool identity / diagonal @ an int64 vector with |x| >= 2^62 crashed the process
    # (the bit route's halves took a matrix with no bit kernel); NumPy is exact here.
    x = np.array([value, 1], dtype=np.int64)
    v = pc.vector(x)
    for m in (pc.identity(2, dtype="bool"), pc.diag(np.array([True, True]))):
        np.testing.assert_array_equal(to_np(m @ v), x)
        np.testing.assert_array_equal(to_np(v @ m), x)
    u = pc.vector(np.array([2**64 - 1, 1], dtype=np.uint64))
    np.testing.assert_array_equal(to_np(pc.identity(2, dtype="bool") @ u), [2**64 - 1, 1])


@pytest.mark.parametrize("dt", ["float16", "float32", "complex_float16"])
def test_a_scaled_rectangular_single_or_half_identity_multiplies_by_its_rounded_value(dt):
    # (0.1 * identity((3, 2), float16)) @ ones gave 0.1, where the identity's elements
    # (and NumPy's product of the exports) hold 0.0999755859375; float32 and complex32 likewise.
    i = pc.identity((3, 2), dtype=dt) * 0.1
    e = to_np(i)
    w = e.astype(np.complex128 if "complex" in dt else np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.testing.assert_array_equal(to_np(i @ pc.vector(np.ones(2))), w @ np.ones(2))
        np.testing.assert_array_equal(to_np(pc.vector(np.ones(3)) @ i), np.ones(3) @ w)
        np.testing.assert_array_equal(to_np(i @ pc.matrix(np.ones((2, 2)))), w @ np.ones((2, 2)))
        k = np.ones((2, 2), dtype=np.int64)
        np.testing.assert_array_equal(to_np(i @ pc.matrix(k)), e @ k)


def test_an_integer_operand_times_an_identity_of_another_integer_dtype_has_numpys_dtype():
    # int32 A @ identity(uint32) was int32 (NumPy int64), uint16 v @ identity(uint64)
    # uint16, bool @ bool identity int8 (the dense rule: int32): the identity's dtype was dropped.
    a = np.array([[1, 2], [3, 4]], dtype=np.int32)
    i = pc.identity(2, dtype="uint32")
    for r in (pc.matrix(a) @ i, i @ pc.matrix(a), pc.matrix(a) @ i[0:2, 0:2]):
        assert r.dtype == "int64"
        np.testing.assert_array_equal(to_np(r), a)
    assert (pc.vector(np.array([1, 2], dtype=np.uint16)) @ pc.identity(2, dtype="uint64")).dtype == "uint64"
    assert (pc.matrix(np.array([[200, 1], [2, 3]], dtype=np.uint8)) @ pc.identity(2, dtype="int8")).dtype == "int16"
    b = pc.matrix(np.ones((2, 2), dtype=bool))
    assert (b @ pc.identity(2, dtype="bool")).dtype == (b @ pc.matrix(np.eye(2, dtype=bool))).dtype


@pytest.mark.parametrize("dt", ["float16", "float32", "float64", "complex_float32"])
def test_a_scaled_identity_written_out_by_a_fold_keeps_its_structural_zeros(dt):
    # (identity(3, float16) * 65504) * 1e30 became a DenseMatrix whose off-diagonal
    # zeros read 0 * inf = nan (documented: a structural zero stays 0 under an inf factor).
    big = {"float16": 65504.0, "float32": 3e38, "float64": 1e308, "complex_float32": 3e38}[dt]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x = (pc.identity(3, dtype=dt) * big) * 1e30
        e = to_np(x)
    assert type(x).__name__ in ("DiagonalMatrix", "IdentityMatrix")
    assert x[0, 1] == 0 and np.all(e[~np.eye(3, dtype=bool)] == 0)
    assert np.all(np.isinf(e.real[np.eye(3, dtype=bool)]))
    assert type((pc.identity(3, dtype=dt) * 2.0) * 3).__name__ in ("DiagonalMatrix", "IdentityMatrix")


def test_an_identity_product_whose_pair_has_no_integer_dtype_uses_the_values():
    # The scaled operand's dtype was checked against the pair's through the
    # dtype rule, which has no integer dtype for uint64 with int8 or int64 with uint64: a uint64
    # identity @ a bool matrix and uint32 @ (2 * identity int8) raised ValueError.
    b = np.array([[True, False], [True, True]])
    for r in (pc.identity(2, dtype="uint64") @ pc.matrix(b), pc.matrix(b) @ pc.identity(2, dtype="uint64")):
        assert r.dtype == "uint64"
        np.testing.assert_array_equal(to_np(r), b.astype(np.uint64))
    assert (pc.identity(2, dtype="uint64") @ pc.vector(np.array([True, False]))).dtype == "uint64"
    u = np.array([[1, 4294967295]], dtype=np.uint32)
    r = pc.matrix(u) @ (pc.identity(2, dtype="int8") * 2)
    assert r.dtype == "int64"
    np.testing.assert_array_equal(to_np(r), [[2, 8589934590]])
    x = np.array([[1, 2], [3, 4]], dtype=np.uint8)
    r = (pc.identity(2, dtype="int8") * 2**31) @ pc.matrix(x)
    np.testing.assert_array_equal(to_np(r), x.astype(np.int64) * 2**31)


def test_uint64_times_a_rectangular_identity_ignores_the_values_it_drops():
    # The dropped column 2**64 - 3 (past int64, with an int32 identity) raised
    # OverflowError though the result [[2 * (2**62 + 3)]] fits uint64.
    a = np.array([[2**62 + 3, 2**64 - 3]], dtype=np.uint64)
    for r in (pc.matrix(a) @ (pc.identity([2, 1], dtype="int32") * 2),
              (pc.identity([1, 2], dtype="int32") * 2) @ pc.matrix(a.T.copy())):
        assert r.dtype == "uint64"
        assert to_np(r).tolist() == [[2 * (2**62 + 3)]]
    with pytest.raises(OverflowError):  # a kept element that does not fit still raises
        pc.matrix(np.array([[2**64 - 3, 1]], dtype=np.uint64)) @ (pc.identity([2, 1], dtype="int32") * -1)


def test_a_scaled_complex_float16_identity_written_out_keeps_its_structural_zeros():
    # identity(2, complex_float16) * 1e10 * 1e10 was a DenseMatrix of nan + nan j
    # everywhere (the second factor wrote it out, the inf factor then met the zeros).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y = pc.identity(2, dtype="complex_float16") * 1e10 * 1e10
        e = to_np(y)
    assert type(y).__name__ in ("DiagonalMatrix", "IdentityMatrix")
    assert e[0, 1] == 0 and e[1, 0] == 0
    z = pc.identity(3, dtype="complex_float16") * 2 * 3
    np.testing.assert_array_equal(to_np(z), 6 * np.eye(3))


def test_an_integer_product_with_a_rectangular_identity_ignores_every_dropped_value():
    # 348's rule held only for uint64 with a signed integer. X int64 @ -identity((3, 2))
    # raised OverflowError for the dropped column's -2**63 (the kept part is [[0, 2**63], ...] in
    # uint64), and (2 * identity((2, 3), uint16)) @ uint64 for a dropped 2**64 - 1.
    x = np.array([[0, -2**63, 5], [-1, -2**63, 6], [-1, -2**63 + 1, -2**63]], dtype=np.int64)
    r = pc.matrix(x) @ (pc.identity([3, 2], dtype="int64") * -1)
    assert r.dtype == "uint64"
    assert to_np(r).tolist() == [[0, 2**63], [1, 2**63], [1, 2**63 - 1]]
    u = np.array([[1, 2, 3], [4, 5, 6], [2**64 - 1, 1, 0]], dtype=np.uint64)
    r = (pc.identity([2, 3], dtype="uint16") * 2) @ pc.matrix(u)
    assert r.dtype == "uint64" and to_np(r).tolist() == [[2, 4, 6], [8, 10, 12]]
    with pytest.raises(OverflowError):  # a kept value past 64 bits still raises
        (pc.identity([3, 2], dtype="uint16") * 2) @ pc.matrix(u[[2, 0], :].copy())


def test_a_scaled_identity_times_uint64_from_2_63_is_the_scalar_product():
    # (-1 * identity(2, int8)) @ uint64 [2**63, 1] raised OverflowError ("uint64
    # values of 2**63 or more with a signed integer operand"), though the product is -1 * v,
    # [-2**63, -1] in int64, and the docs call identity products exact as `*` is.
    v = pc.vector(np.array([2**63, 1], dtype=np.uint64))
    n_id = pc.identity(2, dtype="int8") * -1
    for r in (n_id @ v, v @ n_id):
        assert r.dtype == "int64" and to_np(r).tolist() == [-2**63, -1]
    w = pc.vector(np.array([-5, 7], dtype=np.int64))
    r = (pc.identity(2, dtype="uint64") * 3) @ w
    assert r.dtype == "int64" and to_np(r).tolist() == [-15, 21]
    m = pc.matrix(np.array([[2**63, 1], [3, 2**64 - 1]], dtype=np.uint64))
    with pytest.raises(OverflowError):  # -(2**64 - 1) fits no 64-bit dtype
        n_id @ m
    with pytest.raises(OverflowError, match="uint64 operand with values of 2"):
        pc.matrix(np.array([[1, -1]], dtype=np.int64)) @ m


def test_uint64_identity_products_lower_triangle_classes_and_division_by_big_python_ints():
    """identity(uint64) @ int8 X kept int8 (narrower than NumPy's float64; `I * X`
    and a dense uint64 eye give int64); T.T * D past int64 was dense (a diagonal with small
    values); an integer matrix divided by a Python int past 64 bits raised (NumPy: float64)."""
    X = pc.matrix(np.array([[1, -2], [3, 4]], dtype=np.int8))
    for dt in ("int8", "int16", "int32"):
        Xd = X.astype(dt)
        for r in (pc.identity(2, dtype="uint64") @ Xd, Xd @ pc.identity(2, dtype="uint64")):
            assert r.dtype == "int64"
            assert np.asarray(r).tolist() == [[1, -2], [3, 4]]
    T = pc.TriangularMatrix(2, dtype="int64")
    T[0, 1] = 2**62
    D = pc.diag(pc.vector(np.array([3, 5], dtype=np.int64)))
    for r in (T.T * D, D * T.T, T.T * pc.identity(2, dtype="uint64") * 3):
        assert type(r).__name__ == "DiagonalMatrix"
    assert (D * T.T).dtype == "uint64" and not np.asarray(D * T.T).any()
    M = pc.matrix(np.array([[3]], dtype=np.int8))
    a = np.array([[3]], np.int8)
    for got, want in ((M / 2**64, a / 2**64), (2**64 / M, 2**64 / a), (M / (-(2**63) - 1), a / (-(2**63) - 1))):
        assert got.dtype == "float64" and np.asarray(got).tolist() == want.tolist()
    with pytest.raises(OverflowError, match="int64 and uint64"):
        M + 2**64


def test_a_diagonal_past_int64_computes_on_its_diagonal():
    """element-wise results of int64 / uint64 diagonals past int64 built n x n dense
    temporaries (D + D at n = 8000: 1.5 GB, then packed back). Now on the n diagonal values."""
    n = 8000
    D = pc.diag(pc.vector(np.full(n, 2**62, dtype=np.int64)))
    two = pc.diag(pc.vector(np.full(n, 2, dtype=np.int64)))
    for f in (lambda: D + D, lambda: D * two):
        r = f()
        assert pc._debug_last_kernel_trace() == "diagonal_from_vector"  # not the dense loop + pack_as
        assert type(r).__name__ == "DiagonalMatrix" and r.dtype == "uint64"
        assert int(np.asarray(r.diagonal())[0]) == 2**63
    with pytest.raises(OverflowError):
        D * D.T  # 2^124: past every 64-bit dtype
    U = pc.diag(pc.vector(np.array([2**63, 0, 1], dtype=np.uint64)))
    with pytest.raises(OverflowError):
        U + U


def test_bool_diagonal_operations_compute_on_the_diagonal():
    """A bool diagonal or identity combined element-wise or bitwise with a bool
    (D * True, D * E, D & True, D | E, D ^ E, I * True) wrote n x n bits and packed them again:
    quadratic (n = 10^5: 12.5 s and 3.7 GB). Now the n diagonal values."""
    n = 50
    rng = np.random.default_rng(2)
    d, e = rng.random(n) < 0.5, rng.random(n) < 0.5
    D, E, I = pc.diag(pc.vector(d)), pc.diag(pc.vector(e)), pc.identity(n, dtype="bool")
    for f, want in ((lambda: D * True, d), (lambda: D * False, d & False), (lambda: D * E, d & e),
                    (lambda: D & True, d), (lambda: D | E, d | e), (lambda: D ^ E, d ^ e),
                    (lambda: I * True, np.ones(n, bool)), (lambda: D * 0.5, d * 0.5)):
        r = f()
        t = pc._debug_last_kernel_trace()
        assert t == "diagonal_from_vector" or t.startswith("zip."), t
        assert type(r).__name__ == "DiagonalMatrix"
        np.testing.assert_array_equal(np.asarray(r), np.diag(want))


def test_a_scaled_half_diagonal_times_a_vector_stays_o_n():
    """(2 * D) @ x of a float16 or complex32 diagonal wrote the rounded view out
    n x n first: 0.6-0.9 s at n = 10^4, MemoryError ("20 GB of temporary storage") at 10^5."""
    n = 100_000
    h = (np.arange(n) % 7).astype(np.float16)
    D, x = pc.diag(pc.vector(h)), pc.vector(np.ones(n, np.float16))
    np.testing.assert_array_equal(np.asarray((2 * D) @ x), (2 * h).astype(np.float16))
    np.testing.assert_array_equal(np.asarray(x @ (D * 0.5)), (h * np.float16(0.5)).astype(np.float16))


def test_unitvector_takes_sizes_and_indices_like_its_siblings():
    """A whole float is a size and bool is not (as DenseVector); a float index is a clean
    TypeError, not pybind's signature dump."""
    assert pc.UnitVector(1e1, 2).shape == (10,)
    with pytest.raises(TypeError, match="a size must be an integer"):
        pc.UnitVector(True, 0)
    with pytest.raises(TypeError, match="an index must be an integer"):
        pc.UnitVector(3, 1.0)


def test_windows_of_structured_classes_read_like_numpy():
    """The row and diagonal readers read every class (windows of structured ones through the
    accessor): no caller writes them out first. A window of a diagonal or triangle need not be
    one, so det and inv do not take its diagonal."""
    rng = np.random.default_rng(0)
    n = 9
    for A in [np.diag(rng.random(n) + 1), np.triu(rng.random((n, n)) + 1), (lambda a: a + a.T)(rng.random((n, n))),
              np.triu(rng.integers(-5, 5, (n, n))).astype(np.int8)]:
        M = pc.matrix(A)
        for r0, r1, c0, c1 in [(0, 4, 1, 5), (2, 7, 2, 7), (1, 8, 0, 6)]:
            W, w = M[r0:r1, c0:c1], A[r0:r1, c0:c1]
            x = rng.random(c1 - c0)
            assert np.array_equal(np.asarray(W), w)
            assert np.array_equal(np.asarray(W.diagonal()), np.diagonal(w))
            assert np.isclose(pc.trace(W), np.trace(w)) and np.isclose(pc.sum(W), w.sum())
            assert np.allclose(np.asarray(W @ pc.vector(x)), w @ x)
            assert np.array_equal(np.asarray(W + 1), w + 1)
            if r1 - r0 == c1 - c0 and A.dtype != np.int8:
                assert np.isclose(pc.det(W), np.linalg.det(w))
                if abs(np.linalg.det(w)) > 1e-9:
                    assert np.allclose(np.asarray(pc.inv(W)), np.linalg.inv(w))
