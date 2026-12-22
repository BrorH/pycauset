"""Regression tests of comparisons and bitwise operations."""
from __future__ import annotations

import operator
import warnings

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import to_np
from tests.engine._regress import native


def test_3_8_C4_bitwise_forms_compute_in_the_engine():
    b = np.array([[True, False], [True, True]])
    for f, g in ((pc.bitwise_and, np.bitwise_and), (pc.bitwise_or, np.bitwise_or), (pc.bitwise_xor, np.bitwise_xor)):
        got = f(b, ~b)
        assert isinstance(got, pc.MatrixBase)
        np.testing.assert_array_equal(np.asarray(got), g(b, ~b))
    assert isinstance(pc.bitwise_not(b), pc.MatrixBase)
    assert isinstance(pc.invert(b), pc.MatrixBase)


def test_bitwise_ops_of_causal_matrices_stay_triangular():
    """C & D, C | D, C ^ D (and C * D, the bool product) of two causal matrices were
    written out dense (twice the memory); they are the same packed triangle now."""
    rng = np.random.default_rng(8)
    ops = {"&": (lambda x, y: x & y, np.bitwise_and), "|": (lambda x, y: x | y, np.bitwise_or),
           "^": (lambda x, y: x ^ y, np.bitwise_xor), "*": (lambda x, y: x * y, np.logical_and)}
    for n in (1, 2, 63, 64, 65, 130):
        for diag in (False, True):
            k = 0 if diag else 1
            a = np.triu(rng.random((n, n)) < 0.5, k)
            b = np.triu(rng.random((n, n)) < 0.5, k)
            A = pc._native._pack_as(pc.matrix(a), "triangular", diag)
            B = pc._native._pack_as(pc.matrix(b), "triangular", diag)
            for name, (f, g) in ops.items():
                for x, y, xa, ya in ((A, B, a, b), (A.T, B.T, a.T, b.T)):
                    r = f(x, y)
                    assert type(r) is pc.TriangularMatrix and r.dtype == "bool", (n, diag, name)
                    np.testing.assert_array_equal(np.asarray(r), g(xa, ya), err_msg=f"{n} {diag} {name}")
    c = pc.causal_matrix(np.triu(rng.random((9, 9)) < 0.5, 1))
    mixed = c & c.T  # an upper and a lower triangle: no shared layout, computed dense
    np.testing.assert_array_equal(np.asarray(mixed), np.asarray(c) & np.asarray(c).T)


def test_3_7_C5_failed_structured_assignment_writes_nothing():
    """D[:, :] = 1 raised after writing the diagonal; int8 T[0, :] = [0, 5, 300] left T[0, 1] == 5."""
    D = pc.DiagonalMatrix(3)
    for i in range(3):
        D[i, i] = i + 1
    with pytest.raises(ValueError):
        D[:, :] = 7
    np.testing.assert_array_equal(np.asarray(D), np.diag([1.0, 2.0, 3.0]))
    T = pc.TriangularMatrix(3, dtype="int8")
    with pytest.raises(OverflowError):
        T[0, :] = [0, 5, 300]
    assert not np.asarray(T).any()
    S = pc.SymmetricMatrix(2)
    S[0, 1] = 2.0
    V = S * 3
    with pytest.raises(ValueError):
        V[0, :] = [1, "x"]
    np.testing.assert_array_equal(np.asarray(V), [[0.0, 6.0], [6.0, 0.0]])


def test_3_8_C17_dtype_compares_with_numpy_and_every_token():
    """A.dtype was a bare str: `A.dtype == np.float64` was False; pc.int_ / pc.uint meant
    something else than NumPy's; to_numpy(dtype="int") disagreed with zeros(dtype="int")."""
    import pickle

    A, C = pc.zeros((2, 2)), pc.zeros(2, dtype="complex64")
    assert A.dtype == np.float64 and A.dtype == "float64" and A.dtype == pc.float64 and A.dtype == np.dtype("float64")
    assert A.dtype != np.float32 and not (A.dtype == "nonsense")
    assert (
        C.dtype == "complex_float32" and C.dtype == "complex64" and C.dtype == np.complex64 and C.dtype == pc.complex64
    )
    assert (
        {A.dtype: 1}["float64"] == 1
        and repr(A.dtype) == "'float64'"
        and pickle.loads(pickle.dumps(A.dtype)) == "float64"
    )
    assert pc.TriangularMatrix(2).dtype == np.float64 and pc.vector([1, 2]).dtype == np.int32
    assert pc.int_ == "int64" and pc.zeros(1, dtype=pc.int_).dtype == np.int_
    assert not hasattr(pc, "float_") and "uint" not in pc.__all__
    for token in ("int", "float", "complex16", "complex64", np.int16, np.float32, "bool", "f4"):
        assert pc.to_numpy(pc.zeros(2), dtype=token).dtype == np.dtype(
            pc._internal.dtypes.NUMPY_EXPORT[pc.zeros(2, dtype=token).dtype])


def test_3_7_C5_matrix_right_hand_sides_are_not_exported():
    """Review 3.7 C-5 leftover: `A[...] = B` with a PyCauset B of A's dtype went through an export
    to NumPy (an extra copy, refused by the export guard for a large B). It is the engine's typed
    copy now; other dtypes keep NumPy's casting (and its warning)."""
    rng = np.random.default_rng(1)
    a, b = rng.random((5, 5)), rng.random((3, 2))
    pc.set_export_max_bytes(16)  # any export would raise
    try:
        for key in ((slice(1, 4), slice(0, 2)), (slice(0, 6, 2), slice(3, 5))):
            m, ref = pc.matrix(a), a.copy()
            m[key] = pc.matrix(b) * 2.0  # a scale view
            ref[key] = b * 2.0
            np.testing.assert_array_equal(to_np(m), ref)
    finally:
        pc.set_export_max_bytes(None)
    m, ref = pc.matrix(np.zeros((3, 3)), dtype="int32"), np.zeros((3, 3), dtype=np.int32)
    with pytest.warns(pc.PyCausetDTypeWarning):  # float64 into int32: NumPy's unsafe cast, warned
        m[0:2, 0:2] = pc.matrix(np.full((2, 2), 2.7))
    ref[0:2, 0:2] = np.full((2, 2), 2.7)
    np.testing.assert_array_equal(to_np(m), ref)


def test_transposed_vectors_index_as_rows_and_ellipsis_fills_nothing():
    """v.T has shape (1, n) but was indexed as 1-D (v.T[2] was an
    element, v.T[0, 2] raised); it is indexed as NumPy's (1, n) array now, reads and writes.
    And `...` in a vector key fills no dimension (v[..., 1] raised "too many indices")."""
    v = pc.vector(np.arange(5.0)) * 2
    t, a = v.T, (np.arange(5.0) * 2).reshape(1, 5)
    for key in ((0, 2), 0, (slice(None), 1), (0, slice(1, 4)), (slice(None), slice(None, None, -2)), (Ellipsis, 1),
                (-1, -1), (np.array([0, 0]), np.array([1, 3]))):
        got = t[key]
        got = to_np(got) if hasattr(got, "dtype") and not isinstance(got, float) else got
        np.testing.assert_array_equal(np.asarray(got), a[key])
    with pytest.raises(IndexError):
        t[2]
    w, ref = pc.vector(np.arange(5.0)).T, np.arange(5.0).reshape(1, 5)
    w[0, 2] = 9
    w[0, 3:5] = [7, 8]
    w[:, 0:1] = [[5]]
    ref[0, 2], ref[0, 3:5], ref[:, 0:1] = 9, [7, 8], [[5]]
    np.testing.assert_array_equal(to_np(w), ref)
    with pytest.raises(IndexError):
        w[1, 0] = 3
    u = pc.vector(np.arange(4.0))
    assert u[..., 1] == u[1, ...] == 1.0
    np.testing.assert_array_equal(to_np(u[...]), np.arange(4.0))


def test_bitwise_results_keep_the_implied_structure():
    """Every & | ^ result but bit triangle with bit triangle was
    dense. & follows the product's zero pattern, | and ^ the sum's (A | A.T is symmetric); with a
    scalar, & k / | 0 / ^ 0 keep zeros and any k keeps symmetry; an antisymmetric operand gives no
    symmetry (bitwise operations are not odd). Values are NumPy's."""
    c = pc.causal_matrix(5, seed=1)
    t = np.triu(np.arange(25).reshape(5, 5) % 4)
    s = np.arange(25).reshape(5, 5) % 3 + np.arange(25).reshape(5, 5).T % 3
    pm = {"C": c, "T": pc._native._pack_as(pc.matrix(t, dtype="int32"), "triangular", True),
          "D": pc.diag(pc.diagonal(pc.matrix(np.diag([1, 2, 3, 4, 5]), dtype="int32"))),
          "S": pc._native._pack_as(pc.matrix(s, dtype="int32"), "symmetric"),
          "A": pc._native._pack_as(pc.matrix(t - t.T, dtype="int32"), "antisymmetric"),
          "M": pc.matrix(np.arange(25).reshape(5, 5) % 7, dtype="int32")}
    an = {k: to_np(v) for k, v in pm.items()}
    expected = {"C&True": "TriangularMatrix", "C|False": "TriangularMatrix", "C|True": "DenseMatrix",
                "T&3": "TriangularMatrix", "T|0": "TriangularMatrix", "T|1": "DenseMatrix",
                "D&3": "DiagonalMatrix", "S&3": "SymmetricMatrix", "S|1": "SymmetricMatrix",
                "S^S": "SymmetricMatrix", "T&D": "DiagonalMatrix", "T|D": "TriangularMatrix",
                "T^T": "TriangularMatrix", "A|0": "AntiSymmetricMatrix", "A&3": "DenseMatrix",
                "A^A": "DenseMatrix", "S&A": "DenseMatrix", "M|M.T": "SymmetricMatrix", "T&M": "TriangularMatrix",
                "C&C": "TriangularMatrix"}
    for expr, cls in expected.items():
        got = eval(expr, {}, pm)
        assert type(got).__name__ == cls, (expr, type(got).__name__)
        np.testing.assert_array_equal(to_np(got), eval(expr, {}, an), err_msg=expr)


def test_comparisons_keep_a_triangle_or_diagonal():
    """Comparison results were dense bool. Where f(0, 0) is False the zeros stay
    False: (C @ C) > 0 (the pairs joined by a 2-chain) is a bool triangle, D != 0 a bool diagonal,
    T != D a triangle; T == 0 and T >= 0 stay dense, and a lower triangle keeps its (transposed)
    triangle. Values are NumPy's, and the links C & ~((C @ C) > 0) stay triangular."""
    c = pc.causal_matrix(8, seed=1)
    ci = to_np(c).astype(np.int32)
    t = np.triu(np.arange(36).reshape(6, 6) % 4).astype(float)
    pm = {"C2": c @ c, "C": c, "T": pc._native._pack_as(pc.matrix(t), "triangular", True),
          "D": pc.diag(pc.diagonal(pc.matrix(np.diag([1.0, 0, 3, 4, 0, 2])))), "I": pc.IdentityMatrix(6)}
    an = {"C2": ci @ ci, "C": ci, "T": t, "D": np.diag([1.0, 0, 3, 4, 0, 2]), "I": np.eye(6)}
    expected = {"C2>0": "TriangularMatrix", "C2>C": "TriangularMatrix", "T!=0": "TriangularMatrix",
                "T>1": "TriangularMatrix", "0<T": "TriangularMatrix", "T==0": "DenseMatrix", "T>=0": "DenseMatrix",
                "D!=0": "DiagonalMatrix", "D>0.5": "DiagonalMatrix", "I!=0": "DiagonalMatrix",
                "T!=D": "TriangularMatrix", "T>T": "TriangularMatrix", "T==T": "DenseMatrix",
                "T.T>0": "TriangularMatrix"}
    for expr, cls in expected.items():
        got = eval(expr, {}, pm)
        assert type(got).__name__ == cls and got.dtype == "bool", (expr, type(got).__name__)
        np.testing.assert_array_equal(to_np(got), eval(expr, {}, an), err_msg=expr)
    links = c & ~((c @ c) > 0)
    assert type(links) is pc.TriangularMatrix and links.dtype == "bool"
    np.testing.assert_array_equal(to_np(links), (ci > 0) & ~((ci @ ci) > 0))


def test_scalar_bitwise_and_comparison_fast_paths_as_numpy():
    # A scalar operand was broadcast into an n x n copy element by element, the
    # comparison widened its matrix to int64 first, and a bit triangle went out through int64
    # rows. The bulk paths (fill / row copy, the matrix in its own dtype, word shifts) must give
    # NumPy's values for every orientation, dtype, storage and view.
    rng = np.random.default_rng(10)
    for n in (1, 2, 63, 64, 65, 130):
        c = pc.causal_matrix(n, seed=n)
        cn = to_np(c)
        refl = pc._native._pack_as(pc.matrix(np.triu(np.ones((n, n), dtype=bool))), "triangular", True)
        for m, a in ((c, cn), (refl, np.triu(np.ones((n, n), dtype=bool))), (c.T, cn.T)):
            for k in (True, False, 0, 1, 2, -1):
                for op in (operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge):
                    np.testing.assert_array_equal(to_np(op(m, k)), op(a, k), err_msg=f"{n} {op} {k}")
                    np.testing.assert_array_equal(to_np(op(k, m)), op(k, a), err_msg=f"{n} {k} {op}")
            for k in (True, False):
                for op in (operator.and_, operator.or_, operator.xor):
                    np.testing.assert_array_equal(to_np(op(m, k)), op(a, k))
                    np.testing.assert_array_equal(to_np(op(k, m)), op(k, a))
            np.testing.assert_array_equal(to_np(~m), ~a)
        for dt in (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint64, np.float32, np.float64):
            x = rng.integers(0, 9, (n, n)).astype(dt)
            if np.issubdtype(dt, np.floating) and n > 1:
                x[0, 1] = np.nan
            tri = np.triu(x)
            d = pc.matrix(x)
            t = pc._native._pack_as(pc.matrix(tri), "triangular", True)
            for m, a in ((d, x), (t, tri), (d.T, x.T), (t.T, tri.T), (d * 2, x * 2)):
                for k in (4, 4.5, -1, np.nan):
                    if np.issubdtype(dt, np.unsignedinteger) and k == -1 and dt == np.uint64:
                        continue
                    for op in (operator.lt, operator.ge, operator.eq, operator.ne):
                        np.testing.assert_array_equal(to_np(op(m, k)), op(a, k), err_msg=f"{dt} {n} {op} {k}")
                        np.testing.assert_array_equal(to_np(op(k, m)), op(k, a), err_msg=f"{dt} {n} {k} {op}")
                if np.issubdtype(dt, np.integer):
                    for op in (operator.and_, operator.or_, operator.xor):
                        np.testing.assert_array_equal(to_np(op(m, 3)), op(a, dt(3)))
                        np.testing.assert_array_equal(to_np(op(3, m)), op(dt(3), a))
            if np.issubdtype(dt, np.integer):
                v = rng.integers(0, 9, n).astype(dt)
                np.testing.assert_array_equal(to_np(d | pc.vector(v)), x | v)


def test_bitwise_over_packed_storage_as_numpy():
    # Structured results of & | ^ were computed dense and packed (3x
    # NumPy's time for symmetric operands); now the op runs over the stored elements when the
    # operands share the result's layout. ~ of a symmetric matrix is symmetric (as S | k).
    rng = np.random.default_rng(11)
    n = 9
    pack = pc._native._pack_as

    def sym(dt):
        x = rng.integers(0, 30, (n, n)).astype(dt)  # x + x.T and its double fit int8
        x = x + x.T
        return pack(pc.matrix(x), "symmetric", False), x

    def tri(dt, diag):
        x = np.triu(rng.integers(1, 50, (n, n)), 0 if diag else 1).astype(dt)
        return pack(pc.matrix(x), "triangular", diag), x

    def anti(dt):
        x = rng.integers(0, 50, (n, n)).astype(dt)
        x = x - x.T
        return pack(pc.matrix(x), "antisymmetric", False), x

    def diag(dt):
        x = np.diag(rng.integers(0, 50, n)).astype(dt)
        return pack(pc.matrix(x), "diagonal", False), x

    ops = (operator.and_, operator.or_, operator.xor)
    for dt in (np.int8, np.int32, np.uint16, np.int64):
        s1, a1 = sym(dt)
        s2, a2 = sym(np.int16)
        t1, b1 = tri(dt, True)
        t2, b2 = tri(dt, True)
        u1, c1 = tri(dt, False)
        d1, e1 = diag(dt)
        k1, f1 = anti(np.int32)
        eye = pc.identity(n, dtype=np.dtype(dt).name)
        cases = [
            (s1, a1, s1, a1, "SymmetricMatrix"), (s1, a1, s2, a2, "SymmetricMatrix"),
            (s1, a1, s1.T, a1.T, "SymmetricMatrix"), (s1 * 2, a1 * 2, s1, a1, "SymmetricMatrix"),
            (t1, b1, t2, b2, "TriangularMatrix"), (t1, b1, u1, c1, None),
            (d1, e1, eye, np.eye(n, dtype=dt), "DiagonalMatrix"),
            (t1, b1, t2.T, b2.T, None), (k1, f1, k1, f1, None),
        ]
        for x, a, y, b, cls in cases:
            for op in ops:
                r = op(x, y)
                np.testing.assert_array_equal(to_np(r), op(a, b), err_msg=f"{dt} {op} {type(x).__name__}")
                if cls:
                    assert type(r).__name__ == cls, (dt, op, type(r).__name__, cls)
        for m, a in ((s1, a1), (t1, b1), (d1, e1), (k1, f1), (k1.T, f1.T)):
            for op in ops:
                for k in (0, 5):
                    np.testing.assert_array_equal(to_np(op(m, k)), op(a, np.asarray(k).astype(a.dtype)))
                    np.testing.assert_array_equal(to_np(op(k, m)), op(np.asarray(k).astype(a.dtype), a))
        assert type(k1 | 0).__name__ == "AntiSymmetricMatrix"
        np.testing.assert_array_equal(to_np(k1.T ^ 0), f1.T)
        for m, a in ((s1, a1), (s1 * 2, a1 * 2), (s1.T, a1.T)):  # (x 2 fits int8: a factor view)
            r = ~m
            assert type(r).__name__ == "SymmetricMatrix"
            np.testing.assert_array_equal(to_np(r), ~a)
    c = pc.causal_matrix(n, seed=2)
    cl = c + c.T  # an int32 closure
    cn = to_np(cl)
    np.testing.assert_array_equal(to_np(~cl), ~cn)
    np.testing.assert_array_equal(to_np(cl | cl), cn | cn)
    b = c | c.T  # bool symmetric storage (bytes), plain and under a conjugation flag (a no-op)
    bn = to_np(b)
    for x in (b, b.conj(), b.H):
        for op in ops:
            np.testing.assert_array_equal(to_np(op(x, b)), op(bn, bn))
            np.testing.assert_array_equal(to_np(op(x, True)), op(bn, True))
        np.testing.assert_array_equal(to_np(~x), ~bn)


@pytest.mark.parametrize("dt", [np.bool_, np.int8, np.uint16, np.int32, np.float32, np.float64])
def test_same_dtype_comparisons_run_in_their_own_type(dt):
    # A == b of two int8 / bool matrices widened both to 64 bits first (int8 3.9 ms,
    # bool 4.7 ms vs NumPy 0.16 / 0.14 at n = 1024). Now in the dtype (bool word by word); the
    # values are NumPy's, a row that is not whole words included, and broadcasting a row too.
    rng = np.random.default_rng(7)
    shape = (37, 70)
    a = (rng.random(shape) * 3).astype(dt) if dt is not np.bool_ else rng.random(shape) < 0.5
    b = (rng.random(shape) * 3).astype(dt) if dt is not np.bool_ else rng.random(shape) < 0.5
    A, B = pc.matrix(a), pc.matrix(b)
    import operator
    for op in (operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge):
        np.testing.assert_array_equal(to_np(op(A, B)), op(a, b), err_msg=op.__name__)
        assert pc._debug_last_kernel_trace().startswith("zip.")
        row = b[:1]
        np.testing.assert_array_equal(to_np(op(A, pc.matrix(row))), op(a, row), err_msg=op.__name__)


@pytest.mark.parametrize("dt", [np.int8, np.uint8, np.int16, np.uint32, np.int64, np.uint64])
def test_integer_scalar_comparisons_inside_and_outside_the_dtype(dt):
    # An integer scalar that fits the dtype compares in it; one outside the dtype's
    # range gives every element the same answer (NumPy's values, both sides).
    import operator
    info = np.iinfo(dt)
    a = np.linspace(info.min, info.max, 70 * 3).astype(dt).reshape(3, 70)
    A = pc.matrix(a)
    edges = (int(info.max), int(info.min), int(info.max) + 1, int(info.min) - 1)
    for k in (0, 1, -1, 100, *edges, 2**64, 2**70, -(2**70)):
        for op in (operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge):
            want = op(a.astype(object), k)
            np.testing.assert_array_equal(to_np(op(A, k)), want.astype(bool), err_msg=f"{op.__name__} {k}")


def test_comparisons_with_ints_beyond_64_bits_answer_as_numpy():
    # `A < 2**70` raised TypeError (the scalar has no engine dtype); NumPy 2 answers.
    import operator
    a = np.array([[1.5, -3.0], [float(2**65), 7.0]])
    for k in (2**64, 2**70, -(2**70)):
        for op in (operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge):
            np.testing.assert_array_equal(to_np(op(pc.matrix(a), k)), op(a, k))
            v = np.array([1, 2], dtype=np.int16)
            np.testing.assert_array_equal(to_np(op(pc.vector(v), k)), op(v, k))


@pytest.mark.parametrize("op", [operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge,
                                operator.and_, operator.or_, operator.xor])
def test_causal_matrix_comparisons_and_bit_ops_on_the_bits(op):
    # Comparisons of causal matrices and their transposes ran on int64
    # rows (C == D at n = 4000: 20 ms vs NumPy 1.8): now packed words; != < > of two causal
    # matrices keep the triangle, word by word over the packed rows.
    n = 150
    C = pc.spacetime.MinkowskiDiamond(3).sprinkle(n, seed=1).C
    D = pc.spacetime.MinkowskiDiamond(3).sprinkle(n, seed=2).C
    c, d = to_np(C).astype(bool), to_np(D).astype(bool)
    G = pc.matrix(np.random.default_rng(1).random((n, n)) < 0.5)
    g = to_np(G).astype(bool)
    for X, x in ((C, c), (C.T, c.T), (G, g), (G.T, g.T)):
        for Y, y in ((D, d), (D.T, d.T), (G, g), (C, c)):
            np.testing.assert_array_equal(to_np(op(X, Y)).astype(bool), op(x, y))
    if op in (operator.ne, operator.lt, operator.gt):
        R = op(C, D)
        assert type(R).__name__ == "TriangularMatrix" and R.dtype == "bool"


@pytest.mark.parametrize("dt", ["int8", "uint8", "int32", "uint64", "float32", "float64"])
def test_structured_scalar_comparisons_in_their_structure(dt):
    # A triangle or diagonal against a scalar, where the result keeps the structure
    # (False on the zeros), was computed dense and packed ((C @ C) > 0 at n = 4000 2.2 ms; now 0.86
    # from the stored rows; an identity >= 3 1.7 ms, now 0.02). Exact against NumPy, scalars inside
    # and outside the dtype, float scalars against integers, NaN.
    rng = np.random.default_rng(12)
    n = 70
    info = np.iinfo(dt) if dt.startswith(("int", "uint")) else None
    lo, hi = (max(int(info.min), -100), min(int(info.max), 100)) if info else (-100, 100)
    t = np.triu(rng.integers(lo, hi, (n, n))).astype(dt)
    T = pc.TriangularMatrix(n, dtype=dt, has_diagonal=True)
    S = pc.TriangularMatrix(n, dtype=dt)  # strict
    for i, j in zip(*np.nonzero(t)):
        T[i, j] = t[i, j].item()
        if j > i:
            S[i, j] = t[i, j].item()
    s = np.triu(t, 1)
    D = pc.DiagonalMatrix(n, dtype=dt)
    d = np.diag(np.diag(t))
    for i in range(n):
        D[i, i] = t[i, i].item()
    ks = [0, 3, -1, 2.5, 300, 2**63, float("nan")] if info else [0, 3, -1, 2.5, 1e300, float("nan")]
    for X, x in ((T, t), (S, s), (D, d)):
        for k in ks:
            for got, want in ((X > k, x > k), (X >= k, x >= k), (X < k, x < k), (X != k, x != k), (X == k, x == k)):
                assert np.array_equal(np.asarray(got), want), (dt, type(X).__name__, k)
        assert type(X > 3) is type(X) and type(X == 3) is type(X)  # False on the zeros: the structure kept


@pytest.mark.parametrize("dt", ["int8", "int16", "int32", "uint8", "float32", "float64"])
def test_symmetric_family_scalar_comparisons_from_the_stored_rows(dt):
    # A symmetric / antisymmetric matrix against a scalar was read through the tile
    # reader (mirroring element by element: 0.3-0.58x NumPy); now the upper rows' bits from the
    # stored values and the lower triangle by 64 x 64 bit transposes (antisymmetric: the mirrored
    # values' bits first). Against the matrix's own export (the class's mirror rule: the int8
    # minimum's mirror wraps), sizes around the 64-bit blocks.
    rng = np.random.default_rng(13)
    for n in (5, 64, 70, 130):
        for kind in ("symmetric", "antisymmetric"):
            if kind == "antisymmetric" and dt.startswith("uint"):
                continue
            M = pc.SymmetricMatrix(n, dtype=dt) if kind == "symmetric" else pc.AntiSymmetricMatrix(n, dtype=dt)
            # (an antisymmetric matrix refuses the int8 minimum: it has no negative)
            lo = (-128 if kind == "symmetric" else -127) if dt == "int8" else (0 if dt.startswith("uint") else -50)
            for i in range(n):
                for j in range(i if kind == "symmetric" else i + 1, n):
                    v = rng.integers(lo, 50).item()
                    M[i, j] = float(v) if dt.startswith("float") else v
            if dt.startswith("float") and n > 5:
                M[0, 3] = float("nan")
            x = np.asarray(M)
            for k in (0, 3, -2, 2.5, float("nan")):
                for got, want in ((M > k, x > k), (M >= k, x >= k), (M < k, x < k), (M == k, x == k), (M != k, x != k)):
                    assert np.array_equal(np.asarray(got), want), (kind, n, k)


def test_a_symmetric_files_comparison_mirrors_across_tiles(tmp_path):
    # Catalog 586: a comparison of a packed symmetric file read its full rows (the stored columns)
    # and mirrored its bool result in place down columns of words; past the memory the
    # write-behind paged those pages out between block rows (sum(S > 10) of a 4.2 GB int8 file
    # over 150 s). Now stored rows only, and the mirror in tiles of 16,384 copied then transposed:
    # rows on both sides of a tile edge, against NumPy.
    n = 16384 + 70
    a = np.random.default_rng(23).integers(-60, 60, (n, n), dtype=np.int8)
    A = pc.matrix(a)
    pc.save(A + A.T, str(tmp_path / "s.pycauset"))  # (f(A, A^T): saved packed)
    a = a + a.T
    S = pc.load(str(tmp_path / "s.pycauset"))
    assert type(S).__name__ == "SymmetricMatrix"
    got = S > 10
    for r0, r1 in ((0, 70), (16320, 16454), (n - 64, n)):
        assert np.array_equal(np.asarray(got[r0:r1]), a[r0:r1] > 10), (r0, r1)
    assert int(pc.sum(got)) == int(np.count_nonzero(a > 10))
    assert int(pc.sum(S == S.T)) == n * n


@pytest.mark.parametrize("dt", ["int8", "int16", "uint8", "float32", "float64"])
def test_negated_operands_compare_stored_values(dt):
    # -x op -y is x mirror(op) y; two negated real operands (an antisymmetric A^T is
    # the view -A) compare their stored values in the bulk kernels (A.T < B.T int8 at n = 1024
    # took the general path, 5 ms vs NumPy 0.11). Values against NumPy, NaN and -128 included.
    rng = np.random.default_rng(19)
    n = 70
    a = rng.integers(-3, 4, (n, n)).astype(np.float64)
    b = rng.integers(-3, 4, (n, n)).astype(np.float64)
    if dt.startswith("float"):
        a[0, 1] = np.nan
        b[2, 3] = np.nan
    pairs = []
    if not dt.startswith("uint"):
        au, bu = np.triu(a, 1), np.triu(b, 1)
        A, B = pc.AntiSymmetricMatrix(n, dtype=dt), pc.AntiSymmetricMatrix(n, dtype=dt)
        pc._native._debug_fill(A, (au - au.T).astype(np.complex128))
        pc._native._debug_fill(B, (bu - bu.T).astype(np.complex128))
        pairs.append((A.T, B.T, -(au - au.T), -(bu - bu.T)))
    if dt == "int8":
        a[5, 5] = -128
    X, Y = pc.matrix(a.astype(dt)), pc.matrix(b.astype(dt))
    pairs.append((-X, -Y, -a.astype(dt).astype(np.float64), -b.astype(dt).astype(np.float64)))
    for P, Q, p, q in pairs:
        for f in (lambda x, y: x < y, lambda x, y: x <= y, lambda x, y: x > y, lambda x, y: x >= y,
                  lambda x, y: x == y, lambda x, y: x != y):
            with np.errstate(invalid="ignore"):
                np.testing.assert_array_equal(np.asarray(f(P, Q)), f(p, q))


def test_diagonal_pair_compares_fill_and_diagonal():
    # Two diagonal / identity operands compare as op(zero_a, zero_b) off the diagonal
    # and elementwise on it (I == I uint8 at n = 1024 wrote both out as 64-bit matrices: 1.9 ms,
    # NumPy 0.11). Every operator, mixed dtypes, views.
    n = 67
    d = np.arange(n) % 5 - 2.0
    ops = (lambda x, y: x < y, lambda x, y: x <= y, lambda x, y: x > y, lambda x, y: x >= y,
           lambda x, y: x == y, lambda x, y: x != y)
    D = pc.diag(d)
    cases = [(pc.IdentityMatrix(n, dtype="uint8"), pc.IdentityMatrix(n, dtype="uint8")),
             (pc.IdentityMatrix(n, dtype="int8"), D), (D, D.T * 2), (D * -1.5, pc.IdentityMatrix(n, dtype="float32")),
             (pc.diag(d.astype(np.complex128) * 1j), D)]  # (inf factors: NEXT §6, open)
    for X, Y in cases:
        with np.errstate(invalid="ignore"):
            x, y = np.asarray(X), np.asarray(Y)
            for f in ops:
                np.testing.assert_array_equal(np.asarray(f(X, Y)), f(x, y))


def test_compare_wide_tiles_every_kind():
    # Two row-readable operands (structured classes, views; finite factors) compare
    # over tiles of rows read in the wide type instead of writing both out whole (complex32
    # triangle == triangle at n = 1024 25 -> 6 ms). Against NumPy, mixed kinds, every operator.
    rng = np.random.default_rng(29)
    n = 75
    base = np.round(rng.standard_normal((n, n)) * 2)
    def build(kind, dt):
        if kind == "triangular":
            m = pc.TriangularMatrix(n, dtype=dt, has_diagonal=True)
            pc._native._debug_fill(m, np.triu(base).astype(np.complex128))
            return m
        if kind == "symmetric":
            m = pc.SymmetricMatrix(n, dtype=dt)
            pc._native._debug_fill(m, (np.triu(base) + np.triu(base, 1).T).astype(np.complex128))
            return m
        return pc.matrix(base.astype(np.complex128 if dt.startswith("complex") else np.float64).astype(
            {"complex_float16": np.complex64}.get(dt, dt)), dtype=dt)
    ops = (lambda x, y: x == y, lambda x, y: x != y, lambda x, y: x < y, lambda x, y: x >= y)
    for da, db in (("complex_float16", "complex_float16"), ("complex64", "complex128"), ("int16", "float64"),
                   ("complex128", "int32"), ("float32", "complex64")):
        for ka, kb in (("triangular", "symmetric"), ("symmetric", "dense"), ("triangular", "triangular")):
            X, Y = build(ka, da), build(kb, db)
            for P, Q in ((X, Y), (X.T, Y), (X * 2, Y), (X, Y.conj() if db.startswith("complex") else Y.T)):
                p, q = np.asarray(P), np.asarray(Q)
                for f in ops:
                    np.testing.assert_array_equal(np.asarray(f(P, Q)), f(p, q), err_msg=f"{da} {ka} {db} {kb}")


def test_unit_vector_compare_with_a_scalar():
    # A unit vector compared with a scalar is a word fill plus the active bit (read
    # off the length-2 proxy); it was written out first (2^20 elements: u >= k 0.37x NumPy).
    import operator as o
    for n in (3, 64, 65, 1000):
        for dt in ("bool", "int8", "uint16", "float32", "float64", "complex128"):
            for k in (0, n // 2, n - 1):
                U = pc.UnitVector(n, k, dtype=dt)
                views = [U] + ([U * 3, U * -2.5] if dt != "bool" else [])
                views += [U.conj() * 1j] if dt == "complex128" else []
                for V in views:
                    v = np.asarray(V)
                    for s in (0, 1, -1, 2.5, float("nan")) + ((1j,) if dt == "complex128" else ()):
                        for f in (o.eq, o.ne, o.lt, o.le, o.gt, o.ge):
                            if dt == "complex128" and f not in (o.eq, o.ne):
                                continue  # (complex order: lexicographic, compared elsewhere)
                            got = f(V, s)
                            np.testing.assert_array_equal(np.asarray(got), f(v, s), err_msg=f"{n} {dt} {k} {s}")


def test_bitwise_on_causal_closure_pairs():
    # & | ^ of two C + C.T closures and ~ of one are computed from the bits (a cell
    # table by the bit pattern) into the symmetric integer result (int8); both
    # closures were packed first (X & Y at n = 1024 3.9 ms). Values and class against the
    # materialized operands.
    rng = np.random.default_rng(33)
    n = 200
    for k1, k2 in ((1, 1), (3, -2)):
        c = np.triu(rng.random((n, n)) < 0.3, 1)
        d = np.triu(rng.random((n, n)) < 0.4, 1)
        C = pc._native._pack_as(pc.matrix(c, dtype="bool"), "triangular", False)
        D = pc._native._pack_as(pc.matrix(d, dtype="bool"), "triangular", False)
        X, Y = (C + C.T) * k1, (D + D.T) * k2
        x, y = np.asarray(X), np.asarray(Y)
        for got, want in ((X & Y, x & y), (X | Y, x | y), (X ^ Y, x ^ y), (~X, ~x), (X.T & Y, x.T & y)):
            np.testing.assert_array_equal(np.asarray(got), want)
            assert type(got).__name__ == "SymmetricMatrix" and got.dtype == "int8"


def test_compare_cast_views_by_their_bits():
    # Two cast views over causal bits with the same values (k * C, C + cI) compare as
    # their bit matrices do (the mirrored operator for a negative factor); each was written out
    # as packed float64 first ((2.5 C) < (2.5 D) at n = 1024 3-3.8 ms, NumPy 0.64). Values and
    # classes as the dense copies' comparison.
    import operator as o
    rng = np.random.default_rng(35)
    n = 150
    c = np.triu(rng.random((n, n)) < 0.3, 1)
    d = np.triu(rng.random((n, n)) < 0.3, 1)
    C = pc._native._pack_as(pc.matrix(c, dtype="bool"), "triangular", False)
    D = pc._native._pack_as(pc.matrix(d, dtype="bool"), "triangular", False)
    I = pc.IdentityMatrix(n)
    for f in (lambda m: m * 2.5, lambda m: m * -3, lambda m: m + I * 2, lambda m: m * 2):
        X, Y = f(C), f(D)
        for P, Q in ((X, Y), (X.T, Y.T)):
            p, q = np.asarray(P), np.asarray(Q)
            for op in (o.eq, o.ne, o.lt, o.le, o.gt, o.ge):
                got = op(P, Q)
                np.testing.assert_array_equal(np.asarray(got), op(p, q))


def test_compare_cast_view_with_a_scalar_by_its_bits():
    # A cast view over causal bits against a scalar is its bits compared with 0 when
    # the clear-bit and structural-zero cells compare alike ((2.5 C) >= 1 at n = 1024 1.15 ms).
    # Values as NumPy's, classes as the same comparison of a stored float triangle.
    import operator as o
    rng = np.random.default_rng(36)
    n = 130
    c = np.triu(rng.random((n, n)) < 0.3, 1)
    C = pc._native._pack_as(pc.matrix(c, dtype="bool"), "triangular", False)
    for V in (C * 2.5, C * -3, C / 4, C * 2):
        v = np.asarray(V)
        stored = pc._native._pack_as(pc.matrix(v.astype(np.float64)), "triangular", False)
        for P, p, S in ((V, v, stored), (V.T, v.T, stored.T)):
            for k in (1, -1, 0, 2.5, -3, float("nan"), 10):
                for op in (o.eq, o.ne, o.lt, o.le, o.gt, o.ge):
                    got = op(P, k)
                    np.testing.assert_array_equal(np.asarray(got), op(p, k))
                    assert type(got) is type(op(S, k)), (k, op)


def test_compare_scaled_symmetric_pairs_on_the_upper_triangle():
    # Two float symmetric matrices with real finite factors compare their upper stored rows as
    # double(x) * f (the view rule) and mirror the bits; NaN and every operator against NumPy.
    rng = np.random.default_rng(13)
    n = 70
    for dt, npdt in (("float32", np.float32), ("float64", np.float64)):
        def sym():
            m = pc.SymmetricMatrix(n, dtype=dt)
            v = rng.integers(-3, 4, (n, n)).astype(np.float64)
            v = np.triu(v) + np.triu(v, 1).T
            v[3, 5] = v[5, 3] = np.nan
            pc._native._debug_fill(m, v.astype(np.complex128))
            return m

        X, Y = sym(), sym()
        x = np.asarray(X).astype(np.float64)
        y = np.asarray(Y).astype(np.float64)
        for fa, fb in ((2.5, 2.5), (2.5, -1.25), (1.0, 0.5)):
            P, Q = X * fa, Y * fb
            for name in ("__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__"):
                with np.errstate(invalid="ignore"):
                    want = getattr(x * fa, name)(y * fb)
                np.testing.assert_array_equal(np.asarray(getattr(P, name)(Q)), want)


def test_transposed_bit_triangles_compare_in_stored_orientation():
    # C.T op D.T is (C op D)^T, computed on the stored triangles.
    rng = np.random.default_rng(67)
    for n in (1, 3, 64, 100):
        a = np.triu(rng.random((n, n)) < 0.5, 1)
        b = np.triu(rng.random((n, n)) < 0.5, 1)
        C, D = pc.causal_matrix(a), pc.causal_matrix(b)
        for got, want in ((C.T == D.T, a.T == b.T), (C.T != D.T, a.T != b.T), (C.T < D.T, a.T < b.T),
                          (C.T >= D.T, a.T >= b.T)):
            np.testing.assert_array_equal(np.asarray(got), want)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            np.testing.assert_array_equal(np.asarray(C + D).astype(np.int64), a.astype(np.int64) + b)
            np.testing.assert_array_equal(np.asarray(C - D).astype(np.int64), a.astype(np.int64) - b)


def test_bitwise_of_two_transposed_dense_matrices():
    # A.T op B.T for dense integer operands is (A op B).T, computed on the stored
    # orientation (the strided read made int8 A.T & B.T 0.28x NumPy). Values and dtypes are
    # NumPy's, mixed dtypes and non-square shapes included.
    rng = np.random.default_rng(74)
    for da, db, shape in (("int8", "int8", (70, 70)), ("int16", "uint8", (65, 130)), ("uint32", "int64", (3, 200)),
                          ("int64", "int64", (1, 1))):
        a = rng.integers(0, 100, shape).astype(da)
        b = rng.integers(0, 100, shape).astype(db)
        A, B = pc.matrix(a), pc.matrix(b)
        for f in (operator.and_, operator.or_, operator.xor):
            got = np.asarray(f(A.T, B.T))
            want = f(a.T, b.T)
            assert got.dtype == want.dtype
            np.testing.assert_array_equal(got, want)


def test_scalar_comparisons_of_symmetric_views_from_stored_rows():
    # A symmetric or antisymmetric matrix under a factor (.T of an antisymmetric one is a factor
    # -1; float: real factors, integers: integer ones, wrapping) compared with a scalar reads its
    # stored rows (the lower half by bit transposes), as a plain one did; it went through the tile
    # reader, which mirrors element by element (float32 2.5 S >= k 0.75 ms at n = 1024, NumPy
    # 0.19; int8 K.T >= k 0.17 ms, NumPy 0.05). The factor as the tile reader applies it.
    n = 70
    rng = np.random.default_rng(13)
    for dtype in ("int8", "int32", "float32", "float64"):
        for cls in (pc.SymmetricMatrix, pc.AntiSymmetricMatrix):
            m = cls(n, dtype=dtype)
            a = rng.integers(-4, 5, (n, n)).astype(np.float64) / (1 if dtype.startswith("int") else 3)
            pc._native._debug_fill(m, a.astype(np.complex128))
            views = [m, m.T, m * 3, m.T * -2, m * 100]  # int8 * 100 wraps, as NumPy's
            if dtype.startswith("float"):
                views = [m, m.T, m * 2.5, m.T * -0.7, m * -1.0]
            for v in views:
                x = to_np(v)
                for k in (0, 1, -2, 0.5):
                    for op in (operator.ge, operator.lt, operator.eq, operator.gt):
                        np.testing.assert_array_equal(
                            to_np(op(v, k)), op(x, k), err_msg=f"{dtype} {cls.__name__} {op.__name__} {k}"
                        )


def test_scaled_operands_compare_with_a_scalar_as_stored():
    # (f * A) op k of a dense matrix, a triangle or a vector under a factor the loop applies (a
    # real one the float dtype holds, an exact integer one on integer storage): read as stored and
    # scaled per element by the view rule, no written-out copy (float32 (2.5 * A) >= k at n = 1024
    # 0.49 ms, NumPy 0.19); a triangle keeps its structure in one pass when f(0, k) is False. The
    # values are the view's own (np.asarray of the view), other factors (0.1 on float32) included.
    rng = np.random.default_rng(17)
    ops = (operator.ge, operator.lt, operator.eq, operator.ne, operator.gt, operator.le)
    for dtype, factors, ks in (("float32", (2.5, -3.0, 0.1), (0.5, -1.25, 0)),
                               ("float64", (2.5, -0.75), (0.5, 1e300)),
                               ("int8", (3, -2), (2, -3, 0, 300)),
                               ("int32", (7, -1), (5, -2**40))):
        for n in (5, 70):
            x = rng.integers(-6, 7, (n, n)).astype(dtype)
            dense, vec = pc.matrix(x), pc.vector(x.ravel())
            tris = []
            for diag in (True, False):
                t = pc.TriangularMatrix(n, dtype=dtype, has_diagonal=diag)
                pc._native._debug_fill(t, np.triu(x, 0 if diag else 1).astype(np.complex128))
                tris.append(t)
            for f in factors:
                for m in (dense, dense.T, vec, *tris):
                    v = m * f
                    want_vals = to_np(v)
                    for k in ks:
                        for op in ops:
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore")
                                got = op(v, k)
                            what = f"{dtype} {n} {f} {k} {op}"
                            np.testing.assert_array_equal(to_np(got), op(want_vals, k), err_msg=what)
                            if any(m is t for t in tris) and not op(0, k) and type(v).__name__ == "TriangularMatrix":
                                assert type(got).__name__ == "TriangularMatrix", (dtype, f, k, op)


def test_antisymmetric_and_transposed_pairs_compare_from_storage():
    # Two antisymmetric matrices (float storage under real factors, `.T` = factor -1; integer
    # storage plain) compare from their stored rows: the lower triangle's bits are the upper
    # values compared by the mirrored operator (-u op -v is v op u), moved down by bit transposes,
    # the diagonal +0 op +0 (float32 2.5 K == 2.5 L at n = 1024 1.5 ms through the tiles, NumPy
    # 0.34). Two transposed dense operands compare as (X op Y).T (complex64 X.T == Y.T 5.0 ms,
    # X == Y 1.3). NumPy's answers on the views' own values, nan and signed zeros included.
    rng = np.random.default_rng(29)
    ops = (operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge)
    for n in (1, 2, 63, 64, 65, 130):
        for dtype in ("float32", "float64", "int8", "int32"):
            a = rng.integers(-3, 4, (n, n)).astype(np.float64)
            b = rng.integers(-3, 4, (n, n)).astype(np.float64)
            if dtype.startswith("float") and n > 2:
                a[0, 2], b[1, 2], a[0, 1], b[0, 1] = np.nan, np.nan, -0.0, 0.0
            K, L = pc.AntiSymmetricMatrix(n, dtype=dtype), pc.AntiSymmetricMatrix(n, dtype=dtype)
            pc._native._debug_fill(K, a.astype(np.complex128))
            pc._native._debug_fill(L, b.astype(np.complex128))
            pairs = [(K, L), (K, K)]
            if dtype.startswith("float"):
                pairs += [(K * 2.5, L * 2.5), (K.T, L), (K * -0.5, L.T * 3)]
            for x, y in pairs:
                vx, vy = to_np(x), to_np(y)
                for op in ops:
                    got = to_np(op(x, y))
                    np.testing.assert_array_equal(got, op(vx, vy), err_msg=f"{n} {dtype} {op}")
            for dt in (dtype, "complex64", "bool"):
                xs = rng.integers(-2, 3, (n, n + 3))
                ys = rng.integers(-2, 3, (n, n + 3))
                X, Y = pc.matrix(xs.astype(dt)), pc.matrix(ys.astype(dt))
                for x, y in ((X.T, Y.T), (X.T * 2, Y.T), (X.T, X.T)):
                    vx, vy = to_np(x), to_np(y)
                    for op in ops:
                        got = op(x, y)
                        np.testing.assert_array_equal(to_np(got), op(vx, vy), err_msg=f"{n} {dt} .T {op}")


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex_views_and_scalar_compares_match_numpy(dtype):
    # Windows timing run: the view rule was a call per element under MSVC (complex diagonals and
    # traces under a factor or conjugation), a transposed complex matrix against a scalar was
    # written out transposed first, and a complex diagonal or identity against a scalar was
    # compared dense. Values against NumPy for each of those paths.
    rng = np.random.default_rng(29)
    n = 37
    z = (rng.integers(-2, 3, (n, n)) + 1j * rng.integers(-2, 3, (n, n))).astype(dtype)
    Z = pc.matrix(z)
    views = [(Z, z), (Z.T, z.T), (Z.conj(), z.conj()), (2.5 * Z, dtype(2.5) * z), (-Z, -z),
             ((1 - 2j) * Z.conj(), dtype(1 - 2j) * z.conj())]
    for X, x in views:
        np.testing.assert_array_equal(to_np(pc.diagonal(X)), np.diagonal(x))
        np.testing.assert_allclose(complex(pc.trace(X)), np.trace(x), rtol=1e-6)
    ops = [operator.ge, operator.gt, operator.le, operator.lt, operator.eq, operator.ne]
    for k in (0.5, -1, 0, 1 + 1j, -2j, 1):
        for op in ops:
            for X, x in views[:3]:
                np.testing.assert_array_equal(to_np(op(X, k)), op(x, k), err_msg=f"{op.__name__} {k}")
            np.testing.assert_array_equal(to_np(op(k, Z.T)), op(k, z.T), err_msg=f"r{op.__name__} {k}")
    d = (rng.integers(-2, 3, n) + 1j * rng.integers(-2, 3, n)).astype(dtype)
    D = pc.DiagonalMatrix(n, dtype=dtype)
    for i in range(n):
        D[i, i] = d[i].item()
    dd = np.diag(d)
    for k in (0.5, -1, 0, 1 + 1j, -2j, 1):
        for op in ops:
            for X, x in ((D, dd), (D.conj(), dd.conj()), (D.T, dd.T), (2.5 * D, dtype(2.5) * dd)):
                np.testing.assert_array_equal(to_np(op(X, k)), op(x, k), err_msg=f"diagonal {op.__name__} {k}")
    eye, e = pc.IdentityMatrix(n, dtype=dtype), np.eye(n, dtype=dtype)
    for k in (0.5, 1, 1j, 0):
        for op in ops:
            np.testing.assert_array_equal(to_np(op(eye, k)), op(e, k), err_msg=f"identity {op.__name__} {k}")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_scaled_float_operands_compare_from_stored_values(dtype):
    # Two operands of one float dtype under real factors (2.5 * T == 2.5 * U of triangles) were
    # read through the wide tiles (float32 at n = 1024: 0.73 ms, NumPy 0.28): their stored values
    # are read in bulk and the view rule applied per element. Every operator, class pair and
    # factor pair against NumPy, with nan, infinities and signed zeros among the values; under an
    # infinite factor (structural zeros stay 0) against the engine's own exported values.
    rng = np.random.default_rng(37)
    n = 70

    def values():
        a = rng.integers(-3, 4, (n, n)).astype(dtype)
        a[rng.integers(0, n, 6), rng.integers(0, n, 6)] = [np.nan, np.inf, -np.inf, -0.0, 0.0, 1.5]
        return a

    def packed(cls, ref, **kwargs):
        m = cls(n, dtype=dtype, **kwargs)
        for i, j in zip(*np.nonzero(np.triu(ref))):
            m[int(i), int(j)] = ref[i, j].item()
        return m, ref

    u, v, w = np.triu(values()), np.triu(values(), 1), np.triu(values())
    d = values()
    with np.errstate(invalid="ignore"):
        operands = [packed(pc.TriangularMatrix, u, has_diagonal=True),
                    packed(pc.TriangularMatrix, v, has_diagonal=False),
                    packed(pc.SymmetricMatrix, w + np.triu(w, 1).T), packed(pc.AntiSymmetricMatrix, v - v.T),
                    (pc.matrix(d), d), (pc.matrix(d).T, d.T)]
    ops = [operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge]
    with np.errstate(invalid="ignore"):
        for fa, fb in ((2.5, 2.5), (2.5, 1.0), (1.0, -1.5), (-1.5, 2.5)):
            for X, x in operands:
                for Y, y in operands:
                    for op in ops:
                        name = f"{op.__name__} {fa} {fb} {type(X).__name__} {type(Y).__name__}"
                        np.testing.assert_array_equal(to_np(op(fa * X, fb * Y)), op(dtype(fa) * x, dtype(fb) * y),
                                                      err_msg=name)
        inf = float("inf")
        for X, _ in operands[:4]:
            for Y, _ in operands[:2]:
                for op in ops:
                    np.testing.assert_array_equal(to_np(op(inf * X, 2.5 * Y)), op(to_np(inf * X), to_np(2.5 * Y)),
                                                  err_msg=f"inf {op.__name__} {type(X).__name__}")


def test_every_comparison_operator_through_every_row_kernel():
    # The comparison kernels are compiled once per kind of right-hand side, the operator only in
    # their row functions, picked by the runtime operator (they were compiled once per operator:
    # 18 units). The atlas checks ==, < and >= against a scalar; here all six operators go
    # through each kernel (named by its trace) for pairs and scalars, plain and viewed, sizes
    # around the 64-bit words, against NumPy on the operands' own values.
    rng = np.random.default_rng(41)
    ops = (operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge)
    seen = set()

    def check(x, y, what):
        vx = to_np(x) if not np.isscalar(x) else x
        vy = to_np(y) if not np.isscalar(y) else y
        for op in ops:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                native._debug_kernel_log_start()
                got = to_np(op(x, y))
                seen.update(native._debug_kernel_log_stop())
                want = op(vx, vy)
            np.testing.assert_array_equal(got, want, err_msg=f"{what} {op.__name__}")

    def filled(cls, n, dtype, lo=-3, hi=4):
        m = cls(n, dtype=dtype)
        native._debug_fill(m, rng.integers(lo, hi, (n, n)).astype(np.complex128))
        return m

    for n in (3, 64, 67, 130):
        for dtype in ("int8", "int32", "int64", "float32", "float64"):
            fl = dtype.startswith("float")
            a = rng.integers(-3, 4, (n, n + 2)).astype(dtype)
            b = rng.integers(-3, 4, (n, n + 2)).astype(dtype)
            if fl:
                a[0, 1], b[1, 1], a[0, 0], b[0, 0] = np.nan, np.nan, -0.0, 0.0
            A, B = pc.matrix(a), pc.matrix(b)
            scalars = [0, 2, -1, 1000, 2.5, float("nan"), 1 + 0j, 2**40]
            # Dense: in place, viewed, tiles (a transpose against a plain operand), broadcast rows.
            check(A, B, f"dense {dtype} {n}")
            check(A, pc.matrix(b[:1]), f"dense row {dtype} {n}")
            check(A, pc.matrix(b[:, :1]), f"dense column {dtype} {n}")
            check(A * 2, B * 3, f"dense scaled {dtype} {n}")
            check(pc.matrix(a[:, :n]).T, pc.matrix(b[:, :n]), f"dense T {dtype} {n}")
            check(A, pc.matrix(b.astype("complex64")), f"dense mixed {dtype} {n}")
            for k in scalars:
                check(A, k, f"dense {dtype} {n} k={k}")
                check(A * 2, k, f"dense scaled {dtype} {n} k={k}")
                check(A.T, k, f"dense T {dtype} {n} k={k}")
            # The symmetric family: pairs and scalars from the stored rows.
            for cls in (pc.SymmetricMatrix, pc.AntiSymmetricMatrix):
                S, U = filled(cls, n, dtype), filled(cls, n, dtype)
                check(S, U, f"{cls.__name__} {dtype} {n}")
                if fl:
                    check(S * 2.5, U * -0.5, f"{cls.__name__} scaled {dtype} {n}")
                for k in scalars:
                    check(S, k, f"{cls.__name__} {dtype} {n} k={k}")
                    check(S * 2, k, f"{cls.__name__} scaled {dtype} {n} k={k}")
                    check(S.T, k, f"{cls.__name__} T {dtype} {n} k={k}")
            # Triangles and diagonals: a structured result, or the dense fill.
            T1, T2 = filled(pc.TriangularMatrix, n, dtype), filled(pc.TriangularMatrix, n, dtype)
            D1, D2 = filled(pc.DiagonalMatrix, n, dtype), filled(pc.DiagonalMatrix, n, dtype)
            check(T1, T2, f"triangles {dtype} {n}")
            check(D1, D2, f"diagonals {dtype} {n}")
            for k in scalars:
                check(T1, k, f"triangle {dtype} {n} k={k}")
                check(T1 * 2, k, f"triangle scaled {dtype} {n} k={k}")
                check(D1, k, f"diagonal {dtype} {n} k={k}")
        # Complex operands: the view rule per element, and the general kernel.
        for dtype in ("complex64", "complex128"):
            z = (rng.integers(-2, 3, (n, n)) + 1j * rng.integers(-2, 3, (n, n))).astype(dtype)
            w = (rng.integers(-2, 3, (n, n)) + 1j * rng.integers(-2, 3, (n, n))).astype(dtype)
            Z, W = pc.matrix(z), pc.matrix(w)
            check(Z, W, f"complex {dtype} {n}")
            check(Z.conj(), W * 2, f"complex views {dtype} {n}")
            check(Z, pc.matrix(w.real.astype("int32")), f"complex with int {dtype} {n}")
            for k in (0, 1 - 1j, 2.5):
                check(Z, k, f"complex {dtype} {n} k={k}")
        # Bits: dense bool pairs and scalars, causal triangles, closures over them.
        p, q = rng.random((n, n + 2)) < 0.5, rng.random((n, n + 2)) < 0.5
        check(pc.matrix(p), pc.matrix(q), f"bool {n}")
        C, E = pc.causal_matrix(n, populate=True, seed=3), pc.causal_matrix(n, populate=True, seed=4)
        check(C, E, f"causal {n}")
        check(C.T, E.T, f"causal T {n}")
        check(C + C.T, E + E.T, f"closures {n}")
        for k in (0, 1, 2, 0.5, -1):
            check(pc.matrix(p), k, f"bool {n} k={k}")
            check(C, k, f"causal {n} k={k}")
            check((C + C.T) * 2.5, k, f"closure {n} k={k}")
            check(C - C.T, k, f"antisymmetric closure {n} k={k}")
    wanted = {"zip.eq", "zip.ne", "zip.lt", "zip.le", "zip.gt", "zip.ge"}
    assert wanted <= seen, sorted(wanted - seen)


@pytest.mark.parametrize("cols", [1, 7, 63, 64, 65, 129, 511, 512, 513, 600])
def test_bit_matrix_padding_stays_zero_after_not_and_fill(cols):
    # A bit row is padded to 64 bytes. ~A and fill(True) cleared the padding only in the row's
    # last word, so every earlier padding bit was set, and a kernel that counts whole words
    # counted them: (~A) @ (~A).T of a 2 x 7 matrix of zeros was 455 where 7 is right.
    rng = np.random.default_rng(cols)
    z = rng.random((5, cols)) < 0.4
    n = ~pc.matrix(z)
    ref = (~z).astype(np.int64)
    assert np.array_equal(to_np(n @ n.T).astype(np.int64), ref @ ref.T)
    assert np.array_equal(to_np(n.T @ n).astype(np.int64), ref.T @ ref)
    assert int(pc.sum(n)) == int(ref.sum())
    for name, np_fn in (("bitwise_nand", lambda a, b: ~(a & b)), ("bitwise_nor", lambda a, b: ~(a | b)),
                        ("bitwise_xnor", lambda a, b: ~(a ^ b))):
        m = getattr(pc, name)(pc.matrix(z), pc.matrix(z.copy()))
        r = np_fn(z, z).astype(np.int64)
        assert np.array_equal(to_np(m @ m.T).astype(np.int64), r @ r.T), name
    ones = pc.ones((5, cols), dtype="bool")
    assert np.array_equal(to_np(ones @ ones.T).astype(np.int64), np.full((5, 5), cols))
    full = pc.matrix(z)
    full.fill(True)
    assert np.array_equal(to_np(full @ full.T).astype(np.int64), np.full((5, 5), cols))


def test_not_of_a_causal_matrix_times_its_transpose():
    cs = pc.spacetime.MinkowskiDiamond(2).sprinkle(300, seed=4)
    c = to_np(cs.C).astype(bool)
    n = ~cs.C
    ref = (~c).astype(np.int64)
    assert np.array_equal(to_np(n @ n.T).astype(np.int64), ref @ ref.T)


def test_block_integer_results_do_not_wrap():
    # A block result's dtype was resolved from the operands' dtypes before evaluation and the
    # result was exported and cast as an operand in it, while the engine widens an integer
    # result by its values (DType System §5.1): int8 blocks of 100 exported B + B as -56, B * 3
    # as 44, B @ B as 64; -U of uint8 200 as 56; the 9th power of a block chain(100) was wrong
    # in its elements too (the 8th, evaluated in int64, went into the next product as int32).
    b = pc.matrix(np.full((2, 2), 100, np.int8))
    B = pc.matrix(((b, b), (b, b)))
    for got, want in ((B + B, 200), (B * B, 10000), (B * 3, 300), (B @ B, 40000), (-(B + B), -200)):
        out = to_np(got)
        assert (out == want).all() and got[3, 3] == want
        assert out.dtype == np.dtype(got.dtype)  # evaluated: the grid reports its blocks' dtype
    U = pc.matrix(((pc.matrix(np.full((2, 2), 200, np.uint8)),),))
    assert (to_np(-U) == -200).all() and (to_np(U + U) == 400).all()
    c = np.triu(np.ones((100, 100), bool), 1)
    BC = pc.matrix(((pc.causal_matrix(c),),))
    X = BC
    for _ in range(8):
        X = X @ BC
    want = np.linalg.matrix_power(c.astype(np.int64), 9)  # largest entry 157,366,449,604
    assert np.array_equal(to_np(X), want) and X[0, 99] == want[0, 99]
    # Float leaves are still cast to the grid's dtype: a float32 leaf beside an int32 one (a
    # float64 grid) computes in float64 (skipping that cast made the result float32: 2**31 + 2
    # exported as 2**31).
    f, i = np.ones((2, 2), np.float32), np.full((2, 2), 2**30 + 1, np.int32)
    F = pc.matrix(((pc.matrix(f), pc.matrix(i)),))
    assert np.array_equal(to_np(F + F), 2 * np.hstack([f.astype(np.float64), i.astype(np.float64)]))


def test_written_lazy_views_of_a_causal_matrix_compare_and_combine():
    # A write into a lazy view over causal bits (K = 3 * C; K[0, 1] = 5) makes it a packed copy;
    # the tile reader still called it bulk-readable by its class, so comparisons, any / all(axis)
    # and bitwise operations with it raised "a bulk-readable operand could not be read".
    C = pc.causal_matrix(np.triu(np.ones((4, 4), bool), 1))
    for make in (lambda: 3 * C, lambda: 2.5 * C, lambda: C + C.T, lambda: C - C.T,
                 lambda: C + pc.identity(4, dtype="int8")):
        K = make()
        K[0, 1] = 5
        a = to_np(K)
        assert to_np(K < 4).tolist() == (a < 4).tolist()
        assert to_np(K == 3).tolist() == (a == 3).tolist()
        assert to_np(K.any(axis=0)).tolist() == a.any(axis=0).tolist()
        assert to_np(K.all(axis=1)).tolist() == a.all(axis=1).tolist()
        if a.dtype.kind == "i":
            assert to_np(K | 1).tolist() == (a | 1).tolist()
            assert to_np(K & K).tolist() == (a & a).tolist()


def test_a_seed_with_a_matrix_is_not_dropped():
    # CausalSet(matrix=C3, seed=5) dropped the seed (.seed None, no coordinates) without a word.
    C3 = pc.causal_matrix(np.triu(np.ones((3, 3), bool), 1))
    # A set made from a matrix takes no seed (a seed belongs to spacetime.sprinkle).
    with pytest.raises(TypeError, match="seed"):
        pc.CausalSet(matrix=C3, seed=5)


def test_booleans_are_not_elements():
    # past(True) was past(1): a bool passed operator.index.
    c = pc.spacetime.MinkowskiDiamond(2).sprinkle(10, seed=3)
    for call in (lambda: c.past(True), lambda: c.future(np.False_), lambda: c.is_chain([True, 2])):
        with pytest.raises(TypeError, match="integer index"):
            call()


def test_past_and_future_are_not_held_to_the_export_ceiling():
    # Under set_export_max_bytes(10), past(5) of a 40-element set raised MemoryError advising
    # "pass allow_huge=True via pycauset.to_numpy(...)", which past cannot take. A row or column is
    # O(n), as layers() and longest_chain(), which never were.
    c = pc.spacetime.MinkowskiDiamond(2).sprinkle(40, seed=1)
    C = to_np(c.C)
    pc.set_export_max_bytes(10)
    try:
        np.testing.assert_array_equal(c.past(5), np.flatnonzero(C[:, 5]))
        np.testing.assert_array_equal(c.future(5), np.flatnonzero(C[5, :]))
        np.testing.assert_array_equal(c.interval(0, 39), np.intersect1d(np.flatnonzero(C[0]), np.flatnonzero(C[:, 39])))
    finally:
        pc.set_export_max_bytes(None)


def test_a_float16_matrix_times_a_float64_scalar_is_not_rounded_to_float16():
    # float16 with a wider float widens as NumPy (float64): its value is the float64 product,
    # whether it is computed now or read through a view of the float16 storage.
    a = np.array([[1.1, 2.2], [3.3, 0.5]], np.float16)
    want = a.astype(np.float64) * np.float64(1.3)
    M = pc.matrix(a) * np.float64(1.3)
    assert M.dtype == "float64"
    np.testing.assert_array_equal(to_np(M), want)
    assert [[float(M[i, j]) for j in range(2)] for i in range(2)] == want.tolist()
    assert float(M.max()) == want.max()


def test_a_refused_vector_write_changes_nothing():
    # The loop stopped at the value that did not convert, with the earlier ones written.
    v = pc.vector(np.zeros(4, np.int8))
    with pytest.raises(OverflowError):
        v[:] = [1, 2, 300, 4]
    assert np.array_equal(np.asarray(v), np.zeros(4))
    w = pc.vector(np.zeros(4, np.int32))
    with pytest.raises(OverflowError):  # a list converts element by element (an array casts as NumPy's astype)
        w[:] = [1.5, 2, np.inf, 4]
    assert np.array_equal(np.asarray(w), np.zeros(4))
    u = pc.vector(np.arange(4, dtype=np.int32)) * 2
    with pytest.raises(OverflowError):
        u[[0, 1, 2]] = [7, 8, 2**40]
    assert np.array_equal(np.asarray(u), [0, 2, 4, 6])


def test_zero_length_matrix_vector_products_print_nothing(capfd):
    # A gemv with leading dimension 0 made OpenBLAS print "On entry to DGEMV parameter
    # number 6 had an illegal value" (zero-length axis sums and products).
    for dt in ("float64", "float32", "complex128"):
        Z = pc.matrix(np.zeros((0, 0)), dtype=dt)
        assert np.asarray(Z.sum(axis=0)).shape == (0,)
        assert np.asarray(pc.vector(np.zeros(0), dtype=dt) @ Z).shape == (0,)
        assert np.asarray(Z @ pc.vector(np.zeros(0), dtype=dt)).shape == (0,)
        R = pc.matrix(np.zeros((3, 0)), dtype=dt)
        np.testing.assert_array_equal(np.asarray(R @ pc.vector(np.zeros(0), dtype=dt)), np.zeros(3))
        np.testing.assert_array_equal(np.asarray(R.sum(axis=1)), np.zeros(3))
    out, err = capfd.readouterr()
    assert "illegal value" not in out + err and "On entry" not in out + err


def test_tester_g_symmetry_with_nan_bitwise_uint64_and_vector_matrix_shapes():
    # A nan mirrored by a nan is symmetric (NumPy's array_equal(equal_nan=True)).
    nan = np.nan
    for a in (np.array([[nan, 2.0], [2.0, 1.0]]), np.array([[1.0, nan], [nan, 1.0]])):
        np.testing.assert_array_equal(np.asarray(pc.symmetric(a)), a)
    np.testing.assert_array_equal(np.asarray(pc.hermitian(np.array([[1.0, nan], [nan, 1.0]], complex))),
                                  np.array([[1.0, nan], [nan, 1.0]], complex))
    np.testing.assert_array_equal(np.asarray(pc.antisymmetric(np.array([[0.0, nan], [nan, 0.0]]))),
                                  np.array([[0.0, nan], [nan, 0.0]]))
    with pytest.raises(ValueError):
        pc.symmetric(np.array([[1.0, nan], [2.0, 1.0]]))
    # int64 with uint64 on the broadcast and scalar routes is NumPy's TypeError.
    M = pc.matrix(np.array([[1, 2]], np.int64))
    for other in (np.uint64(3), pc.matrix(np.array([[1]], np.uint64)), pc.matrix(np.array([[1, 2]], np.uint64))):
        with pytest.raises(TypeError, match="no common integer dtype"):
            M & other
    with pytest.raises(TypeError):
        pc.matrix(np.array([[1, 2], [3, 4]], np.int16)) & pc.vector(np.array([1, 2], np.uint64))
    # V & M with a one-row M is (1, n), as v + M and NumPy.
    v = pc.vector(np.array([3, 1], np.int64))
    for r in (v & M, v | M, v ^ M, pc.bitwise_nand(v, M), M & v):
        assert r.shape == (1, 2)
    np.testing.assert_array_equal(np.asarray(v & M), np.array([3, 1]) & np.array([[1, 2]]))
    assert (v & v).shape == (2,)


@pytest.mark.parametrize("dt", ["float16", "float32", "complex_float16", "complex_float32"])
def test_a_scaled_single_precision_view_does_not_derive_from_the_cached_unscaled_answer(dt):
    # Det / eigvals / inv of 2.5 * D were derived in double from D's cached answers
    # once those existed; the view's values are rounded to the storage's precision, so the answer
    # depended on what had been computed before.
    d = np.array([3.371, 1.13])
    fresh = pc.diag(pc.vector(d, dtype=dt))
    want = (pc.det(2.5 * fresh), np.asarray(pc.eigvals(2.5 * fresh)), np.asarray(pc.inv(2.5 * fresh)))
    D = pc.diag(pc.vector(d, dtype=dt))
    pc.eigvals(D), pc.det(D), pc.inv(D)
    got = (pc.det(2.5 * D), np.asarray(pc.eigvals(2.5 * D)), np.asarray(pc.inv(2.5 * D)))
    assert got[0] == want[0]
    np.testing.assert_array_equal(got[1], want[1])
    np.testing.assert_array_equal(got[2], want[2])
    assert pc.det(-D) == pc.det(D)  # a negation still derives (exact)


def test_tester_h_argument_errors_are_numpys_not_the_bindings():
    """Solve / lstsq with a vector, eigen counts that are not integers or
    past a C int, sizes past 2**63, a bool byte ceiling and a bad max_points gave pybind11's
    "incompatible function arguments" or were taken as 1."""
    from pycauset import vis

    import pytest
    s = pc.matrix(np.triu(np.ones((4, 4)), 1) - np.tril(np.ones((4, 4)), -1))
    v = pc.vector([1.0, 2.0])
    for f in (pc.solve, pc.lstsq):
        with pytest.raises(np.linalg.LinAlgError, match="1-dimensional"):
            f(v, v)
    with pytest.raises(np.linalg.LinAlgError, match="1-dimensional"):
        pc.solve([], [1.0])
    for k in (None, "x", 1.5, True):
        for f in (pc.eig_skew, pc.eigvals_skew, pc.eigvals_arnoldi):
            with pytest.raises(TypeError, match="integer"):
                f(s, k)
    assert pc.eig_skew(s, 2**70)[0].size == 4 and pc.eigvals_skew(s, 2**70).size == 4
    with pytest.raises(ValueError, match="exceeds"):
        pc.eigvals_arnoldi(s, 2**70)
    for f in (lambda: pc.zeros(2**70), lambda: pc.ones((2, 2**70)), lambda: pc.empty(2**70),
              lambda: pc.identity(2**70), lambda: pc.identity([2, 2**70]), lambda: pc.causal_matrix(2**70)):
        with pytest.raises(ValueError, match="Maximum allowed dimension"):
            f()
    with pytest.raises(TypeError):
        pc.set_export_max_bytes(True)
    with pytest.raises(ValueError):
        vis._subset(10, -1, False, "plot_hasse")
    with pytest.raises(TypeError):
        vis._subset(10, 2.5, False, "plot_hasse")
    assert vis._subset(10, 20, False, "plot_hasse") == (None, "")


def test_a_list_operand_is_an_array_for_every_operator():
    # `v == [1, 2, 3]` was Python's identity test (False), then a TypeError (catalog 170), while
    # `M // [1, 2]` took the list as NumPy does. One operand front (operand.hpp): a list or tuple
    # is np.asarray's array for every operator, as in NumPy.
    v, M = pc.vector([1.0, 2.0, 3.0]), pc.matrix(np.array([[1, 2], [3, 4]]))
    v_np, M_np = np.array([1.0, 2.0, 3.0]), np.array([[1, 2], [3, 4]])
    cases = [(lambda a: a == [1.0, 2.0, 3.0], v, v_np), (lambda a: a != (1.0, 2.0, 3.0), v, v_np),
             (lambda a: a == [[1, 2], [3, 4]], M, M_np), (lambda a: [1.0, 5.0, 3.0] == a, v, v_np),
             (lambda a: a < [[1, 2], [3, 5]], M, M_np), (lambda a: a + [1, 2], M, M_np),
             (lambda a: [10, 20] - a, M, M_np), (lambda a: a * (2, 3), M, M_np), (lambda a: a / [[1], [2]], M, M_np),
             (lambda a: a & [1, 0], M, M_np), (lambda a: a // [1, 2], M, M_np),
             (lambda a: a + [1.0, 2.0, 3.0], v, v_np)]
    for f, a, a_np in cases:
        got, want = np.asarray(f(a)), f(a_np)
        assert got.dtype == want.dtype and got.shape == want.shape, (got, want)
        np.testing.assert_array_equal(got, want)
    with pytest.raises(ValueError):
        M + [1, 2, 3]  # shapes that do not broadcast, as NumPy's


def test_a_vector_takes_a_list_for_matmul_and_dot_as_a_matrix_does():
    # M @ [list] worked while v @ [list], [list] @ v, the tuple forms and v.dot(list) raised
    # TypeError for every dtype: the vector's @ had its own overload ladder. One front.
    for dt in ("int32", "int64", "float32", "float64", "complex128"):
        v_np = np.array([1, 2, 3], dtype=dt)
        v = pc.vector(v_np)
        cases = [(lambda a: a @ [1, 0, 2], v), (lambda a: [1, 0, 2] @ a, v), (lambda a: a @ (1, 0, 2), v),
                 (lambda a: (1, 0, 2) @ a, v), (lambda a: a.dot([1, 0, 2]), v),
                 (lambda a: a @ [[1, 0], [0, 1], [2, 2]], v), (lambda a: [[1, 0, 2], [0, 1, 1]] @ a, v)]
        for f, a in cases:
            got, want = f(a), f(v_np)
            got = np.asarray(got) if isinstance(got, (pc.MatrixBase, pc.VectorBase)) else np.asarray(got)
            assert got.shape == np.shape(want), (dt, got, want)
            np.testing.assert_array_equal(got, want)
    with pytest.raises(TypeError):
        pc.vector([1.0, 2.0]).dot(None)
    with pytest.raises(TypeError):
        pc.vector([1.0, 2.0]) @ 2.0  # a scalar is not an operand of @, as NumPy's


def test_a_view_whose_values_overflow_does_not_derive_from_the_cached_unscaled_answer():
    # With sum(A) = 0 cached, sum(1e308 * A) (values inf, -inf) answered 0 (NumPy on
    # the values: nan); slogdet, rank, norm 2 and inv likewise, and 5e-324 * A (subnormal values).
    def run(f, x):
        try:
            r = f(x)
        except Exception as e:  # noqa: BLE001 - the fresh call's error is the answer to match
            return type(e).__name__
        r = np.asarray(r) if isinstance(r, (pc.MatrixBase, pc.VectorBase)) else np.asarray(r, dtype=complex)
        return repr(np.round(r.astype(complex), 9).tolist())  # (nan == nan is False)

    def upper(a):
        T = pc.TriangularMatrix(2, dtype="float64", has_diagonal=True)
        for i, j in ((0, 0), (0, 1), (1, 1)):
            T[i, j] = a[i][j]
        return T

    fs = (pc.sum, pc.trace, pc.slogdet, pc.matrix_rank, lambda x: pc.norm(x, 2), pc.inv, pc.svdvals, pc.det)
    makers = (pc.matrix, lambda a: pc.matrix(np.asarray(a, complex)),
              lambda a: pc.hermitian(np.asarray(a) + np.asarray(a).T),
              lambda a: pc.diag(np.diag(a)), upper)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for a in ([[3.0, 2.0], [0.0, -5.0]], [[0.3, 0.7], [0.2, 0.9]]):
            for make in makers:
                for k in (1e308, 5e-324, 1e308j, 1e-310):
                    for f in fs:
                        if isinstance(k, complex) and make is pc.matrix:
                            continue
                        fresh = run(f, k * make(a))
                        A = make(a)
                        run(f, A)
                        assert run(f, k * A) == fresh, (f, k, a)
                        B = make(a)
                        run(f, k * B)  # the overflowed view's answer must not answer B
                        assert run(f, B) == run(f, make(a)), (f, k, a)


def test_a_python_scalar_in_a_comparison_takes_the_operands_precision_first():
    # NumPy 2 rounds a Python float / int / complex to a float32 / float16 /
    # complex64 operand's precision before comparing (NEP 50); it was compared unrounded.
    a = np.array([0.1, 1.0], np.float32)
    A = pc.vector(a)
    assert np.array_equal(np.asarray(A == 0.1), a == 0.1)
    assert np.array_equal(np.asarray(A > 0.1), a > 0.1)
    assert np.array_equal(np.asarray(0.1 < A), 0.1 < a)
    assert np.asarray(pc.matrix(a.reshape(1, 2)) == 0.1).tolist() == [[True, False]]
    assert np.asarray(pc.vector(np.array([0.0], np.float16)) == 5e-324).tolist() == [True]
    assert np.asarray(pc.vector(np.array([0.1 + 0.2j], np.complex64)) == (0.1 + 0.2j)).tolist() == [True]
    assert np.asarray(pc.vector(np.array([16777216.0], np.float32)) == 16777217).tolist() == [True]
    assert np.asarray(pc.vector(np.array([np.inf], np.float16)) == 2**64 - 1).tolist() == [True]
    # float64 and integer operands: the scalar as it is.
    assert np.asarray(pc.vector(np.array([0.1], np.float32)).astype("float64") == 0.1).tolist() == [False]
    assert np.asarray(pc.vector(np.array([3], np.int32)) == 3.5).tolist() == [False]


def test_two_scaled_float32_symmetric_matrices_compare_their_rounded_values():
    # The symmetric-pair kernel compared double(x) * f, not the float32 value the
    # view holds (S * 1.3 == its own export was False at three of four places).
    S = pc.symmetric(np.array([[0.1, 0.2], [0.2, 0.3]], np.float32))
    V = S * 1.3
    X = pc.symmetric(np.asarray(V))
    assert np.asarray(X == V).all() and np.asarray(V == X).all()
    assert not np.asarray(X != V).any()
    W = pc.symmetric(np.array([[-3.0, -1.0], [-1.0, 2.0]], np.float32)) * 1e-300
    assert np.asarray(pc.symmetric(np.zeros((2, 2), np.int8)) == W).all()


def test_a_bit_compare_keeps_its_padding_clear():
    # R1 9(c): a bool matrix compared with a scalar complements its words (B == False); without
    # clearing the last word's padding the suite passed. bits @ bits counts whole words.
    rng = np.random.default_rng(2)
    b = rng.random((5, 70)) < 0.3
    for f in (lambda m: m == False, lambda m: m != True, lambda m: m < 1, lambda m: m >= 0):  # noqa: E712
        got, want = f(pc.matrix(b)), f(b)
        assert np.array_equal(np.asarray(got), want)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", pc.PyCausetDTypeWarning)
            gram = np.asarray(got @ got.T)
        assert np.array_equal(gram, want.astype(np.int64) @ want.T.astype(np.int64))


def test_a_closure_compared_with_an_integer_past_two_to_the_53_is_numpys():
    # NumPy compares a float64 array with an int64 scalar in float64 (10**16 + 1 is 1e16 there);
    # the closure's word kernel and the general one give that, on both sides of the value.
    C = pc.causal_matrix(130, populate=True, seed=1)
    c = np.asarray(pc.to_numpy(C)).astype(float)
    for x, xn in ((1e16 * (C - C.T), 1e16 * (c - c.T)), ((C + C.T) * 1e16, 1e16 * (c + c.T))):
        for k in (np.int64(10**16 + 1), np.int64(-(10**16) - 1), np.int64(10**16), np.int64(2**60 + 1)):
            for op in (operator.lt, operator.le, operator.eq, operator.gt, operator.ne):
                assert np.array_equal(np.asarray(op(x, k)), op(xn, k)), (op, k)


def test_products_of_scaled_rectangular_identities_do_not_recurse():
    # (s I) @ J moved s onto J, which made it a scaled rectangular identity in turn: the product
    # called itself until the stack ran out and the process died. Two identities give
    # the plain product times both factors; every place but the first k diagonal ones is a
    # structural zero (0 under an infinite factor).
    I32, I24 = pc.identity((3, 2)), pc.identity((2, 4))
    for A, B in ((2 * I32, I24), (-I32, I24), (I32, 2 * I24), (2.5 * I32, 3 * I24),
                 (2 * pc.identity((3, 2), dtype="float16"), I24)):
        np.testing.assert_array_equal(to_np(A @ B), to_np(A) @ to_np(B))
    with np.errstate(all="ignore"):
        np.testing.assert_array_equal(to_np((np.inf * I32) @ I24), [[np.inf, 0, 0, 0], [0, np.inf, 0, 0], [0, 0, 0, 0]])
    Ai, Bi = 3 * pc.identity((3, 2), dtype="int32"), pc.identity((2, 4), dtype="int32")
    np.testing.assert_array_equal(to_np(Ai @ Bi), to_np(Ai) @ to_np(Bi))
    np.testing.assert_array_equal(to_np((2 * pc.identity(3)) @ pc.identity((3, 4))), 2 * np.eye(3, 4))


def test_a_scaled_rectangular_integer_identity_in_a_matrix_product_does_not_wrap():
    # int8 [[100, 1]] @ (3 * identity((2, 3), int8)) was int8 [[44, 3, 0]]: the
    # scaled operand, widened to int16 by its bounds, was converted back to int8.
    a = np.array([[100, 1]], dtype=np.int8)
    r = pc.matrix(a) @ (pc.identity((2, 3), dtype="int8") * 3)
    assert r.dtype == "int16"
    np.testing.assert_array_equal(to_np(r), [[300, 3, 0]])
    b = np.array([[2**30 - 1, 1]], dtype=np.int32)
    r = pc.matrix(b) @ (pc.identity((2, 3), dtype="int32") * 5)
    np.testing.assert_array_equal(to_np(r), [[5 * (2**30 - 1), 5, 0]])
    c = np.full((3, 2), 100, dtype=np.uint8)
    r = (pc.identity((2, 3), dtype="uint8") * 100) @ pc.matrix(c)
    np.testing.assert_array_equal(to_np(r), np.full((2, 2), 10000))


def test_compute_k_errors_name_what_is_wrong():
    # compute_k of a dense bool matrix said "expects ... dtype bool, got bool". (C & a list was
    # a TypeError called a "comparison"; a list is now an operand: catalog 635.)
    with pytest.raises(TypeError, match="another class"):
        pc.compute_k(pc.matrix(np.zeros((3, 3), bool)), 2.0)
    C = pc.causal_matrix(3)
    assert np.array_equal(np.asarray(C & [[True] * 3] * 3), np.asarray(C) & [[True] * 3] * 3)


def test_comparisons_with_a_numpy_float64_or_complex128_scalar_do_not_round_it():
    # np.float64 and np.complex128 subclass Python's float and complex, and were taken
    # as weak Python scalars: rounded to float16 / float32 / complex64 before comparing (NumPy
    # compares in float64 tester A).
    h = np.array([np.inf, 0.0], dtype=np.float16)
    f = np.array([16777216.0, 0.1], dtype=np.float32)
    c = np.array([0.1 + 0j], dtype=np.complex64)
    cases = [(h, np.float64(1e5), operator.eq), (h, np.float64(1e-8), operator.lt),
             (f, np.float64(16777217.0), operator.ge), (f, np.float64(0.1), operator.eq),
             (c, np.complex128(0.1), operator.eq)]
    for x, k, op in cases:
        for a in (pc.vector(x), pc.matrix(x[None])):
            assert np.asarray(op(a, k)).ravel().tolist() == op(x, k).tolist()
            assert np.asarray(op(k, a)).ravel().tolist() == op(k, x).tolist()
    assert np.asarray(pc.vector(f) == 0.1).tolist() == [False, True]  # a Python float stays weak


def test_an_out_of_range_numpy_integer_is_not_called_a_python_integer():
    """int8 v[[0, 2]] = np.uint16(300) raised "Python integer 300 out of bounds". It
    still raises for every key (Differences from NumPy: NumPy's index-array writes wrap there)."""
    v = pc.vector(np.zeros(3, np.int8))
    for key in (1, slice(0, 2), np.array([0, 2]), [0, 2], np.array([True, False, True])):
        with pytest.raises(OverflowError, match=r"^integer 300 out of bounds"):
            v[key] = np.uint16(300)
    with pytest.raises(OverflowError, match="Python integer 300"):
        v[0] = 300


def test_a_transposed_triangle_compared_with_a_scalar_keeps_its_triangle():
    """U > 0 was a TriangularMatrix but U.T > 0, C.T != 0, (0.5 * C).T > 0 were dense
    (Matrix Guide, Comparisons: a triangular operand keeps its structure where 0 op k is False)."""
    rng = np.random.default_rng(388)
    c = pc.causal_matrix(8, seed=388)
    u = pc._native._pack_as(pc.matrix(np.triu(rng.integers(-2, 3, (8, 8))).astype(np.int16)), "triangular", True)
    for m in (u.T, c.T, (0.5 * c).T):
        for got, want in ((m > 0, np.asarray(m) > 0), (m != 0, np.asarray(m) != 0), (m < 0.5, np.asarray(m) < 0.5)):
            np.testing.assert_array_equal(np.asarray(got), want)
        assert isinstance(m > 0, pc.TriangularMatrix) and isinstance(m != 0, pc.TriangularMatrix)
    assert not isinstance(u.T == 0, pc.TriangularMatrix)


def test_a_diagonal_compared_with_a_scalar_into_a_dense_result_reads_n_values():
    """A complex diagonal against a scalar where the zeros compare True (D != 1, D < 2)
    was written out as n x n complex128 values first (n = 10000: 1.6 GB, 0.5 s)."""
    n = 3000
    d = (np.arange(n) % 5 + 1).astype(np.complex128)
    for D in (pc.diag(pc.vector(d)), pc.diag(pc.vector(d.real)), 2 * pc.identity(n)):
        dv = np.diag(np.asarray(D))
        for r, want in ((D != 1, dv != 1), (D < 2, dv < 2), (D >= 0, dv >= 0)):
            assert pc._debug_last_kernel_trace().startswith("zip.")
            got = np.asarray(r)
            assert got.dtype == bool and got[0, 1] and got[n - 1, 0]
            np.testing.assert_array_equal(np.diag(got), want)


def test_comparison_and_bitwise_broadcast_errors_name_both_shapes():
    """Comparisons said "(cols 4 vs 5)" and bitwise ops
    "(bitwise ops: shapes 4 vs 5)" where + - * / give NumPy's "with shapes (3,4) and (3,5)"."""
    A, B = pc.matrix(np.ones((3, 4))), pc.matrix(np.ones((3, 5)))
    for f in (lambda: A < B, lambda: A == B):
        with pytest.raises(ValueError, match=r"broadcast together with shapes \(3,4\) and \(3,5\)"):
            f()
    Ab, Bb = pc.matrix(np.ones((3, 4), bool)), pc.matrix(np.ones((3, 5), bool))
    with pytest.raises(ValueError, match=r"broadcast together with shapes \(3,4\) and \(3,5\)"):
        Ab & Bb


def test_a_bool_symmetric_matrix_with_a_constant_is_mirrored_without_its_bits_written_out():
    # `~B`, `B ^ True` of a bool symmetric matrix: a 1 x 1 constant is symmetric, so the result is
    # the zip family's mirrored one, as `B & B`'s; B was written out as dense bits first, a second
    # copy of the result past the memory (catalog 599: 3.3 -> 2.5 GB written for a 1 GB result).
    from pycauset._internal.context import native

    rng = np.random.default_rng(8)
    for n in (1, 63, 64, 65, 700):
        a = np.triu(rng.random((n, n)) < 0.5)
        a = a | a.T
        B = native._pack_as(pc.matrix(a), "symmetric", False)
        native._debug_kernel_log_start()
        try:
            C = ~B
            C[0, 0]
        finally:
            log = native._debug_kernel_log_stop()
        assert "bit_words.symmetric" not in log
        for got, ref in ((C, ~a), (B ^ True, ~a), (B | False, a), (B & True, a), (True ^ B, ~a)):
            np.testing.assert_array_equal(pc.to_numpy(got), ref)


def test_an_int_past_float64_still_compares_with_integers_as_numpy():
    # NumPy 2 answers int8 [1] == 10**400 (False); float(10**400) raised OverflowError on every
    # operator once every operand went through one scalar reading (catalog 635). Arithmetic and a
    # float operand still raise, as NumPy's.
    a = np.array([[1, -2]], dtype=np.int8)
    M, v = pc.matrix(a), pc.vector(a[0])
    for k in (10**400, -(10**400)):
        for op in (operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge):
            np.testing.assert_array_equal(to_np(op(M, k)), op(a, k))
            np.testing.assert_array_equal(to_np(op(v, k)), op(a[0], k))
    F = pc.matrix(a.astype(np.float64))
    k = 10**400
    for f in (lambda: F == k, lambda: M + k, lambda: v * k, lambda: M**k, lambda: M & k):
        with pytest.raises(OverflowError):
            f()
