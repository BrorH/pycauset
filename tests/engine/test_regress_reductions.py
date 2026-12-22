"""Regression tests of reductions: sums, extremes, axis reductions, trace."""
from __future__ import annotations

import warnings

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import to_np
from tests.engine._regress import native


# L2a: A ± A^T is stored packed (exactly symmetric / antisymmetric), values unchanged.
@pytest.mark.parametrize("src", ["causal", "float", "int16"])
def test_transpose_pair_sums_are_packed(src, rng):
    if src == "causal":
        m = pc.causal_matrix(12, seed=4)
        a = to_np(m).astype(np.int32)
    elif src == "float":
        a = rng.standard_normal((12, 12))
        m = pc.matrix(a)
    else:
        a = rng.integers(-50, 50, (12, 12)).astype(np.int16)
        m = pc.matrix(a)
    s, d, e = m + m.T, m - m.T, m.T - m
    assert type(s) is pc.SymmetricMatrix and type(d) is pc.AntiSymmetricMatrix and type(e) is pc.AntiSymmetricMatrix
    np.testing.assert_array_equal(to_np(s), a + a.T)
    np.testing.assert_array_equal(to_np(d), a - a.T)
    np.testing.assert_array_equal(to_np(e), a.T - a)


def test_transitive_reduction_rejects_views():
    c = pc.causal_matrix(np.triu(np.ones((4, 4), dtype=bool), 1))
    with pytest.raises(TypeError):
        native._transitive_reduction(c.T)


def test_3_6_C6_integer_conj_sums_exactly():
    """Review 3.6 C-6: integer .conj() / .H views summed and traced in float."""
    a = np.array([[2**60 + 1, 1], [3, 2**60 + 1]], np.int64)
    A = pc.matrix(a)
    for v in (A.conj(), A.H):
        assert pc.sum(v) == int(a.sum()) and isinstance(pc.sum(v), int)
        assert pc.trace(v) == int(np.trace(a))


def test_3_8_C16_setters_validate_before_changing_anything():
    """Review 3.8 C-16: set_export_max_bytes(1.5) / ("10") changed the Python ceiling, then the
    engine raised RuntimeError; -5 was accepted; set_memory_threshold(0.5) set 0 (now set_memory_limit)."""
    from pycauset._internal import export_guard

    before_t, before_e = pc.get_memory_limit(), export_guard.get_max_bytes()
    for bad, exc in ((1.5, TypeError), ("10", TypeError), (-5, ValueError), (2**70, ValueError)):
        with pytest.raises(exc):
            pc.set_export_max_bytes(bad)
        with pytest.raises(exc):
            pc.set_memory_limit(bad)
    with pytest.raises(ValueError):
        pc.set_memory_limit(0)  # (None lifts the limit)
    assert pc.get_memory_limit() == before_t and export_guard.get_max_bytes() == before_e
    assert pc.set_memory_limit(np.int64(1 << 40)) == 1 << 40
    assert pc.get_memory_limit() == 1 << 40
    pc.set_memory_limit(before_t)


@pytest.mark.parametrize("n", [5, 64, 130, 1100])
@pytest.mark.parametrize("dense", [False, True])
def test_6_5_bit_matvec_sums_over_the_packed_bits(n, dense):
    """C @ v, C.T @ v, v @ C and v @ C.T of a bit matrix (causal triangular or dense) sum v over
    the packed bits for every integer / float result dtype: the bits were converted to an n x n
    matrix of the result dtype first (65x NumPy's float32 gemv at n = 256). Integer
    results are exact, in a wider dtype when the sums do not fit the vector's."""
    rng = np.random.default_rng(n)
    bits = rng.random((n, n)) < 0.4
    if dense:
        C = pc.matrix(bits)
        ref = bits
    else:
        ref = np.triu(bits, 1)
        C = pc.causal_matrix(ref)
    vals = rng.integers(-50, 50, n)
    for dt in ("bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "float32", "float64"):
        x = np.abs(vals) % 2 if dt == "bool" else (np.abs(vals) if dt.startswith("u") else vals)
        x = x.astype(dt)
        v = pc.vector(x)
        for M, R in ((C, ref), (C.T, ref.T)):
            for left in (False, True):
                pc._debug_clear_kernel_trace()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    r = v @ M if left else M @ v
                assert pc._debug_last_kernel_trace() == "cpu.matvec.bit", (dt, left)
                xf, Rf = x.astype(np.float64), R.astype(np.float64)  # exact here; NumPy's bool @ bool is logical
                expected = xf @ Rf if left else Rf @ xf
                if dt == "bool" or dt.startswith("float"):
                    assert r.dtype == ("int32" if dt == "bool" else dt)
                else:  # an integer result is in the vector's dtype, or wider when the sums need it
                    assert str(r.dtype).lstrip("u").startswith("int")
                    assert np.dtype(str(r.dtype)).itemsize >= np.dtype(dt).itemsize
                np.testing.assert_allclose(np.asarray(r), expected, rtol=1e-6, err_msg=dt)


def test_sum_along_an_axis_as_numpy():
    """NumPy's sum(axis=0 / 1 / -1 / -2) for every structure, view and dtype family: the values
    and NumPy's dtype (int64 / uint64 for integers and bool). A causal matrix's row sums (each
    element's future) come from its bits."""
    rng = np.random.default_rng(0)
    c = pc.causal_matrix(40, seed=1)
    a = to_np(c)
    b = np.triu(np.arange(1, 26).reshape(5, 5) % 3 + 1)
    cases = [(c, a), (c.T, a.T), (c - c.T, a.astype(np.int32) - a.T.astype(np.int32)), (0.5 * c, 0.5 * a),
             (pc._native._pack_as(pc.matrix(b.astype(float)), "triangular", True) * 2, b * 2.0),
             (pc.diag(pc.diagonal(pc.matrix(b, dtype="int16"))), np.diag(np.diag(b)).astype(np.int16))]
    for dt in ("int8", "int32", "uint8", "float32", "float64", "complex128", "bool"):
        x = rng.integers(0, 5, (4, 6)).astype(dt)
        cases.append((pc.matrix(x), x))
    for m, x in cases:
        for axis in (0, 1, -1, -2):
            got, want = to_np(pc.sum(m, axis=axis)), np.sum(x, axis=axis)
            assert got.dtype == want.dtype, (m, axis, got.dtype, want.dtype)
            np.testing.assert_allclose(got, want, rtol=1e-6)
    native._debug_clear_kernel_trace()
    pc.sum(c, axis=1)
    assert native._debug_last_kernel_trace() == "reduce.rows"
    v = pc.vector([1.0, 2.0])
    assert pc.sum(v, axis=0) == 3.0
    with pytest.raises(np.exceptions.AxisError):
        pc.sum(c, axis=2)
    with pytest.raises(TypeError):
        pc.sum(c, axis=1.0)


def test_ndarray_methods_as_numpy():
    """x.sum(axis), x.mean(axis), x.any(), x.all(), x.astype(dtype), x.copy(),
    x.dot(y), x.tolist() on matrices and vectors, each the module function or one engine call.
    Values and dtypes as NumPy's; copy keeps the class and is a new object."""
    rng = np.random.default_rng(0)
    c = pc.causal_matrix(6, seed=1)
    objs = [pc.matrix(rng.integers(-3, 4, (3, 4)).astype(np.int32)), pc.matrix(rng.standard_normal((3, 4))),
            pc.matrix(rng.standard_normal((2, 3)) + 1j), c, c.T * 2, 0.5 * (c - c.T),
            pc.diag(pc.diagonal(pc.matrix(np.diag([1, 2, 3]), dtype="int16"))), pc.IdentityMatrix(3) * 2,
            pc.vector(rng.standard_normal(5)), pc.vector(np.arange(5), dtype="int8") * 3,
            pc.vector(np.array([True, False, True])), pc.UnitVector(4, 1) * 2, pc.matrix(np.zeros((2, 2)))]
    for m in objs:
        a = to_np(m)
        assert m.sum() == pytest.approx(a.sum()) and m.mean() == pytest.approx(a.mean())
        assert m.any() == bool(a.any()) and m.all() == bool(a.all())
        assert m.tolist() == a.tolist()
        if a.ndim == 2:
            np.testing.assert_allclose(to_np(m.sum(axis=0)), a.sum(axis=0))
            np.testing.assert_allclose(to_np(m.mean(axis=1)), a.mean(axis=1))
        for dt, np_dt in (("float32", np.float32), ("bool", bool), ("complex_float64", np.complex128)):
            if np.iscomplexobj(a) and dt != "complex_float64":
                continue
            r = m.astype(dt)
            assert to_np(r).dtype == np_dt
            np.testing.assert_array_equal(to_np(r), a.astype(np_dt))
        k = m.copy()
        assert k is not m and type(k) is type(m) and k.dtype == m.dtype
        np.testing.assert_array_equal(to_np(k), a)
    x = pc.matrix(np.array([[1.7, -2.5]]))
    np.testing.assert_array_equal(to_np(x.astype("int32")), np.array([[1.7, -2.5]]).astype(np.int32))
    m = pc.matrix(np.arange(4.0).reshape(2, 2))
    np.testing.assert_array_equal(to_np(m.dot(m)), np.arange(4.0).reshape(2, 2) @ np.arange(4.0).reshape(2, 2))
    k = m.copy()
    k[0, 0] = 99.0
    assert m[0, 0] == 0.0  # independent


def test_numpy_functions_use_the_methods():
    """np.sum / np.mean / np.any / np.all call the object's method with NumPy's keywords (the
    methods made np.mean(v) raise TypeError on `dtype=None` before they took NumPy's signature)."""
    v = pc.vector([1.0, 2.0, 3.0])
    m = pc.matrix(np.array([[0.0, 1.0], [2.0, 3.0]]))
    a = np.array([[0.0, 1.0], [2.0, 3.0]])
    assert np.mean(v) == 2.0 and np.sum(v) == 6.0 and np.any(v) and not np.all(m)
    assert np.std(v) == pytest.approx(np.std([1.0, 2.0, 3.0]))  # no method: NumPy converts
    for f in (np.sum, np.mean, np.any, np.all):
        for axis in (0, 1):
            np.testing.assert_array_equal(to_np(f(m, axis=axis)), f(a, axis=axis))
    with pytest.raises(TypeError, match="keepdims"):
        np.sum(m, keepdims=True)


def test_max_min_and_value_bounds_as_numpy():
    # One engine reduction for NumPy's max / min, which is also the value
    # bounds. Exact for every dtype (uint64 and int64 beyond 2^53), every structure (implicit
    # zeros count) and view; nan as NumPy; bool as any / all; cached until a write.
    rng = np.random.default_rng(13)
    pack = pc._native._pack_as
    for dt in ("bool", "int8", "int16", "int32", "int64", "uint8", "uint64", "float16", "float32", "float64",
               "complex_float32", "complex_float64"):
        npdt = {"complex_float32": np.complex64, "complex_float64": np.complex128}.get(dt, dt)
        x = rng.integers(-50, 50, (7, 7))
        if dt == "bool":
            x = x > 0
        elif dt.startswith("u"):
            x = np.abs(x) + 1
        x = x.astype(npdt)
        if dt == "int64":
            x[1, 2], x[3, 4] = 2**61 + 1, -(2**61) - 3  # beyond 2^53; x 2 fits int64
        if dt == "uint64":
            x[1, 2] = 2**64 - 5
        if dt.startswith("complex"):
            x = x + 1j * rng.integers(-5, 5, (7, 7)).astype(npdt)
        sym = (x | x.T) if dt == "bool" else x + x.T
        cases = [(pc.matrix(x), x), (pc.matrix(x).T, x.T), (pc.matrix(x)[1:4, 2:7], x[1:4, 2:7]),
                 (pack(pc.matrix(np.triu(x)), "triangular", True), np.triu(x)),
                 (pack(pc.matrix(np.triu(x)), "triangular", True)[1:5, 1:5], np.triu(x)[1:5, 1:5]),
                 (pack(pc.matrix(sym), "symmetric", False), sym),
                 (pc.diag(np.diagonal(x).copy()), np.diag(np.diagonal(x))),
                 (pc.vector(x[0]), x[0])]
        if dt not in ("bool", "uint8", "uint64"):
            cases.append((pc.matrix(x) * 2, x * np.asarray(2).astype(npdt)))  # fits int8: a factor view
            cases.append((-pc.matrix(x), -x))
            anti = x - x.T
            cases.append((pack(pc.matrix(anti), "antisymmetric", False), anti))
        for m, a in cases:
            for f, g in ((pc.max, np.max), (pc.min, np.min)):
                got, want = f(m), g(a)
                assert got == want, (dt, f.__name__, got, want)
                assert type(got) is type(want.item()), (dt, type(got), type(want.item()))
            assert m.max() == np.max(a) and m.min() == np.min(a)
            assert np.max(m) == np.max(a)  # NumPy calls the method
            vb = m.value_bounds
            if dt.startswith("complex"):
                assert vb is None
            else:
                assert vb == (np.min(a).item(), np.max(a).item())
    c = pc.causal_matrix(6, seed=2)
    assert (pc.min(c), pc.max(c)) == (False, True) and c.value_bounds == (False, True)
    assert (pc.min(c + c.T), pc.max(c + c.T)) == (0, 1)
    assert (pc.min(0.5 * (c - c.T)), pc.max(0.5 * (c - c.T))) == (-0.5, 0.5)
    assert (pc.min(pc.identity(3) * -2), pc.max(pc.identity(3) * -2)) == (-2.0, 0.0)
    f = pc.matrix(np.array([[1.0, np.nan], [3.0, -1.0]]))
    assert np.isnan(pc.max(f)) and np.isnan(pc.min(f)) and f.value_bounds is None
    with pytest.raises(ValueError):
        pc.max(pc.matrix(np.zeros((0, 3))))
    assert np.asarray(pc.max(pc.matrix(np.eye(2)), axis=0)).tolist() == [1.0, 1.0]
    # A write drops the cached bounds: the next answer is the new data's.
    m = pc.matrix(np.array([[1, 2], [3, 4]], dtype=np.int32))
    assert m.value_bounds == (1, 4)
    m[0, 0] = -9
    assert m.value_bounds == (-9, 4)
    m[1, 1] = 100
    assert pc.max(m) == 100


@pytest.mark.filterwarnings("ignore::pycauset.PyCausetDTypeWarning")
def test_causal_matrix_sums_combine_the_bits_row_by_row():
    # C + D and C - D of two causal matrices read int64 rows and wrote element by
    # element (100 ms at n = 4000, NumPy 20); each stored row's bits now pick op(0 | 1, 0 | 1).
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(200, seed=1).C
    D = pc.spacetime.MinkowskiDiamond(2).sprinkle(200, seed=2).C
    c, d = to_np(C).astype(np.int64), to_np(D).astype(np.int64)
    for R, want in ((C + D, c + d), (C - D, c - d), (D - C, d - c), (C + C, 2 * c), (2.5 * C + D, 2.5 * c + d)):
        np.testing.assert_array_equal(to_np(R), want)
    assert type(C + D).__name__ == "TriangularMatrix"


@pytest.mark.filterwarnings("ignore::pycauset.PyCausetDTypeWarning")
@pytest.mark.parametrize("dtype", ["int8", "int32", "float64"])
def test_structured_extremes_from_stored_rows_and_closures_packed_first(dtype):
    # Max / min of triangular and symmetric-family matrices went through the row
    # reader (3 ms for a 1024 x 1024 int32 symmetric; every integer op scans them for its dtype),
    # and arithmetic between C + C.T closures read them element by element (7.7 ms, NumPy 0.15).
    # The extremes now come from the stored rows plus the values the class implies (a triangle's
    # zeros, an antisymmetric matrix's mirror); a closure operand is packed first.
    rng = np.random.default_rng(3)
    a = (rng.random((130, 130)) * 200 - 100).astype(dtype)
    for diag in (True, False):
        ref = np.triu(a, 0 if diag else 1)
        M = pc._native._pack_as(pc.matrix(ref), "triangular", diag)
        for X, r in ((M, ref), (M.T, ref.T)):
            assert pc.max(X) == r.max() and pc.min(X) == r.min()
    sym = np.triu(a) + np.triu(a, 1).T
    anti = np.triu(a, 1) - np.triu(a, 1).T
    for st, ref in (("symmetric", sym), ("antisymmetric", anti)):
        M = pc._native._pack_as(pc.matrix(ref), st, False)
        for X, r in ((M, ref), (M.T, ref.T)):
            assert pc.max(X) == r.max() and pc.min(X) == r.min(), st
    if dtype == "int8":  # an antisymmetric int8 cannot hold -128 (its mirror does not exist)
        r = np.zeros((3, 3), np.int8)
        r[0, 1] = r[1, 0] = -128
        with pytest.raises(OverflowError):
            pc._native._pack_as(pc.matrix(r), "antisymmetric", False)
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(130, seed=2).C
    c = to_np(C).astype(np.int64)
    X, Y = C + C.T, C - C.T
    for R, want in ((X + X, 2 * (c + c.T)), (X * Y, (c + c.T) * (c - c.T)), (X - Y, 2 * c.T), (X + 1, c + c.T + 1)):
        np.testing.assert_array_equal(to_np(R), want)


@pytest.mark.filterwarnings("ignore::pycauset.PyCausetDTypeWarning")
def test_closure_pairs_and_closure_extremes_read_the_bits():
    # X op Y for two C +- C.T closures packed (or read element by element) both, and
    # every integer op scanned a closure's extremes through the view (X + Y 10.5 ms at n = 1024,
    # NumPy 0.15). The extremes follow from the cells and C's popcount; a pair of closures maps
    # each stored cell through a four-value table of the two bits.
    import operator as o
    st = pc.spacetime.MinkowskiDiamond(2)
    C1, C2 = st.sprinkle(120, seed=1).C, st.sprinkle(120, seed=2).C
    c1, c2 = to_np(C1).astype(np.int64), to_np(C2).astype(np.int64)
    xs = [(C1 + C1.T, c1 + c1.T), (C1 - C1.T, c1 - c1.T), (3 * (C1 + C1.T), 3 * (c1 + c1.T)),
          (0.5 * (C1 - C1.T), 0.5 * (c1 - c1.T)), ((C1 - C1.T).T, (c1 - c1.T).T)]
    ys = [(C2 + C2.T, c2 + c2.T), (C2 - C2.T, c2 - c2.T), (-2 * (C2 - C2.T), -2 * (c2 - c2.T))]
    for X, x in xs:
        assert pc.max(X) == x.max() and pc.min(X) == x.min()
        for Y, y in ys:
            for f in (o.add, o.sub, o.mul):
                np.testing.assert_array_equal(to_np(f(X, Y)), f(x, y))
    E = pc.causal_matrix(np.zeros((4, 4), bool))
    assert pc.max(E + E.T) == 0 and pc.min(E - E.T) == 0


@pytest.mark.filterwarnings("ignore::pycauset.PyCausetDTypeWarning")
def test_cast_view_extremes_and_symmetric_scalar_ops_with_a_view():
    # A cast view k * C packed one row at a time and had no extremes rule (0.5 * C +
    # 0.5 * D took 7 ms at n = 1024); a scalar op on a symmetric-family matrix carrying a factor
    # or a transpose went through set() on one thread (7 ms). Values unchanged, NumPy's.
    st = pc.spacetime.MinkowskiDiamond(2)
    C, D = st.sprinkle(130, seed=3).C, st.sprinkle(130, seed=4).C
    c, d = to_np(C).astype(np.int64), to_np(D).astype(np.int64)
    I = pc.identity(130)
    for X, x in ((2.5 * C, 2.5 * c), (3 * C, 3 * c), (-2 * C, -2 * c), (C + 2 * I, c + 2 * np.eye(130, dtype=np.int64)),
                 ((0.5 * C).T, 0.5 * c.T)):
        assert pc.max(X) == x.max() and pc.min(X) == x.min()
    np.testing.assert_array_equal(to_np(0.5 * C + 0.5 * D), 0.5 * c + 0.5 * d)
    np.testing.assert_array_equal(to_np(3 * C - 2 * D), 3 * c - 2 * d)
    E = pc.causal_matrix(np.zeros((3, 3), bool))
    assert pc.max(-4 * E) == 0 and pc.min(-4 * E) == 0
    rng = np.random.default_rng(6)
    a = rng.random((90, 90))
    sym = np.triu(a) + np.triu(a, 1).T
    S = pc._native._pack_as(pc.matrix(sym), "symmetric", False)
    k = (np.triu(rng.integers(-50, 50, (90, 90)), 1)).astype(np.int32)
    K = pc._native._pack_as(pc.matrix(k - k.T), "antisymmetric", False)
    kk = (k - k.T).astype(np.int64)
    for R, want in ((2.5 * S + 1, 2.5 * sym + 1), (1 - 2.5 * S, 1 - 2.5 * sym), (-K.T, -kk.T), (K.T * 3, kk.T * 3),
                    (K.T * 1.5, kk.T * 1.5)):
        np.testing.assert_array_equal(to_np(R), want)


@pytest.mark.parametrize("dt", ["complex64", "complex128"])
def test_complex_vector_reductions_and_conjugate_dot_in_parallel(dt):
    # A complex vector (one row) was summed and scanned on one thread
    # (2^20 complex128: sum 4.9 ms, max 8.2, NumPy 0.6 / 2.5), and x.conj() @ y went to the
    # generic product (10.7 ms, NumPy 0.4). Flat chunks in parallel through the view; ?dotc.
    rng = np.random.default_rng(4)
    for shape in ((70000,), (120, 130), (1, 5)):
        a = (rng.integers(-50, 50, shape) + 1j * rng.integers(-50, 50, shape)).astype(dt)
        X = pc.vector(a) if len(shape) == 1 else pc.matrix(a)
        views = [(X, a), (X.conj(), a.conj()), (X * (2 - 1j), a.astype(np.complex128) * (2 - 1j))]
        for V, v in views:
            assert complex(pc.max(V)) == complex(v.max()) and complex(pc.min(V)) == complex(v.min())
            np.testing.assert_allclose(complex(pc.sum(V)), v.sum(), rtol=1e-9)
    x = (rng.random(70000) + 1j * rng.random(70000)).astype(dt)
    y = (rng.random(70000) + 1j * rng.random(70000)).astype(dt)
    X, Y = pc.vector(x), pc.vector(y)
    tol = 1e-5 if dt == "complex64" else 1e-12
    for got, want in ((pc.dot(X.conj(), Y), np.dot(x.conj(), y)), (pc.dot(X, Y.conj()), np.dot(x, y.conj())),
                      (pc.dot(X.conj(), Y.conj()), np.dot(x.conj(), y.conj()))):
        np.testing.assert_allclose(complex(np.asarray(got).ravel()[0]), want, rtol=tol)


@pytest.mark.parametrize("dt", ["int8", "int32", "int64", "uint64", "float32", "float64", "complex128"])
def test_trace_and_diagonal_read_packed_row_starts(dt):
    # The main diagonal of a packed triangle / symmetric-family matrix is each stored
    # row's first value (none when strictly triangular or antisymmetric), read by offset; integer
    # traces sum the typed diagonal reader's values (get() per element: 8-10 us at n = 1024,
    # NumPy 1.4-2.2). Values against NumPy for every view.
    rng = np.random.default_rng(18)
    n = 9
    a = rng.integers(-40, 40, (n, n)).astype(np.float64)
    if dt == "complex128":
        a = a + 1j * rng.integers(-40, 40, (n, n))
    if dt == "uint64":
        a = np.abs(a)
    shapes = {"triangular": (np.triu(a), lambda: pc.TriangularMatrix(n, dtype=dt, has_diagonal=True)),
              "strict_triangular": (np.triu(a, 1), lambda: pc.TriangularMatrix(n, dtype=dt, has_diagonal=False)),
              "symmetric": (np.triu(a) + np.triu(a, 1).T, lambda: pc.SymmetricMatrix(n, dtype=dt))}
    if dt != "uint64":
        shapes["antisymmetric"] = (np.triu(a, 1) - np.triu(a, 1).T, lambda: pc.AntiSymmetricMatrix(n, dtype=dt))
    if dt == "complex128":
        h = np.triu(a) + np.triu(a, 1).conj().T
        np.fill_diagonal(h, np.diag(a).real)
        shapes["hermitian"] = (h, lambda: pc.HermitianMatrix(n, dtype=dt))
    shapes["dense"] = (a, None)
    for name, (ref, make) in shapes.items():
        if make is None:
            m = pc.matrix(ref.astype(dt))
        else:
            m = make()
            pc._native._debug_fill(m, np.asarray(ref, dtype=np.complex128))
        ref = ref.astype(dt)
        views = [(m, ref), (m.T, ref.T), (m * 3, ref * np.asarray(3, dtype=ref.dtype))]
        if dt == "complex128":
            views += [(m.conj(), ref.conj()), (m * (2 - 1j), ref * (2 - 1j))]
        for M, r in views:
            want = np.trace(r)
            got = M.trace()
            assert got == want, (name, got, want)
            np.testing.assert_array_equal(np.asarray(M.diagonal()), np.diagonal(r))


def test_unit_vector_reductions_by_proxy():
    # Sum / min / max / norm of a unit vector are those of the length-2 one-hot vector
    # with its dtype and view (no n-element write-out: 8-16 MB for 2^20 elements). Against NumPy on
    # the exported values, views and special factors included.
    n = 1000
    for dt in ("bool", "int8", "uint16", "int64", "float32", "float64", "complex64", "complex128"):
        views = [lambda u: u]
        if dt not in ("bool",):
            views.append(lambda u: u * 3)
        if dt.startswith("float") or dt.startswith("complex"):
            views += [lambda u: u * -0.0, lambda u: u * -2.5]
        if dt.startswith("complex"):
            views += [lambda u: u.conj(), lambda u: u * (1 - 2j)]
        for k in (0, 517, n - 1):
            for f in views:
                U = f(pc.UnitVector(n, k, dtype=dt))
                u = np.asarray(U)
                assert pc.sum(U) == u.sum(), (dt, k)
                assert np.isclose(pc.norm(U), np.linalg.norm(u.astype(np.complex128)), rtol=1e-6)
                if not dt.startswith("complex"):
                    assert pc.max(U) == u.max() and pc.min(U) == u.min(), (dt, k)
    assert pc.sum(pc.UnitVector(1, 0, dtype="int32") * 5) == 5


@pytest.mark.parametrize("dt", ["float16", "complex_float16"])
def test_half_scalar_ops_from_any_operand_in_tiles(dt):
    # A dense half-precision result from a view or a triangle / diagonal under an op
    # that does not keep zeros reads tiles of rows in float64 / complex128 and rounds in spans
    # (it wrote an n x n complex128 intermediate: complex32 triangle + 3 at n = 1024 12.5 -> 2.6
    # ms). Bit-exact against the rule: the double result rounded to float, then to half.
    rng = np.random.default_rng(30)
    n = 90
    cplx = dt == "complex_float16"
    a = rng.standard_normal((n, n)) * 50
    if cplx:
        a = a + 1j * rng.standard_normal((n, n)) * 50
    T = pc.TriangularMatrix(n, dtype=dt, has_diagonal=True)
    pc._native._debug_fill(T, np.triu(a).astype(np.complex128))
    D = pc.DiagonalMatrix(n, dtype=dt)
    pc._native._debug_fill(D, np.diag(np.diag(a)).astype(np.complex128))
    M = pc.matrix(a.astype(np.complex64 if cplx else np.float32), dtype=dt)
    wide = np.complex128 if cplx else np.float64
    t, d, m = (np.asarray(X).astype(wide) for X in (T, D, M))
    # (view, its values: the stored values through the factor, rounded to the storage's half
    # precision as every route reads a view)
    def r(z):
        z = np.asarray(z)
        h = lambda p: p.astype(np.float32).astype(np.float16).astype(np.float64)  # noqa: E731
        return h(z.real) + 1j * h(z.imag) if cplx else h(z)

    views = [(T, t), (T.T, t.T), (T * 2.5, r(t * 2.5)), (D, d), (D * -1.5, r(d * -1.5)), (M.T, m.T),
             (M * 3, r(m * 3)), (pc.IdentityMatrix(n, dtype=dt) * 2, np.eye(n) * 2)]
    S = pc.SymmetricMatrix(n, dtype=dt)
    pc._native._debug_fill(S, (np.triu(a) + np.triu(a, 1).T).astype(np.complex128))
    sv = np.asarray(S).astype(wide)
    views += [(S, sv), (S.T, sv), (S * 2.5, r(sv * 2.5))]
    if cplx:
        views += [(T.conj(), t.conj()), (M.conj(), m.conj()), (D.conj(), d.conj()), (S.conj(), sv.conj())]

    def halves(z):
        z = np.asarray(z)
        parts = (z.real, z.imag) if cplx else (z,)
        return [p.astype(np.float32).astype(np.float16) for p in parts]

    for V, v in views:
        for k in (3, -1.25) + (((2 - 1j),) if cplx else ()):
            for got, want in ((V + k, v + k), (k - V, k - v)):
                assert got.dtype == dt
                for g, w in zip(halves(np.asarray(got).astype(np.complex128 if cplx else np.float64)), halves(want)):
                    np.testing.assert_array_equal(g.view(np.uint16), w.view(np.uint16))


def test_bulk_sum_reuses_its_tile_buffers():
    # Bulk sums of structured matrices keep a per-thread tile buffer between calls
    # (fresh 256 KB tiles paid their page faults each time); the tiles and chunks are unchanged,
    # so repeated sums of matrices of different sizes give identical values.
    rng = np.random.default_rng(37)
    mats = []
    for n in (50, 700, 90):
        a = rng.standard_normal((n, n))
        T = pc.TriangularMatrix(n, dtype="float64", has_diagonal=True)
        pc._native._debug_fill(T, np.triu(a).astype(np.complex128))
        S = pc.SymmetricMatrix(n, dtype="float32")
        pc._native._debug_fill(S, (np.triu(a) + np.triu(a, 1).T).astype(np.complex128))
        mats += [(T, np.triu(a)), (S * 2.5, (np.triu(a) + np.triu(a, 1).T).astype(np.float32) * 2.5)]
    first = [pc.sum(M) for M, _ in mats]
    for _ in range(3):
        assert [pc.sum(M) for M, _ in mats] == first
    for (M, ref), s in zip(mats, first):
        assert np.isclose(s, ref.astype(np.float64).sum(), rtol=1e-5, atol=1e-3)


def test_diagonal_and_trace_fast_readers():
    # Diagonals and traces read bit words (dense bits, bit triangles, cast views of causal bits),
    # a DiagonalMatrix's stored values, and round float16 / complex32 results in bulk; the trace
    # sums with four accumulators. Every offset, transposes and factors against NumPy.
    rng = np.random.default_rng(7)
    n = 70
    C = pc.causal_matrix(n)
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < 0.4:
                C[i, j] = True
    B = pc.matrix(rng.random((n, 67)) > 0.5)
    T = pc.TriangularMatrix(n, dtype="bool", has_diagonal=True)
    for i in range(n):
        for j in range(i, n):
            if rng.random() < 0.5:
                T[i, j] = True
    D16 = pc.DiagonalMatrix(n, dtype="float16")
    for i in range(n):
        D16[i, i] = rng.standard_normal()
    Z = pc.matrix((rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))).astype(np.complex64)).astype(
        "complex_float16")
    views = []
    for M in (C, B, T, D16, Z):
        views += [M, M.T, M * 2.5, M.T * -3]
    views += [C + pc.identity(n), (C - 2 * pc.identity(n)).T, C * 2]
    for X in views:
        a = np.asarray(X)
        tol = 2e-3 if X.dtype in ("float16", "complex_float16") else 1e-12
        for k in (-3, -1, 0, 1, 2, 5):
            got = np.asarray(pc.diagonal(X, k))
            np.testing.assert_allclose(got, np.diagonal(a, k), rtol=tol, atol=tol)
        np.testing.assert_allclose(complex(pc.trace(X)), complex(np.trace(a)), rtol=tol, atol=tol * n)
    assert pc.diagonal(B, 1).dtype == "bool"
    assert int(pc.trace(B)) == int(np.trace(np.asarray(B)))


def test_symmetric_rows_signs_widening_and_grouped_extremes():
    # The symmetric-rows kernel fixes each operand's sign per call (a factor -1, an antisymmetric
    # transpose), reads narrower integer storage into a wider bounds dtype (uint16 S - S is
    # int32), and packed extremes scan row groups (in parallel past ~2M stored elements).
    rng = np.random.default_rng(5)

    def sym(n, dtype, anti=False, lo=-100, hi=100):
        cls = pc.AntiSymmetricMatrix if anti else pc.SymmetricMatrix
        m = cls(n, dtype=dtype)
        vals = rng.integers(lo, hi, (n, n))
        pc._native._debug_fill(m, np.asarray((vals - vals.T) if anti else (vals + vals.T) // 2, dtype=np.complex128))
        return m

    n = 67
    S1, S2 = sym(n, "int8"), sym(n, "int8")
    K1, K2 = sym(n, "int16", anti=True), sym(n, "int16", anti=True)
    U1, U2 = sym(n, "uint16", lo=0, hi=60000), sym(n, "uint16", lo=0, hi=60000)
    pairs = ((S1, S2), (S1.T, S2), (S1 * -1, S2.T), (K1.T, K2), (K1 * -1, K2.T), (K1.T, K2.T), (U1, U2), (U1.T, U2))
    for P, Q in pairs:
        p = np.asarray(P).astype(np.int64)
        q = np.asarray(Q).astype(np.int64)
        for f in (lambda u, v: u + v, lambda u, v: u - v, lambda u, v: u * v):
            got = f(P, Q)
            np.testing.assert_array_equal(np.asarray(got).astype(np.int64), f(p, q))
    assert (U1 - U2).dtype == "int32" and type(U1 - U2).__name__ == "SymmetricMatrix"
    big = 2100  # n (n + 1) / 2 >= 2^21: grouped in parallel
    for M in (sym(big, "int8"), sym(big, "int16", anti=True)):
        a = np.asarray(M)
        assert int(pc.max(M)) == int(a.max()) and int(pc.min(M)) == int(a.min())
    T = pc.TriangularMatrix(big, dtype="float32", has_diagonal=False)
    pc._native._debug_fill(T, np.triu(rng.standard_normal((big, big)) + 3, 1).astype(np.complex128))
    t = np.asarray(T)
    assert float(pc.max(T)) == float(t.max()) and float(pc.min(T)) == float(t.min())


def test_bool_extremes_word_scan_vector_chunk_sums_and_widened_triangles():
    # bool max / min stop at the first set and clear bits (dense bits, bit triangles); dense
    # complex / half vectors sum in parallel chunks through the view rule; k - T, T + k, T - k of
    # an integer triangle into a wider dtype are one pass into the dense result.
    rng = np.random.default_rng(9)
    for n in (1, 2, 63, 64, 65, 130):
        for fill in (0.0, 1.0, 0.5):
            a = rng.random((n, n + 3)) < fill
            for M, ref in ((pc.matrix(a), a), (pc.matrix(a).T, a.T)):
                assert bool(pc.max(M)) == bool(ref.max()) and bool(pc.min(M)) == bool(ref.min())
        for diag in (True, False):
            T = pc.TriangularMatrix(n, dtype="bool", has_diagonal=diag)
            lo = 0 if diag else 1
            for i in range(n):
                for j in range(i + lo, n):
                    T[i, j] = True
            t = np.asarray(T)
            assert bool(pc.max(T)) == bool(t.max()) and bool(pc.min(T)) == bool(t.min())
    for dt, npdt in (("complex_float16", np.complex64), ("complex_float32", np.complex64),
                     ("complex_float64", np.complex128), ("float16", np.float32)):
        for n in (1, 4095, 4097, 20000):
            x = rng.standard_normal(n) + (1j * rng.standard_normal(n) if dt.startswith("complex") else 0)
            v = pc.vector(x.astype(npdt)).astype(dt)
            ref = np.asarray(v).astype(np.complex128)
            # (a scaled single-precision view holds the rounded products)
            tol = 2e-3 if "16" in dt else 1e-6 if dt == "complex_float32" else 1e-9
            for V, r in ((v, ref.sum()), (v * 2.5, 2.5 * ref.sum()), (v.conj(), np.conj(ref).sum())):
                assert abs(complex(pc.sum(V)) - r) <= tol * (np.abs(ref).sum() + 1)
    for dt, npdt in (("uint8", np.uint8), ("int8", np.int8), ("int16", np.int16)):
        n = 70
        T = pc.TriangularMatrix(n, dtype=dt, has_diagonal=True)
        vals = rng.integers(np.iinfo(npdt).min, np.iinfo(npdt).max, (n, n), endpoint=True)
        pc._native._debug_fill(T, np.triu(vals).astype(np.complex128))
        t = np.asarray(T).astype(np.int64)
        for X, x in ((T, t), (T.T, t.T)):
            for k in (300, -300, 7):
                for got, want in ((k - X, k - x), (X + k, x + k), (X - k, x - k)):
                    np.testing.assert_array_equal(np.asarray(got).astype(np.int64), want)


def test_bool_diagonal_extremes_from_the_diagonal():
    # Max / min of a bool diagonal or identity from its n diagonal bits (and the
    # zeros off it), not a sum over n^2.
    for d in ([True], [False], [True, True], [False, True, False], [True] * 70):
        D = pc.diag(pc.vector(np.array(d), dtype="bool"))
        full = np.diag(np.array(d))
        assert bool(pc.max(D)) == bool(full.max()) and bool(pc.min(D)) == bool(full.min())
    for n in (1, 3):
        I = pc.identity(n, dtype="bool")
        assert bool(pc.max(I)) and bool(pc.min(I)) == (n == 1)


@pytest.mark.filterwarnings("ignore:pycauset subtract")  # documented: C - C.T counts its bits
@pytest.mark.parametrize("fill", ["empty", "full", "random", "one_relation", "all_but_one"])
@pytest.mark.parametrize("n", [2, 70])
def test_extremes_and_diagonals_of_views_over_causal_bits(fill, n):
    # max / min of C +- C^T and k C counted every bit of C (now a scan that stops once a set and a
    # clear bit are seen), and diagonal(C + C.T, k) read each element through a bounds-checked
    # get() (now from its bit's word): exact for causal sets with no relation, every relation,
    # one, or all but one.
    upper = np.triu(np.ones((n, n), dtype=bool), 1)
    c = {"empty": np.zeros((n, n), dtype=bool), "full": upper,
         "random": upper & (np.random.default_rng(1).random((n, n)) < 0.5),
         "one_relation": np.zeros((n, n), dtype=bool), "all_but_one": upper.copy()}[fill]
    if fill == "one_relation":
        c[0, n - 1] = True
    if fill == "all_but_one":
        c[0, n - 1] = False
    C = pc.causal_matrix(c)
    ci = c.astype(np.int64)
    views = [(C + C.T, ci + ci.T), (C - C.T, ci - ci.T), ((C - C.T).T, ci.T - ci), (0.5 * (C - C.T), 0.5 * (ci - ci.T)),
             (3 * (C + C.T), 3 * (ci + ci.T)), (-2.5 * (C + C.T), -2.5 * (ci + ci.T)), (2 * C, 2 * ci),
             (-1.5 * C, -1.5 * ci)]
    for view, ref in views:
        assert pc.max(view) == ref.max() and pc.min(view) == ref.min()
        for k in sorted({-(n - 1), -2, -1, 0, 1, 2, n - 1}):
            if abs(k) < n:
                np.testing.assert_array_equal(to_np(pc.diagonal(view, k)), np.diagonal(ref, k))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_float_extremes_over_lanes_match_numpy(dtype):
    # MSVC left the float min / max loop scalar (float32 max of 2^20 elements 0.86 ms, NumPy
    # 0.08): there it runs over SSE2 / AVX lanes. Every length around the lane counts, the
    # extreme in every position, nan, infinities and signed values.
    rng = np.random.default_rng(11)
    for n in [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 1000, 70001]:
        a = (rng.standard_normal(n) * 50).astype(dtype)
        cases = [a]
        for pos in sorted({0, n // 2, n - 1}):
            for v in (1e6, -1e6, np.inf, -np.inf, np.nan):
                b = a.copy()
                b[pos] = v
                cases.append(b)
        for b in cases:
            v = pc.vector(b)
            with np.errstate(all="ignore"):
                np.testing.assert_array_equal(float(pc.max(v)), b.max())
                np.testing.assert_array_equal(float(pc.min(v)), b.min())
    m = (rng.standard_normal((300, 300)) * 50).astype(dtype)
    for x, ref in ((pc.matrix(m), m), (-2.5 * pc.matrix(m).T, dtype(-2.5) * m.T)):
        assert float(pc.max(x)) == ref.max() and float(pc.min(x)) == ref.min()


def test_mean_of_nothing_and_of_large_integers():
    # mean() of an empty matrix raised ZeroDivisionError (NumPy: nan); mean(axis) of int64
    # values whose column sums pass 64 bits raised OverflowError (NumPy: float64).
    assert np.isnan(pc.zeros((0, 0)).mean()) and np.isnan(pc.zeros((0, 3)).mean())
    assert np.isnan(pc.vector(np.zeros(0)).mean())
    a = np.full((4, 3), 2**62, np.int64)
    m = pc.matrix(a)
    assert m.mean() == 2.0**62
    for axis in (0, 1):
        np.testing.assert_allclose(to_np(m.mean(axis=axis)), a.astype(np.float64).mean(axis=axis))
    u = np.full((3, 2), 2**64 - 1, np.uint64)
    np.testing.assert_allclose(to_np(pc.matrix(u).mean(axis=0)), u.astype(np.float64).mean(axis=0))


@pytest.mark.parametrize("f", [np.inf, -np.inf, np.nan])
def test_real_matrix_times_inf_sums_along_an_axis_and_multiplies_a_vector(f):
    # M * inf is a view with the factor inf; composed with the vector's factor 1 as complex numbers
    # ((inf + 0j) * (1 + 0j) = inf + nan j) the matrix-vector product refused it as "a complex
    # factor on real storage": sum(axis), mean(axis) and M @ x raised. As a BLAS alpha it would
    # give inf where NumPy has nan (a zero element: 0 * inf).
    for a in (np.arange(1.0, 7.0).reshape(2, 3), np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 0.0]])):
        V = pc.matrix(a) * f
        with np.errstate(invalid="ignore"):
            want = a * f
            np.testing.assert_array_equal(to_np(V.sum(axis=1)), want.sum(axis=1))
            np.testing.assert_array_equal(to_np(V.sum(axis=0)), want.sum(axis=0))
            np.testing.assert_array_equal(to_np(V.mean(axis=0)), want.mean(axis=0))
            np.testing.assert_array_equal(to_np(V @ pc.vector(np.ones(3))), want @ np.ones(3))
            np.testing.assert_array_equal(to_np(pc.vector(np.ones(2)) @ V), np.ones(2) @ want)
            x = np.array([1.0, 0.0, 2.0])
            np.testing.assert_array_equal(to_np(pc.matrix(a) @ (pc.vector(x) * f)), a @ (x * f))


@pytest.mark.parametrize("dt", [np.complex64, np.complex128])
def test_complex_x_minus_x_transpose_keeps_a_non_finite_diagonal(dt):
    # X - X.T of a complex matrix with inf / nan on the diagonal was packed as an
    # antisymmetric matrix with a 0 diagonal; NumPy has nan there (inf - inf). Real dtypes were
    # already written dense.
    for d in (complex(np.inf, 0), complex(np.nan, 0), complex(0, np.inf)):
        k = np.array([[d, 1], [2, 3]], dtype=dt)
        K = pc.matrix(k)
        with np.errstate(invalid="ignore"):
            want = k - k.T
        np.testing.assert_array_equal(to_np(K - K.T), want)
        with np.errstate(invalid="ignore"):
            want = 2 * k - (2 * k).T
        np.testing.assert_array_equal(to_np(2 * K - (2 * K).T), want)


@pytest.mark.parametrize("n", [5, 301, 4097])
def test_a_bit_matrix_times_int64_is_exact_when_only_a_partial_sum_leaves_int64(n):
    # C @ v raised OverflowError when a partial sum left int64 though the result fits.
    big = 2**63 - 1
    c = np.zeros((n, n), bool)
    c[0, 1:] = True
    v = np.zeros(n, np.int64)
    v[1:] = np.tile(np.array([big, big, -big, -big], np.int64), (n - 1) // 4)
    for A in (pc.causal_matrix(c), pc.matrix(c)):
        assert not np.asarray(A @ pc.vector(v)).any()
        assert not np.asarray(pc.vector(v) @ A.T).any()
    v[-4:] = big  # the sum of the last four is now 4 (2^63 - 1): past int64
    with pytest.raises(OverflowError):
        pc.causal_matrix(c) @ pc.vector(v)


def test_axis_reductions_of_a_transposed_or_empty_vector_follow_numpy():
    # mean(axis=0) of an empty vector divided by zero; v.T's (1, n) shape was
    # ignored by sum / mean / any / all with an axis; all(axis=1.0) named sum.
    e = pc.vector(np.zeros(0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert np.isnan(e.mean(axis=0))
    v = pc.vector([1.0, 2.0, 3.0])
    a = np.array([1.0, 2.0, 3.0])[None, :]
    for axis in (0, 1, -1, -2):
        np.testing.assert_array_equal(np.asarray(pc.sum(v.T, axis=axis)).ravel(), a.sum(axis=axis))
        np.testing.assert_array_equal(np.asarray(v.T.mean(axis=axis)).ravel(), a.mean(axis=axis))
        np.testing.assert_array_equal(np.asarray(v.T.any(axis=axis)).ravel(), a.any(axis=axis))
    with pytest.raises(np.exceptions.AxisError):
        v.T.sum(axis=2)
    with pytest.raises(np.exceptions.AxisError):
        v.sum(axis=1)
    M = pc.matrix(np.eye(2))
    with pytest.raises(TypeError, match="all"):
        M.all(axis=1.0)


@pytest.mark.parametrize("dt", ["complex_float16", "complex_float32", "complex_float64"])
def test_complex_axis_sums_add_so_inf_and_nan_stay_in_their_part(dt):
    # An axis sum was a product with ones: 0 * inf made inf + 0i nan + nan i
    # (complex_float16 kept that route after 86 fixed the others).
    a = np.array([[np.inf + 0j, 1], [2, 3]])
    M = pc.matrix(a, dtype=dt)
    for axis in (0, 1):
        np.testing.assert_array_equal(np.asarray(M.sum(axis=axis)).astype(complex), a.sum(axis=axis))
    b = np.array([[complex(np.nan, 1)], [2]])
    np.testing.assert_array_equal(np.asarray(pc.matrix(b, dtype=dt).sum(axis=0)).astype(complex), b.sum(axis=0))
    assert str(M.sum(axis=0).dtype) == dt


def test_reductions_products_and_wider_operations_of_a_scaled_half_or_single_view_read_its_rounded_values():
    # Sum, mean, norm, axis sums, products and element-wise ops
    # with a wider operand used the unrounded product k * x.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        A = pc.matrix(np.array([[1.0, -2.0], [3.0, 4.0]], np.float32))
        V = 1e300 * A
        e = np.asarray(V)
        assert np.isnan(V.sum()) and np.isnan(e.sum())
        np.testing.assert_array_equal(np.asarray(V.sum(axis=0)), e.sum(axis=0))
        assert (1e-300 * A).sum() == 0.0
    S = pc.matrix(np.array([[16777215.0]], np.float32)) * 3
    assert S.sum() == 50331644.0 and S.mean() == 50331644.0 and pc.norm(S) == 50331644.0
    X = 2.5 * pc.matrix(np.array([[0.1, 0.7]], np.float32))
    assert pc.norm(X) == np.linalg.norm(np.asarray(X).astype(np.float64))
    assert pc.norm(1e-300 * pc.identity(3, dtype="float32")) == 0.0
    np.testing.assert_array_equal(np.asarray(X @ pc.matrix(np.ones((2, 1), np.float32))),
                                  np.asarray(X) @ np.ones((2, 1), np.float32))
    h = pc.vector(np.array([138.4], np.float16)) * 3
    assert h.sum() == 415.0 and h.mean() == 415.0
    assert np.asarray(h * pc.vector(np.ones(1)))[0] == 415.0
    H = pc.matrix(np.array([[138.4]], np.float16)) * 3
    assert np.asarray(H + pc.matrix(np.zeros((1, 1), np.float32)))[0, 0] == 415.0
    o = pc.vector(np.array([30000.0 + 0j], np.complex64), dtype="complex_float16") * 3
    assert np.isinf(np.asarray(o + pc.vector(np.zeros(1)))[0].real) and np.isinf(o.sum().real)


def test_a_scaled_half_view_sums_its_rounded_values_and_means_add_in_float32():
    # (2 M) of float16 holds inf / -inf (2 * 40000); its axis sums and means read the
    # unrounded products (sum [2.], NumPy nan). NumPy's float16 mean adds in float32.
    a = np.array([[40000, -40000, 1], [1, 2, 3], [30000, 30000, -1]], dtype="float16")
    for M, A in ((pc.matrix(a), a), (pc.matrix(np.triu(a)), np.triu(a))):
        for k in (2.0, -3.0, 0.5, 1.0):
            V, R = k * M, (np.float16(k) * A).astype("float16")
            with np.errstate(all="ignore"):
                for ax in (0, 1):
                    for f in ("sum", "mean"):
                        got, exp = np.asarray(getattr(V, f)(axis=ax)), getattr(R, f)(axis=ax)
                        assert got.dtype == exp.dtype, (k, f, ax)
                        np.testing.assert_allclose(got.astype(float), exp.astype(float), rtol=2e-3,
                                                   err_msg=f"{k} {f} {ax}")


def test_a_complex_half_mean_along_an_axis_adds_in_single_precision():
    # Summed in complex_float16, a row of 66 values of 1000 was inf + nan j.
    a = np.full((2, 66), 1000.0)
    M = pc.matrix(a + 0j, dtype="complex_float16")
    for axis in (0, 1):
        r = M.mean(axis=axis)
        assert r.dtype == "complex_float16" and np.asarray(r).tolist() == [1000.0 + 0j] * a.shape[1 - axis]


def test_a_vector_with_inf_or_nan_meets_every_matrix_by_numpys_rule_and_the_structural_zero():
    # The bit kernels added the set bits' x_j
    # only (a causal matrix's False bits skipped inf / nan), dense bool times float16 too, a
    # scaled causal view took a third route, `0 * A @ v` and `(0 * v) @ A` applied the factor
    # after BLAS (0 for nan). Now: NumPy's value on the export, a structural zero's terms skipped.
    rng = np.random.default_rng(194)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for n in (1, 3, 17, 65):
            c = np.triu(rng.random((n, n)) < 0.5, 1)
            C = pc.causal_matrix(c)
            Sc = ~np.triu(np.ones((n, n), bool), 1)
            D = pc.diag(rng.integers(-2, 3, n).astype(float))
            Sd = ~np.eye(n, dtype=bool)
            Bd = rng.random((n, n)) < 0.5
            cases = [(C, Sc), (1.0 * C, Sc), (3 * C, Sc), (C - C.T, np.eye(n, dtype=bool)), (C.T, Sc.T),
                     (D, Sd),
                     (pc.matrix(Bd), np.zeros((n, n), bool)),
                     (0.0 * pc.matrix(rng.random((n, n))), np.zeros((n, n), bool))]
            for M, S in cases:
                for vdt in ("float64", "float32", "float16"):
                    x = rng.integers(-3, 4, n).astype(float)
                    x[rng.choice(n, max(1, n // 4), replace=False)] = rng.choice([np.inf, -np.inf, np.nan])
                    for g in (1, 0):
                        v = pc.vector(x.astype(vdt), dtype=vdt)
                        v = v if g == 1 else g * v
                        E, xv = np.asarray(M).astype(float), np.asarray(v).astype(float)
                        for got, want in ((M @ v, np.where(S, 0.0, E * xv).sum(axis=1)),
                                          (v @ M, np.where(S, 0.0, xv[:, None] * E).sum(axis=0))):
                            np.testing.assert_allclose(np.asarray(got).astype(float), want, rtol=1e-2, atol=1e-2)


def test_membership_is_numpys_any_of_equal():
    # `x in v` compared Python numbers (2.0**53 not in an int64 [2**53 + 1]); `x in M`
    # raised past one column. NumPy: (a == x).any().
    cases = [(pc.vector(np.array([2**53 + 1, 3], np.int64)), [2.0**53, 3, 4, np.nan]),
             (pc.vector(np.array([2**64 - 1], np.uint64)), [2.0**64, 1]),
             (pc.matrix([[1.0, 2.0], [3.0, np.nan]]), [4.0, 3, np.nan, True]),
             (pc.causal_matrix(np.triu(np.ones((3, 3), bool), 1)), [True, 0, 2]),
             (pc.identity(3), [0, 1, 2]), (pc.vector(np.zeros(0)), [0.0])]
    for X, xs in cases:
        a = np.asarray(X)
        for x in xs:
            assert (x in X) == (x in a), (X, x)
    assert "a" not in pc.vector([1, 2])


def test_a_float_operand_with_any_python_int_in_a_bitwise_op_is_a_type_error():
    # Past int64 it raised OverflowError (NumPy: TypeError, as for a small int).
    F = pc.matrix(np.array([[1.5]]))
    for k in (3, 2**63, 2**70):
        with pytest.raises(TypeError):
            F & k
        with pytest.raises(TypeError):
            k | F


def test_an_integer_axis_sum_past_64_bits_names_the_sum():
    # The documented OverflowError of int64 sum(axis) said "Integer matmul overflow".
    M = pc.matrix(np.full((5, 5), 2**62, dtype=np.int64))  # sums of 5 * 2^62: past uint64 too
    for axis, part in ((0, "column"), (1, "row")):
        with pytest.raises(OverflowError, match=f"sum: a {part} sum does not fit int64"):
            M.sum(axis=axis)
    # mean(axis) still gives NumPy's float64 means.
    assert np.array_equal(pc.to_numpy(M.mean(axis=0)), np.full((5, 5), 2.0**62).mean(axis=0))
    # A sum past int64 within uint64 is exact in uint64.
    S = pc.matrix(np.full((3, 2), 2**62, dtype=np.int64)).sum(axis=0)
    assert S.dtype == "uint64" and pc.to_numpy(S).tolist() == [3 * 2**62, 3 * 2**62]


@pytest.mark.parametrize("scalar", [np.uint16(2), np.uint8(3), np.int32(2), np.int8(-2)])
def test_a_scalar_over_a_negated_float16_structured_view_is_minus_inf_at_its_zeros(scalar):
    # A dtype-changing scalar over a negated float16 diagonal / triangle had +inf at
    # the structural zeros (NumPy -inf: they read -0.0): the half operand was widened with its
    # factor folded into a +0.0 empty part. A negative factor now stays a view of the widened copy.
    n = 4
    D = pc.DiagonalMatrix(n, dtype="float16")
    T = pc.TriangularMatrix(n, "float16", has_diagonal=True)
    for i in range(n):
        D[i, i] = 0.1 * (i + 1)
        for j in range(i, n):
            T[i, j] = 0.3 + i + j
    for M in (D, T):
        for f in (-1.0, -2.5):
            V = f * M
            with np.errstate(divide="ignore"):
                want = scalar / pc.to_numpy(V)
            got = pc.to_numpy(scalar / V)
            assert got.dtype == want.dtype and np.array_equal(got, want), (type(M).__name__, f)


def test_a_scaled_float32_view_sums_its_rounded_values_along_an_axis():
    # R1 9(c): the column sums of a scaled float32 view added x * k unrounded with the defect
    # and passed the suite; the view's values are x * k rounded to float32 (ViewValue.hpp), so
    # its sums are its copy's, bit for bit, on both axes.
    rng = np.random.default_rng(4)
    a = rng.standard_normal((300, 700)).astype(np.float32)
    for k in (0.1, -3.7, 1.0 / 3.0):
        v = k * pc.matrix(a)
        c = v.copy()
        for axis in (0, 1):
            assert np.array_equal(np.asarray(v.sum(axis=axis)), np.asarray(c.sum(axis=axis))), (k, axis)


def test_a_product_of_another_dtype_needs_no_temporary_of_the_matrix():
    # The guard behind the fix above (core/MemoryPlan.hpp) bounds a matrix-vector product's own
    # storage by what its plan declares or the room. Its last case, a float32 triangular matrix
    # times a complex64 vector, wrote the matrix out as dense complex64 (4x its packed storage) and
    # was refused with no room; it now reads the matrix's rows a block at a time in complex64
    # (cpu::product_panels, catalog 556) and runs with no room. (No route left writes a matrix-vector
    # product's operand out: the guard has no case to refuse.)
    n = 5000
    F = pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=1).C.astype("float32")
    rng = np.random.default_rng(0)
    vn = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    v = pc.vector(vn)
    old = pc.get_memory_limit()
    pc.set_memory_limit(1)  # no room: a call may create only the storage its plan declares
    try:
        got = to_np(F @ v)
    finally:
        pc.set_memory_limit(old)
    want = to_np(F).astype(np.complex128) @ vn.astype(np.complex128)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-3)


def test_float_sums_are_pairwise_as_numpys():
    # Four running accumulators summed 10,000 x 0.1 to 999.9999999999603 (~350 ulps
    # from NumPy's pairwise 999.9999999999999); 300-600 ulps up to 10^7, mean too.
    rng = np.random.default_rng(273)
    for a in (np.full(10_000, 0.1), np.full(1_000_003, 0.1), rng.random(200_001)):
        want = np.sum(a)
        ulp = np.spacing(want)
        assert abs(pc.sum(pc.vector(a)) - want) <= 4 * ulp
        assert abs(pc.sum(pc.matrix(a.reshape(1, -1))) - want) <= 4 * ulp
        assert abs(pc.vector(a).mean() * a.size - want) <= 8 * ulp
    c = np.full(10_000, 0.1 + 0.1j)
    got = pc.sum(pc.vector(c))
    assert abs(got.real - 1000.0) <= 4 * np.spacing(1000.0) and abs(got.imag - 1000.0) <= 4 * np.spacing(1000.0)


def test_axis_sums_of_a_signed_matrix_are_int64_when_the_bound_passes_it():
    # The value bounds gave uint64 for [[2**62, 1]] * 2 rows (docs and NumPy: int64).
    a = np.array([[2**62, 1], [2**62, 1]], np.int64)
    r = pc.sum(pc.matrix(a), axis=1)
    assert r.dtype == "int64" and to_np(r).tolist() == a.sum(axis=1).tolist()
    assert pc.sum(pc.diag(pc.vector(np.array([2**62, 2**62]))), axis=0).dtype == "int64"
    r = pc.sum(pc.matrix(a), axis=0)  # 2**63: past int64, exact in uint64 (catalog 58; NumPy wraps)
    assert r.dtype == "uint64" and to_np(r).tolist() == [2**63, 2]
    assert pc.sum(pc.matrix(np.array([[2**63, 1]], np.uint64)), axis=1).dtype == "uint64"


def test_complex_extremes_of_a_transpose_return_numpys_first_nan():
    # The flat scan read a transposed complex matrix in storage order, so with several
    # nan the result was the first nan in storage order, not in NumPy's row-major order.
    rng = np.random.default_rng(288)
    for _ in range(200):
        a = rng.standard_normal((4, 5)) + 1j * rng.standard_normal((4, 5))
        for _ in range(int(rng.integers(2, 4))):
            a[rng.integers(0, 4), rng.integers(0, 5)] = complex(np.nan if rng.random() < 0.5 else 1.0,
                                                                np.nan if rng.random() < 0.5 else 2.0)
        for M in (pc.matrix(a).T, pc.matrix(a).conj().T):
            A = to_np(M)
            for f, g in ((pc.max, np.max), (pc.min, np.min)):
                assert str(complex(f(M))) == str(complex(g(A)))


def test_integer_column_sums_of_a_dense_matrix_are_numpys():
    # The column sums went through the product with ones read as doubles (~3x NumPy);
    # a column-block kernel now (sum.axis0_small_int), int64 / uint64 as NumPy's, exact.
    rng = np.random.default_rng(280)
    for dt in (np.int8, np.int16, np.int32, np.uint8, np.uint16, np.uint32):
        info = np.iinfo(dt)
        a = rng.integers(info.min, info.max, (300, 2100), endpoint=True).astype(dt)
        for M, A in ((pc.matrix(a), a), (pc.matrix(a).T, a.T), (pc.matrix(a) * 2, a.astype(np.int64) * 2)):
            r = pc.sum(M, axis=0)
            assert to_np(r).tolist() == A.sum(axis=0, dtype=np.int64 if info.min < 0 or A.dtype == np.int64
                                              else np.uint64).tolist()
        assert str(pc.sum(pc.matrix(a), axis=0).dtype) == str(a.sum(axis=0).dtype)


def test_uint64_minus_uint64_whose_range_needs_a_sign_and_passes_int64_uses_the_elements():
    # [2**63 + 1, 0] - [1, 0] has the range [-1, 2**63 + 1], which fits no 64-bit type:
    # it raised OverflowError, though the result [2**63, 0] fits uint64 (NumPy: uint64).
    a = pc.vector(np.array([2**63 + 1, 0], dtype=np.uint64))
    r = a - pc.vector(np.array([1, 0], dtype=np.uint64))
    assert r.dtype == "uint64" and to_np(r).tolist() == [2**63, 0]
    with pytest.raises(OverflowError):  # an actual negative element
        a - pc.vector(np.array([1, 1], dtype=np.uint64))
    small = pc.vector(np.array([5, 0], dtype=np.uint64)) - pc.vector(np.array([1, 0], dtype=np.uint64))
    assert small.dtype == "int64" and to_np(small).tolist() == [4, 0]  # the range rule, as before
    m = pc.matrix(np.array([[2**63 + 1, 7]], dtype=np.uint64)) - pc.identity(2, dtype="uint64")[0:1, 0:2]
    assert m.dtype == "uint64" and to_np(m).tolist() == [[2**63, 7]]


def test_an_axis_sum_past_int64_with_negative_elements_is_uint64_when_the_sums_are_not_negative():
    # The sums [3 * 2**62, 0] fit uint64, but the elements' signed range passed int64
    # and the row-sum product raised OverflowError.
    a = np.array([[2**62] * 3, [1, 2, -3]], dtype=np.int64)
    r = pc.matrix(a).sum(axis=1)
    assert r.dtype == "uint64" and to_np(r).tolist() == [3 * 2**62, 0]
    r = pc.matrix(a.T.copy()).sum(axis=0)
    assert r.dtype == "uint64" and to_np(r).tolist() == [3 * 2**62, 0]
    with pytest.raises(OverflowError, match="does not fit"):
        pc.matrix(np.array([[2**62] * 3, [-2**62] * 3], dtype=np.int64)).sum(axis=1)


def test_extremes_and_casts_of_a_window_read_its_stored_rows():
    """The min / max of a window (a[1:, 1:], its transpose) went through the
    element-wise reader (an int8 4000 x 4000 window's max: 16 ms, NumPy 0.9), and so did every
    integer + - * on windows, which reads both operands' ranges; a window's astype took the general
    conversion (18x the whole matrix's). Both read the window's stored rows now, same values."""
    rng = np.random.default_rng(369)
    for dt in (np.int8, np.uint16, np.int32, np.uint64, np.float32, np.float64):
        a = rng.integers(0 if np.dtype(dt).kind == "u" else -90, 90, (37, 41)).astype(dt)
        if np.dtype(dt).kind == "f":
            a[5, 7] = np.nan
        m = pc.matrix(a)
        views = ((m[3:30, 2:39], a[3:30, 2:39]), (m[3:30, 2:39].T, a[3:30, 2:39].T), (m.T[2:39, 3:30], a.T[2:39, 3:30]))
        for view, ref in views:
            for f in ("min", "max"):
                pc._native._debug_clear_kernel_trace()
                got = getattr(view, f)()
                assert pc._native._debug_last_kernel_trace() == "reduce.extremes"
                np.testing.assert_array_equal(np.float64(got), np.float64(getattr(ref, f)()))
        w = m[3:30, 2:39]
        for target in ("int16", "float64", "complex64", "uint8"):
            pc._native._debug_clear_kernel_trace()
            got = w.astype(target)
            assert pc._native._debug_last_kernel_trace() == "convert.map"
            with np.errstate(invalid="ignore"):
                np.testing.assert_array_equal(np.asarray(got), a[3:30, 2:39].astype(target))


def test_negating_int64_minimum_gives_uint64_when_every_result_is_non_negative():
    """-A of int64 data holding -2^63 raised OverflowError where every result fits
    uint64 (A * -1 and 0 - A gave uint64, Value Bounds' rule); mixed signs still raise."""
    m = np.int64(-(2**63))
    for a in (pc.matrix(np.array([[m, -1], [0, -5]])), pc.vector(np.array([m, -1])),
              pc.diag(pc.vector(np.array([m, -1]))), pc.identity(2, dtype="int8") * -(2**63)):
        want = np.asarray(a * -1)
        r = -a
        assert r.dtype == "uint64" and type(r).__name__ == type(a * -1).__name__
        np.testing.assert_array_equal(np.asarray(r), want)
        assert np.asarray(r).astype(object).max() == 2**63
    with pytest.raises(OverflowError):
        -pc.matrix(np.array([[m, 5]]))


def test_trace_of_a_vector_raises_numpys_error():
    """pc.trace(vector) said "matrix() expects 2-D input ... use vector()", a hint
    about another function; NumPy: "diag requires an array of at least two dimensions"."""
    with pytest.raises(ValueError, match="at least two dimensions"):
        pc.trace(pc.vector(np.ones(5)))
    with pytest.raises(ValueError, match="at least two dimensions"):
        pc.trace([1, 2])
    assert pc.trace(pc.vector(np.array([3.0, 4.0])).T) == 3.0


def test_a_row_vector_sum_past_its_dtype_raises_the_sum_message():
    """u.sum(axis=1) of a uint64 row (a transposed vector) past uint64 raised
    "OverflowError: int too big to convert"; a matrix says the row sum does not fit."""
    u = pc.vector(np.array([-1, -2, 3], np.int64)).T.astype("uint64")
    with pytest.raises(OverflowError, match="row sum does not fit uint64"):
        u.sum(axis=1)
    assert np.asarray(pc.vector(np.array([1, 2, 3], np.uint64)).T.sum(axis=1)).tolist() == [6]


# Bug catalog 527: an axis reduction of a transpose reads it as stored, its axis flipped (column by
# column through the view, a file past the memory was read once per 16 columns: 300 s for 1 s).
@pytest.mark.parametrize("dt", ["float64", "float32", "int8", "uint16", "complex128", "bool"])
def test_axis_reductions_of_a_transpose_read_it_as_stored(dt, rng):
    x = rng.integers(0, 7, (37, 53)).astype(dt)
    if dt == "complex128":
        x = x + 1j * rng.integers(0, 7, x.shape)
    m = pc.matrix(x)
    # (view, its untransposed form, NumPy's values): the dtype is the untransposed view's along
    # the other axis (bool * 3 is int8 here, int64 in NumPy: dtype-exceptions), the values NumPy's
    views = [(m.T, m, x.T), (m.T * 3, m * 3, x.T * 3)]
    if dt == "complex128":
        views.append((m.conj().T, m.conj(), x.conj().T))
    ops = ["sum", "prod", "count_nonzero"]
    if dt != "complex128":
        ops += ["max", "min", "argmax", "argmin"] + ([] if dt == "bool" else ["ptp"])
    if dt != "bool":
        ops += ["std"]
    for v, plain, want_of in views:
        for axis in (0, 1):
            for op in ops:
                got = to_np(getattr(pc, op)(v, axis=axis))
                want = getattr(np, op)(want_of, axis=axis)
                ref = to_np(getattr(pc, op)(plain, axis=1 - axis))
                assert got.dtype == ref.dtype, (dt, op, axis, got.dtype, ref.dtype)
                np.testing.assert_allclose(got, want, rtol=1e-6, err_msg=f"{dt} {op} {axis}")
    if dt == "bool":
        return  # (bits: column sums are the bit kernels' products with ones)
    native._debug_clear_kernel_trace()
    pc.sum(m.T, axis=0)
    assert native._debug_last_kernel_trace() == "reduce.rows"
    pc.sum(m.T, axis=1)
    assert native._debug_last_kernel_trace() == "reduce.columns"


# Catalog 564: a Hermitian kind is reduced over its upper triangle, each span standing for its
# conjugate mirror too (sum, nansum, mean, norm, count_nonzero), under a real factor and a
# conjugation; a complex factor (k conj(x) is not conj(k x)) is read in full.
@pytest.mark.parametrize("dt", [np.complex128, np.complex64])
@pytest.mark.parametrize("n", [1, 2, 3, 65])
def test_hermitian_reductions_read_the_upper_half_as_the_values_give(dt, n, rng):
    a = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))).astype(dt)
    m = pc.matrix(a)
    tol = 1e-4 if dt == np.complex64 else 1e-12
    pairs = [(m + m.H, a + a.conj().T, pc.HermitianMatrix), (m - m.H, a - a.conj().T, pc.SkewHermitianMatrix)]
    for packed, ref, cls in pairs:
        if n > 1:
            assert type(packed) is cls
        for view, r in [(packed, ref), (packed * 2, ref * 2), (packed * -0.5, ref * -0.5), (packed * 1j, ref * 1j),
                        (packed.conj(), ref.conj())]:
            for f, g in [(pc.sum, np.sum), (pc.nansum, np.nansum), (pc.mean, np.mean), (pc.norm, np.linalg.norm)]:
                np.testing.assert_allclose(f(view), g(r), rtol=tol, atol=tol * n)
            assert pc.count_nonzero(view) == np.count_nonzero(r)


def test_hermitian_sum_keeps_an_inf_or_nan_part_of_the_mirror():
    a = np.zeros((4, 4), complex)
    a[0, 1] = complex(1.0, np.inf)
    a[1, 2] = complex(np.nan, 1.0)
    m = pc.matrix(a)
    h = m + m.H
    assert type(h) is pc.HermitianMatrix
    ref = a + a.conj().T
    np.testing.assert_array_equal(pc.sum(h), np.sum(ref))
    np.testing.assert_array_equal(pc.nansum(h), np.nansum(ref))


# Catalog 565, 569: the lines of a packed kind (symmetric, antisymmetric, Hermitian, skew-Hermitian)
# come from its stored rows only, read once: line q is column q above the diagonal (mirrored for
# rows) then row q (mirrored past the diagonal for columns). Sizes give one block, several blocks,
# and blocks of several tiles (n = 3000). Integers with ties for the positions.
_LINE_OPS = [("sum", np.sum), ("max", np.max), ("min", np.min), ("argmax", np.argmax), ("argmin", np.argmin),
             ("count_nonzero", np.count_nonzero), ("mean", np.mean), ("var", np.var), ("ptp", np.ptp),
             ("prod", np.prod), ("nansum", np.nansum), ("nanmax", np.nanmax)]
_EXACT = ("argmax", "argmin", "count_nonzero")


@pytest.mark.parametrize("n", [2, 5, 300, 3000])
@pytest.mark.parametrize("dt", [np.float64, np.float32, np.int32])
def test_line_reductions_of_a_packed_kind_read_its_stored_rows(dt, n, rng):
    if dt == np.int32:
        base = rng.integers(-3, 4, (n, n)).astype(dt)
    else:
        base = (1 + 0.01 * rng.standard_normal((n, n))).astype(dt)
    ops = _LINE_OPS if n <= 300 else [op for op in _LINE_OPS if op[0] in ("sum", "max", "argmin", "count_nonzero")]
    for make, ref in [(pc.symmetric, base + base.T), (pc.antisymmetric, base - base.T)]:
        packed = make(ref)
        for view, r in [(packed, ref), (packed.T, ref.T), (packed * 2, ref * 2)]:
            for name, g in ops:
                if name == "prod" and dt == np.int32:
                    continue  # (overflow: its own tests)
                for axis in (0, 1):
                    got, want = np.asarray(getattr(pc, name)(view, axis=axis)), g(r, axis=axis)
                    msg = f"{make.__name__} {name} {axis}"
                    if name in _EXACT or (dt == np.int32 and name not in ("mean", "var")):
                        np.testing.assert_array_equal(got, want, err_msg=msg)
                    else:
                        tol = 1e-4 if dt == np.float32 else 1e-10
                        np.testing.assert_allclose(got, want, rtol=tol, atol=tol, err_msg=msg)


@pytest.mark.parametrize("n", [3, 300, 3000])
def test_line_reductions_of_a_packed_hermitian_kind_read_its_stored_rows(n, rng):
    base = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    for ref in [base + base.conj().T, base - base.conj().T]:
        packed = pc.hermitian(ref) if np.allclose(ref, ref.conj().T) else pc.matrix(base) - pc.matrix(base).H
        for view, r in [(packed, ref), (packed.T, ref.T), (packed * -0.5, ref * -0.5), (packed * 1j, ref * 1j)]:
            fs = [(pc.sum, np.sum), (pc.mean, np.mean), (pc.count_nonzero, np.count_nonzero), (pc.prod, np.prod)]
            for f, g in fs:
                if f is pc.prod and n > 3:
                    continue
                for axis in (0, 1):
                    np.testing.assert_allclose(np.asarray(f(view, axis=axis)), g(r, axis=axis), rtol=1e-10, atol=1e-9)


@pytest.mark.parametrize("dt", [np.float64, np.int32])
def test_row_extremes_and_deviations_of_a_large_packed_kind(dt, rng):
    # Rows of a packed kind by accumulators without lanes (extremes, positions, var) take the
    # mirrored parts from n = 6,144 (below: full rows, faster in memory); ties for the positions.
    n = 6200
    base = rng.integers(-3, 4, (n, n)).astype(dt)
    for make, ref in [(pc.symmetric, base + base.T), (pc.antisymmetric, base - base.T)]:
        packed = make(ref)
        for name, g in [("max", np.max), ("argmax", np.argmax), ("argmin", np.argmin), ("var", np.var)]:
            for axis in (0, 1):
                got, want = np.asarray(getattr(pc, name)(packed, axis=axis)), g(ref, axis=axis)
                if name == "var":
                    np.testing.assert_allclose(got, want, rtol=1e-12, err_msg=f"{make.__name__} {name} {axis}")
                else:
                    np.testing.assert_array_equal(got, want, err_msg=f"{make.__name__} {name} {axis}")


@pytest.mark.parametrize("dt", [np.float32, np.complex64])
def test_line_sums_of_a_lazy_narrow_float_difference_keep_numpy_accuracy(dt, rng):
    # Catalog 575: sum(A - A.T, axis) of float32 was ones @ A - ones @ A.T, each rounded to float32
    # first (4.6e-3 off at n = 3,000, values near 1, NumPy 1e-5): the terms' lines in double now.
    n = 3000
    a = (0.5 + rng.random((n, n))).astype(dt)
    if dt == np.complex64:
        a = a + 1j * (0.5 + rng.random((n, n))).astype(np.float32)
    m = pc.matrix(a)
    exact = a.astype(np.complex128 if dt == np.complex64 else np.float64)
    for expr, ref in [(m - m.T, exact - exact.T), (m + m.T, exact + exact.T), ((m - m.T) * 3, 3 * (exact - exact.T)),
                      (m - pc.matrix(a.T.copy()) + m, exact - exact.T + exact)]:
        for axis in (0, 1):
            got = pc.sum(expr, axis=axis)
            assert str(got.dtype) == str(pc.matrix(a).dtype)
            want = ref.sum(axis=axis)
            tol = 4 * np.abs(want).max() * 6e-8  # (a few float32 ulps of the largest line)
            np.testing.assert_allclose(np.asarray(got).astype(want.dtype), want, rtol=0, atol=tol)


def test_whole_argmax_of_a_symmetric_matrix_reads_its_upper_half(rng):
    base = rng.integers(0, 3, (70, 70)).astype(np.float64)
    s = pc.symmetric(base + base.T)
    ref = base + base.T
    for f, g in [(pc.argmax, np.argmax), (pc.argmin, np.argmin)]:
        assert f(s) == g(ref)
        assert f(s * -1) == g(-ref)
