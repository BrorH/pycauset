"""Regression tests of half precision and complex operands."""
from __future__ import annotations

import warnings

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import requires_lazy, to_np


@pytest.mark.parametrize("dtype", ["float16", "float32", "float64", "int16", "int64", "complex64"])
@pytest.mark.parametrize("step", [1, -1, 2, -2])
def test_vector_arith_with_numpy_operand(dtype, step):
    """`v + array` imports the array through the one shared importer (numpy_import.hpp,
    review 4.2: bind_vector had a diverging copy with an unsigned stride and a float32 ->
    float64 branch)."""
    base = np.arange(8).astype(dtype)
    x = base[::step]
    v = pc.vector(np.ones(len(x), dtype=dtype))
    got = v + x
    want = np.ones(len(x), dtype=dtype) + x
    assert np.asarray(got).dtype == want.dtype
    np.testing.assert_array_equal(np.asarray(got), want)


def test_float_and_complex_vector_views_stay_views(tmp_path):
    """-v, 2.5 * v and v.conj() of float / complex vectors are O(1) views (they were written
    out: complex -v took 12 ms for 1M elements); reads, writes, save / load see the view."""
    z = np.array([1 + 2j, -0.0 + 0j, 3 - 1j])
    v = pc.vector(z)
    neg = -v
    np.testing.assert_array_equal(np.asarray(neg), -z)
    np.testing.assert_array_equal(np.asarray(v * 2.5), z * 2.5)
    np.testing.assert_array_equal(np.asarray(v.conj()), z.conj())
    assert neg.dot(v) == pytest.approx(np.dot(-z, z))
    pc.save(neg, tmp_path / "n.pycauset")
    np.testing.assert_array_equal(np.asarray(pc.load(tmp_path / "n.pycauset")), -z)
    neg[0] = 5.0  # a write folds the view into the writer's own copy
    np.testing.assert_array_equal(np.asarray(neg), np.array([5.0, *(-z[1:])]))
    np.testing.assert_array_equal(np.asarray(v), z)
    f = pc.vector(np.array([0.0, -0.0, 1.5]))
    np.testing.assert_array_equal(np.signbit(np.asarray(-f)), np.signbit(-np.array([0.0, -0.0, 1.5])))


def test_complex32_bulk_reads_match_numpy():
    """complex_float16 matrices (two float16 planes) are read in bulk by whole-matrix kernels;
    values match NumPy's complex64 on data exact in float16."""
    a = ((np.arange(36).reshape(6, 6) % 7) / 4 + 1j * ((np.arange(36).reshape(6, 6) % 5) / 8)).astype(np.complex64)
    m = pc.matrix(a, dtype="complex_float16")
    for got, want in [(m, a), (m.T, a.T)]:
        np.testing.assert_allclose(np.asarray(got + (1 + 1j)), want + (1 + 1j), rtol=1e-3)
        np.testing.assert_allclose(np.asarray(got * 2), want * 2, rtol=1e-3)
        assert complex(pc.sum(got)) == pytest.approx(complex(want.sum()), rel=1e-3)
        np.testing.assert_allclose(np.asarray(got + got), want + want, rtol=1e-3)


@pytest.mark.parametrize("dtype", ["bool", "int8", "uint64", "float16", "float64", "complex_float16", "complex128"])
@pytest.mark.parametrize("storage", ["ram", "file"])
def test_zeros_needs_no_fill(dtype, storage):
    """pc.zeros relies on new storage being zero (it filled every byte again: 18 ms for
    4000 x 4000, NumPy 0). RAM is calloc'd; a new file is sized, not written."""
    previous = pc._native._set_thread_placement(-1)
    if storage == "file":
        pc._native._set_thread_placement(1)
    try:
        for shape in ((70, 3), (5,)):
            z = pc.zeros(shape, dtype=dtype)
            assert not np.any(to_np(z))
    finally:
        pc._native._set_thread_placement(previous)


def test_3_8_C3_vector_keeps_the_matrix_rules():
    assert pc.vector([1, 2]).dtype == "int32"
    assert pc.vector([True, False]).dtype == "bool"
    assert pc.vector([1 + 2j]).dtype == "complex_float64"
    assert pc.vector([np.float32(1.5)]).dtype == "float32"
    v = pc.vector([1 + 2j, 3], dtype="complex_float16")
    assert v.dtype == "complex_float16" and np.allclose(np.asarray(v), [1 + 2j, 3])
    np.testing.assert_array_equal(np.asarray(pc.vector(np.arange(4), dtype="float32")), np.arange(4.0))


def test_4_1e_complex_float16_is_one_generic_class(tmp_path):
    """Dense complex_float16 had hand-written classes with split real / imaginary
    float16 planes; it is DenseMatrix<complex_half> / DenseVector<complex_half> now, interleaved
    like every structured complex_float16 class. Same values everywhere."""
    rng = np.random.default_rng(5)
    a = (rng.standard_normal((7, 5)) + 1j * rng.standard_normal((7, 5))).astype(np.complex64)
    q = a.real.astype(np.float16).astype(np.float32) + 1j * a.imag.astype(np.float16).astype(np.float32)
    m = pc.matrix(a, dtype="complex_float16")
    assert type(m) is pc.DenseMatrix and m.dtype == "complex_float16"
    assert pc._native._storage_bytes(m) == 7 * 5 * 4  # interleaved float16 pairs
    np.testing.assert_array_equal(np.asarray(m), q)  # exported as complex64, exactly
    np.testing.assert_array_equal(np.asarray(m.T), q.T)
    np.testing.assert_array_equal(np.asarray(m * 2), (q * 2).astype(np.complex64))
    s = m + m  # element-wise, rounded once to complex32
    np.testing.assert_array_equal(np.asarray(s), (q + q).astype(np.complex64))
    v = pc.vector(a[0], dtype="complex_float16")
    np.testing.assert_array_equal(np.asarray(v), q[0])
    v[1] = 3 - 2j
    assert complex(v[1]) == 3 - 2j
    w = m * 1j  # a view; a write folds it and keeps the imaginary parts
    w[0, 0] = 1 + 1j
    assert complex(w[0, 0]) == 1 + 1j and complex(w[1, 1]) == complex(q[1, 1] * 1j)
    h = np.array([[1, 2 + 1j], [2 - 1j, 3]], dtype=np.complex64)
    herm = pc.hermitian(pc.matrix(h, dtype="complex_float16"))  # pack_as row copy
    assert herm.dtype == "complex_float16"
    np.testing.assert_array_equal(np.asarray(herm), h)
    # windows of structured complex_float16 matrices (a gather copy) keep their imaginary parts
    t = pc._native._pack_as(pc.matrix(a[:5, :5], dtype="complex_float16"), "triangular", True)
    np.testing.assert_array_equal(np.asarray(t[1:3, 0:4]), np.triu(q[:5, :5])[1:3, 0:4])
    u = pc.UnitVector(3, 1, dtype="complex_float16") * (2 + 1j)
    np.testing.assert_array_equal(np.asarray(u + u), np.array([0, 4 + 2j, 0], dtype=np.complex64))
    path = tmp_path / "c16.pycauset"
    pc.save(m, path)
    np.testing.assert_array_equal(np.asarray(pc.load(path)), q)


def test_N7_complex_structured_results():
    """Review N.7: element-wise results of structured complex operands were always
    dense, and with a view operand (conj, a scale) some raised "Unsupported result type in
    binary_op_impl"; complex multiples of causal / triangular matrices were dense too. They keep
    the structure their zero pattern or symmetry implies now, with NumPy's values."""
    rng = np.random.default_rng(10)
    n = 6
    z = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    up = np.triu(z)
    T = pc._native._pack_as(pc.matrix(up), "triangular", True)
    S = pc._native._pack_as(pc.matrix(z + z.T), "symmetric")
    D = pc.diag(pc.diagonal(pc.matrix(np.diag(np.diag(z)))))
    cases = [
        (lambda: T + T, pc.TriangularMatrix, up + up),
        (lambda: T * T.conj(), pc.TriangularMatrix, up * up.conj()),
        (lambda: T - 2 * T, pc.TriangularMatrix, up - 2 * up),
        (lambda: S + S.conj(), pc.SymmetricMatrix, (z + z.T) + (z + z.T).conj()),
        (lambda: S * (1j * S), pc.SymmetricMatrix, (z + z.T) * (1j * (z + z.T))),
        (lambda: D * S, pc.DiagonalMatrix, np.diag(np.diag(z)) * (z + z.T)),
        (lambda: T + D, pc.TriangularMatrix, up + np.diag(np.diag(z))),
    ]
    for f, cls, ref in cases:
        r = f()
        assert type(r) is cls and r.dtype == "complex_float64", (type(r), cls)
        np.testing.assert_allclose(np.asarray(r), ref, rtol=1e-14, atol=1e-14)
    tt = T @ T  # complex upper @ upper: the dense GEMM packed into the triangle (NumPy's values)
    assert type(tt) is pc.TriangularMatrix and tt.dtype == "complex_float64"
    np.testing.assert_allclose(np.asarray(tt), up @ up, rtol=1e-13, atol=1e-13)
    st = pc._native._pack_as(pc.matrix(np.triu(z, 1)), "triangular", False)
    assert np.asarray(st @ T).tolist() == np.asarray(pc.matrix(np.triu(z, 1)) @ pc.matrix(up)).tolist()
    assert type(st @ T) is pc.TriangularMatrix
    c = pc.causal_matrix(np.triu(rng.random((n, n)) < 0.5, 1))
    r = (0.5 - 2j) * c
    assert type(r) is pc.TriangularMatrix and r.dtype == "complex_float64"
    np.testing.assert_array_equal(np.asarray(r), (0.5 - 2j) * np.asarray(c))


def test_pickling_keeps_complex_float16():
    """complex_float16 exports as complex64 (NumPy has no complex32): a pickled complex_float16
    matrix or vector came back complex_float32. The pickle carries the dtype name."""
    import copy
    import pickle

    for x in (pc.matrix(np.arange(4.0).reshape(2, 2) + 1j, dtype="complex_float16"),
              pc.vector(np.arange(3.0) - 1j, dtype="complex_float16")):
        for f in (lambda y: pickle.loads(pickle.dumps(y)), copy.deepcopy):
            r = f(x)
            assert type(r) is type(x) and r.dtype == "complex_float16"
            np.testing.assert_array_equal(to_np(r), to_np(x))


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
def test_single_precision_structured_matvec_reads_the_packed_storage(dtype):
    # float32 / complex64 structured matrices were written out to an n x n dense
    # matrix before every matvec / vecmat (a float32 symmetric 0.67 ms at n = 1024); the packed
    # kernel now runs in the result type (NumPy's single-precision values, to rounding).
    rng = np.random.default_rng(5)
    n = 140
    a = rng.random((n, n)).astype(dtype)
    if dtype == "complex64":
        a = (a + 1j * rng.random((n, n))).astype(dtype)
    x = rng.random(n).astype(np.float32 if dtype == "float32" else np.complex64)
    X = pc.vector(x)
    up = np.triu(a, 1)
    kinds = [("triangular", np.triu(a), True), ("triangular", up, False),
             ("symmetric", np.triu(a) + up.T, False), ("antisymmetric", up - up.T, False)]
    if dtype == "complex64":
        kinds.append(("hermitian", np.triu(a, 1) + np.triu(a, 1).conj().T + np.diag(np.diag(a).real), False))
    wide = np.complex128
    for st, ref, diag in kinds:
        M = pc._native._pack_as(pc.matrix(ref.astype(dtype)), st, diag)
        for Mv, r in ((M, ref), (M.T, ref.T), (M * 2, ref * 2)):
            y = Mv @ X
            assert y.dtype == dtype
            np.testing.assert_allclose(to_np(y), r.astype(wide) @ x.astype(wide), rtol=1e-4, atol=1e-3)
            np.testing.assert_allclose(to_np(X @ Mv), x.astype(wide) @ r.astype(wide), rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("dt", ["complex_float32", "complex_float64"])
def test_complex_symmetric_family_matvec_fused(dt):
    # Complex symmetric / antisymmetric / Hermitian / skew-Hermitian matrix-vector
    # products ran a BLAS dot and a separate scatter per stored row (0.62-0.78x NumPy's dense gemv
    # at n = 4000); now the fused four-row pass of the real case on the interleaved parts (the
    # scatter conjugated for the Hermitian kinds; 1.0-1.4x). Sizes at and off the four-row groups,
    # M @ v, v @ M and the transposes, against NumPy.
    from tests.atlas import atlas as A

    old = A.N
    try:
        for n in (4, 5, 71, 130):
            A.N = n
            for st in ("symmetric", "antisymmetric", "hermitian", "skew_hermitian"):
                X = A.build(st, dt, A.reference(st, dt, 2), 2)
                x = np.asarray(X).astype(np.complex128)
                rng = np.random.default_rng(n)
                v = rng.random(n) + 1j * rng.random(n)
                V = pc.vector(v.astype(np.asarray(X).dtype))
                vv = np.asarray(V).astype(np.complex128)
                tol = 1e-5 if dt == "complex_float32" else 1e-12
                scale = np.max(np.abs(x)) * np.max(np.abs(vv)) * n
                for got, want in ((X @ V, x @ vv), (V @ X, vv @ x), (X.T @ V, x.T @ vv), (X.H @ V, x.conj().T @ vv)):
                    assert np.max(np.abs(np.asarray(got) - want)) <= tol * scale, (st, n)
    finally:
        A.N = old


@pytest.mark.parametrize("dt", ["float16", "complex_float16"])
def test_half_scalar_ops_in_spans_are_bit_exact(dt):
    # A plain half-precision operand with a result of its own dtype converts in spans
    # (F16C where present) and computes in double as the wide path did (complex32 X + 3 at
    # n = 1024 2.4 -> 0.61 ms). Bit-exact against double arithmetic rounded float -> half.
    rng = np.random.default_rng(23)
    cplx = dt == "complex_float16"
    a = rng.standard_normal((200, 300)) * 300
    if cplx:
        a = a + 1j * rng.standard_normal((200, 300))
    a = a.astype(np.complex64 if cplx else np.float32)
    a.flat[:3] = [np.inf, np.nan, 6.5e4]
    X = pc.matrix(a, dtype=dt)
    x = np.asarray(X).astype(np.complex128 if cplx else np.float64)
    ks = (3, -2.5, 1e-3) + ((1.5 - 2j),) * cplx
    for k in ks:
        with np.errstate(all="ignore"):
            for got, want in ((X + k, x + k), (k - X, k - x), (X - k, x - k)):
                assert got.dtype == dt
                g = np.asarray(got)
                w = want.astype(np.complex64 if cplx else np.float32)
                for gp, wp in ((g.real, w.real), (g.imag, w.imag)) if cplx else ((g, w),):
                    gh, wh = gp.astype(np.float16), wp.astype(np.float16)
                    assert (np.isnan(gh) == np.isnan(wh)).all()
                    np.testing.assert_array_equal(gh[~np.isnan(gh)].view(np.uint16), wh[~np.isnan(wh)].view(np.uint16))


def test_complex32_dot_in_blocks():
    # complex32 . complex32 widens blocks of halves to floats and sums in double (it
    # took the general 1 x n @ n x 1 product: 0.05x NumPy's complex64 dot). Conjugated operands
    # follow ?dotc's rule; the result is complex32, rounded once.
    rng = np.random.default_rng(60)
    for n in (1, 7, 5000, 70000):
        z = (rng.random(n) - 0.5 + 1j * (rng.random(n) - 0.5)).astype(np.complex64)
        w = (rng.random(n) - 0.5 + 1j * (rng.random(n) - 0.5)).astype(np.complex64)
        Z, W = pc.vector(z, dtype="complex_float16"), pc.vector(w, dtype="complex_float16")
        zz, ww = np.asarray(Z).astype(np.complex128), np.asarray(W).astype(np.complex128)
        for got, want in ((pc.dot(Z, W), zz @ ww), (pc.dot(Z.conj(), W), zz.conj() @ ww),
                          (pc.dot(Z, W.conj()), zz @ ww.conj()), (pc.dot(Z.conj(), W.conj()), np.conj(zz @ ww))):
            assert abs(complex(got) - want) <= 2e-3 * max(1.0, abs(want))


@pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "int8"])
def test_real_matrix_times_a_complex_scalar_is_numpys(dtype):
    # A real x times a complex s is (x sr - 0 si, x si + 0 sr) (no full complex
    # product per element), and float32 -> complex64 takes the contiguous kernel. NumPy's values,
    # with inf / nan in the matrix or the scalar; dense, transposed and triangular sources.
    rng = np.random.default_rng(72)
    n = 37
    a = rng.integers(-5, 6, (n, n)).astype(np.float64)
    if dtype.startswith("float"):
        a[0, 0], a[1, 2], a[3, 1] = np.inf, -np.inf, np.nan
    x = a.astype(dtype)
    M = pc.matrix(x)
    T = pc.TriangularMatrix(n, dtype=dtype, has_diagonal=True)
    pc._native._debug_fill(T, np.triu(x).astype(np.complex128))
    for s in (1.5j, complex(-2, 0.5), complex(0, -1), complex(np.inf, 1), complex(1, np.nan)):
        with np.errstate(invalid="ignore", over="ignore"):
            up = np.triu(np.ones((n, n), bool))
            for P, y, stored in ((M, x, None), (M.T, x.T, None), (T, np.triu(x), up), (T.T, np.triu(x).T, up.T)):
                want = y * s if stored is None else np.where(stored, y * s, 0)  # structural zeros: 0
                got = np.asarray(P * s)
                assert got.dtype == want.dtype
                np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("n", [1, 2, 129, 300])
def test_conjugated_complex_triangles_multiply_without_a_copy(n):
    # conj(A) @ conj(B) of complex triangles: the conjugation is BLAS's conj op inside the block-row
    # ?gemm and a factor is conjugated onto the product, as for dense operands; each operand was
    # written out first (complex64 n = 384 2.4 ms, NumPy 0.97). One or both conjugated, under
    # complex factors (conj(A * s) is conj(A) * conj(s)), strict and with diagonals; the product
    # stays triangular. Small integer values: every sum is exact.
    rng = np.random.default_rng(n + 3)
    for dtype in ("complex_float32", "complex_float64"):
        np_dt = np.complex64 if dtype == "complex_float32" else np.complex128
        def tri(k):
            return np.triu(rng.integers(-3, 4, (n, n)) + 1j * rng.integers(-3, 4, (n, n)), k).astype(np_dt)
        u, s = tri(0), tri(1)
        U = pc._native._pack_as(pc.matrix(u), "triangular", True)
        S = pc._native._pack_as(pc.matrix(s), "triangular", False)
        cases = ((U.conj(), U.conj(), u.conj(), u.conj()), (U.conj(), S, u.conj(), s),
                 (S, U.conj(), s, u.conj()), (S.conj(), S.conj(), s.conj(), s.conj()),
                 ((U * 2j).conj(), (S * (1 - 1j)).conj(), (u * 2j).conj(), (s * (1 - 1j)).conj()),
                 (U.conj() * 2j, U * 3, u.conj() * 2j, u * 3))
        for X, Y, x, y in cases:
            R = X @ Y
            assert type(R).__name__ == "TriangularMatrix", (dtype, n)
            want = x.astype(np.complex128) @ y.astype(np.complex128)
            np.testing.assert_array_equal(to_np(R).astype(np.complex128), want, err_msg=f"{dtype} {n}")


def test_complex_division_is_smiths_method_without_branches():
    # Complex division picks Smith's order and NumPy's zero-denominator case by selects, not
    # branches, so a loop of divisions vectorizes (complex64 2 / v of 2^20 random values: 26 ms on
    # one thread, a mispredicted branch every other element and a call per element; NumPy 7.6).
    # The same operations in each order: NumPy's values, signed zeros, infinities and NaNs
    # included, for every pair of special parts, random values in both orders, under views, for
    # vector / vector, scalar / vector and vector / scalar.
    specials = [0.0, -0.0, 1.0, -2.5, 3.0, np.inf, -np.inf, np.nan, 1e-30, -7e30]
    parts = np.array([complex(r, i) for r in specials for i in specials])
    rng = np.random.default_rng(23)
    for dt in (np.complex64, np.complex128):
        x = np.repeat(parts, parts.size)
        y = np.tile(parts, parts.size)
        r = rng.standard_normal(3000) * 10.0 ** rng.integers(-3, 4, 3000)
        q = rng.standard_normal(3000) * 10.0 ** rng.integers(-3, 4, 3000)
        x = np.concatenate([x, r + 1j * q]).astype(dt)
        y = np.concatenate([y, q + 1j * r]).astype(dt)

        def same(got, want, what):
            got = to_np(got)
            assert got.dtype == want.dtype, what
            for g, w in ((got.real, want.real), (got.imag, want.imag)):
                assert np.array_equal(np.isnan(g), np.isnan(w)), what
                ok = ~np.isnan(w)
                np.testing.assert_array_equal(g[ok], w[ok], err_msg=what)
                assert np.array_equal(np.signbit(g[ok]), np.signbit(w[ok])), what

        X, Y = pc.vector(x), pc.vector(y)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            same(X / Y, x / y, f"{dt} x / y")
            for k in (2.0, 1 - 3j, -0.5j):
                same(k / Y, (k / y).astype(dt), f"{dt} {k} / y")
                same(Y / k, (y / k).astype(dt), f"{dt} y / {k}")
            same(2.0 / Y.conj(), (2.0 / np.conj(y)).astype(dt), f"{dt} 2 / conj(y)")
            same(2.0 / (Y * 2.5), (2.0 / (y * dt(2.5))).astype(dt), f"{dt} 2 / (2.5 y)")


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex_packed_matvec_matches_numpy_at_every_length(dtype):
    # The packed matrix-vector kernel reads four stored rows at a time. Its complex loop is
    # written over SIMD lanes for MSVC, which left it scalar (a complex64 Hermitian matrix times
    # a vector at n = 1024 took 0.20 ms, NumPy 0.10), with the scalar loop as the tail. Every
    # length around the lane widths, every packed complex class and view, both products, against
    # NumPy; the operands are small integers, so every sum is exact and the values are equal
    # whatever the order of the lanes.
    rng = np.random.default_rng(41)
    for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 16, 17, 23, 37, 70):
        base = (rng.integers(-3, 4, (n, n)) + 1j * rng.integers(-3, 4, (n, n))).astype(dtype)
        up, strict = np.triu(base), np.triu(base, 1)
        refs = [(pc.TriangularMatrix, {"has_diagonal": True}, up),
                (pc.TriangularMatrix, {"has_diagonal": False}, strict),
                (pc.SymmetricMatrix, {}, up + strict.T), (pc.AntiSymmetricMatrix, {}, strict - strict.T),
                (pc.HermitianMatrix, {}, strict + strict.conj().T + np.diag(up.diagonal().real)),
                (pc.SkewHermitianMatrix, {}, strict - strict.conj().T + 1j * np.diag(up.diagonal().imag))]
        v = (rng.integers(-3, 4, n) + 1j * rng.integers(-3, 4, n)).astype(dtype)
        V = pc.vector(v)
        for cls, kwargs, ref in refs:
            ref = ref.astype(dtype)
            m = cls(n, dtype=dtype, **kwargs)
            for i, j in zip(*np.nonzero(np.triu(ref))):
                m[int(i), int(j)] = ref[i, j].item()
            views = [(m, ref), (m.T, ref.T), (m.conj(), ref.conj()), (m.H, ref.conj().T), (2.5 * m, dtype(2.5) * ref),
                     ((1 - 2j) * m.conj(), dtype(1 - 2j) * ref.conj())]
            for q, (X, x) in enumerate(views):
                name = f"{cls.__name__} {kwargs} n={n} view {q}"
                got = to_np(X @ V)
                assert got.dtype == dtype, name
                np.testing.assert_array_equal(got.ravel(), x @ v, err_msg=name)
                np.testing.assert_array_equal(to_np(V @ X).ravel(), v @ x, err_msg=name)


def test_hermitian_classes_default_to_complex128():
    # HermitianMatrix(n) and SkewHermitianMatrix(n) raised: the shared constructor's default
    # dtype was float64, which neither class has.
    for cls in (pc.HermitianMatrix, pc.SkewHermitianMatrix):
        m = cls(3)
        assert type(m) is cls and m.dtype == "complex_float64" and m.shape == (3, 3)
        assert not to_np(m).any()
    assert pc.SymmetricMatrix(3).dtype == "float64"  # the real classes keep float64
    assert pc.AntiSymmetricMatrix(3).dtype == "float64"


def test_half_precision_mixed_with_a_wider_float_widens():
    # float16 with float32 was float16 (three digits, inf from 65,504; maintainer 2026-12-05:
    # follow NumPy). float32 with float64 stays float32.
    h = np.full((3, 3), 1.0009765625, np.float16)
    w = np.full((3, 3), 70000.0, np.float32)
    got = pc.matrix(h) + pc.matrix(w)
    assert got.dtype == "float32" and np.array_equal(to_np(got), h + w)
    assert (pc.matrix(h) + np.float32(1)).dtype == "float32"
    assert (pc.matrix(h) * pc.matrix(np.ones((3, 3)))).dtype == "float64"
    assert (pc.vector(h[0]) + pc.vector(w[0])).dtype == "float32"
    ch = pc.matrix(h.astype(np.complex64)).astype("complex_float16")
    assert (ch + pc.matrix(np.ones((3, 3), np.complex128))).dtype == "complex_float64"
    assert (ch + pc.matrix(np.ones((3, 3), np.float32))).dtype == "complex_float32"
    assert (pc.matrix(np.ones((3, 3), np.float32)) + pc.matrix(np.ones((3, 3)))).dtype == "float32"
    assert (pc.matrix(h) * 1.5).dtype == "float16"  # a Python float stays weak


def test_structured_constructors_read_the_mirrored_half_of_a_structured_input():
    # pc.symmetric / antisymmetric / hermitian compared a structured input with its transpose
    # read through the transposed flag, which the symmetric family and C +- C.T do not read
    # (their transpose is a factor and a conjugation): the mirrored half was read as a copy of
    # the stored half. pc.symmetric(0.5 * (C - C.T)) returned a SymmetricMatrix;
    # pc.hermitian(0.5j * (C - C.T)) and pc.antisymmetric(C - C.T) were refused.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = pc.spacetime.MinkowskiDiamond(2).sprinkle(5, seed=1).C
        d = c - c.T
        big = pc.spacetime.MinkowskiDiamond(2).sprinkle(400, seed=2).C  # more rows than one block of the check
        k = np.array([[0.0, 2.0, -1.0], [-2.0, 0.0, 3.0], [1.0, -3.0, 0.0]])
        h = np.array([[1.0, 2 + 1j], [2 - 1j, 3.0]])
        s = np.array([[1.0, 2.0], [2.0, 3.0]])
        inputs = [d, 0.5 * d, 0.5j * d, c + c.T, pc.materialize(d), big - big.T, big + big.T,
                  pc.antisymmetric(k), pc.antisymmetric(k).T, pc.hermitian(h), pc.hermitian(h).T,
                  pc.hermitian(h).conj(), pc.symmetric(s), pc.symmetric(s.astype(np.complex128)) * 1j]
        for x in inputs:
            v = to_np(x)  # small integers, halves and imaginary units: NumPy's checks are exact
            for f, holds, cls in ((pc.symmetric, np.array_equal(v, v.T), pc.SymmetricMatrix),
                                  (pc.antisymmetric, np.array_equal(v, -v.T), pc.AntiSymmetricMatrix),
                                  (pc.hermitian, np.array_equal(v, v.conj().T), pc.HermitianMatrix)):
                if not holds:
                    with pytest.raises(ValueError):
                        f(x)
                    continue
                got = f(x)
                assert type(got) is cls, (f.__name__, x)
                assert f is pc.hermitian or got.dtype == x.dtype, (f.__name__, x)
                np.testing.assert_array_equal(to_np(got), v)
    with pytest.raises(ValueError, match="not symmetric"):
        pc.symmetric(0.5 * d)


@pytest.mark.parametrize("dt", ["float16", "complex_float16"])
@pytest.mark.parametrize("vdt", [np.int32, np.int64, np.uint32, np.float64])
def test_half_structured_matrix_times_a_wide_vector_is_computed_in_double(dt, vdt):
    # A float16 / complex_float16 structured matrix @ a float64 or 32 / 64-bit integer vector is
    # float64 / complex128 (NumPy's dtype), but the half kernel read the vector in single
    # precision: 2**24 + 1 came out 2**24 (the dense class was right).
    big = 2**24 + 1
    x = pc.vector(np.array([3, big], vdt))
    S = pc.SymmetricMatrix(2, dtype=dt)
    S[0, 1] = 1.0
    T = pc.TriangularMatrix(2, dtype=dt)
    T[0, 1] = 1.0
    assert to_np(S @ x).tolist() == [big, 3]
    assert to_np(x @ S).tolist() == [big, 3]
    assert to_np(T @ x).tolist() == [big, 0]
    assert to_np(x @ T).tolist() == [0, 3]
    assert (S @ pc.vector(np.array([3, 100], np.int8))).dtype == dt  # a half result keeps the half kernel


def test_a_python_scalar_a_half_or_single_dtype_cannot_hold_is_numpys_rounded_value():
    # NumPy 2 rounds a Python scalar to float32 / float16 first; one past the range
    # is inf, one below it 0 (float32 [0, inf] * 1e-50: [0, nan]; it was [0, inf]).
    a = np.array([1e30, 0.0, np.inf], np.float32)
    h = np.array([0.0, 1.0], np.float16)
    c = np.array([1 + 1j, np.inf], np.complex64)
    with np.errstate(all="ignore"):
        for k in (1e-50, 1e39, 5e-324, 1e-30, 3.0):
            for got, want in ((pc.vector(a) * k, a * k), (pc.vector(a) / k, a / k), (k * pc.vector(a), k * a)):
                assert np.array_equal(np.asarray(got), want, equal_nan=True), k
        for got, want in ((pc.vector(h) / 1e-8, h / 1e-8), (pc.vector(h) * 1e5, h * 1e5),
                          (pc.vector(h) * 70000, h * 70000), (pc.vector(c) * (1e300 + 1e300j), c * (1e300 + 1e300j))):
            assert np.array_equal(np.asarray(got), want, equal_nan=True)
        assert np.asarray(pc.matrix(np.array([[0.0, np.inf]], np.float32)) * 1e-50)[0, 0] == 0
        assert np.isnan(np.asarray(pc.matrix(np.array([[0.0, np.inf]], np.float32)) * 1e-50)[0, 1])


def test_a_scalar_that_changes_the_dtype_keeps_the_class():
    # int32 T * inf, causal C * inf, float64 T * np.float32(inf), bool D * np.float16(2),
    # int8 T / np.float16(-7), float16 T * np.float32(2) were dense (the dtype-keeping float views
    # stayed triangular): the kernels kept the class only where 0 op s is 0, and a structural zero
    # times anything is 0 (R1.md §8). Values: NumPy's, the structural zeros 0.
    n = 4
    c = np.triu(np.ones((n, n), bool), 1)
    c[0, 3] = False  # a stored False: False * inf is nan
    C = pc.causal_matrix(c)

    def tri(dt):
        T = pc.TriangularMatrix(n, dtype=dt)
        T[0, 1], T[1, 3] = 3, -2  # T[0, 2] a stored 0
        return T

    Di = pc.diag(pc.vector(np.array([1, 0, 2, -3], np.int32)))
    Db = pc.diag(pc.vector(np.array([True, False, True, True])))
    S_upper, S_diag = ~np.triu(np.ones((n, n), bool), 1), ~np.eye(n, dtype=bool)
    cases = [(C, S_upper, np.inf, "*"), (C, S_upper, np.nan, "*"), (tri("int32"), S_upper, np.inf, "*"),
             (tri("float64"), S_upper, np.float32(np.inf), "*"), (tri("int8"), S_upper, np.float16(-7), "/"),
             (tri("float16"), S_upper, np.float32(2), "*"), (Db, S_diag, np.float16(2), "*"),
             (Di, S_diag, np.inf, "*"), (tri("int64"), S_upper, np.nan, "*")]
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for M, S, k, op in cases:
            R = M * k if op == "*" else M / k
            assert type(R) is type(M), (M.dtype, k, op, type(R))
            E = np.asarray(M)
            want = np.where(S, 0.0, (E * k if op == "*" else E / k).astype(float))
            np.testing.assert_array_equal(np.asarray(R).astype(float), want, err_msg=f"{M.dtype} {k} {op}")


def test_a_complex_closure_times_a_single_precision_vector_is_complex64():
    # 3j * (C + C.T) @ v (and v @ it) with v float32 (or complex64) gave complex128;
    # the product rule (DType System §4.3) gives complex64, as for the same matrix written out.
    # (Fixed with 239 / 240: the single-precision product rounds the double operand first.)
    a = (np.random.default_rng(6).random((70, 70)) < 0.3)
    C = pc.causal_matrix(np.triu(a, 1))
    M = 3j * (C + C.T)
    dense = pc.matrix(pc.to_numpy(M))
    for dt in ("float32", "complex64", "float64"):
        v = pc.vector(np.random.default_rng(7).standard_normal(70).astype(dt))
        for got, want in ((M @ v, dense @ v), (v @ M, v @ dense)):
            assert got.dtype == want.dtype, (dt, got.dtype, want.dtype)
            g, w = pc.to_numpy(got), pc.to_numpy(want)
            np.testing.assert_allclose(g, w, rtol=0, atol=1e-6 * np.abs(w).max())


def test_a_hermitian_matrix_keeps_its_kind_under_a_finite_real_scalar():
    # H / 3 of a HermitianMatrix (and a skew-Hermitian one) was a DenseMatrix:
    # complex division is not a view, and the kernels kept the symmetric family's class for real
    # sources only. A finite real scalar keeps the kind (+ and - too for a Hermitian); a complex
    # or infinite one does not (an imaginary one makes it skew-Hermitian). Values bit for bit the
    # dense route's.
    rng = np.random.default_rng(9)
    for dt in ("complex128", "complex64"):
        H = pc.HermitianMatrix(4, dtype=dt)
        K = pc.SkewHermitianMatrix(4, dtype=dt)
        for i in range(4):
            for j in range(i, 4):
                z = complex(*rng.standard_normal(2))
                H[i, j] = z.real if i == j else z
                K[i, j] = 1j * z.imag if i == j else z
        cases = [(H, lambda X: X / 3, pc.HermitianMatrix), (H, lambda X: X / np.float32(0.1), pc.HermitianMatrix),
                 (H, lambda X: X + 1, pc.HermitianMatrix), (H, lambda X: 1 - X, pc.HermitianMatrix),
                 (K, lambda X: X / 3, pc.SkewHermitianMatrix), (H, lambda X: X / 1j, pc.SkewHermitianMatrix),
                 (H, lambda X: X / np.inf, pc.DenseMatrix), (K, lambda X: X + 1, pc.DenseMatrix)]
        for M, f, cls in cases:
            r = f(M)
            assert type(r) is cls, (dt, type(r).__name__, cls.__name__)
            np.testing.assert_array_equal(pc.to_numpy(r), pc.to_numpy(f(pc.matrix(pc.to_numpy(M)))))


def test_a_float16_triangle_product_stays_triangular():
    # float16 T @ T was a DenseMatrix (float32 / float64 stay triangular), so
    # matrix_power of a float16 triangle stored its zeros, and an inf met them as nan in the next
    # product. It is the float32 triangular product rounded once, as the dense half product.
    rng = np.random.default_rng(7)
    for has_diagonal in (True, False):
        for with_inf in (False, True):
            T16 = pc.TriangularMatrix(5, "float16", has_diagonal=has_diagonal)
            T32 = pc.TriangularMatrix(5, "float32", has_diagonal=has_diagonal)
            for i in range(5):
                for j in range(i if has_diagonal else i + 1, 5):
                    x = float(rng.integers(-3, 4))
                    T16[i, j] = T32[i, j] = x
            if with_inf:
                T16[0, 4] = T32[0, 4] = float("inf")
            with np.errstate(all="ignore"):
                for got, ref in ((T16 @ T16, T32 @ T32), (pc.matrix_power(T16, 3), pc.matrix_power(T32, 3))):
                    assert type(got).__name__ == "TriangularMatrix", (has_diagonal, with_inf)
                    assert got.dtype == "float16"
                    want = pc.to_numpy(ref).astype(np.float16)
                    assert np.array_equal(pc.to_numpy(got), want, equal_nan=True), (has_diagonal, with_inf)


def test_float16_values_are_rounded_once_from_double():
    # Double -> float16 went through float32 (two roundings): 1 + 2^-11 + 2^-40 gave
    # 1.0 where NumPy's single rounding gives 1.001 (astype, element writes, fill, scalar
    # products). Now rounded to odd into float32 first, then to half: one correct rounding.
    x = 1 + 2**-11 + 2**-40
    want = np.float16(x)
    assert want != np.float16(np.float32(x))  # the case double rounding gets wrong
    M = pc.matrix(np.array([[x, -x, 65519.99, 2**-25 + 2**-70]]))
    for dt in ("float16", "complex_float16"):
        got = pc.to_numpy(M.astype(dt)).real
        assert np.array_equal(got, np.array([[x, -x, 65519.99, 2**-25 + 2**-70]]).astype(np.float16))
    H = pc.zeros((2, 2), dtype="float16")
    H[0, 0] = x
    assert H[0, 0] == float(want)
    H.fill(x)
    assert pc.to_numpy(H)[1, 1] == want
    D = pc.DiagonalMatrix(2)
    D[0, 0] = x
    assert pc.to_numpy(D.astype("float16"))[0, 0] == want
    rng = np.random.default_rng(5)
    vals = rng.standard_normal(4000) * 10.0 ** rng.integers(-8, 6, 4000)
    assert np.array_equal(pc.to_numpy(pc.matrix(vals.reshape(1, -1)).astype("float16"))[0], vals.astype(np.float16))
    # The complex_float16 import of double input (catalog 168, route of 128: through complex64).
    z = np.array([[x + 1j * x]])
    for f in (lambda: pc.matrix(z, dtype="complex_float16"), lambda: pc.asarray(z, dtype="complex_float16"),
              lambda: pc.vector(z[0], dtype="complex_float16")):
        assert pc.to_numpy(f()).ravel()[0] == complex(want, want)


@pytest.mark.parametrize("src", ["complex128", "complex64", "float64"])
def test_a_float_or_complex_cast_to_a_signed_integer_reads_its_real_part_by_every_route(src):
    # Route of 6: a complex operand went to int8 / int16 / int32 through int64 and
    # wrapped (nan, inf and 3e9 into int32 read 0 and -1294967296; the float path and NumPy give
    # -2^31). Out-of-range values are NumPy's x86 values; NumPy agrees with itself there for the
    # signed dtypes (not for uint32, whose value depends on the array's length).
    import warnings
    v = np.array([[np.inf, 3e9, -np.inf], [0.0, np.nan, -3e9], [0.0, 0.0, 70000.5]]).astype(src)
    d = pc.matrix(v)
    t = pc.TriangularMatrix(3, dtype=src, has_diagonal=True)
    for i in range(3):
        for j in range(i, 3):
            t[i, j] = v[i, j]
    for dt in ("int8", "int16", "int32", "int64", "uint8", "uint16"):
        for m in (d, (2 * d) * 0.5, t, -t, d.T, d[0:3, 1:3], t[0:2, 0:3]):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                want = np.repeat(pc.to_numpy(m).ravel(), 16).astype(dt)[::16]
            assert pc.to_numpy(m.astype(dt)).ravel().tolist() == want.tolist(), (dt, m)


def test_a_half_vector_with_an_inf_keeps_numpys_inf_past_the_half_range():
    # The finite terms were summed in float16 (2 * -60000 = -inf) and the inf
    # term added to them gave nan; NumPy accumulates half products in float32: inf.
    w = np.array([np.inf, -60000.0], np.float16)
    for X in (np.array([[1, 2]], np.uint8), np.array([[1, 2], [3, 4]], np.int8)):
        r = pc.matrix(X) @ pc.vector(w)
        assert r.dtype == "float16"
        np.testing.assert_array_equal(to_np(r), X @ w)
        np.testing.assert_array_equal(to_np(pc.vector(w) @ pc.matrix(X.T.copy())), w @ X.T)


@requires_lazy
@pytest.mark.parametrize("dt", ["float32", "complex64", "complex128"])
def test_a_causal_matrix_and_its_views_times_a_single_or_complex_vector_read_the_bits(dt):
    # These vector dtypes had no bit kernel. Complex vectors read C's rows as
    # complex values (20-40x the float64 product); float32 and complex64 with a view of C wrote
    # the view out as an n x n matrix (refused at n = 50,000). Now two float64 passes over the
    # bits, rounded once; NumPy's values (the matrix in the result dtype, PyCauset's rule).
    from pycauset import _native as nt

    rng = np.random.default_rng(5)
    n = 257
    C = pc.causal_matrix(n, seed=4)
    x = rng.standard_normal(n) + (1j * rng.standard_normal(n) if dt.startswith("complex") else 0)
    x = x.astype(dt)
    v = pc.vector(x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        views = {"C": C, "C.T": C.T, "C + C.T": C + C.T, "C - C.T": C - C.T, "2 * C": 2 * C,
                 "-2.5 * C.T": -2.5 * C.T, "0.5 * (C - C.T)": 0.5 * (C - C.T)}
        for name, M in views.items():
            Mn = to_np(M)
            for left in (False, True):
                r = v @ M if left else M @ v
                trace = nt._debug_last_kernel_trace()
                plain_bits = dt == "float32" and name in ("C", "C.T")  # the float32 bit kernel
                assert trace == "cpu.matvec.bit" if plain_bits else trace.endswith("bit_split"), (name, left, trace)
                got = to_np(r)
                ref = (x @ Mn if left else Mn @ x)
                assert got.dtype == np.dtype(dt), (name, got.dtype)
                tol = 1e-5 if dt != "complex128" else 1e-12
                np.testing.assert_allclose(got, ref, rtol=tol, atol=tol * np.abs(ref).max(), err_msg=f"{name} {left}")


@pytest.mark.parametrize("dt", ["float16", "complex_float16"])
def test_a_python_float_with_half_precision_is_numpys_half_value(dt):
    # float16 [0.1] - 0.1 was -2.4e-05 (the scalar applied in float32); NumPy 2 rounds
    # a Python float to the array's float16 first: 0.
    a = np.array([[0.1, 0.3, 7.0]], dtype=np.float16)
    m = pc.matrix(a)
    if dt == "complex_float16":
        m = m.astype("complex_float16")
    for got, ref in ((m - 0.1, a - 0.1), (0.1 - m, 0.1 - a), (m / 0.1, a / 0.1), (m + 0.1, a + 0.1)):
        g = to_np(got)
        np.testing.assert_array_equal(g.real if dt == "complex_float16" else g, ref)


def test_a_scaled_half_vector_against_a_float64_matrix_is_float64():
    # float64 ones @ (float16 [1, 2] * 1e5) was inf at float16 (NumPy float64 3e5:
    # 1e5 is a weak scalar, the float16 vector holds inf, and float64 @ float16 is float64).
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h = np.array([1, 2], dtype=np.float16)
        r = pc.matrix(np.ones((2, 2))) @ (pc.vector(h) * 1e5)
        ref = np.ones((2, 2)) @ (h * 1e5)
        assert r.dtype == "float64"
        np.testing.assert_array_equal(to_np(r), ref)


def test_a_real_structured_matrix_times_a_complex_vector_keeps_its_structural_zeros():
    """A real triangle or diagonal (every real dtype) times a complex vector holding
    inf gave nan in every row: the complex row reader turned each structural zero into 0 + 0j and
    0 * inf is nan (Differences from NumPy: products skip structural zeros). A complex triangle
    gave the right rows."""
    for xd in (np.complex128, np.complex64):
        x = pc.vector(np.array([1 + 1j, complex(np.inf, 0), 2], dtype=xd))
        for dt in ("float64", "float32", "int64", "int8", "float16", "bool"):
            T = pc.TriangularMatrix(3, has_diagonal=True, dtype=dt)
            for i in range(3):
                for j in range(i, 3):
                    T[i, j] = 1
            finite = (T @ pc.vector(np.ones(3, xd))).dtype
            r = T @ x
            assert r.dtype == finite
            got = np.asarray(r)
            assert got[2] == 2 and got[0].imag == 1 and np.isinf(got[0].real), (dt, got)
            assert np.asarray(x @ T)[0] == 1 + 1j and np.asarray(T.T @ x)[0] == 1 + 1j
            D = pc.diag(pc.vector(np.array([1, 2, 3]).astype(dt if dt != "float16" else np.float16)))
            for g in (np.asarray(D @ x), np.asarray(x @ D)):
                assert g[0] == 1 + 1j and g[2] == (6 if dt != "bool" else 2), (dt, g)


def test_an_antisymmetric_matrix_times_inf_casts_to_complex32_with_its_class():
    # (A * inf).astype("complex_float16") raised "Diagonal of an antisymmetric matrix must be zero"
    # (the structural diagonal read as 0 * inf); the other casts worked.
    A = pc.antisymmetric(np.array([[0, 2.0, 1], [-2, 0, 3], [-1, -3, 0]]))
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        B = A * np.inf
        for dt in ("complex_float16", "complex64", "float16"):
            r = B.astype(dt)
            assert isinstance(r, pc.AntiSymmetricMatrix), dt
            got = np.asarray(r).astype(complex)
            want = np.asarray(B).astype(complex)
            assert np.array_equal(got, want), dt


def test_issue100_ufunc_power_is_pow_for_every_exponent():
    # np.power (the ufunc) takes pow / cpow for 0.5 too; `**` (ndarray.__pow__) takes NumPy's sqrt
    # loop. They differ at infinities: sqrt(inf - inf j) is inf - inf j, cpow's inf + nan j.
    a = np.array([[complex(np.inf, -np.inf), 4.0], [-np.inf, 2.0 + 1j]])
    M = pc.matrix(a)
    with np.errstate(all="ignore"):
        for got, ref in ((np.power(M, 0.5), np.power(a, 0.5)), (M**0.5, a**0.5), (np.power(2.0, M), np.power(2.0, a))):
            np.testing.assert_array_equal(to_np(got), ref)
    v = pc.vector(a[0])
    with np.errstate(all="ignore"):
        np.testing.assert_array_equal(to_np(np.power(v, 0.5)), np.power(a[0], 0.5))


@pytest.mark.parametrize("dtype", ["complex64", "complex128", "float32", "float64"])
@pytest.mark.parametrize("shape", [(1, 1, 1), (3, 1, 4), (1, 2, 1), (1, 7, 3), (4, 7, 1), (3, 5, 4)])
def test_a_dense_product_takes_numpys_routine_for_its_shape(dtype, shape):
    """catalog 290 / 323: an overflowing sum's nan / inf parts depend on the routine, so a product
    takes NumPy's for its shape (an inner dimension of 1: its own loop; a 1 x 1 result: ?dot; a row
    or a column: ?gemv; else ?gemm). [4.1] @ [3.4e38 + 1.08j] in complex64 is inf + 4.43j as NumPy,
    not ?gemm's inf + nan j."""
    m, k, n = shape
    rng = np.random.default_rng(sum(shape))
    big = 3e38 if dtype in ("float32", "complex64") else 1e308
    for _ in range(20):
        a = rng.standard_normal((m, k)) * rng.choice([1, 1e19, big], (m, k))
        b = rng.standard_normal((k, n)) * rng.choice([1, 1e19, big], (k, n))
        if dtype.startswith("complex"):
            a = a + 1j * rng.standard_normal((m, k)) * rng.choice([1, 1e19, big], (m, k))
            b = b + 1j * rng.standard_normal((k, n)) * rng.choice([1, 1e19, big], (k, n))
        a, b = a.astype(dtype), b.astype(dtype)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            want = a @ b
            got = to_np(pc.matrix(a) @ pc.matrix(b))
        real = np.float32 if dtype in ("float32", "complex64") else np.float64
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(got.view(real), want.view(real))


def test_catalog_323_a_real_row_times_a_complex_column():
    a = np.array([[4.1, 0]], dtype=np.float32)
    b = np.array([[3.4e38 + 1.08j], [2.73 - 0.41j]], dtype=np.complex64)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = a @ b
        got = to_np(pc.matrix(a) @ pc.matrix(b))
    np.testing.assert_array_equal(got.view(np.float32), want.view(np.float32))


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex128"])
@pytest.mark.parametrize("s", [np.inf, -np.inf, np.nan, 1e308])
def test_catalog_265_chained_complex_factors_times_inf_are_numpys(dtype, s):
    """(1j * X) * inf: the chained factors give NumPy's step-by-step values (nan + inf j, not a
    folded factor's nan + nan j)."""
    x = np.array([[1.0, -2.0], [0.0, 3.5]], dtype=dtype)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pairs = (((1j * x) * s, (1j * pc.matrix(x)) * s), (((2j * x) * s) * 1j, ((2j * pc.matrix(x)) * s) * 1j))
        for want, got in pairs:
            got = to_np(got)
            assert got.dtype == want.dtype
            real = np.float32 if got.dtype == np.complex64 else np.float64
            np.testing.assert_array_equal(got.view(real), want.view(real))


@pytest.mark.parametrize("op", ["*", "+", "-", "/"])
def test_catalog_305_float16_times_a_python_complex_is_complex64(op):
    """NumPy has no complex32: float16 (+) a Python complex is complex64 there, and here."""
    x = np.array([[8.7421875, -2.5]], dtype=np.float16)
    f = {"*": lambda a: a * 1.5j, "+": lambda a: a + 1.5j, "-": lambda a: 1.5j - a, "/": lambda a: a / 1.5j}[op]
    want = f(x)
    got = to_np(f(pc.matrix(x)))
    assert got.dtype == want.dtype == np.complex64
    np.testing.assert_array_equal(got, want)
    assert f(pc.matrix(x, dtype="complex_float16")).dtype == "complex_float16"
