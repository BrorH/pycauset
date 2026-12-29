"""Running sums on the once-through loop (documentation/dev/design/STREAM_FAMILY.md): cumsum, cumprod,
nancumsum and nancumprod against NumPy, on what the atlas does not see (Adding Operations §6): NaN, infinities,
signed zeros and integer extremes, every dtype's result dtype, the result class, `dtype=` and
`out=`, long and short lines, every class and view, and the out-of-core and explicit routes."""
from __future__ import annotations

from itertools import accumulate

import pycauset as pc

import numpy as np
import pytest

from tests.engine import test_explicit_reads as reads
from tests.engine.test_explicit_writes import _Explicit, _routes
from tests.engine.test_out_of_core import _file_backed, _NoRam
from tests.engine.test_rows_by_parts import classes, scratch_of

native = pc._native
SCANS = [(pc.cumsum, np.cumsum), (pc.cumprod, np.cumprod), (pc.nancumsum, np.nancumsum), (pc.nancumprod, np.nancumprod)]
DTYPES = ["bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "float16", "float32",
          "float64", "complex64", "complex128"]


def _values(rng, shape, dtype):
    if dtype == "bool":
        return rng.integers(0, 2, size=shape).astype(bool)
    a = rng.integers(0, 3, size=shape)
    if dtype.startswith("complex"):
        return (a + 1j * rng.integers(-1, 2, size=shape)).astype(dtype)
    return a.astype(dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("axis", [0, 1, None])
@pytest.mark.parametrize("pair", SCANS, ids=lambda p: p[0].__name__ if callable(p[0]) else "")
def test_every_dtype_gives_numpys_values_and_dtype(pair, axis, dtype):
    f, g = pair
    a = _values(np.random.default_rng(1), (13, 9), dtype)
    if f in (pc.cumprod, pc.nancumprod):
        a = np.where(a == 0, 1, a).astype(dtype)  # (an int product of 13 ones and twos: within int64)
    r = f(pc.matrix(a), axis=axis)
    e = g(a, axis=axis)
    assert str(r.dtype) == str(e.dtype)
    np.testing.assert_array_equal(np.asarray(r), e)


@pytest.mark.parametrize("axis", [0, 1, None])
def test_float_scans_round_every_prefix_as_numpy(axis):
    """NumPy stores each prefix in the result dtype: a float16 / float32 running sum is rounded at
    each element, so its values are NumPy's bit for bit (a wider running sum would differ)."""
    rng = np.random.default_rng(2)
    for dt in ("float16", "float32"):
        a = rng.standard_normal((40, 300)).astype(dt)
        for f, g in SCANS[:2]:
            np.testing.assert_array_equal(np.asarray(f(pc.matrix(a), axis=axis)), g(a, axis=axis))


def test_nan_inf_and_signed_zeros():
    a = np.array([[-0.0, -0.0, 1.0, np.nan, 2.0], [np.inf, -np.inf, 1.0, 0.0, -0.0],
                  [np.nan, np.nan, 3.0, -1.0, np.inf]])
    for f, g in SCANS:
        for axis in (0, 1, None):
            r = np.asarray(f(pc.matrix(a), axis=axis))
            e = g(a, axis=axis)
            np.testing.assert_array_equal(r, e)
            num = ~np.isnan(e)  # (a nan's sign bit is the hardware's)
            assert np.array_equal(np.signbit(r)[num], np.signbit(e)[num])  # (a line's first -0.0 stays -0.0)


def test_integers_raise_where_numpy_wraps():
    big = np.array([[np.iinfo(np.int64).max, 1]], dtype=np.int64)
    with pytest.raises(OverflowError):
        pc.cumsum(pc.matrix(big), axis=1)
    with pytest.raises(OverflowError):
        pc.cumprod(pc.matrix(np.full((1, 70), 2, dtype=np.int64)), axis=1)
    with pytest.raises(OverflowError):
        pc.cumsum(pc.matrix(np.array([[np.iinfo(np.uint64).max], [1]], dtype=np.uint64)), axis=0)
    # (Up to the extremes exactly: no false alarm.)
    edge = np.array([[np.iinfo(np.int64).max - 1, 1, -5]], dtype=np.int64)
    np.testing.assert_array_equal(np.asarray(pc.cumsum(pc.matrix(edge), axis=1)), np.cumsum(edge, axis=1))
    neg = np.array([[np.iinfo(np.int64).min, 0, 1]], dtype=np.int64)
    np.testing.assert_array_equal(np.asarray(pc.cumsum(pc.matrix(neg), axis=1)), np.cumsum(neg, axis=1))


@pytest.mark.parametrize("structure", ["triu", "triu_strict", "diagonal", "identity", "symmetric", "causal", "dense_T",
                                       "triu_T", "antisymmetric", "scaled", "window"])
@pytest.mark.parametrize("axis", [0, 1, None])
def test_structures_and_views(structure, axis):
    rng = np.random.default_rng(3)
    n = 37
    a = rng.integers(-3, 4, size=(n, n)).astype(np.float64)
    if structure == "triu":
        M, m = pc.triu(pc.matrix(a)), np.triu(a)
    elif structure == "triu_strict":
        M, m = pc.triu(pc.matrix(a), 1), np.triu(a, 1)
    elif structure == "diagonal":
        M, m = pc.diag(pc.vector(a[0])), np.diag(a[0])
    elif structure == "identity":
        M, m = pc.identity(n), np.eye(n)
    elif structure == "symmetric":
        M, m = pc.symmetric(pc.matrix(a + a.T)), a + a.T
    elif structure == "causal":
        c = np.triu(rng.integers(0, 2, size=(n, n)), 1).astype(bool)
        M, m = pc.causal_matrix(c), c
    elif structure == "dense_T":
        M, m = pc.matrix(a).T, a.T
    elif structure == "triu_T":
        M, m = pc.triu(pc.matrix(a)).T, np.triu(a).T
    elif structure == "antisymmetric":
        M, m = pc.antisymmetric(pc.matrix(a - a.T)), a - a.T
    elif structure == "scaled":
        M, m = pc.matrix(a) * 2.5, a * 2.5
    else:
        M, m = pc.matrix(a)[3:30, 5:20], a[3:30, 5:20]
    for f, g in SCANS:
        np.testing.assert_array_equal(np.asarray(f(M, axis=axis)), g(m, axis=axis))


def test_the_result_class_keeps_a_triangle_along_its_rows():
    a = np.arange(1.0, 26.0).reshape(5, 5)
    T = pc.triu(pc.matrix(a))
    assert isinstance(pc.cumsum(T, axis=1), pc.TriangularMatrix)
    assert isinstance(pc.cumprod(T, axis=1), pc.TriangularMatrix)
    assert isinstance(pc.cumsum(T, axis=0), pc.DenseMatrix)
    L = pc.cumsum(T.T, axis=0)  # (a lower triangle: its rows as stored, transposed)
    assert isinstance(L, pc.TriangularMatrix) and L.is_transposed()
    np.testing.assert_array_equal(np.asarray(L), np.cumsum(np.triu(a).T, axis=0))
    D = pc.cumsum(pc.diag(pc.vector([1.0, 2.0, 3.0])), axis=1)
    assert isinstance(D, pc.TriangularMatrix)
    np.testing.assert_array_equal(np.asarray(D), np.cumsum(np.diag([1.0, 2.0, 3.0]), axis=1))


def test_vectors_and_long_rows():
    rng = np.random.default_rng(4)
    v = rng.standard_normal(200_001)
    for f, g in SCANS[:2]:
        r = f(pc.vector(v))
        assert isinstance(r, pc.VectorBase)
        np.testing.assert_array_equal(np.asarray(r), g(v))
    a = rng.standard_normal((3, 150_000))  # (long rows stay one line each: NumPy's order)
    np.testing.assert_array_equal(np.asarray(pc.cumsum(pc.matrix(a), axis=1)), np.cumsum(a, axis=1))
    np.testing.assert_array_equal(np.asarray(pc.cumsum(pc.matrix(a))), np.cumsum(a))


def test_dtype_and_out():
    a = np.arange(12, dtype=np.int16).reshape(3, 4)
    r = pc.cumsum(pc.matrix(a), axis=0, dtype="float64")
    assert str(r.dtype) == "float64"
    np.testing.assert_array_equal(np.asarray(r), np.cumsum(a, axis=0, dtype=np.float64))
    r = pc.cumsum(pc.matrix(a), axis=1, dtype=np.int32)
    assert str(r.dtype) == "int32"
    with pytest.raises(TypeError):
        pc.cumsum(pc.matrix(a), dtype="int8")  # (not a safe cast of int16)
    out = pc.matrix(np.zeros((3, 4), dtype=np.int64))
    assert pc.cumsum(pc.matrix(a), axis=1, out=out) is out
    np.testing.assert_array_equal(np.asarray(out), np.cumsum(a, axis=1))
    # In place: each element is read before it is written, at the same position.
    b = pc.matrix(np.arange(1.0, 13.0).reshape(3, 4))
    pc.cumsum(b, axis=0, out=b)
    np.testing.assert_array_equal(np.asarray(b), np.cumsum(np.arange(1.0, 13.0).reshape(3, 4), axis=0))
    # NumPy's own calls reach the method.
    assert isinstance(np.cumsum(pc.matrix(a), axis=1), pc.MatrixBase)


@pytest.mark.parametrize("axis", [0, 1, None])
def test_past_the_memory(axis):
    rng = np.random.default_rng(6)
    a = rng.standard_normal((300, 257))
    t = np.triu(rng.standard_normal((300, 300)))
    x, T = pc.matrix(a), pc.triu(pc.matrix(t))
    with _NoRam():
        r, rt = pc.cumsum(x, axis=axis), pc.cumprod(T, axis=axis)
    assert _file_backed(r)
    np.testing.assert_array_equal(np.asarray(r), np.cumsum(a, axis=axis))
    np.testing.assert_array_equal(np.asarray(rt), np.cumprod(t, axis=axis))


@pytest.mark.parametrize("axis", [0, 1, None])
def test_explicit_and_mapped_writes_give_the_same_values(axis):
    rng = np.random.default_rng(7)
    a = rng.standard_normal((1100, 1100))
    with _Explicit():
        A = pc.matrix(a)
        T = pc.triu(A)
        (on, log_on, bytes_on), (off, _, _) = _routes(lambda: [np.asarray(pc.cumsum(A, axis=axis)),
                                                                np.asarray(pc.cumsum(T, axis=axis))])
        for x, y in zip(on, off, strict=True):
            assert np.array_equal(x, y)
        np.testing.assert_array_equal(on[0], np.cumsum(a, axis=axis))
        np.testing.assert_array_equal(on[1], np.cumsum(np.triu(a), axis=axis))
        assert "io.write.explicit" in log_on and bytes_on > 0


def test_the_values_do_not_depend_on_the_thread_count():
    a = np.random.default_rng(8).standard_normal((257, 513)).astype(np.float32)
    threads = pc.get_num_threads()
    try:
        out = []
        for k in (1, threads):
            pc.set_num_threads(k)
            out.append([np.asarray(pc.cumsum(pc.matrix(a), axis=ax)) for ax in (0, 1, None)])
    finally:
        pc.set_num_threads(threads)
    for x, y in zip(*out, strict=True):
        assert np.array_equal(x, y)


def _complex_products(m, axis):
    """np.cumprod of complex values, each multiplication and addition rounded. NumPy's Windows build fuses
    them (2.6.0), which moves the last digit; elsewhere this is np.cumprod to the bit."""
    def line(v):
        pairs = accumulate(zip(v.real.tolist(), v.imag.tolist(), strict=True),
                           lambda p, q: (p[0] * q[0] - p[1] * q[1], p[0] * q[1] + p[1] * q[0]))
        return np.array([complex(*p) for p in pairs], dtype=m.dtype)
    return line(m.ravel()) if axis is None else np.apply_along_axis(line, axis, m)


def _same_as_numpy(M):
    """Against NumPy on M's own values (whole numbers: sums only, a product of theirs does not fit)."""
    with np.errstate(all="ignore"):
        m = np.asarray(M)
        for f, g in SCANS if m.dtype.kind in "fc" else SCANS[::2]:
            for axis in (0, 1, None):
                r, e = np.asarray(f(M, axis=axis)), g(m, axis=axis)
                assert r.dtype == e.dtype
                if m.dtype == "complex128" and "prod" in g.__name__:
                    e = _complex_products(m, axis)
                np.testing.assert_array_equal(r, e)


@pytest.mark.parametrize("name, m", list(classes()))
def test_every_class_and_its_transpose(name, m):
    """Mirrored, structural and constant diagonals, bits with two values, closures, zeros under an infinite factor."""
    for M in (m, m * 0.03125):
        _same_as_numpy(M)
        _same_as_numpy(M.T)


def test_a_grid_and_a_shifted_causal_matrix():
    rng = np.random.default_rng(9)
    a, b = rng.standard_normal((40, 30)), rng.standard_normal((40, 25)).astype(np.float32)
    _same_as_numpy(pc.block([[pc.matrix(a), pc.matrix(b)], [pc.matrix(-a), pc.matrix(b)]]))
    c = np.triu(rng.integers(0, 2, (70, 70)), 1).astype(bool)
    _same_as_numpy(0.5 * pc.causal_matrix(c) + 3.0 * pc.identity(70))


@pytest.mark.parametrize("shape", [(150_000, 1), (40_000, 3), (3_000, 64), (3_000, 65), (2, 70_000), (0, 4), (4, 0)])
@pytest.mark.parametrize("dtype", ["bool", "int32", "float16", "float64", "complex64"])
def test_short_and_long_rows(dtype, shape):
    """Rows taken many at a time (up to 64 values) and in pieces (over 65,536): whole, scaled and windowed."""
    a = _values(np.random.default_rng(10), shape, dtype)
    a = np.where(a == 0, 1, a // 2 if a.dtype.kind in "iu" else a).astype(dtype) if dtype != "bool" else a
    A = pc.matrix(a)
    for f, g in (SCANS[0], SCANS[2]):
        for M, m in ((A, a), (A.T, a.T), (A[1:, : max(shape[1] - 1, 1)], a[1:, : max(shape[1] - 1, 1)])):
            for axis in (0, 1, None):
                e = g(m, axis=axis)
                np.testing.assert_array_equal(np.asarray(f(M, axis=axis)), e)
        if dtype != "bool":
            K = A * 3
            k = np.asarray(K)
            for axis in (0, 1, None):
                np.testing.assert_array_equal(np.asarray(f(K, axis=axis)), g(k, axis=axis))


def test_in_place_along_every_line():
    a = np.random.default_rng(11).standard_normal((700, 90))
    for axis in (0, 1):
        for M, m in ((pc.matrix(a), a), (pc.matrix(a[:, :1]), a[:, :1])):
            pc.cumsum(M, axis=axis, out=M)
            np.testing.assert_array_equal(np.asarray(M), np.cumsum(m, axis=axis))


@pytest.mark.parametrize("shape", [(1100, 1100), (300_000, 3), (400_000, 1), (64, 70_000)])
@pytest.mark.parametrize("dtype", ["bool", "int32", "float64"])
def test_explicit_and_mapped_reads_give_the_same_values(dtype, shape):
    """A held band serves the values as they lie, converted, under a factor, and as bits."""
    a = _values(np.random.default_rng(12), shape, dtype)
    with reads._Explicit():
        A = pc.matrix(a)
        operands = [A, A.astype("float64") * 2.5] + ([pc.triu(A)] if shape[0] == shape[1] else [])
        on, off, log, _ = reads._routes(
            lambda: [np.asarray(pc.cumsum(x, axis=k)) for x in operands for k in (0, 1, None)])
        assert "io.explicit" in log
        refs = [np.asarray(x) for x in operands]
    for x, y in zip(on, off, strict=True):
        assert np.array_equal(x, y)
    for r, e in zip(on, [np.cumsum(x, axis=k) for x in refs for k in (0, 1, None)], strict=True):
        np.testing.assert_array_equal(r, e)


def test_a_long_vector_takes_no_whole_row_of_scratch():
    n = 2_000_000
    A = pc.matrix(np.ones((1, n), np.int32))
    for axis in (1, None):
        peak, r = scratch_of(lambda: pc.cumsum(A, axis=axis))
        assert int(np.asarray(r).ravel()[-1]) == n
        assert peak < n * 8 / 2, peak


def test_a_band_shrinks_to_what_the_plan_grants():
    """Bands of rows are the plan's grant, not a fixed size: less room, less scratch, the same values."""
    a = np.random.default_rng(14).integers(-9, 9, (9000, 1500)).astype(np.int32)
    A = pc.matrix(a, storage="disk")
    limit = pc.get_memory_limit()
    roomy, r = scratch_of(lambda: pc.cumsum(A, axis=0))
    try:
        pc.set_memory_limit(1)  # no room
        tight, t = scratch_of(lambda: pc.cumsum(A, axis=0))
    finally:
        pc.set_memory_limit(limit)
    np.testing.assert_array_equal(np.asarray(t), np.cumsum(a, axis=0))
    np.testing.assert_array_equal(np.asarray(r), np.asarray(t))
    assert tight < roomy, (tight, roomy)


def test_a_bulk_band_keeps_its_rows_up_to_64_mb():
    """A shorter band of a transposed operand reads its stored pages again: with no room it keeps every row it
    wants up to 64 MB (access::kHeld), and is cut there."""
    a = np.random.default_rng(15).integers(-9, 9, (20_000, 520)).astype(np.int8)
    limit = pc.get_memory_limit()
    peaks = []
    for cols in (2_000, 20_000):  # (bands of 8 MB and 82 MB)
        A = pc.matrix(a[:cols], storage="disk")
        try:
            pc.set_memory_limit(1)
            peak, r = scratch_of(lambda A=A: pc.cumsum(A.T))
        finally:
            pc.set_memory_limit(limit)
        np.testing.assert_array_equal(np.asarray(r).ravel(), np.cumsum(a[:cols].T, dtype=np.int64))
        peaks.append(peak)
    assert 512 * 2_000 * 8 <= peaks[0] < 10 << 20, peaks
    assert 60 << 20 < peaks[1] <= 65 << 20, peaks
