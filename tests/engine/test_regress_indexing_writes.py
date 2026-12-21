"""Regression tests of indexing, element access, slices, writes and bulk reads."""
from __future__ import annotations

import operator
import os
import sys
import warnings

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import requires_lazy, to_np
from tests.engine._regress import _LONGDOUBLE_IS_WIDER


@pytest.mark.parametrize("make", [
    lambda **k: pc.zeros(3, **k), lambda **k: pc.ones((2, 3), **k), lambda **k: pc.empty((2, 2), **k),
    lambda **k: pc.vector([1.0, 2.0], **k), lambda **k: pc.vector(np.arange(3.0), **k),
    lambda **k: pc.matrix(np.ones((2, 2)), **k),
])
def test_3_8_C3_constructors_reject_bad_dtypes_and_keywords(make):
    """Review 3.8 C-3: vector / zeros / ones / empty ignored a bad dtype (float64) and unknown
    keywords, and storage= for NumPy vector input."""
    with pytest.raises(TypeError, match="dtype"):
        make(dtype="junk")
    if _LONGDOUBLE_IS_WIDER:
        with pytest.raises(TypeError, match="dtype"):
            make(dtype=np.longdouble)
    with pytest.raises(TypeError, match="unexpected keyword"):
        make(foo=1)
    with pytest.raises(ValueError, match="storage"):
        make(storage="tape")
    assert make(storage="disk").backing_file != ":memory:"
    assert make(storage="ram").backing_file == ":memory:"
    assert make(max_in_ram_bytes=0).backing_file != ":memory:"


def test_3_8_C4_pack_as_rows_match_the_elements():
    """pack_as copies whole stored rows (memcpy, bit rows shifted); same values as before."""
    rng = np.random.default_rng(4)
    for n in (1, 2, 63, 64, 65, 130):
        b = np.triu(rng.random((n, n)) < 0.5, 1)
        c = pc.causal_matrix(b) if n > 1 else pc.causal_matrix(np.zeros((1, 1), dtype=bool))
        np.testing.assert_array_equal(np.asarray(c), np.triu(b, 1) if n > 1 else np.zeros((1, 1), bool))
        x = rng.standard_normal((n, n)).astype(np.float32)
        for structure, ref in (("triangular", np.triu(x, 1)), ("symmetric", np.triu(x) + np.triu(x, 1).T)):
            got = pc._native._pack_as(pc.matrix(x), structure)
            np.testing.assert_array_equal(np.asarray(got), ref)
        got = pc._native._pack_as(pc.matrix(x), "triangular", True)
        np.testing.assert_array_equal(np.asarray(got), np.triu(x))
        got = pc._native._pack_as(pc.matrix(x).T, "triangular", True)  # a view: written out first
        np.testing.assert_array_equal(np.asarray(got), np.triu(x.T))


def test_3_4_C5_elementwise_ops_release_the_gil_on_large_operands():
    """Review 3.4 C-5 rest: element-wise ops, scalar ops and sums held the GIL. They release it
    from 2**14 elements on; concurrent calls on shared inputs give the serial results."""
    import threading

    rng = np.random.default_rng(1)
    A = pc.matrix(rng.random((300, 300)))
    B = pc.matrix(rng.random((300, 300)))
    v = pc.vector(rng.random(40000))
    small = pc.matrix(rng.random((4, 4)))
    jobs = {
        "add": lambda: np.asarray(A + B), "sub": lambda: np.asarray(A - B), "mul": lambda: np.asarray(A * B),
        "div": lambda: np.asarray(A / B), "scalar": lambda: np.asarray(A * 3.0), "sum": lambda: pc.sum(A),
        "vadd": lambda: np.asarray(v + v), "vscalar": lambda: np.asarray(v * 2.0), "vsum": lambda: pc.sum(v),
        "small": lambda: np.asarray(small + small),
    }
    serial = {k: f() for k, f in jobs.items()}
    errors: list = []
    out: dict = {}

    def run(k):
        try:
            for _ in range(5):
                out.setdefault(k, []).append(jobs[k]())
        except Exception as e:  # pragma: no cover - reported below
            errors.append((k, e))

    threads = [threading.Thread(target=run, args=(k,)) for k in jobs for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors and not any(t.is_alive() for t in threads)
    for k, rs in out.items():
        for r in rs:
            np.testing.assert_array_equal(r, serial[k], err_msg=k)

    big = pc.matrix(rng.random((3000, 3000)))
    done, ticks = threading.Event(), [0]
    # (big + big is a pending sum, formed in microseconds: the sum computed is what holds or releases the GIL.)
    t = threading.Thread(target=lambda: ([pc.materialize(big + big) for _ in range(3)], done.set()))
    t.start()
    while not done.is_set():
        ticks[0] += 1
    t.join()
    assert ticks[0] > 1000


def test_3_7_C2_list_keys_index_rows_as_numpy():
    """Review 3.7 C-2: A[[0, 2]] read the element A[0, 2]; A[True, 0] read A[1, 0]; float index
    arrays were truncated."""
    a = np.arange(12.0).reshape(3, 4)
    A = pc.matrix(a)
    np.testing.assert_array_equal(np.asarray(A[[0, 2]]), a[[0, 2]])
    np.testing.assert_array_equal(np.asarray(A[[1]]), a[[1]])
    np.testing.assert_array_equal(np.asarray(A[1:3]), a[1:3])
    np.testing.assert_array_equal(np.asarray(A[np.array([2, 0])]), a[np.array([2, 0])])
    with pytest.raises(IndexError):
        A[True, 0]
    with pytest.raises(IndexError):
        A[np.array([0.7, 1.9]), 0]
    z = pc.zeros((3, 4))
    z[[0, 2]] = 5.0
    want = np.zeros((3, 4))
    want[[0, 2]] = 5.0
    np.testing.assert_array_equal(np.asarray(z), want)


def test_3_7_C7_rows_of_integer_scale_views_read_elementwise():
    """Review 3.7 C-7: B[0, :][1] of B = int_matrix * 3 raised "integer vector carries a scale
    factor"."""
    for dt in (np.int8, np.int64, np.uint64):
        a = np.arange(6, dtype=dt).reshape(2, 3)
        for k in (3, -1) if dt != np.uint64 else (3,):
            B = pc.matrix(a) * k
            with np.errstate(over="ignore"):
                want = (a * dt(k) if dt != np.uint64 else a * np.uint64(k)).astype(dt)
            row, col = B[0, :], B[:, 1]
            assert [row[j] for j in range(3)] == want[0].tolist()
            assert [col[i] for i in range(2)] == want[:, 1].tolist()


def test_3_7_C6_exception_classes_as_numpy():
    """Review 3.7 C-6: pybind11's cast failures and huge indices surfaced as RuntimeError."""
    A = pc.zeros((2, 2))
    with pytest.raises(ValueError):  # NumPy: could not convert string to float
        A[0, 0] = "abc"
    with pytest.raises(ValueError):
        A[-1, 0] = "abc"
    A[0, 1] = "1.5"  # NumPy converts numeric strings
    assert A[0, 1] == 1.5
    with pytest.raises(TypeError):
        A[0, 0] = object()
    with pytest.raises(IndexError):
        A[2**70, 0]
    with pytest.raises(IndexError):
        A[0, 0, 0]


def test_3_7_C5_slice_assignment_as_numpy():
    """Review 3.7 C-5: a 1-D value could not fill a column, lists / tuples / pycauset matrices
    were rejected, and slice scalars converted by other rules than element assignment."""
    def both(dtype, key, value, np_value=None):
        a = np.zeros((3, 3), dtype)
        A = pc.matrix(a.copy())
        a[key] = value if np_value is None else np_value
        A[key] = value
        np.testing.assert_array_equal(np.asarray(A), a)

    both(np.float64, (slice(None), 0), np.array([1.0, 2.0, 3.0]))
    both(np.float64, ([0, 1], 1), np.array([7.0, 8.0]))
    both(np.float64, (0, slice(None)), [1, 2, 3])
    both(np.float64, (0, slice(None)), (1, 2, 3))
    both(np.float64, (slice(0, 2), slice(0, 2)), pc.matrix(np.ones((2, 2))) * 2, np.full((2, 2), 2.0))
    both(np.float64, (slice(None), 1), np.ones((1, 3)))
    both(np.int32, (0, slice(None)), 1.5)
    both(np.float64, (slice(None), slice(None)), [[1, 2, 3]])
    A = pc.matrix(np.zeros((3, 3), np.int8))
    with pytest.raises(OverflowError):
        A[0, :] = 300
    with pytest.raises(OverflowError):
        A[0, :] = [0, 5, 300]
    assert np.asarray(A)[0].tolist() == [0, 0, 0]  # nothing written before the error
    with pytest.raises(ValueError):
        pc.matrix(np.zeros((2, 2)))[:, 0] = np.ones((2, 1))  # NumPy: (2,1) into (2,)


def test_3_7_C13_indexing_as_numpy():
    """Single-axis keys, masks, 0-d indices, vector keys and structured slices (they raised)."""
    a = np.arange(12.0).reshape(3, 4)
    A = pc.matrix(a)
    for key in (
        0,
        -1,
        np.int64(2),
        slice(1, None),
        [0, 2],
        a > 5,
        (np.array(1), 2),
        (np.array([0, 2]), np.array([1, 3])),
    ):
        np.testing.assert_array_equal(np.asarray(A[key]), a[key])
    np.testing.assert_array_equal(np.asarray(A[A > 5]), a[a > 5])  # a pycauset bool matrix as mask
    assert [np.asarray(r).tolist() for r in A] == a.tolist()
    for key in (1.5, None, (0, 0, 0)):
        with pytest.raises(IndexError):
            A[key]
    with pytest.raises(IndexError):
        A[np.ones((2, 2), bool)]  # a mask of the wrong shape

    vn = np.array([1.0, -2.0, 3.0, 4.0, 5.0])
    for v, ref in ((pc.vector(vn), vn), (pc.vector(vn) * 2, vn * 2)):
        for key in (1, -1, slice(1, 3), slice(None, None, -2), [0, 2], ..., ref > 2, (1,)):
            np.testing.assert_array_equal(np.asarray(v[key]), ref[key])
        np.testing.assert_array_equal(np.asarray(v[v > 2]), ref[ref > 2])
    with pytest.raises(IndexError):
        pc.vector(vn)[1, 2]
    c = np.array([1 + 2j, 3 - 1j, 2j])
    np.testing.assert_array_equal(np.asarray(pc.vector(c).conj()[0:2]), c.conj()[0:2])
    x, xn = pc.vector(vn), vn.copy()
    x[1:3] = [9, 8]; xn[1:3] = [9, 8]
    x[x > 8] = 0; xn[xn > 8] = 0
    x[::2] = -1; xn[::2] = -1
    np.testing.assert_array_equal(np.asarray(x), xn)

    # Structured and complex_float16 slices are dense copies of the source dtype, view folded in.
    dn = np.diag([1.0, 2.0, 3.0, 4.0])
    D = pc.DiagonalMatrix(4)
    for i in range(4):
        D[i, i] = i + 1
    for key in ((slice(0, 2), slice(0, 2)), 1, ([0, 3], [0, 3]), dn > 1):
        np.testing.assert_array_equal(np.asarray(D[key]), dn[key])
        np.testing.assert_array_equal(np.asarray((D * 3)[key]), (dn * 3)[key])
    Di = pc.DiagonalMatrix(3, dtype="int32")
    for i in range(3):
        Di[i, i] = i + 5
    s = (Di * -2)[0:2, 0:3]
    assert s.dtype == "int32"
    np.testing.assert_array_equal(np.asarray(s), (np.diag([5, 6, 7]) * -2)[0:2, 0:3])
    cn = np.array([[1 + 1j, 2], [3, 4j]])
    C16 = pc.matrix(cn, dtype="complex_float16")
    assert C16[0:1, 0:2].dtype == "complex_float16"
    np.testing.assert_array_equal(np.asarray(C16.conj()[0]), cn.conj()[0])
    D[D > 1] = 7
    np.testing.assert_array_equal(np.asarray(D), np.diag([1.0, 7, 7, 7]))
    B, b = pc.matrix(a), a.copy()
    B[B > 2] = np.arange(9.0); b[b > 2] = np.arange(9.0)
    B[1] = 5; b[1] = 5
    np.testing.assert_array_equal(np.asarray(B), b)


def test_3_7_C13_write_into_a_view_of_structured_complex_float16_keeps_imaginary_parts():
    """viewed_element read complex_half (structured complex_float16) as real: the fold lost every imaginary part."""
    T = pc.TriangularMatrix(3, dtype="complex_float16", has_diagonal=True)
    T[0, 1] = 1 + 2j
    T[1, 1] = 3j
    V = T.conj()
    V[2, 2] = 1
    assert V[0, 1] == 1 - 2j and V[1, 1] == -3j and V[2, 2] == 1


def test_3_7_C11_first_write_into_a_scale_view_folds_in_place():
    """The fold collected every element in a vector of tuples first: 4x the matrix in RAM."""
    import subprocess

    code = (
        "import sys, pycauset as pc\n"
        "def peak_kb():  # resource is POSIX-only; Windows: the peak working set\n"
        "    if sys.platform == 'win32':\n"
        "        import psutil\n"
        "        return psutil.Process().memory_info().peak_wset / 1024\n"
        "    import resource\n"
        "    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "    return peak / 1024 if sys.platform == 'darwin' else peak  # macOS: bytes, Linux: KiB\n"
        "B = pc.zeros((2000, 2000)) * 2\n"
        "r0 = peak_kb()\n"
        "B[0, 0] = 1\n"
        "r1 = peak_kb()\n"
        "assert B[0, 0] == 1 and B[1, 1] == 0 and B.scalar == 1\n"
        "print((r1 - r0) / 1024)\n"
    )
    import os

    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert float(out.stdout.strip()) < 1.5 * 31  # the matrix is 31 MB: its private copy, no more
    for dt in ("int32", "complex128", "float32"):
        A = pc.matrix(np.arange(1, 10).reshape(3, 3).astype(dt))
        V = (A * 3).conj() if dt == "complex128" else A * 3
        V[0, 0] = 7
        ref = (np.arange(1, 10).reshape(3, 3).astype(dt) * 3)
        ref = ref.conj() if dt == "complex128" else ref
        ref[0, 0] = 7
        np.testing.assert_array_equal(np.asarray(V), ref)
    T = pc.TriangularMatrix(3, dtype="float64", has_diagonal=True)
    T[0, 1] = 2.0
    T[1, 1] = 4.0
    W = T.T * 2
    W[2, 0] = 1.0  # a transposed triangular view: the fold walks its stored (lower) part
    np.testing.assert_array_equal(np.asarray(W)[:2, :2], np.array([[0.0, 0.0], [4.0, 8.0]]))


def test_3_7_C6_element_values_and_arguments_as_numpy():
    """None into a float matrix is NaN, strings parse as NumPy's, bool elements take the truth
    value; negative dimensions are a ValueError and get / set index as A[i, j]."""
    def outcome(target, value):
        try:
            target[0, 0] = value
        except (TypeError, ValueError, OverflowError) as e:
            return type(e).__name__
        v = np.asarray(target)[0, 0]
        return "nan" if v != v else complex(v)

    for dt in ("float64", "float32", "float16", "complex128", "int32", "int8", "bool"):
        for value in (None, "abc", "1.5", "3", "1+2j", 2.5, 1000):
            assert outcome(pc.matrix(np.zeros((2, 2), dtype=dt)), value) == outcome(
                np.zeros((2, 2), dtype=dt), value
            ), (dt, value)
    for make in (lambda: pc.DenseMatrix(-1), lambda: pc.TriangularMatrix(-2), lambda: pc.DiagonalMatrix(-1),
                 lambda: pc.SymmetricMatrix(-1), lambda: pc.IdentityMatrix(-1), lambda: pc.DenseVector(-1)):
        with pytest.raises(ValueError, match="negative"):
            make()
    A = pc.matrix(np.arange(4.0).reshape(2, 2))
    assert A[-1, -1] == 3.0 and pc.vector([1.0, 2.0])[-1] == 2.0
    with pytest.raises(IndexError):
        A[2, 0]
    with pytest.raises(IndexError):
        pc.UnitVector(3, 5)


def test_value_bounds_choose_the_elementwise_dtype():
    # + - * of integer operands.
    i8 = lambda x: pc.matrix(np.array(x, dtype=np.int8))  # noqa: E731
    assert (i8([[1, 2]]) + i8([[3, 4]])).dtype == "int8"  # fits NumPy's dtype: NumPy's
    r = i8([[100, 2]]) + i8([[100, 4]])
    assert r.dtype == "int16" and to_np(r).tolist() == [[200, 6]]
    r = i8([[100, -100]]) * i8([[100, 100]])
    assert r.dtype == "int16" and to_np(r).tolist() == [[10000, -10000]]
    u = pc.matrix(np.array([[1, 5]], dtype=np.uint8)) - pc.matrix(np.array([[3, 1]], dtype=np.uint8))
    assert u.dtype == "int16" and to_np(u).tolist() == [[-2, 4]]
    # The bound passes 64 bits but no element does: computed exactly, not refused.
    a = pc.matrix(np.array([[2**62, 0]], dtype=np.int64))
    b = pc.matrix(np.array([[0, 2**62]], dtype=np.int64))
    assert to_np(a + b).tolist() == [[2**62, 2**62]]  # bound [0, 2^63]; every element fits
    r = a + a + a  # 3 * 2^62 does not fit int64: uint64
    assert r.dtype == "uint64" and to_np(r).tolist() == [[3 * 2**62, 0]]
    with pytest.raises(OverflowError):
        a + a + a + a + a  # 5 * 2^62 does not fit uint64
    with pytest.raises(OverflowError):
        (a - b) * 3  # [-2^62, 2^62] * 3: the range needs a sign, int64, and 3 * 2^62 does not fit it
    big = pc.matrix(np.array([[2**63 + 5]], dtype=np.uint64))
    assert to_np(big + pc.matrix(np.array([[1]], dtype=np.uint64))).tolist() == [[2**63 + 6]]
    with pytest.raises(OverflowError):
        big + big
    # Broadcasting: a vector row against a matrix.
    r = i8([[100, 1], [2, 3]]) + pc.vector(np.array([100, 1], dtype=np.int8))
    assert r.dtype == "int16" and to_np(r).tolist() == [[200, 2], [102, 4]]


def test_bool_transposes_copy_and_write_out_by_bit_blocks():
    # C.T.copy() and materialize(D.T) of bool matrices raised ValueError ("scalar
    # operation: unsupported result dtype bool"); a transposed bool matrix is now written out by
    # 64 x 64 bit-block transposes (it went through int64 rows).
    rng = np.random.default_rng(3)
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(200, seed=5).C
    c = to_np(C).astype(bool)
    for n, m in ((1, 1), (63, 65), (64, 64), (130, 70)):
        d = rng.random((n, m)) < 0.4
        D = pc.matrix(d)
        np.testing.assert_array_equal(to_np(D.T.copy()), d.T)
        np.testing.assert_array_equal(to_np(pc.materialize(D.T)), d.T)
        np.testing.assert_array_equal(to_np(D.T == D.T), np.ones((m, n), bool))
    for X, want in ((C.T, c.T), (pc.materialize(C.T), c.T)):
        got = X.copy()
        assert got.dtype == "bool"
        np.testing.assert_array_equal(to_np(got), want)
    y = C.T.copy()
    y[5, 0] = not bool(y[5, 0])  # a copy: the original keeps its bits
    np.testing.assert_array_equal(to_np(C), c)


@pytest.mark.parametrize("dtype", ["bool", "int8", "int32", "float32", "float64", "complex128"])
def test_windows_slices_and_copies_read_rows_in_bulk(dtype):
    # Slices of bool matrices, copy() of any dense window and slices of structured
    # matrices went element by element (75-90 ms for a 1900 x 2950 window; NumPy 1-13 ms). Now
    # whole rows (bit rows shifted a word at a time); the values are NumPy's.
    rng = np.random.default_rng(7)
    a = (rng.random((150, 140)) * 5).astype(dtype) if dtype != "bool" else rng.random((150, 140)) < 0.5
    A = pc.matrix(a)
    keys = [(slice(3, 120), slice(5, 133)), (slice(0, 150, 3), slice(64, 128)), (slice(None), slice(1, 2)),
            ([4, 9, 4, 100], slice(60, 139)), (slice(10, 11), slice(0, 140)), (7, slice(3, 77)), (slice(2, 90), 5)]
    for key in keys:
        np.testing.assert_array_equal(to_np(A[key]), a[key], err_msg=str(key))
        np.testing.assert_array_equal(to_np(A[key].copy()) if hasattr(A[key], "copy") else to_np(A[key]), a[key])
        np.testing.assert_array_equal(to_np(A.T[key[::-1]]), a.T[key[::-1]], err_msg=f"T {key}")
    if dtype == "bool":
        C = pc.spacetime.MinkowskiDiamond(2).sprinkle(300, seed=3).C
        c = to_np(C).astype(bool)
        for key in [(slice(10, 250), slice(5, 290)), (slice(100, 101), slice(None)), ([299, 0, 150], slice(0, 300)),
                    (slice(0, 300, 7), slice(130, 200))]:
            np.testing.assert_array_equal(to_np(C[key]), c[key], err_msg=str(key))
            np.testing.assert_array_equal(to_np(C.T[key]), c.T[key], err_msg=f"T {key}")
        np.testing.assert_array_equal(np.asarray(C), c)  # rows unpacked from the triangle
    else:
        sq = a[:140, :140]
        for st, want in (("triangular", np.triu(sq, 1)), ("symmetric", np.triu(sq) + np.triu(sq, 1).T)):
            if st == "symmetric" and dtype == "int8":
                continue
            M = pc._native._pack_as(pc.matrix(want), st, False)
            keys = ((slice(10, 100), slice(20, 139)), ([5, 130, 5], slice(0, 140)), (slice(0, 140, 9), slice(64, 65)))
            for key in keys:
                np.testing.assert_array_equal(to_np(M[key]), want[key], err_msg=f"{st} {key}")


def test_causal_matrix_input_checks_bits_by_words():
    # The bool input check widened the bits to int64 rows (40 ms at n = 4000).
    a = np.triu(np.random.default_rng(1).random((130, 130)) < 0.4, 1)
    C = pc.causal_matrix(a)
    np.testing.assert_array_equal(to_np(C), a)
    for i, j in ((0, 0), (64, 63), (129, 129), (65, 0), (127, 64)):
        b = a.copy()
        b[i, j] = True
        with pytest.warns(pc.PyCausetWarning, match="lower triangle"):
            D = pc.causal_matrix(b)
        np.testing.assert_array_equal(to_np(D), np.triu(b, 1))


@pytest.mark.parametrize("n", [1, 2, 127, 128, 129, 300, 1100])
def test_triangle_products_through_gemm_by_block_rows(n):
    # A product of float or complex triangles is ?gemm by block rows of the product (A[I, Ib:] @
    # B[Ib:, Ib:], packed a block row at a time): ?trmm took 0.62 ms at n = 384 float32, NumPy's
    # dense product 0.30. Every combination of diagonals, the block edges (b = 128; 192 at
    # n = 1100), real triangles below 128 through the row kernel; factors on both.
    rng = np.random.default_rng(n)
    for dtype in ("float32", "float64", "complex_float32", "complex_float64"):
        np_dt = to_np(pc.vector([0], dtype=dtype)).dtype
        cplx = np_dt.kind == "c"
        def tri(k):
            x = rng.integers(-3, 4, (n, n)) + (1j * rng.integers(-3, 4, (n, n)) if cplx else 0)
            return np.triu(x, k).astype(np_dt)
        u, s = tri(0), tri(1)
        U = pc._native._pack_as(pc.matrix(u), "triangular", True)
        S = pc._native._pack_as(pc.matrix(s), "triangular", False)
        f = (1.5 - 0.5j) if cplx else 1.5
        for X, Y, x, y in ((U, U, u, u), (U, S, u, s), (S, U, s, u), (S, S, s, s), (U * f, S * 2.0, u * f, s * 2.0)):
            R = X @ Y
            assert type(R).__name__ == "TriangularMatrix", (dtype, n)
            want = x.astype(np.complex128 if cplx else np.float64) @ y.astype(np.complex128 if cplx else np.float64)
            tol = 1e-5 if dtype in ("float32", "complex_float32") else 1e-12
            np.testing.assert_allclose(to_np(R), want, rtol=tol, atol=tol * max(1.0, np.abs(want).max()),
                                       err_msg=f"{dtype} {n}")


def test_complex_multiple_of_a_real_symmetric_family_matrix_runs_on_the_rows():
    # 1j * (K - K.T) (the Pauli-Jordan operator from a propagator) widened a real
    # antisymmetric matrix to complex through get / set on one thread: 39 ms at n = 2000 (NumPy
    # 26). The stored rows now convert in parallel; the values and the class are unchanged.
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(150, seed=7).C
    K = pc.compute_k(C, 3.0)
    for X, kind in ((K - K.T, "AntiSymmetricMatrix"), (K + K.T, "SymmetricMatrix")):
        x = to_np(X)
        for R, want in ((1j * X, 1j * x), (X * (2 - 1j), x * (2 - 1j)), (X * 2.0, x * 2.0)):
            assert type(R).__name__ == kind
            np.testing.assert_array_equal(to_np(R), want)


@pytest.mark.filterwarnings("ignore::pycauset.PyCausetDTypeWarning")
def test_scalar_ops_on_bool_symmetric_and_long_rows_in_bulk():
    # A scalar op on a bool symmetric matrix read every element through
    # the class's checked get (5 ms at n = 1024), and a vector (one long row) took the row tiles on
    # one thread (bool vector * 2.5: 5 ms for 2^20 elements, NumPy 0.6). Values unchanged.
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(150, seed=8).C
    S = pc._native._pack_as(C | C.T, "symmetric")  # (C | C.T itself is dense bits)
    assert type(S).__name__ == "SymmetricMatrix"
    s = to_np(S).astype(np.int64)
    for R, want in ((S + 1, s + 1), (3 - S, 3 - s), (S * 2.5, s * 2.5), (S / 4, s / 4)):
        np.testing.assert_array_equal(to_np(R), want)
        assert type(R).__name__ == "SymmetricMatrix"  # S * 2.5 came out dense
    rng = np.random.default_rng(2)
    for dt in ("bool", "int16", "float32"):
        v = (rng.random(70000) < 0.5) if dt == "bool" else (rng.random(70000) * 9).astype(dt)
        V = pc.vector(v)
        for R, want in ((V * 2.5, v * 2.5), (V + 3, v.astype(np.int64) + 3 if dt == "bool" else v + 3)):
            np.testing.assert_allclose(to_np(R), want, rtol=1e-6)
        M = pc.matrix(v.reshape(2, 35000))
        np.testing.assert_allclose(to_np(M * 2.5), v.reshape(2, 35000) * 2.5, rtol=1e-6)


def test_principal_windows_in_bulk_and_bit_scatter_by_rows():
    # C[:2000, :2000] (a principal window, so a
    # causal matrix) was gathered element by element (62 ms; now the bulk window copy, 0.4 ms), and
    # v @ C scattered each set bit from column blocks that scanned every row (0.42x NumPy; now
    # whole rows into per-task buffers summed in order, dense words by lanes). Exact values.
    rng = np.random.default_rng(14)
    for n, p in ((300, 0.1), (900, 0.45), (130, 0.02)):
        c = np.triu(rng.random((n, n)) < p, 1)
        C = pc.causal_matrix(c)
        for sl in (slice(0, n // 2), slice(n // 3, n), slice(5, n - 7), slice(0, n, 3)):
            W = C[sl, sl]
            assert type(W) is pc.TriangularMatrix and np.array_equal(np.asarray(W), c[sl, sl])
        v = rng.integers(-4, 5, n).astype(np.int32)
        x = rng.random(n)
        x[3] = 0.0
        assert np.array_equal(np.asarray(pc.vector(v) @ C), v.astype(np.int64) @ c)
        np.testing.assert_allclose(np.asarray(pc.vector(x) @ C), x @ c, rtol=1e-12)
        y = x.copy()
        y[1] = np.inf
        # A stored False times inf is nan (NumPy), the empty triangle's zeros are structural
        # catalog 194 (the bit kernels had skipped every zero of C).
        with np.errstate(all="ignore"):
            want = np.where(np.tril(np.ones((n, n), bool)), 0.0, y[:, None] * c).sum(axis=0)
        np.testing.assert_array_equal(np.asarray(pc.vector(y) @ C), want)


@pytest.mark.parametrize("dt", ["float16", "complex_float16"])
def test_half_precision_matvec_reads_rows(dt):
    # A float16 / complex32 matrix-vector product wrote the matrix out widened (n x n
    # float32 / complex64) through the general product (complex32 at n = 1024 0.01-0.02x NumPy's
    # complex64); it reads blocks of rows in float64 / complex128 and rounds the n results once.
    # Every structure, plain / T / scaled / conj, matvec and vecmat, against NumPy in 64 bits.
    rng = np.random.default_rng(17)
    n = 70
    cplx = dt == "complex_float16"
    npdt = np.complex64 if cplx else np.float32

    def rnd(*shape):
        x = rng.standard_normal(shape)
        return x + 1j * rng.standard_normal(shape) if cplx else x

    def half(x):  # the values half storage holds
        x = np.asarray(x)
        r = x.real.astype(np.float16).astype(np.float64)
        return r + 1j * x.imag.astype(np.float16).astype(np.float64) if cplx else r

    a = rnd(n, n)
    shapes = {"dense": a, "triangular": np.triu(a), "strict_triangular": np.triu(a, 1), "diagonal": np.diag(np.diag(a)),
              "symmetric": np.triu(a) + np.triu(a, 1).T, "antisymmetric": np.triu(a, 1) - np.triu(a, 1).T}
    classes = {"triangular": lambda: pc.TriangularMatrix(n, dtype=dt, has_diagonal=True),
               "strict_triangular": lambda: pc.TriangularMatrix(n, dtype=dt, has_diagonal=False),
               "diagonal": lambda: pc.DiagonalMatrix(n, dtype=dt),
               "symmetric": lambda: pc.SymmetricMatrix(n, dtype=dt),
               "antisymmetric": lambda: pc.AntiSymmetricMatrix(n, dtype=dt)}
    if cplx:
        shapes["hermitian"] = np.triu(a) + np.triu(a, 1).conj().T
        np.fill_diagonal(shapes["hermitian"], np.diag(a).real)
        classes["hermitian"] = lambda: pc.HermitianMatrix(n, dtype=dt)
    x = rnd(n)
    xv = pc.vector(x.astype(npdt), dtype=dt)
    xh = half(x)
    for name, ref in shapes.items():
        ref = half(ref)
        if name in classes:
            m = classes[name]()
            pc._native._debug_fill(m, np.asarray(ref, dtype=np.complex128))
        else:
            m = pc.matrix(ref.astype(npdt), dtype=dt)
        views = [(m, ref), (m.T, ref.T), (m * 2, ref * 2)]
        if cplx:
            views.append((m.conj(), ref.conj()))
        for M, r in views:
            for got, want in ((M @ xv, r @ xh), (xv @ M, xh @ r)):
                assert got.dtype == dt, (name, got.dtype)
                g = np.asarray(got).astype(np.complex128)
                assert np.allclose(g, want, rtol=2e-3, atol=2e-3 * np.abs(want).max()), name


def test_complex32_elementwise_views_and_transposed_pairs():
    # complex32 element-wise with views ran on one thread (16 tasks of 64-row tiles
    # for n = 1024, below ParallelFor's floor of 32: tiles_and_spans now splits columns), and
    # A.T op B.T / lower triangles excluded complex32 from the transposed rules (its dense class
    # is the generic one now). Values against NumPy on the complex32 grid, rounded once.
    rng = np.random.default_rng(21)
    n = 600
    a = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))).astype(np.complex64)
    b = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))).astype(np.complex64)
    X, Y = pc.matrix(a, dtype="complex_float16"), pc.matrix(b, dtype="complex_float16")
    x, y = np.asarray(X).astype(np.complex128), np.asarray(Y).astype(np.complex128)
    for P, Q, p, q in ((X.T, Y.T, x.T, y.T), (X.conj(), Y.conj(), x.conj(), y.conj()), (X * 2, Y * 2, x * 2, y * 2),
                       (X.T, Y, x.T, y)):
        for f in (lambda u, v: u + v, lambda u, v: u - v, lambda u, v: u * v):
            got = f(P, Q)
            assert got.dtype == "complex_float16"
            np.testing.assert_allclose(np.asarray(got), f(p, q), rtol=2e-3, atol=2e-3)
    T = pc.TriangularMatrix(n, dtype="complex_float16", has_diagonal=True)
    pc._native._debug_fill(T, np.triu(x))
    L = T.T
    got = L + L
    np.testing.assert_allclose(np.asarray(got), np.tril(x.T) * 2, rtol=2e-3, atol=2e-3)  # (dense: StructureResolver)


def test_complex32_plain_elementwise_is_bit_exact():
    # Two plain complex32 operands convert in spans (F16C where present) and compute
    # in double as before: X + Y at n = 1024 3.7 -> 0.47 ms. Bit-exact against the same rule in
    # NumPy (double result, rounded to float then to half per part), specials included.
    rng = np.random.default_rng(22)
    n = 300
    a = (rng.standard_normal((n, n)) * 100 + 1j * rng.standard_normal((n, n))).astype(np.complex64)
    b = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)) * 1e-3).astype(np.complex64)
    a[0, :4] = [np.inf, -np.inf + 1j, np.nan, 6.0e4 + 6.0e4j]
    b[0, :4] = [1.0, np.inf, 2.0, 6.0e4 - 1j]
    X, Y = pc.matrix(a, dtype="complex_float16"), pc.matrix(b, dtype="complex_float16")
    x, y = np.asarray(X).astype(np.complex128), np.asarray(Y).astype(np.complex128)

    def half_round(z):
        z = z.astype(np.complex64)
        return z.real.astype(np.float16), z.imag.astype(np.float16)

    with np.errstate(all="ignore"):
        prod = np.empty_like(x)  # parts assigned: re + 1j * im would spread a nan im into re
        prod.real, prod.imag = x.real * y.real - x.imag * y.imag, x.real * y.imag + x.imag * y.real
        refs = {"+": x + y, "-": x - y, "*": prod}
    for op, ref in refs.items():
        got = np.asarray({"+": X + Y, "-": X - Y, "*": X * Y}[op]).astype(np.complex128)
        for g, w in zip((got.real.astype(np.float16), got.imag.astype(np.float16)), half_round(ref)):
            assert (np.isnan(g) == np.isnan(w)).all(), op
            np.testing.assert_array_equal(g[~np.isnan(g)].view(np.uint16), w[~np.isnan(w)].view(np.uint16), err_msg=op)
    # Views (the strided reader: conj and factors in spans, results rounded in spans).
    with np.errstate(all="ignore"):
        for P, Q, p, q in ((X.conj(), Y.conj(), x.conj(), y.conj()), (X * 2, Y, x * 2, y), (X.T, Y, x.T, y)):
            got = np.asarray(P + Q).astype(np.complex128)
            for g, w in zip((got.real.astype(np.float16), got.imag.astype(np.float16)), half_round(p + q)):
                assert (np.isnan(g) == np.isnan(w)).all()
                np.testing.assert_array_equal(g[~np.isnan(g)].view(np.uint16), w[~np.isnan(w)].view(np.uint16))


def test_packed_elementwise_with_views_matches_the_general_path():
    # Packed float / complex operands with a factor or conjugation (finite, not a
    # transposed layout other than symmetric / diagonal, not antisymmetric) run the packed kernel,
    # each stored element through the view rule (complex64 S * 2.5 + S * 2.5 at n = 1024 6.4 ms,
    # NumPy 1.4). Bit for bit the values of the same op on the operands written out dense.
    rng = np.random.default_rng(25)
    n = 50
    a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    b = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    for dt in ("float32", "float64", "complex64", "complex128"):
        cplx = dt.startswith("complex")
        x, y = (a, b) if cplx else (a.real, b.real)
        builds = {"symmetric": (pc.SymmetricMatrix, np.triu(x) + np.triu(x, 1).T, np.triu(y) + np.triu(y, 1).T),
                  "triangular": (lambda k, dtype: pc.TriangularMatrix(k, dtype=dtype, has_diagonal=True),
                                 np.triu(x), np.triu(y)),
                  "diagonal": (pc.DiagonalMatrix, np.diag(np.diag(x)), np.diag(np.diag(y)))}
        if cplx:
            h = lambda z: np.triu(z, 1) + np.triu(z, 1).conj().T + np.diag(np.diag(z).real)  # noqa: E731
            builds["hermitian"] = (pc.HermitianMatrix, h(x), h(y))
        for name, (cls, rx, ry) in builds.items():
            X, Y = cls(n, dtype=dt), cls(n, dtype=dt)
            pc._native._debug_fill(X, rx.astype(np.complex128))
            pc._native._debug_fill(Y, ry.astype(np.complex128))
            views = [(X * 2.5, Y * -1.25), (X * 2.5, Y)]
            if cplx:
                views += [(X.conj(), Y.conj()), (X.conj() * 3, Y)]
            if name in ("symmetric", "diagonal"):
                views.append((X.T * 2, Y))
            for P, Q in views:
                for f in (lambda u, v: u + v, lambda u, v: u - v, lambda u, v: u * v):
                    got = f(P, Q)
                    want = f(pc.matrix(np.asarray(P)), pc.matrix(np.asarray(Q)))  # dense: the general kernel
                    np.testing.assert_array_equal(np.asarray(got), np.asarray(want), err_msg=f"{dt} {name}")


@pytest.mark.parametrize("dt", ["float16", "complex_float16"])
def test_half_rows_read_in_spans(dt):
    # The typed row reader converts half-precision storage a span at a time (F16C
    # where present), then applies the view rule to the same values; sums read rows in parallel
    # tiles (complex32 sum at n = 1024 4.5 -> 0.9 ms). Same values: a structured or viewed half
    # matrix sums exactly as its dense copy does, and as NumPy within rounding.
    rng = np.random.default_rng(31)
    n = 300
    cplx = dt == "complex_float16"
    a = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cplx else 0)
    T = pc.TriangularMatrix(n, dtype=dt, has_diagonal=True)
    pc._native._debug_fill(T, np.triu(a).astype(np.complex128))
    S = pc.SymmetricMatrix(n, dtype=dt)
    pc._native._debug_fill(S, (np.triu(a) + np.triu(a, 1).T).astype(np.complex128))
    for V in (T, T.T, S, T * 2.5, S * -1.5) + ((T.conj(), S.conj()) if cplx else ()):
        v = np.asarray(V)
        dense = pc.matrix(v, dtype=dt) if not (V.scalar != 1) else None
        if dense is not None:
            assert pc.sum(V) == pc.sum(dense)
        assert np.isclose(pc.sum(V), v.astype(np.complex128).sum(), rtol=1e-3, atol=1e-3 * n)  # (half sums round)
        np.testing.assert_array_equal(np.asarray(V == V), np.ones((n, n), bool))


def test_unit_vector_elementwise_by_proxy():
    # element-wise ops of unit vectors (u op w, -u, u op k) are one fill plus the active
    # positions, read off the op on short one-hot proxies (the n elements were written out
    # first). Dtype and values (bits, nan included) as the general path on dense copies.
    import warnings
    n = 1000
    for dt in ("bool", "int8", "uint8", "int32", "float32", "float64", "complex64"):
        views = [lambda u: u]
        if dt != "bool":
            views.append(lambda u: u * 3)
        if dt.startswith("complex"):
            views.append(lambda u: u.conj() * (1 - 2j))
        for f in views:
            for ka, kb in ((5, 5), (5, 900), (999, 0)):
                U, W = f(pc.UnitVector(n, ka, dtype=dt)), f(pc.UnitVector(n, kb, dtype=dt))
                Ud, Wd = pc.vector(np.asarray(U)), pc.vector(np.asarray(W))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pairs = [(U + W, Ud + Wd), (U - W, Ud - Wd), (U * W, Ud * Wd)]
                    if dt != "bool":
                        pairs += [(-U, -Ud), (U + 7, Ud + 7), (3 - U, 3 - Ud), (U / W, Ud / Wd)]
                for got, want in pairs:
                    assert got.dtype == want.dtype, (dt, ka, kb, got.dtype, want.dtype)
                    # (values: a folded factor's signed zeros, -(u * 3), are the general path's
                    # own; nan positions must match)
                    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_scalar_ops_on_causal_cast_views_by_rows():
    # A scalar op keeping the triangle of a cast view over causal bits (k * C,
    # C + cI) reads the view's rows in bulk and runs the span loop ((C * 2.5) * 1j at n = 1024 37
    # -> 2.1 ms; it went through get / set per element). Values against NumPy.
    rng = np.random.default_rng(32)
    n = 300
    c = np.triu(rng.random((n, n)) < 0.3, 1)
    C = pc._native._pack_as(pc.matrix(c, dtype="bool"), "triangular", False)
    cf = c.astype(np.float64)
    for V, v in ((C * 2.5, cf * 2.5), (C * -3, cf * -3), (C + pc.IdentityMatrix(n) * 2, cf + 2 * np.eye(n)),
                 (C / 4, cf / 4)):
        for k in (1j, 2.5 - 1j, -2, 0.5):
            got, want = V * k, v * k
            np.testing.assert_array_equal(np.asarray(got), want)
            assert type(got).__name__ == "TriangularMatrix"


def test_checked_int64_elementwise_product_no_int128_overflow():
    # The checked element-wise product multiplied two 64-bit values in int128 without a check:
    # near 2^64 the product overflows int128 (UBSan, sanitizers since ab061e7). It now uses
    # mul_overflow and raises OverflowError (integers never wrap).
    big = np.array([[2**64 - 2, 3]], dtype=np.uint64)
    with pytest.raises(OverflowError):
        _ = pc.matrix(big) * pc.matrix(big)
    ok = np.array([[2**32 - 1, 3]], dtype=np.uint64)
    np.testing.assert_array_equal(np.asarray(pc.matrix(ok) * pc.matrix(ok)), ok * ok)
    neg = np.array([[-(2**31), 3], [7, -(2**62)]], dtype=np.int64)
    with pytest.raises(OverflowError):
        _ = pc.matrix(neg) * pc.matrix(neg)
    small_vals = np.array([[-(2**31), 3]], dtype=np.int64)
    np.testing.assert_array_equal(np.asarray(pc.matrix(small_vals) * pc.matrix(small_vals)), small_vals * small_vals)


def test_half_matvec_interleaved_and_column_kernels():
    # complex32 / float16 A @ v reads a plain dense A in place (the interleaved complex kernel),
    # v @ A of one by column blocks of the stored rows; views (factor, conj, transpose) and sizes
    # off the vector width against NumPy in complex128.
    rng = np.random.default_rng(1)
    for n, m in ((1, 1), (5, 3), (37, 70), (300, 129), (260, 1024)):
        a = (rng.standard_normal((n, m)) + 1j * rng.standard_normal((n, m))).astype(np.complex64)
        A = pc.matrix(a).astype("complex_float16")
        ar = np.asarray(A).astype(np.complex128)
        X = pc.vector((rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64))
        X = X.astype("complex_float16")
        xr = np.asarray(X).astype(np.complex128)
        Y = pc.vector((rng.standard_normal(m) + 1j * rng.standard_normal(m)).astype(np.complex64))
        Y = Y.astype("complex_float16")
        yr = np.asarray(Y).astype(np.complex128)
        cases = [(X @ A, xr @ ar), (A @ Y, ar @ yr), ((A.T * 2.5) @ X, (ar.T * 2.5) @ xr),
                 (A.conj().T @ X, ar.conj().T @ xr), (X @ A.conj(), xr @ ar.conj())]
        for got, ref in cases:
            assert got.dtype == "complex_float16"
            g = np.asarray(got).astype(np.complex128)
            assert np.abs(g - ref).max() <= 5e-3 * (np.abs(ref).max() + 1e-9)
        F = pc.matrix(a.real).astype("float16")
        fr = np.asarray(F).astype(np.float64)
        fx = pc.vector(a.real[:, 0].copy()).astype("float16")
        ref = np.asarray(fx).astype(np.float64) @ fr
        assert np.abs(np.asarray(fx @ F).astype(np.float64) - ref).max() <= 5e-3 * (np.abs(ref).max() + 1e-9) + 1e-3


def test_complex32_structured_elementwise_keeps_structure():
    # complex_float16 X op Y of one packed layout keeps the structure and runs over the stored
    # halves (packed_complex16); it was a dense result through the general kernel. Views (a real
    # or complex factor, conj; symmetric / diagonal transposes), every kind, values against NumPy.
    rng = np.random.default_rng(3)
    n = 37

    def cz(shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    def filled(cls, ref, lo=0, **kw):
        m = cls(n, dtype="complex_float16", **kw)
        for i in range(n):
            for j in range(i + lo, n):
                if cls is pc.DiagonalMatrix and i != j:
                    continue
                m[i, j] = complex(ref[i, j])
        return m

    kinds = []
    for _ in range(2):
        z = cz((n, n))
        kinds.append([
            ("symmetric", filled(pc.SymmetricMatrix, z)),
            ("hermitian", filled(pc.HermitianMatrix, z + z.conj().T)),
            ("antisymmetric", filled(pc.AntiSymmetricMatrix, z, lo=1)),
            ("skew_hermitian", filled(pc.SkewHermitianMatrix, z - z.conj().T)),
            ("triangular", filled(pc.TriangularMatrix, z, has_diagonal=True)),
            ("strict", filled(pc.TriangularMatrix, z, lo=1, has_diagonal=False)),
            ("diagonal", filled(pc.DiagonalMatrix, z)),
        ])
    for (name, X), (_, Y) in zip(kinds[0], kinds[1]):
        views = [(X, Y), (X * 2.5, Y), (X, Y.conj())]
        if name in ("symmetric", "diagonal"):
            views += [(X.T, Y * (1 - 2j))]
        for P, Q in views:
            p = np.asarray(P).astype(np.complex128)
            q = np.asarray(Q).astype(np.complex128)
            for opname, f in (("add", lambda u, v: u + v), ("sub", lambda u, v: u - v), ("mul", lambda u, v: u * v)):
                got = f(P, Q)
                assert got.dtype == "complex_float16"
                want = f(p, q)
                np.testing.assert_allclose(np.asarray(got).astype(np.complex128), want, rtol=3e-3,
                                           atol=3e-3 * np.abs(want).max())
                if opname != "mul" or name in ("symmetric", "hermitian", "triangular", "strict", "diagonal"):
                    if name not in ("antisymmetric",) or P is X and Q is Y:
                        assert type(got).__name__ != "DenseMatrix", (name, opname)


def test_structured_lower_reads_of_small_elements():
    # The row reader's lower triangle of symmetric-family and transposed triangular
    # storage, for 1- and 2-byte elements, is transposed 16 x 16 / 8 x 8 in registers (SSE2).
    # Every size around the tile edges, every mirror (antisymmetric negates).
    rng = np.random.default_rng(61)
    for n in (1, 15, 16, 17, 40, 100):
        for dt in (np.int8, np.uint8, np.int16, np.float16):
            a = rng.integers(0, 100, (n, n)).astype(dt)
            sym = np.triu(a) + np.triu(a, 1).T
            S = pc._native._pack_as(pc.matrix(sym), "symmetric", False)
            np.testing.assert_array_equal(np.asarray(S + 1), sym + dt(1))
            T = pc._native._pack_as(pc.matrix(np.triu(a)), "triangular", True)
            np.testing.assert_array_equal(np.asarray(T.T + 1), np.triu(a).T + dt(1))
            if dt != np.uint8:
                anti = np.triu(a, 1) - np.triu(a, 1).T
                A = pc._native._pack_as(pc.matrix(anti), "antisymmetric", False)
                np.testing.assert_array_equal(np.asarray(A + 1), anti + dt(1))


def test_narrow_integer_triangles_and_diagonals_widen_on_read():
    # uint8 T - T2 is int16 (value bounds); triangles and diagonals of one narrower
    # integer type are widened row by row in their packed layout (the general kernel: 0.05x NumPy).
    rng = np.random.default_rng(62)
    for n in (1, 9, 70):
        for dt in (np.uint8, np.int8, np.uint16):
            a = rng.integers(0, 120, (n, n)).astype(dt)
            b = rng.integers(0, 120, (n, n)).astype(dt)
            for diag in (True, False):
                ua, ub = (np.triu(a), np.triu(b)) if diag else (np.triu(a, 1), np.triu(b, 1))
                A = pc._native._pack_as(pc.matrix(ua), "triangular", diag)
                B = pc._native._pack_as(pc.matrix(ub), "triangular", diag)
                wa, wb = ua.astype(np.int64), ub.astype(np.int64)
                for X, x in ((A - B, wa - wb), (A + B, wa + wb), (A * B, wa * wb), (A.T - B.T, (wa - wb).T)):
                    np.testing.assert_array_equal(np.asarray(X).astype(np.int64), x)
            D, E = pc.diag(pc.vector(a[0])), pc.diag(pc.vector(b[0]))
            np.testing.assert_array_equal(np.asarray(D - E).astype(np.int64),
                                          np.diag(a[0].astype(np.int64) - b[0].astype(np.int64)))


def test_elementwise_ops_of_symmetric_family_views_over_stored_values():
    # Symmetric-family operands under views (a factor, conj, .T: a factor and conj on these
    # classes) into a symmetric-family result run over the stored values, of mixed kinds too, an
    # antisymmetric diagonal +0 whatever its view; they read whole rows, the mirrored half element
    # by element (complex64 2.5 K + 2.5 K at n = 1024 3.5 ms, NumPy 1.0). S1 * S2 of two
    # skew-Hermitian matrices is Hermitian and H * S skew-Hermitian (both were dense). Every pair
    # of kinds, against NumPy on the exported views.
    n = 37
    rng = np.random.default_rng(11)
    kinds = {"symmetric": pc.SymmetricMatrix, "antisymmetric": pc.AntiSymmetricMatrix,
             "hermitian": pc.HermitianMatrix, "skew_hermitian": pc.SkewHermitianMatrix}
    for dtype in ("float32", "float64", "complex_float32", "complex_float64"):
        cplx = dtype.startswith("complex")
        mats = {}
        for name, cls in kinds.items():
            if name in ("hermitian", "skew_hermitian") and not cplx:
                continue
            a = np.asarray(rng.integers(-3, 4, (n, n)) + (1j * rng.integers(-3, 4, (n, n)) if cplx else 0),
                           dtype=np.complex128)
            if name == "hermitian":
                a[np.diag_indices(n)] = a.diagonal().real
            elif name == "skew_hermitian":
                a[np.diag_indices(n)] = 1j * a.diagonal().imag
            m = cls(n, dtype=dtype)
            pc._native._debug_fill(m, a)
            mats[name] = m
        def views(m):
            out = [m, m.T, m * 2.5, m.T * -0.5]
            if cplx:
                out += [m.conj(), m.conj().T * (1 - 2j), m * 1j]
            return out
        for ka, x in mats.items():
            for kb, y in mats.items():
                for p in views(x):
                    for q in views(y):
                        for op in (operator.add, operator.sub, operator.mul):
                            r = op(p, q)
                            herm = (pc.HermitianMatrix, pc.SkewHermitianMatrix)
                            if op is operator.mul and type(p) in herm and type(q) in herm:
                                want_cls = herm[type(p) is not type(q)]
                                assert type(r) is want_cls, (dtype, ka, kb, type(r).__name__)
                            got = to_np(r)
                            want = op(to_np(p), to_np(q))
                            tol = 1e-6 if dtype in ("float32", "complex_float32") else 1e-14
                            np.testing.assert_allclose(got, want.astype(got.dtype), rtol=tol, atol=0,
                                                       err_msg=f"{dtype} {ka} {kb} {op.__name__}")


def test_scalar_ops_of_complex_symmetric_family_views_read_the_stored_rows():
    # A complex symmetric, antisymmetric, Hermitian or skew-Hermitian matrix under a view (a
    # factor, conj, .T: a factor and conj on these classes) with a scalar into the same dtype:
    # the typed kernel applies the view to the stored rows (it went through a complex128 copy of
    # the whole operand: complex64 (2.5 * H) * 1j at n = 1024 1.6 ms, NumPy 0.63). The viewed
    # value is rounded to the dtype once, then the op: + and - bit-equal to the same op on the
    # viewed values written out dense, signed zeros included (an antisymmetric diagonal is +0
    # under every view); a Hermitian kind times a complex scalar (computed, not a view) equal to
    # the product's plain formula in the dtype, and of the other kind for an imaginary scalar.
    n = 67
    rng = np.random.default_rng(72)
    kinds = (pc.SymmetricMatrix, pc.AntiSymmetricMatrix, pc.HermitianMatrix, pc.SkewHermitianMatrix)
    ops = (lambda v: v + 1.5, lambda v: 2 - v, lambda v: (1 + 1j) - v, lambda v: v - 0.5j)
    for dtype in ("complex_float32", "complex_float64"):
        for cls in kinds:
            a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
            if cls is pc.HermitianMatrix:
                a[np.diag_indices(n)] = a.diagonal().real
            elif cls is pc.SkewHermitianMatrix:
                a[np.diag_indices(n)] = 1j * a.diagonal().imag
            m = cls(n, dtype=dtype)
            pc._native._debug_fill(m, a)
            for v in (m * 2.5, m.T, m.conj(), m * (1 - 2j), m * -1, m.T * -0.5, m.conj().T * 3j):
                x = to_np(v)
                d = pc.matrix(x)
                for k, op in enumerate(ops):
                    got, want = to_np(op(v)), to_np(op(d))
                    assert got.dtype == want.dtype, (dtype, cls.__name__, k)
                    np.testing.assert_array_equal(got, want, err_msg=f"{dtype} {cls.__name__} op {k}")
                    for part, wpart in ((got.real, want.real), (got.imag, want.imag)):
                        assert np.array_equal(np.signbit(part), np.signbit(wpart)), (dtype, cls.__name__, k)
                if cls in (pc.HermitianMatrix, pc.SkewHermitianMatrix):
                    for sc in (1j, 0.5 - 2j):
                        r = v * sc
                        # An imaginary scalar swaps the kinds (1j * H is skew-Hermitian); a computed
                        # v (m * (1 - 2j)) is dense, and so is every other product.
                        swapped = {"HermitianMatrix": "SkewHermitianMatrix", "SkewHermitianMatrix": "HermitianMatrix"}
                        kept = swapped.get(type(v).__name__, "DenseMatrix") if sc == 1j else "DenseMatrix"
                        assert type(r).__name__ == kept, (type(v).__name__, sc, type(r).__name__)
                        f = x.real.dtype.type
                        sr, si = f(np.real(sc)), f(np.imag(sc))
                        want = (x.real * sr - x.imag * si) + 1j * (x.real * si + x.imag * sr)
                        np.testing.assert_array_equal(to_np(r), want.astype(x.dtype), err_msg=f"{dtype} {sc}")


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128, np.int32])
def test_packed_classes_under_views_write_out_as_numpy(dtype):
    # A packed class (triangles, the symmetric family) under a factor or a conjugation, or read
    # in another dtype, was written out through the general reader, which gathers each mirrored
    # element from its own packed row (complex128 H.conj() >= k at n = 1024: 4.9 ms, NumPy 1.4).
    # A complex class's stored values are copied out dense and the view applied to the copy,
    # and the comparison reads complex64 in its own dtype. Exports, scalar comparisons and
    # products of every class and view against NumPy; a structural zero under an infinite factor
    # stays 0 (the copy's stored zeros would give nan).
    rng = np.random.default_rng(31)
    n = 70  # more than two of the copy's 32 x 32 tiles
    cplx = np.issubdtype(dtype, np.complexfloating)
    base = rng.integers(-3, 4, (n, n)).astype(dtype)
    if cplx:
        base = (base + 1j * rng.integers(-3, 4, (n, n))).astype(dtype)
    up, strict = np.triu(base), np.triu(base, 1)
    refs = [(pc.TriangularMatrix, {"has_diagonal": True}, up), (pc.TriangularMatrix, {"has_diagonal": False}, strict),
            (pc.SymmetricMatrix, {}, up + strict.T), (pc.AntiSymmetricMatrix, {}, strict - strict.T)]
    if cplx:
        refs += [(pc.HermitianMatrix, {}, strict + strict.conj().T + np.diag(up.diagonal().real)),
                 (pc.SkewHermitianMatrix, {}, strict - strict.conj().T + 1j * np.diag(up.diagonal().imag))]
    other = rng.integers(-2, 3, (n, n)).astype(dtype)
    Other = pc.matrix(other)
    f = dtype(3) if dtype is np.int32 else dtype(2.5)
    for cls, kwargs, ref in refs:
        ref = ref.astype(dtype)
        m = cls(n, dtype=dtype, **kwargs)
        for i, j in zip(*np.nonzero(np.triu(ref))):
            m[int(i), int(j)] = ref[i, j].item()
        views = [(m, ref), (m.T, ref.T), (m.conj(), ref.conj()), (m.H, ref.conj().T), (f.item() * m, f * ref),
                 (-m, -ref), (f.item() * m.T, f * ref.T)]
        if cplx:
            views.append(((1 - 2j) * m.conj(), dtype(1 - 2j) * ref.conj()))
        for X, x in views:
            name = f"{cls.__name__} {kwargs}"
            got = to_np(X)
            assert got.dtype == x.dtype, name
            np.testing.assert_array_equal(got, x, err_msg=name)
            if cls is pc.AntiSymmetricMatrix and dtype is not np.int32:
                # An antisymmetric diagonal is +0 under every view (not the view of a stored zero).
                dg = got.diagonal()
                assert not np.signbit(dg.real).any() and not np.signbit(dg.imag).any(), name
            for k in (0.5, -1, 1 + 1j) if cplx else (0.5, -1):
                for op in (operator.ge, operator.lt, operator.eq):
                    np.testing.assert_array_equal(to_np(op(X, k)), op(x, k), err_msg=f"{name} {op.__name__} {k}")
            np.testing.assert_allclose(to_np(X @ Other), x @ other, rtol=1e-5, atol=1e-4, err_msg=name)
            np.testing.assert_allclose(to_np(Other @ X), other @ x, rtol=1e-5, atol=1e-4, err_msg=name)
        if cls is pc.TriangularMatrix and dtype is not np.int32:
            with np.errstate(invalid="ignore"):
                below = np.tril(to_np(float("inf") * m), -1)
                below_conj = np.tril(to_np((float("inf") * m).conj()), -1)
            assert np.all(below == 0) and np.all(below_conj == 0), f"{cls.__name__} {kwargs}"


def test_slice_assignment_from_a_list_keeps_large_uint64_values():
    # v[:] = [2**64 - 1, 2**63 + 5, 7] went through np.asarray(list), which is float64 for such
    # a list: the uint64 vector stored 2**63 twice, without a word.
    want = [2**64 - 1, 2**63 + 5, 7]
    v = pc.vector(np.zeros(3, np.uint64))
    v[:] = want
    assert [int(x) for x in to_np(v)] == want
    v = pc.vector(np.zeros(5, np.uint64))
    v[1:4] = tuple(want)
    assert [int(x) for x in to_np(v)] == [0] + want + [0]
    w = pc.vector(np.zeros(3, np.int64))
    w[:] = [2**62 + 1, -(2**63), 3]
    assert [int(x) for x in to_np(w)] == [2**62 + 1, -(2**63), 3]
    m = pc.matrix(np.zeros((2, 3), np.uint64))
    m[0, :] = want
    assert [int(x) for x in to_np(m)[0]] == want
    f = pc.vector(np.zeros(3))
    f[:] = [1.5, 2, True]
    assert to_np(f).tolist() == [1.5, 2.0, 1.0]


def test_rows_columns_and_slices_of_scaled_structured_views_read_structural_zeros_as_zero():
    # Rows, columns, slices, fancy indexing and iteration of a structured matrix under an inf or
    # nan factor read its structural zeros as nan (the stored 0 times the factor) where export
    # and M[i, j] give 0, and an antisymmetric view's diagonal as -0.0 under a negative factor
    # where they give +0.0; a principal window of an antisymmetric view under inf or nan raised
    # (its nan diagonal refused). Expected: NumPy's m * f where the class stores the element, and
    # +0.0 at a structural zero and on an antisymmetric diagonal (ViewValue.hpp's rule).
    n = 4
    D = pc.DiagonalMatrix(n, dtype="float64")
    Dc = pc.DiagonalMatrix(n, dtype="complex128")
    T = pc.TriangularMatrix(n, dtype="float32", has_diagonal=True)
    A = pc.AntiSymmetricMatrix(n, dtype="float64")
    for i in range(n):
        D[i, i] = i + 1.0
        Dc[i, i] = complex(i + 1, 1)
        for j in range(i, n):
            T[i, j] = 1.0 + j
            if j > i:
                A[i, j] = 1.0 + i
    eye = np.eye(n, dtype=bool)
    upper = np.triu(np.ones((n, n), dtype=bool))
    cases = [(D, eye), (Dc, eye), (T, upper), (T.T, upper.T), (A, ~eye), (pc.identity(n), eye)]

    def same(x, y):  # the same values, nan where nan, the sign of a real zero included
        x, y = np.asarray(x), np.asarray(y)
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(np.signbit(x.real), np.signbit(y.real))

    for M, stored in cases:
        m = to_np(M)
        for f in (np.inf, -np.inf, np.nan, -2.0):
            with np.errstate(invalid="ignore"):
                want = np.where(stored, m * f, 0.0)
            X = M * f
            same(to_np(X), want)
            same(np.array([[X[i, j] for j in range(n)] for i in range(n)], dtype=want.dtype), want)
            same(np.array([to_np(X[i]) for i in range(n)]), want)
            same(np.array([to_np(r) for r in X]), want)  # iteration: the rows
            same(np.array([to_np(X[:, j]) for j in range(n)]).T, want)
            same(to_np(X[0:2, 0:3]), want[0:2, 0:3])
            same(to_np(X[[0, 2], [1, 2]]), want[[0, 2], [1, 2]])
            # Principal windows keep the class; a computed structured result's zeros are +0.0.
            np.testing.assert_array_equal(to_np(X[1:3, 1:3]), want[1:3, 1:3])
            np.testing.assert_array_equal(to_np(X[::2, ::2]), want[::2, ::2])


def test_a_refused_write_into_a_scaled_view_leaves_the_view_unchanged():
    # A write into a view folds the view's factor into the storage first. The factor was
    # cleared before the values were rewritten, so a viewed value the class refuses (a
    # Hermitian view's diagonal (inf + 0j) * -2 = -inf + nan j; a skew-Hermitian one's under an
    # inf factor) raised half way and the view had lost its factor: its values changed though
    # the write failed. Every value is now checked before the first is written.
    H = pc.HermitianMatrix(2)
    H[:, :] = np.array([[np.inf, 2 + 1j], [2 - 1j, 3]])
    H2 = pc.HermitianMatrix(2)
    H2[:, :] = np.array([[1, 2 + 1j], [2 - 1j, 3]])
    K = pc.SkewHermitianMatrix(2)
    K[0, 1] = 1 + 1j
    K[0, 0] = 1j
    # The fold reads a Hermitian (skew-Hermitian) diagonal as the view does (real: -inf + 0j, not
    # the complex product's -inf + nan j), so these views are values the class holds and the
    # write goes through.
    for V, value, mirror in ((-2.0 * H, 1 + 1j, 1 - 1j), (H2 * np.inf, 1 + 1j, 1 - 1j), (K * np.inf, 5.0, -5.0)):
        with np.errstate(all="ignore"):
            want = to_np(V).copy()
        V[0, 1] = value
        want[0, 1], want[1, 0] = value, mirror
        np.testing.assert_array_equal(to_np(V), want)
    # A view the class can hold is folded and written as before.
    V = -2.0 * H2
    V[0, 1] = 1 + 1j
    np.testing.assert_array_equal(to_np(V), [[-2, 1 + 1j], [1 - 1j, -6]])


@pytest.mark.parametrize("dt", ["float16", "complex_float16"])
def test_half_precision_slices_take_arrays_and_matrices_of_other_dtypes(dt):
    # pybind11 has no NumPy type for the half elements: every ndarray (and every matrix of another
    # dtype, which goes through one) assigned into a slice of a float16 / complex_float16 matrix
    # raised "NumPy type info missing for struct pycauset::float16_t".
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        M = pc.zeros((2, 3), dtype=dt)
        M[:, :] = np.arange(6, dtype=np.float32).reshape(2, 3) + 0.5
        M[1] = np.array([1.25, -2.5, 65504.0])
        M[0, 1:] = pc.matrix(np.array([[7.0, 8.0]]))
        M[:, 0] = np.array([3, 4], np.int64)
        want = np.arange(6, dtype=np.float64).reshape(2, 3) + 0.5
        want[1] = [1.25, -2.5, 65504.0]
        want[0, 1:] = [7.0, 8.0]
        want[:, 0] = [3, 4]
        assert to_np(M).tolist() == want.tolist()
        if dt == "float16":
            M[0, :] = np.array([0.1, 0.2, 0.3])  # NumPy's rounding to half
            assert to_np(M)[0].tolist() == np.array([0.1, 0.2, 0.3]).astype(np.float16).tolist()
        else:
            M[0, :] = np.array([1 + 2j, 0.5j, -3])
            assert to_np(M)[0].tolist() == [1 + 2j, 0.5j, -3]


def test_matrix_times_a_row_vector_is_numpys_matmul():
    # A transposed vector is a (1, n) row, but M @ v.T ignored it: (3, 3) @ (1, 3) gave M @ v
    # (NumPy raises) and (3, 1) @ (1, 3) raised (NumPy: the 3 x 3 product).
    x = np.array([1.0, 2.0, 3.0])
    v = pc.vector(x)
    with pytest.raises(ValueError):
        pc.matrix(np.arange(9.0).reshape(3, 3)) @ v.T
    np.testing.assert_array_equal(to_np(pc.matrix(np.ones((3, 1))) @ v.T), np.ones((3, 1)) @ x[None, :])


def test_coordinates_take_element_indices():
    # coordinates(indices) dropped an index out of range ([0, 7, 1] on 5 elements gave 2 rows),
    # truncated 0.9 to 0, read a bool mask as indices 1 / 0, refused -1 with the binding's
    # "incompatible function arguments", and gave shape (0,) for no rows.
    c = pc.spacetime.MinkowskiDiamond(2).sprinkle(5, seed=1)
    X = c.coordinates()
    for bad in ([5], [0, 7, 1]):
        with pytest.raises(IndexError, match="out of range"):
            c.coordinates(bad)
    for bad in ([0.9], np.array([True, False, True, False, True])):
        with pytest.raises(TypeError, match="integer index"):
            c.coordinates(bad)
    np.testing.assert_array_equal(c.coordinates([-1, 0]), X[[4, 0]])
    np.testing.assert_array_equal(c.coordinates(np.array([2, 3])), X[2:4])
    assert c.coordinates([]).shape == (0, 2)
    assert pc.spacetime.MinkowskiDiamond(4).sprinkle(0, seed=1).coordinates().shape == (0, 4)


def test_a_repeated_element_is_one_element():
    # is_chain([2, 2]) was False (2 "not comparable" with itself) while is_antichain([2, 2])
    # was True; a set of elements is meant, as for [2].
    c = pc.spacetime.MinkowskiDiamond(2).sprinkle(10, seed=3)
    C = to_np(c.C)
    assert c.is_chain([2, 2]) and c.is_antichain([2, 2]) and c.is_chain([2])
    related = bool(C[0, 2] or C[2, 0])
    assert c.is_chain([0, 2, 2, 0]) == related and c.is_antichain([0, 0, 2]) == (not related)
    assert c.is_chain([-1, 9])  # one element, once counted from the end


def test_a_ragged_list_index_raises_numpys_error_instead_of_crashing():
    # array::ensure swallowed NumPy's error and returned a null array.
    v = pc.vector([1.0, 2.0])
    M = pc.matrix(np.eye(3))
    for f in (lambda: v[[0, [1]]], lambda: M[[[1, 2], [3]]], lambda: M[[[0], [1, 2]], 0],
              lambda: M[1, [[1, 2], [3]]], lambda: M.__setitem__(([[0, 1], [2]], 0), 5),
              lambda: v.__setitem__([[1, 2], [3]], 5),
              lambda: M.__setitem__(([0, 1], [0, 1]), [[1, 2], [3]])):
        with pytest.raises(ValueError, match="inhomogeneous"):
            f()
    assert np.array_equal(np.asarray(M), np.eye(3)) and np.array_equal(np.asarray(v), [1.0, 2.0])


def test_writes_into_a_transposed_vector_honour_the_row_selection():
    # v.T is (1, n); a row selection of no rows wrote the columns anyway.
    for key in ((slice(1, 2), 3), slice(2, None), (np.array([False]), 3), (slice(0, 0), slice(None))):
        vt = pc.vector(np.arange(6.0)).T
        ref = np.arange(6.0).reshape(1, 6)
        vt[key] = -1
        ref[key] = -1
        assert np.array_equal(np.asarray(vt), ref), key
    vt = pc.vector(np.arange(6.0)).T
    vt[0, 3] = -1
    vt[:, 1] = -2
    assert np.array_equal(np.asarray(vt), [[0.0, -2.0, 2.0, -1.0, 4.0, 5.0]])


def test_an_empty_tuple_key_is_the_whole_matrix():
    # M[()] raised "too many indices"; NumPy reads and writes the whole array.
    for M in (pc.matrix(np.arange(6.0).reshape(2, 3)), pc.causal_matrix(4), pc.symmetric(np.eye(3))):
        want = np.asarray(M)
        got = M[()]
        assert type(got) is type(M) and tuple(got.shape) == want.shape
        np.testing.assert_array_equal(np.asarray(got), want)
        M[()] = 0
        assert not np.asarray(M).any()


def test_vector_writes_take_the_matrix_path_and_keep_copies_apart():
    # Vector writes went element by element (5-9x slower than now), a transposed
    # vector's fancy write with index arrays of mismatched lengths wrote some values before
    # raising, and `v.T[[0], j] = [False]` on bool stored True.
    vt = pc.vector([1.0, 2.0, 3.0, 4.0]).T
    with pytest.raises((IndexError, ValueError)):
        vt[np.array([0, 0, 0]), np.array([1, 3])] = -1.0
    assert np.asarray(vt).tolist() == [[1.0, 2.0, 3.0, 4.0]]
    for key, rhs in ((([0], 2), [False]), (([0, 0], 2), [False, False]), ((np.array([0]), 2), np.array([False]))):
        bt = pc.vector([True, True, True]).T
        bt[key] = rhs
        assert np.asarray(bt).tolist() == [[True, True, False]]
    it = pc.vector(np.zeros(3, np.int8)).T
    it[[0, 0], 2] = [5, 7]
    assert np.asarray(it).tolist() == [[0, 0, 7]]
    rng = np.random.default_rng(5)
    for dt in ("float64", "int32", "bool", "complex_float64", "float16"):
        npdt = {"complex_float64": "complex128"}.get(dt, dt)
        a = rng.integers(0, 9, 37).astype(npdt)
        v = pc.vector(a.copy(), dtype=dt)
        keep, T, s = v.copy(), v.T, 2 * v
        before = np.asarray(keep).copy()
        for key, val in ((slice(3, 30, 4), 1), (np.array([5, -1, 5]), [2, 3, 4]), (a > 4, 0),
                         ((Ellipsis, slice(None, 6)), np.arange(6) % 2), (slice(None, None, -3), 7)):
            a[key] = val
            v[key] = val
            np.testing.assert_array_equal(np.asarray(v), a)
        for X, E in ((keep, before), (T, before.reshape(1, -1)), (s, 2 * before)):
            np.testing.assert_array_equal(np.asarray(X), E)
    w = 2.5 * pc.vector([1.0, 2.0, 3.0])
    w[0:2] = 1.0
    assert np.asarray(w).tolist() == [1.0, 1.0, 7.5]
    c = pc.vector([1 + 1j, 2]).conj()
    c[1:] = [3j]
    assert np.asarray(c).tolist() == [1 - 1j, 3j]
    t = pc.vector([1.0, 2.0, 3.0]).T
    t[0, 1:] = [8.0, 9.0]
    assert np.asarray(t).tolist() == [[1.0, 8.0, 9.0]] and t.shape == (1, 3)


def test_an_ellipsis_in_a_matrix_key_stands_for_the_missing_axes():
    # M[1, ..., 2], M[..., 1, 2], M[1, 2, ...] raised "too many indices"; M[..., ...]
    # was accepted (NumPy: a single ellipsis).
    a = np.arange(12.0).reshape(3, 4)
    M = pc.matrix(a)
    keys = [(1, ..., 2), (..., 1, 2), (1, 2, ...), (..., 1), (1, ...), (...,), (), (..., slice(1, 3)),
            (slice(None), ..., 0), (..., 1, ...), (..., ...), (1, 2, 3), (1, ..., 2, 3)]
    for k in keys:
        try:
            want = ("ok", np.asarray(a[k]).tolist())
        except IndexError:
            want = ("IndexError",)
        try:
            got = ("ok", np.asarray(M[k]).tolist())
        except IndexError:
            got = ("IndexError",)
        assert got == want, k
    M[1, ..., 2] = -1.0
    assert M[1, 2] == -1.0


def test_structural_zeros_of_identity_and_antisymmetric_stay_zero_against_inf_elementwise():
    # A float16 identity became dense on its way through float32 (0 * inf = nan off
    # the diagonal); an antisymmetric diagonal times inf was nan. 0 x anything is 0 there.
    X = np.full((4, 4), np.inf)
    for dt in ("float16", "complex_float16"):
        I = pc.IdentityMatrix(4, dtype=dt)
        g = np.asarray(I * pc.matrix(X).astype(dt))
        assert not np.isnan(g[~np.eye(4, dtype=bool)]).any(), dt
        assert np.all(g[~np.eye(4, dtype=bool)] == 0), dt
    u = np.triu(np.arange(1.0, 17.0).reshape(4, 4), 1)
    for dt in ("float64", "float32", "float16", "complex_float64"):
        A = pc.antisymmetric(u - u.T).astype(dt)
        M = pc.matrix(X).astype(dt)
        for r in (A * M, M * A, (2.0 * A) * M):
            assert np.all(np.diag(np.asarray(r)) == 0), dt
    # A triangular or diagonal partner with inf on its diagonal: the same rule (tester Q, item 5).
    A = pc.antisymmetric(np.array([[0.0, 1.0], [-1.0, 0.0]]))
    T = pc.TriangularMatrix(2, dtype="float64", has_diagonal=True)
    T[0, 0] = T[1, 1] = np.inf
    T[0, 1] = 1.0
    assert np.asarray(A * T).tolist() == [[0.0, 1.0], [0.0, 0.0]]
    assert np.all(np.asarray(A * pc.diag(pc.vector([np.inf, np.inf]))) == 0)


def test_a_row_vector_with_a_plain_one_broadcasts_to_a_row():
    # `v + w.T`, `w - v.T` and `ndarray + v.T` were (n,): the
    # orientation came from the first operand. NumPy: (n,) with (1, n) is (1, n).
    v, w = pc.vector([1.0, 2.0, 3.0]), pc.vector([1.0, 0.5, 2.0])
    a = np.array([1.0, 1.0, 1.0])
    pairs = [(v, w.T), (v.T, w), (v.T, w.T), (a, v.T), (v.T, a), (v, w)]
    for x, y in pairs:
        X, Y = np.asarray(x), np.asarray(y)
        for op in (operator.add, operator.sub, operator.mul, operator.truediv, operator.lt, operator.eq):
            got, want = np.asarray(op(x, y)), op(X, Y)
            assert got.shape == want.shape, (op, X.shape, Y.shape, got.shape)
            np.testing.assert_array_equal(got, want)
    vi, wi = pc.vector(np.array([1, 6, 3], np.int32)), pc.vector(np.array([3, 2, 1], np.int32))
    for x, y in ((vi, wi.T), (vi.T, wi), (vi, wi)):
        for op in (operator.and_, operator.or_, operator.xor):
            got, want = np.asarray(op(x, y)), op(np.asarray(x), np.asarray(y))
            assert got.shape == want.shape and np.array_equal(got, want), (op, got.shape, want.shape)
    u = pc.unit_vector(6, 2) if hasattr(pc, "unit_vector") else None
    if u is not None:
        assert np.asarray(u + u.T).shape == (1, 6)


def test_a_range_key_is_an_integer_array_and_a_float_slice_a_type_error():
    # v[range(3)] raised IndexError (NumPy: an integer array), v[slice(1.0, 3)]
    # ValueError "Invalid slice" (NumPy: TypeError).
    a = np.arange(12.0).reshape(3, 4)
    M, v = pc.matrix(a), pc.vector(a[0])
    assert np.array_equal(np.asarray(v[range(3)]), a[0][range(3)])
    assert np.array_equal(np.asarray(M[range(2)]), a[range(2)])
    assert np.array_equal(np.asarray(M[:, range(1, 4, 2)]), a[:, range(1, 4, 2)])
    assert np.asarray(v[range(0)]).shape == (0,)
    for X in (v, M):
        with pytest.raises(TypeError):
            X[slice(1.0, 3)]


def test_a_single_precision_product_rounds_its_double_operand_first_on_every_route():
    # float32 with float64 is computed in float32 (Differences from NumPy); the
    # dense route rounded the float64 operand first, the structured kernels read it in double:
    # [[1e39, 1e39]] @ diag(float32 [1, 1]) was nan (1e39 met the structural zeros as inf),
    # diag([1e39, 1]) @ diag(float32 [1e-10, 1]) 1e29 where dense gives inf.
    inf, nan = np.inf, np.nan
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        D32 = pc.diag(np.array([1.0, 1.0], dtype=np.float32))
        A = pc.matrix(np.array([[1e39, 1e39]]))
        R = A @ D32
        assert R.dtype == "float32" and np.array_equal(np.asarray(R), [[inf, inf]])
        assert np.array_equal(np.asarray(pc.vector([1e39, 1e39]) @ D32), [inf, inf])
        assert np.array_equal(np.asarray(D32 @ pc.vector([1e39, 1e39])), [inf, inf])
        T = pc.TriangularMatrix(2, dtype="float32", has_diagonal=False)
        T[0, 1] = 1.0
        np.testing.assert_array_equal(np.asarray(pc.matrix(np.array([[1e39, 1e39], [1.0, 1.0]])) @ T),
                                      [[0.0, inf], [0.0, 1.0]])
        R = pc.diag(np.array([1e39, 1.0])) @ pc.diag(np.array([1e-10, 1.0], np.float32))
        assert np.array_equal(np.asarray(R), [[inf, 0.0], [0.0, 1.0]])
        Bf = pc.matrix(np.array([[inf, 1.0], [1.0, 1.0]], dtype=np.float32))
        np.testing.assert_array_equal(np.asarray(pc.diag(np.array([1e-310, 1.0])) @ Bf), [[nan, 0.0], [1.0, 1.0]])


def test_an_element_write_casts_a_numpy_scalar_as_numpy_does():
    # A NumPy scalar or 0-d array on an element write was read as a Python number
    # (uint8 M[0, 0] = np.array(-1) raised OverflowError, a complex one into a real matrix
    # TypeError). NumPy casts it unsafely: 255, the real part with ComplexWarning. Python
    # numbers keep NumPy's rules: -1 raises, a complex raises.
    import warnings

    for M in (pc.matrix(np.zeros((2, 2), dtype=np.uint8)), pc.SymmetricMatrix(2, dtype="uint8"),
              pc.TriangularMatrix(2, dtype="uint8", has_diagonal=True)):
        for v, want in ((np.array(-1), 255), (np.int64(-1), 255), (np.array(300), 44), (np.int16(7), 7)):
            M[0, 1] = v
            assert pc.to_numpy(M)[0, 1] == want, (type(M).__name__, v)
        with pytest.raises(OverflowError):
            M[0, 1] = -1
    F = pc.matrix(np.zeros((2, 2)))
    for v in (np.complex128(1 + 2j), np.array(1 + 2j)):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            F[0, 0] = v
        assert pc.to_numpy(F)[0, 0] == 1.0
        assert any(issubclass(x.category, np.exceptions.ComplexWarning) for x in w)
    with pytest.raises(TypeError):
        F[0, 0] = 1 + 2j
    v = pc.vector(np.zeros(3, dtype=np.uint8))
    v[0] = np.int64(-1)
    assert v[0] == 255
    with pytest.raises(OverflowError):
        v[0] = -1
    f = pc.vector(np.zeros(3))
    with pytest.warns(np.exceptions.ComplexWarning):
        f[1] = np.complex128(1 + 2j)
    assert f[1] == 1.0


def test_structured_slice_writes_broadcast_as_numpy():
    # The structured classes did not broadcast a right-hand side (T[0:2, :] =
    # np.zeros(4), S[:, :] = np.full(4, 2.0)) nor pair a length-1 index array (T[[0, 1], [3]] =
    # 0.0), refused an empty selection's valid value (T[0:0, :] = np.zeros(4)) and accepted an
    # invalid one (int T[[], []] = inf; NumPy OverflowError).
    def tri(dtype="float64"):
        T = pc.TriangularMatrix(4, dtype, has_diagonal=True)
        for i in range(4):
            for j in range(i, 4):
                T[i, j] = 1 + i + j
        return T

    T = tri()
    ref = pc.to_numpy(T)
    T[0:2, :] = np.array([0.0, 5.0, 6.0, 7.0])  # each row; (1, 0) is a structural zero
    ref[0:2, :] = np.array([0.0, 5.0, 6.0, 7.0])
    assert np.array_equal(pc.to_numpy(T), ref)
    T = tri()
    T[[0, 1], [3]] = 0.0
    assert T[0, 3] == 0.0 and T[1, 3] == 0.0 and T[2, 3] == 6.0
    S = pc.SymmetricMatrix(4)
    S[:, :] = np.full(4, 2.0)
    assert np.array_equal(pc.to_numpy(S), np.full((4, 4), 2.0))
    T = tri()
    before = pc.to_numpy(T)
    T[0:0, :] = np.zeros(4)
    assert np.array_equal(pc.to_numpy(T), before)
    with pytest.raises(ValueError):
        T[0:0, :] = np.zeros(3)  # NumPy: (0, 4) from (3,) does not broadcast
    with pytest.raises(ValueError):
        T[0:2, :] = np.zeros(3)
    with pytest.raises(OverflowError):
        tri("int32")[[], []] = np.inf
    # An integer element took inf and nan as one ValueError; NumPy's errors differ.
    M = pc.zeros((2, 2), dtype="int8")
    # A NumPy float scalar raises too, into unsigned dtypes as well (NumPy stores a
    # platform-dependent value there); a 0-d array keeps NumPy's unsafe cast.
    for M in (pc.zeros((2, 2), dtype="int8"), pc.zeros((2, 2), dtype="uint8"),
              pc.TriangularMatrix(2, "uint64", has_diagonal=True), pc.vector([0, 0], dtype="int32")):
        key = 0 if isinstance(M, pc.VectorBase) else (0, 0)
        for value in (float("inf"), -np.inf, np.float32("inf"), np.float16("-inf"), np.longdouble("inf")):
            with pytest.raises(OverflowError, match="infinity"):
                M[key] = value
        for value in (float("nan"), np.float32("nan")):
            with pytest.raises(ValueError, match="NaN"):
                M[key] = value
    M = pc.zeros((2, 2), dtype="int8")
    with np.errstate(invalid="ignore"):
        M[0, 0] = np.array(np.inf)
        assert M[0, 0] == np.array(np.inf).astype(np.int8)
    # NumPy range-checks a NumPy scalar into a signed dtype (after truncation; a complex one by
    # its real part) and raises; an unsigned dtype and a 0-d array cast unsafely.
    for M in (pc.zeros((2, 2), dtype="int8"), pc.SymmetricMatrix(2, dtype="int8"), pc.vector([0, 0], dtype="int8")):
        key = 0 if isinstance(M, pc.VectorBase) else (0, 0)
        for value in (np.int64(300), np.uint8(200), np.int16(-129), np.float64(128.0), np.complex64(300)):
            with pytest.raises(OverflowError):
                M[key] = value
        M[key] = np.float64(-128.9)
        assert M[key] == -128
        with pytest.warns(np.exceptions.ComplexWarning):
            M[key] = np.complex128(5 + 1j)
        assert M[key] == 5
        M[key] = np.array(300)
        assert M[key] == 44
    U = pc.zeros((2, 2), dtype="uint8")
    U[0, 0] = np.int64(300)
    assert U[0, 0] == 44
    with pytest.raises(OverflowError):
        pc.zeros((2, 2), dtype="int64")[0, 0] = np.uint64(2**63)


def test_indexing_errors_have_numpys_types():
    # Mismatched index arrays raised ValueError (NumPy IndexError "shape mismatch"),
    # a 2-D index array TypeError (an unsupported index: IndexError, as None and bool scalars),
    # M[np.True_, 1] the generic message where M[True, 1] names bool scalars, and a vector or
    # list for one element float()'s TypeError (NumPy: ValueError "setting an array element
    # with a sequence"; a bool element took the list's truth value).
    a = np.arange(16.0).reshape(4, 4)
    for M in (pc.matrix(a), pc.TriangularMatrix(4, "float64", has_diagonal=True), pc.SymmetricMatrix(4)):
        with pytest.raises(IndexError, match="shape mismatch"):
            M[[0, 1], [0, 1, 2]]
        with pytest.raises(IndexError, match="shape mismatch"):
            M[[0, 1], [0, 1, 2]] = 1.0
        for key in (np.array([[0, 1], [2, 3]]), (np.array([[0, 1]]), 0), (np.ones((4, 1), bool), 0)):
            with pytest.raises(IndexError, match="1-D"):
                M[key]
        with pytest.raises(IndexError, match="boolean scalar"):
            M[np.True_, 1]
        for value in (pc.vector([1.0, 2.0]), pc.vector([1.0]), [1.0], (1.0,), np.array([1.0]), pc.matrix([[1.0]])):
            with pytest.raises(ValueError, match="sequence"):
                M[0, 0] = value
    B = pc.zeros((2, 2), dtype="bool")
    with pytest.raises(ValueError, match="sequence"):
        B[0, 0] = [1]
    v = pc.vector([1.0, 2.0])
    with pytest.raises(ValueError, match="sequence"):
        v[0] = [1.0]
    with pytest.raises(IndexError, match="1-D"):
        v[np.array([[0, 1]])]


@pytest.mark.parametrize("dt", ["float16", "complex_float16"])
def test_a_half_precision_row_or_column_takes_a_vector_of_its_dtype(dt):
    # A row / column assignment from a same-dtype float16 vector raised.
    for key, n in ((1, 3), ((slice(None), 1), 3), ((1, slice(0, 2)), 2), ((slice(0, 2), 2), 2)):
        m = pc.matrix(np.zeros((3, 3)), dtype=dt)
        v = pc.vector(np.arange(1.0, n + 1), dtype=dt)
        want = pc.to_numpy(m).copy()
        m[key] = v
        want[key] = pc.to_numpy(v)
        assert np.array_equal(pc.to_numpy(m), want), key
    t = pc.TriangularMatrix(3, dtype=dt, has_diagonal=True)
    t[0] = pc.vector([1.0, 2.0, 3.0], dtype=dt)
    assert pc.to_numpy(t)[0].tolist() == [1, 2, 3]


def test_a_diagonal_times_a_dense_matrix_scales_its_rows_or_columns():
    # D @ A and A @ D wrote D out n x n and ran a GEMM (n = 4000: 0.47 s, NumPy's
    # broadcast 0.026); a rectangular identity likewise. Now a row / column scaling with R5's
    # values (operands rounded to the kernel dtype, one product).
    rng = np.random.default_rng(5)
    for dt in ("float64", "float32", "float16", "complex128", "complex64", "int32", "int64", "int8"):
        if dt.startswith("int"):
            a = rng.integers(-5, 6, (6, 4)).astype(dt)
            d = rng.integers(-5, 6, 6).astype(dt)
        else:
            im = 1j if dt.startswith("complex") else 0
            a = (rng.standard_normal((6, 4)) + im * rng.standard_normal((6, 4))).astype(dt)
            d = (rng.standard_normal(6) + im * rng.standard_normal(6)).astype(dt)
        D = pc.diag(pc.vector(d))
        A = pc.matrix(a)
        work = "float32" if dt == "float16" else dt
        for got, want in (((D @ A), (np.diag(d).astype(work) @ a.astype(work)).astype(dt)),
                          ((A.T @ D), (a.T.astype(work) @ np.diag(d).astype(work)).astype(dt)),
                          ((2 * D) @ A[0:6, 1:4], (np.diag(2 * d).astype(work) @ a[:, 1:4].astype(work)).astype(dt))):
            g = pc.to_numpy(got)
            # (An integer result's dtype follows the value bounds: int8 values may widen.)
            assert (got.dtype == dt or dt.startswith("int")) and g.shape == want.shape
            if dt.startswith("complex"):
                assert np.allclose(g, want, rtol=1e-6, atol=0)
            else:
                assert np.array_equal(g, want), dt
    pc._native._debug_kernel_log_start()
    try:
        D = pc.diag(pc.vector(rng.standard_normal(5)))
        pc.to_numpy(D @ pc.matrix(rng.standard_normal((5, 3))))
    finally:
        log = pc._native._debug_kernel_log_stop()
    assert "cpu.matmul.diagonal_dense" in log, log
    # A rectangular identity (rows / columns past its diagonal are 0).
    a = rng.standard_normal((5, 5))
    for I in (pc.IdentityMatrix(5, 7), pc.IdentityMatrix(7, 5)):
        assert np.array_equal(pc.to_numpy(pc.matmul(pc.matrix(a), I) if I.rows() == 5 else pc.matmul(I, pc.matrix(a))),
                              a @ np.eye(5, 7) if I.rows() == 5 else np.eye(7, 5) @ a)
    # Integer products past the result dtype raise, as the other exact integer products.
    D8 = pc.diag(pc.vector(np.array([100, 2], dtype=np.int64)))
    with pytest.raises(OverflowError):
        pc.to_numpy(D8 @ pc.matrix(np.array([[2**62, 1], [1, 1]], dtype=np.int64)))


@pytest.mark.parametrize("dt", ["float64", "float32", "float16", "complex128", "complex64", "complex_float16", "int32",
                                "int8", "uint16", "bool"])
def test_a_row_or_column_slice_and_a_vector_slice_read_by_one_strided_copy(dt):
    # `v[1:]` of 3e7 float64 took 0.37 s (9x NumPy's copy): a position list and a
    # copy element by element; `A[0, 1:]` built a position list too. Now one strided copy.
    rng = np.random.default_rng(3)
    base = rng.integers(-3, 4, (7, 9))
    if dt == "bool":
        a = base > 0
    elif dt.startswith("complex"):
        a = base + 1j * rng.integers(-3, 4, (7, 9))
    else:
        a = base
    np_dt = {"complex_float16": "complex64"}.get(dt, dt)
    a = a.astype(np_dt)
    M = pc.matrix(a, dtype=dt)
    keys = [slice(None), slice(1, None), slice(None, None, -1), slice(7, 1, -2), slice(2, 3), slice(5, 2),
            slice(0, 9, 4)]
    views = [M, M.T, M[1:6, 2:8], M.T[1:8, 0:5]]
    if dt != "bool":
        views += [2 * M, -(M.T)]
    if dt.startswith("complex"):
        views += [M.conj()]
    assert np.array_equal(pc.to_numpy(views[1]), a.T)
    for m in views:
        ref = pc.to_numpy(m)  # each view against its own export
        for k in keys:
            for key in ((1, k), (k, 2), (-1, k), (k, -1)):
                got = m[key]
                want = ref[key]
                assert got.shape == want.shape and np.array_equal(pc.to_numpy(got), want), (key, dt)
    v = pc.vector(a[2], dtype=dt)
    for k in keys:
        assert np.array_equal(pc.to_numpy(v[k]), a[2][k]), k
    if dt != "bool":
        assert np.array_equal(pc.to_numpy((3 * v)[1::2]), pc.to_numpy(3 * v)[1::2])
    if dt != "bool":  # (bits: the packed gather)
        pc._native._debug_kernel_log_start()
        try:
            v[1:], M[0, ::-1], M.T[1:, 2]
        finally:
            log = pc._native._debug_kernel_log_stop()
        assert log.count("gather_dense_line") == 3, log
    w = v[1:]
    w[0] = a[2][0]  # a copy: the vector keeps its values
    assert np.array_equal(pc.to_numpy(v), a[2])


def test_a_diagonal_times_a_wide_matrix_reads_it_in_several_row_blocks():
    # R1 9(c): the diagonal product reads its dense operand 2^18 / cols rows at a time; an offset
    # defect past the first block passed the suite (every test had one block).
    rng = np.random.default_rng(5)
    for dt in (np.float64, np.int64):
        d = rng.integers(-9, 10, 9).astype(dt)
        x = rng.integers(-9, 10, (9, 70000)).astype(dt)
        d2 = rng.integers(-9, 10, 70000).astype(dt)
        for left, (p, q, want) in (
            (True, (pc.diag(d), pc.matrix(x), d[:, None] * x)),
            (False, (pc.matrix(x), pc.diag(d2), x * d2[None, :])),
        ):
            pc._native._debug_kernel_log_start()
            try:
                got = pc.to_numpy(p @ q)
            finally:
                log = pc._native._debug_kernel_log_stop()
            assert "cpu.matmul.diagonal_dense" in log, (dt, left, log)
            assert np.array_equal(got, want), (dt, left)


def test_a_bit_column_broadcast_against_a_wide_bit_matrix_keeps_its_padding_clear():
    # R1 9(c): a column of bits repeated across 70 columns fills whole words; without clearing
    # the last word's padding the suite passed: the element readers mask it, a product of two
    # bit matrices (a popcount over whole words) does not.
    rng = np.random.default_rng(2)
    b = rng.random((5, 70)) < 0.3
    for col in (np.ones((5, 1), bool), np.array([[True], [False], [True], [True], [False]])):
        for op in ("__or__", "__and__", "__xor__"):
            want = getattr(b, op)(col)
            got = getattr(pc.matrix(b), op)(pc.matrix(col))
            assert np.array_equal(np.asarray(got), want), op
            assert int(got.sum()) == int(want.sum()), op
            assert int((~got).sum()) == int((~want).sum()), op
            assert bool(got.all()) == bool(want.all()) and bool(got.any()) == bool(want.any()), op
            assert np.array_equal(np.asarray(got.sum(axis=1)), want.sum(axis=1)), op
            ones = np.ones((70, 1))
            assert np.array_equal(np.asarray(got @ pc.matrix(ones)), want @ ones), op
            # Bits times bits counts whole words: padding bits counted as set.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", pc.PyCausetDTypeWarning)
                gram = np.asarray(got @ got.T)
            assert np.array_equal(gram, want.astype(np.int64) @ want.T.astype(np.int64)), op


def test_a_dense_window_times_a_structured_matrix_skips_its_structural_zeros():
    # The non-finite rule (a structural zero times anything is 0) passed over every windowed
    # operand: M[1:2, :] @ T had nan where T's zeros met M's nan (at n = 1000 the whole row), the
    # copy and M @ T did not. A window of a dense matrix has no structural zeros of its
    # own; the other operand's are skipped, either side, triangular or antisymmetric.
    M = pc.matrix([[1.0, 2.0], [3.0, np.nan]])
    T = pc.TriangularMatrix(2, dtype="float64", has_diagonal=True)
    T[:, :] = [[1, 1], [0, 1]]
    A = pc.antisymmetric(np.array([[0.0, 1.0], [-1.0, 0.0]]))
    for f in (lambda W: W @ T, lambda W: W @ A):
        np.testing.assert_array_equal(to_np(f(M[1:2, :])), to_np(f(M[1:2, :].copy())))
    for f in (lambda W: T.T @ W, lambda W: A @ W):
        np.testing.assert_array_equal(to_np(f(M[:, 1:2])), to_np(f(M[:, 1:2].copy())))
    np.testing.assert_array_equal(to_np(M[1:2, :] @ T), [[3.0, np.nan]])


def test_bits_and_integer_classes_times_complex64_read_their_rows():
    # C @ v with a complex64 vector wrote C out as a dense complex64 matrix (8 bytes an
    # element: 72 MB at n = 3,000, 320 GB at 200,000); (C + I) the same. Now the rows are read in
    # complex128 (integers exact there) and the n results rounded once: no temporary of the
    # matrix's size (with no share of the free memory for temporaries it would be refused).
    n = 3000
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=1).C
    Cn = to_np(C).astype(np.float64)
    rng = np.random.default_rng(0)
    vn = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    v = pc.vector(vn)
    v128 = vn.astype(np.complex128)
    old = pc.get_memory_limit()
    pc.set_memory_limit(1)  # no room: a call may create only the storage its plan declares
    try:
        for name, got, want in [
            ("C @ v", lambda: C @ v, Cn @ v128),
            ("C.T @ v", lambda: C.T @ v, Cn.T @ v128),
            ("v @ C", lambda: v @ C, v128 @ Cn),
            ("(C + I) @ v", lambda: (C + pc.identity(n, dtype="int8")) @ v, (Cn + np.eye(n)) @ v128),
            ("(3 * C) @ v", lambda: (3 * C) @ v, 3 * Cn @ v128),
        ]:
            r = got()
            assert "complex_float32" in str(r.dtype) or "complex64" in str(r.dtype), name
            # The exact sum rounded once: within one complex64 rounding of each part.
            np.testing.assert_allclose(to_np(r), want.astype(np.complex64), rtol=2e-7, atol=1e-6, err_msg=name)
    finally:
        pc.set_memory_limit(old)
    # Dense bool and integer matrices keep the general product (the route took a dense
    # bool matrix, which the device refuses: "kernel contract").
    B = np.array([[True, False], [True, True]])
    w = np.array([1, 2 + 1j], np.complex64)
    for M in (pc.matrix(B), pc.matrix(B).T, pc.matrix(B.astype(np.int16))):
        np.testing.assert_array_equal(to_np(M @ pc.vector(w)), to_np(M).astype(np.complex64) @ w)


def test_a_one_element_row_times_a_row_is_numpys_matrix():
    # (1, 1) @ (1, 3) raised "a row times a row"; NumPy gives [[8, 10, 12]].
    r = pc.vector([2]).T @ pc.vector([4, 5, 6]).T
    assert isinstance(r, pc.MatrixBase)
    assert np.array_equal(np.asarray(r), np.array([[2]]) @ np.array([[4, 5, 6]]))
    r = pc.vector([2.0]).T @ pc.vector([3.0]).T
    assert isinstance(r, pc.MatrixBase) and np.asarray(r).tolist() == [[6.0]]
    with pytest.raises(ValueError):
        pc.vector([1, 2]).T @ pc.vector([4, 5, 6]).T


def test_a_transposed_bool_vector_masks_a_row():
    # v.T[v.T > 0] raised IndexError; NumPy's (1, n) mask selects the values.
    a = np.array([1.0, -2.0, 3.0])
    v = pc.vector(a)
    assert np.asarray(v.T[v.T > 0]).tolist() == a[None, :][a[None, :] > 0].tolist()
    M = pc.matrix(a[None, :])
    assert np.asarray(M[v.T > 0]).tolist() == [1.0, 3.0]
    y = v.T
    y[y < 0] = 0
    assert np.asarray(y).tolist() == [[1.0, 0.0, 3.0]]
    with pytest.raises(IndexError):
        pc.matrix(np.ones((2, 3)))[v.T > 0]


def test_a_write_into_a_scaled_hermitian_with_an_infinite_diagonal_keeps_the_viewed_values():
    # The fold computed the diagonal as a complex product (inf + nan j) and refused
    # the write; the view reads inf + 0j.
    for k in (2, -2.5):
        V = k * pc.hermitian(np.array([[np.inf, 1 + 1j], [1 - 1j, 2]]))
        before = np.asarray(V).copy()
        assert before[0, 0] == k * np.inf + 0j
        V[0, 1] = 5 + 1j
        want = before.copy()
        want[0, 1], want[1, 0] = 5 + 1j, 5 - 1j
        assert np.array_equal(np.asarray(V), want)


def test_floats_past_the_range_cast_to_narrow_integers_as_the_dense_class_does():
    # Antisymmetric / Hermitian / skew-Hermitian float values past a narrow
    # integer's range went through int64 (2.5e10 -> 47616 in uint16); NumPy (x86) and the dense
    # class give 0.
    a = np.array([[0, 2.5e10], [-2.5e10, 0]])
    K = pc.SkewHermitianMatrix(2, "complex_float64")
    K[0, 1] = 2.5e10 + 1j
    H = pc.hermitian(np.array([[1, 2.5e10 + 1j], [2.5e10 - 1j, 2]]))
    for M in (pc.antisymmetric(a), K, H):
        for dt in ("uint16", "int16", "uint8", "int32"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                want = to_np(pc.matrix(to_np(M)).astype(dt))
                got = to_np(M.astype(dt))
            assert got.tolist() == want.tolist(), (type(M).__name__, dt)


def test_an_element_or_small_window_of_a_lazy_integer_product_reads_a_row_and_a_column():
    # (C @ C)[0, n - 1] computed the whole product (n = 8000: 1.6 s; the row times
    # the column 0.15 ms). The product stays lazy; values are the whole product's.
    n = 300
    c = pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=1).C
    a = to_np(c).astype(np.int64)
    r = a @ a
    lazy = pc._native._get_lazy()  # PYCAUSET_LAZY=0: every product computed; values checked either way
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for f, t in ((1, False), (1, True), (3, False), (-2, True)):
            p = c @ c if f == 1 else (c @ c) * f
            if t:
                p = p.T
            ref = (r * f).T if t else r * f
            assert p.is_lazy or not lazy
            assert all(p[i, j] == ref[i, j] for i in range(0, n, 37) for j in range(0, n, 41))
            w = p[3:40, 100:180]
            assert w.dtype == p.dtype and np.array_equal(to_np(w), ref[3:40, 100:180])
            assert p.is_lazy or not lazy
            np.testing.assert_array_equal(to_np(p), ref)
        p = c @ c
        assert [p[i, i + 5] for i in range(100)] == [r[i, i + 5] for i in range(100)]
        assert not p.is_lazy  # after 64 element reads the product is computed


def test_bool_symmetric_slices_bool_vector_slices_and_vector_index_arrays_gather_in_bulk():
    """S[10:800, 10:1200] of a 4000 x 4000 bool symmetric matrix read each row whole
    as int64 and packed a bit at a time (10 ms, NumPy 0.08); a bool vector's slice built a
    position list and gathered a bit at a time (v[::-1] of 10^7: 46 ms); a vector's index array or
    mask went element by element through get / set (v[idx] 22-32 ms, NumPy 1.2-3.5). Same values."""
    rng = np.random.default_rng(372)
    b = rng.random((300, 300)) < 0.5
    s = np.triu(b) | np.triu(b, 1).T
    sym = pc.symmetric(s)
    for key in ((slice(3, 40), slice(100, 200)), (slice(None, None, -3), slice(5, 300, 7)), ([3, 299, 0], slice(None)),
                ([7, 7, 250], slice(299, 0, -2))):
        pc._native._debug_clear_kernel_trace()
        got = np.asarray(sym[key])
        # (rows in another order than a run: tiles of bytes, catalog 602)
        want = "bit_words.symmetric_elements" if key[0] == slice(3, 40) else "bit_words.symmetric_tiles"
        assert pc._native._debug_last_kernel_trace() == want
        np.testing.assert_array_equal(got, s[key])
    bv = rng.random(1000) < 0.5
    v = pc.vector(bv)
    m = pc.matrix(b)
    lines = ((lambda: v[::-1], bv[::-1]), (lambda: v[3::7], bv[3::7]), (lambda: v[900:2:-5], bv[900:2:-5]),
             (lambda: m[4, ::-2], b[4, ::-2]), (lambda: m[::3, 7], b[::3, 7]), (lambda: m.T[::-1, 5], b.T[::-1, 5]))
    for got_f, ref in lines:
        pc._native._debug_clear_kernel_trace()
        got = np.asarray(got_f())
        assert pc._native._debug_last_kernel_trace() == "gather_dense_line"
        np.testing.assert_array_equal(got, ref)
    x = rng.standard_normal(1000)
    for vec, ref in ((pc.vector(x), x), (pc.vector(bv), bv), (pc.vector(x.astype(np.int8)), x.astype(np.int8))):
        for key in (np.array([5, -1, 0, 5]), [999, 3], x > 0, np.zeros(1000, bool)):
            pc._native._debug_clear_kernel_trace()
            got = np.asarray(vec[key])
            assert pc._native._debug_last_kernel_trace() == "gather_dense_points"
            np.testing.assert_array_equal(got, ref[key])
            assert got.dtype == ref[key].dtype


def test_complex_float16_writes_and_list_constructors_round_float64_values_once():
    """An array, a PyCauset vector or a list written into complex_float16 (and
    pc.matrix / pc.vector of a list with dtype complex_float16) went through complex64 first, so a
    float64 value just above a half midpoint was rounded twice, to the wrong neighbour:
    14548.00048828125 gave 14544, float16 14552. astype and the NumPy-array constructor were right."""
    x = 14548.00048828125
    vals = np.array([x, -x, 1.0009765625 + 2**-30, 3.5, 2.0**-24 * 1.5000001, 65519.99])
    z = vals + 1j * vals[::-1]
    ref = vals.astype(np.float16).astype(np.float32) + 1j * vals[::-1].astype(np.float16).astype(np.float32)
    n = len(z)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = pc.zeros((1, n), dtype="complex_float16")
        m[:, :] = z.reshape(1, n)
        v = pc.zeros(n, dtype="complex_float16")
        v[:] = z
        w = pc.zeros(n, dtype="complex_float16")
        w[:] = pc.vector(z)
        r = pc.zeros((1, n), dtype="complex_float16")
        r[0, :] = pc.vector(z)
        real = pc.zeros((1, n), dtype="complex_float16")
        real[:, :] = vals.reshape(1, n)
        got = [m, v, w, r, pc.matrix([list(z)], dtype="complex_float16"), pc.vector(list(z), dtype="complex_float16"),
               pc.matrix(z.reshape(1, n), dtype="complex_float16")]
    for g in got:
        np.testing.assert_array_equal(np.asarray(g).ravel(), ref.astype(np.complex64))
    np.testing.assert_array_equal(np.asarray(real).ravel().real, vals.astype(np.float16).astype(np.float32))


def test_datetime_and_timedelta_values_are_refused_in_writes():
    """np.datetime64("2020-01-01") written into an int32 element stored 18262, and an
    array of them raised "cannot include dtype 'M' in a buffer". Writes refuse them as the
    constructors do."""
    m = pc.zeros((2, 2), dtype="int32")
    v = pc.zeros(2, dtype="float64")
    for value in (np.datetime64("2020-01-01"), np.timedelta64(5, "D"), np.array(["2020-01-01"], dtype="M8[D]"),
                  [np.timedelta64(1, "D")]):
        with pytest.raises(TypeError, match="Unsupported NumPy dtype"):
            m[0, 0] = value if np.ndim(value) == 0 else value[0]
        with pytest.raises(TypeError, match="Unsupported NumPy dtype"):
            m[0, :1] = value
        with pytest.raises(TypeError, match="Unsupported NumPy dtype"):
            v[:1] = value
    np.testing.assert_array_equal(np.asarray(m), 0)


def test_numpy_scalar_and_zero_d_writes_into_structured_blocks_cast_as_numpy():
    """S[0, 1:3] = np.int64(300) of an int8 symmetric matrix stored the wrapped 44 (a
    triangle -128, an antisymmetric np.uint64(2**63) 0); element and dense block writes raise
    NumPy's OverflowError. catalog 380: a 0-d array was not cast as NumPy casts it in a block
    write (M[0, :] = np.array(300.) raised; NumPy stores 44) or for nan (ValueError)."""
    s = pc.symmetric(np.zeros((3, 3), np.int8))
    t = pc.TriangularMatrix(3, dtype="int8", has_diagonal=True)
    a = pc.antisymmetric(np.zeros((3, 3), np.int8))
    for m, value in ((s, np.int64(300)), (t, np.int32(128)), (a, np.uint64(2**63))):
        with pytest.raises(OverflowError):
            m[0, 1:3] = value
        np.testing.assert_array_equal(np.asarray(m), 0)
    u = pc.symmetric(np.zeros((3, 3), np.uint8))
    ref = np.zeros((3, 3), np.uint8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for value in (np.float64(-1.0), np.float32(-1.5), np.complex128(2 + 1j)):
            u[0, 1:3] = value
            ref[0, 1:3] = value
            ref[1:3, 0] = ref[0, 1:3]
            np.testing.assert_array_equal(np.asarray(u), ref)
        m = pc.matrix(np.zeros((2, 2), np.int8))
        m[0, :] = np.array(300.0)
        np.testing.assert_array_equal(np.asarray(m)[0], [44, 44])
        v = pc.vector(np.zeros(2, np.int32))
        w = np.zeros(2, np.int32)
        v[0] = np.array(np.nan)
        w[0] = np.array(np.nan)
        v[:] = np.array(300.0)
        w[:] = np.array(300.0)
        np.testing.assert_array_equal(np.asarray(v), w)


@requires_lazy
def test_a_lazy_product_counts_its_own_element_reads():
    """The 64 element reads a lazy integer product answers before it is computed were counted per
    thread by the storage's address: a new product whose storage landed on a freed one's address
    inherited its count, and its first element read computed all of it (67 of 500 fresh products
    here on Windows; the flaky failure of the test above on CI). The storage counts its own reads."""
    c = pc.causal_matrix(300, seed=5)
    q = np.asarray(c @ c)

    def use_the_64_reads():
        a = c @ c
        for k in range(64):
            assert a[k, 299] == q[k, 299] and a.is_lazy
        assert a[70, 299] == q[70, 299] and not a.is_lazy  # then it is computed: the same values

    def first_read_keeps_it_lazy():
        p = c @ c
        assert p.is_lazy and p[3, 250] == q[3, 250]
        return p.is_lazy

    for _ in range(300):
        use_the_64_reads()
        assert first_read_keeps_it_lazy()
    # Two products read in turn each count their own reads.
    a, b = c @ c, c @ c
    for k in range(40):
        assert a[k, 299] == q[k, 299] and b[k, 298] == q[k, 298]
    assert a.is_lazy and b.is_lazy


def test_exact_64_bit_elementwise_results_keep_the_structure_rules():
    D = pc.diag(np.array([2**40, 3], dtype=np.uint64))
    X = pc.matrix(np.array([[1, 2**40], [2**40, 1]], dtype=np.uint64))
    Di = pc.diag(np.array([-1, 3], dtype=np.int64))
    Xu = pc.matrix(np.array([[0, 2**63], [2**63, 0]], dtype=np.uint64))
    S = pc.symmetric(np.array([[2**63, 1], [1, 2]], dtype=np.uint64))
    S8 = pc.symmetric(np.array([[1, 2], [2, 3]], dtype=np.int8))
    t = np.triu(np.full((3, 3), 2**62, dtype=np.int64))
    T = pc._native._pack_as(pc.matrix(t), "triangular", True)
    D8 = pc.diag(np.array([2**62, 1, 1], dtype=np.int64))
    cases = [
        (D * X, "DiagonalMatrix", [[2**40, 0], [0, 3]]),
        (Di * Xu, "DiagonalMatrix", [[0, 0], [0, 0]]),
        (S + S8, "SymmetricMatrix", [[2**63 + 1, 3], [3, 5]]),
        (T + D8, "TriangularMatrix", (t.astype(object) + np.diag([2**62, 1, 1]).astype(object)).tolist()),
    ]
    for r, cls, want in cases:
        assert type(r).__name__ == cls
        assert [[int(x) for x in row] for row in np.asarray(r).tolist()] == want
    L = T.T + D8.T
    assert type(L).__name__ == "TriangularMatrix"
    assert [[int(x) for x in row] for row in np.asarray(L).tolist()] == np.array(cases[3][2], dtype=object).T.tolist()


def test_crafted_metadata_raises_a_clear_error(tmp_path):
    """A saved file's metadata edited with its checksums recomputed: a string shape
    loaded, a string factor raised the binding's TypeError, and a dense payload under an identity
    or unit-vector header loaded as that class."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("edit_meta", os.path.join(os.path.dirname(__file__), "_edit_meta.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cases = [
        (pc.matrix(np.ones((2, 2))), lambda m: m.__setitem__("rows", "2"), "integers"),
        (pc.matrix(np.ones((2, 2))), lambda m: m.setdefault("view", {}).__setitem__("scalar", "x"), "number"),
        (pc.matrix(np.ones((2, 2))), lambda m: m.__setitem__("structure", "identity"), "stores none"),
        (pc.vector(np.ones(3)), lambda m: m.__setitem__("structure", "unit_vector"), "stores none"),
    ]
    for k, (obj, edit, msg) in enumerate(cases):
        p = tmp_path / f"c{k}.pycauset"
        pc.save(obj, p)
        mod.rewrite(p, edit)
        with pytest.raises(ValueError, match=msg):
            pc.load(p)


def test_crafted_metadata_values_of_the_wrong_type_raise_value_error(tmp_path):
    """More edited metadata (checksums recomputed): a dict seed or structure, a payload
    offset of 0 raised TypeError / RuntimeError; a string view, "yes" as is_transposed, a complex
    factor on float64 storage and 0.5 or nan on int32 storage loaded other values silently."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("edit_meta", os.path.join(os.path.dirname(__file__), "_edit_meta.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    M = pc.matrix(np.array([[1.0, 2.0], [3.0, 4.0]])) * 2.0
    Mi = pc.matrix(np.array([[7, 8], [9, 10]], np.int32))
    cases = [
        (M, lambda m: m.__setitem__("seed", {"a": 1})),
        (M, lambda m: m.__setitem__("structure", {"a": 1})),
        (M, lambda m: m.__setitem__("view", "str")),
        (M, lambda m: m["view"].__setitem__("is_transposed", "yes")),
        (M, lambda m: m["view"].__setitem__("scalar", {"real": 1.0, "imag": 1.0})),
        (Mi, lambda m: m.setdefault("view", {}).__setitem__("scalar", 0.5)),
        (Mi, lambda m: m.setdefault("view", {}).__setitem__("scalar", float("nan"))),
    ]
    for k, (obj, edit) in enumerate(cases):
        p = tmp_path / f"c{k}.pycauset"
        pc.save(obj, p)
        mod.rewrite(p, edit)
        with pytest.raises(ValueError, match="invalid file"):
            pc.load(p)
    # Factors the dtypes carry still load: an integer factor on integer storage, 1j on complex.
    for k, obj in enumerate((pc.identity(3, dtype="int8") * -(2**63), pc.matrix(np.ones((2, 2), np.int8)) * 3,
                             pc.matrix(np.ones((2, 2))) * 1j)):
        p = tmp_path / f"ok{k}.pycauset"
        pc.save(obj, p)
        np.testing.assert_array_equal(np.asarray(pc.load(p)), np.asarray(obj))


def test_a_transitivity_violation_is_reported_without_exporting_the_matrix():
    M = np.zeros((50, 50), dtype=bool)
    M[40, 41] = M[41, 42] = True  # 40 -> 41 -> 42 without 40 -> 42
    pc.set_export_max_bytes(100)  # below the 2,500 bytes of the whole matrix
    try:
        with pytest.raises(ValueError, match="not transitive"):
            pc.causet(M)
    finally:
        pc.set_export_max_bytes(None)


@pytest.mark.parametrize("dtype", ["float16", "float32", "complex64", "complex128"])
def test_a_scaled_unit_vectors_element_is_its_exported_value(dtype):
    """u[k] of a scaled unit vector is the value its export holds. (The active element was read
    by a dtype switch that sent every float dtype through float64: a float32 u * 0.1 read 0.1,
    not float32(0.1); it now reads through the view rule of its own dtype.)"""
    u = pc.UnitVector(5, 2, dtype=dtype) * 0.1
    assert complex(u[2]) == complex(np.asarray(u)[2])
