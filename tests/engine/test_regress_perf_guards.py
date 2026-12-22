"""Performance guards: tests that bound a cost (time, or a route that reads n values rather than n^2).

They are marked `timed` and run alone after the sharded run (tools/pytest_shards.py), since
they measure wall-clock time; several also assert the values they time."""
from __future__ import annotations

import re
import time
import warnings

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import requires_lazy, to_np
from tests.engine._regress import _LONGDOUBLE_IS_WIDER


@pytest.mark.timed
def test_3_8_C4_causal_matrix_of_data_is_packed_in_the_engine():
    """Review 3.8 C-4: pc.causal_matrix(1500 x 1500) set each bit from Python (154 ms)."""
    import time

    rng = np.random.default_rng(0)
    b = np.triu(rng.random((1500, 1500)) < 0.5, 1)
    t = time.perf_counter()
    c = pc.causal_matrix(b)
    elapsed = time.perf_counter() - t
    np.testing.assert_array_equal(np.asarray(c), np.triu(b, 1))
    assert elapsed < 0.05, elapsed
    with pytest.raises(TypeError, match="keyword"):
        pc.causal_matrix(b, storage="disk")
    with pytest.warns(pc.PyCausetDTypeWarning, match="non-binary"):
        c2 = pc.causal_matrix(np.array([[0, 2], [0, 0]]))
    assert c2[0, 1]
    with pytest.warns(pc.PyCausetWarning, match="lower triangle"):
        pc.causal_matrix(np.array([[1.0, 0.0], [0.0, 0.0]]))
    with pytest.raises(ValueError, match="square 2-D"):
        pc.causal_matrix(np.zeros((2, 3)))


@pytest.mark.timed
def test_F142_complex_float16_import_is_one_engine_conversion():
    """F-142: pc.matrix(complex64 ndarray, dtype="complex_float16") set each element from Python
    (0.8 s for 1024^2); it imports as complex64 and converts once in the engine now, same values."""
    import time

    rng = np.random.default_rng(6)
    a = (rng.standard_normal((1024, 1024)) + 1j * rng.standard_normal((1024, 1024))).astype(np.complex64)
    t = time.perf_counter()
    m = pc.matrix(a, dtype="complex_float16")
    assert time.perf_counter() - t < 0.2
    ref = np.asarray(pc._native._cast(pc.matrix(a), "complex_float16"))
    np.testing.assert_array_equal(np.asarray(m), ref)
    v = pc.vector(a[3], dtype="complex_float16")
    np.testing.assert_array_equal(np.asarray(v), ref[3])
    v[0] = 1 + 2j
    assert complex(v[0]) == 1 + 2j and v.size == 1024
    w = pc.vector(a[3].astype(np.complex128), dtype="complex_float16")  # complex128 input too
    np.testing.assert_array_equal(np.asarray(w), ref[3])


@pytest.mark.timed
def test_3_7_C12_one_numpy_importer_for_every_path():
    """Five per-dtype ladders had diverged; the operand path set bool bits one call at a time (40x)."""
    import time

    rng = np.random.default_rng(0)
    base = rng.standard_normal((7, 9)) * 50
    for dt in ("bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
               "float16", "float32", "float64", "complex64", "complex128"):
        a = (base > 0) if dt == "bool" else (np.abs(base) if dt.startswith("u") else base).astype(dt)
        if dt.startswith("complex"):
            a = a + 1j * a[::-1]
        for x in (a, a.T, a[::2, ::-3], np.asfortranarray(a)):
            got = np.asarray(pc.asarray(x))
            assert got.dtype == x.dtype and (got == x).all(), (dt, x.strides)
            assert (np.asarray(pc.asarray(x[1])) == x[1]).all()
            assert (np.asarray(pc.zeros(x.shape, dtype="bool") | (x != 0)) == (x != 0)).all()  # operand path
            row = np.asarray(pc.matrix(np.zeros(x.shape, dtype=x.dtype)) + x[0])  # a 1-D operand is a row
            assert (row == np.zeros(x.shape, dtype=x.dtype) + x[0]).all()
    if _LONGDOUBLE_IS_WIDER:
        with pytest.raises(TypeError):
            pc.asarray(np.zeros(3, dtype=np.longdouble))
    b = rng.random((2000, 2000)) > 0.5
    Z = pc.zeros((2000, 2000), dtype="bool")

    def best(f):
        times = []
        for _ in range(3):
            t = time.perf_counter()
            f()
            times.append(time.perf_counter() - t)
        return min(times)

    assert best(lambda: Z * b) < 10 * best(lambda: pc.asarray(b)) + 0.002


@pytest.mark.timed
def test_synthetic_generators_do_not_loop_over_pairs_in_python():
    # The random orders drew pair by pair in Python and closed with Floyd-Warshall (n dense
    # n x n passes); product_order compared every pair in Python: percolation at n = 1500 took
    # 2.4 s, product_order((40, 40)) 8 s, a 2,000-element poset chain 4 s. Later a dense NumPy
    # array and a row closure: n = 30,000 needed 900 MB and minutes. The engine now draws and
    # closes into the bits (the closure family; values: tests/order/test_order_closure.py).
    import time

    import pycauset.synthetic as synthetic

    for make in (lambda: synthetic.transitive_percolation(0.001, 30000, seed=1),
                 lambda: synthetic.transitive_percolation(0.1, 30000, seed=1),
                 lambda: synthetic.product_order((150, 150)),
                 lambda: synthetic.poset([(i, i + 1) for i in range(1999)])):
        start = time.perf_counter()
        c = make()
        assert time.perf_counter() - start < 1.5  # about 0.15 s or less on 4 cores
    assert int(pc.sum(c.C)) == 2000 * 1999 // 2


@pytest.mark.timed
def test_the_one_and_inf_norms_read_the_matrix_once_in_parallel():
    # norm(M, 1 / -1 / inf / -inf) made a float64 (or complex128) copy of the matrix
    # and a second one of |M|, then summed on one thread: n = 4097 float64 120 ms (NumPy 48),
    # complex64 300 ms (NumPy 25). The rows are read in blocks on the pool now, each sum in the
    # same order (the same values).
    import time

    pc._native._set_derived_cache(False)
    try:
        a = np.random.default_rng(3).standard_normal((3001, 3001))
        M = pc.matrix(a)
        best = {}
        for o in (1, np.inf):
            ts = []
            for _ in range(3):
                t = time.perf_counter()
                r = pc.norm(M, o)
                ts.append(time.perf_counter() - t)
            best[o] = min(ts)
            assert r == pytest.approx(np.linalg.norm(a, o), rel=1e-14)
        t = time.perf_counter()
        np.linalg.norm(a, 1)
        ref = time.perf_counter() - t
        assert max(best.values()) < max(1.5 * ref, 0.02), (best, ref)
    finally:
        pc._native._set_derived_cache(True)


@pytest.mark.timed
def test_the_spectral_functions_of_a_diagonal_matrix_read_its_diagonal():
    # Svdvals, eigvalsh, pinv, cond, matrix_rank and norm(M, 2 / -2 / 'nuc') of a
    # DiagonalMatrix or IdentityMatrix wrote it out and ran dense O(n^3) LAPACK: n = 2049 took
    # 0.8-3.1 s. Its diagonal answers them (|d| sorted, d sorted, 1 / d above the cutoff).
    import time

    pc._native._set_derived_cache(False)
    try:
        n = 2049
        d = np.random.default_rng(4).standard_normal(n)
        d[7] = 0.0
        D = pc.DiagonalMatrix(n)
        for i, x in enumerate(d):
            D[i, i] = x
        cases = [
            (lambda: pc.svdvals(D), np.sort(np.abs(d))[::-1]),
            (lambda: pc.eigvalsh(D), np.sort(d)),
            (lambda: pc.matrix_rank(D), n - 1),
            (lambda: pc.norm(D, "nuc"), np.abs(d).sum()),
            (lambda: pc.matrix_rank(pc.IdentityMatrix(n) * 3), n),
            (lambda: pc.cond(pc.IdentityMatrix(n) * 3), 1.0),
        ]
        for f, want in cases:
            t = time.perf_counter()
            r = f()
            took = time.perf_counter() - t
            r = r if np.isscalar(r) else pc.to_numpy(r)
            np.testing.assert_allclose(r, want, rtol=1e-13)
            assert took < 0.1, took
        t = time.perf_counter()
        P = pc.pinv(D)
        assert time.perf_counter() - t < 0.1
        assert isinstance(P, pc.DiagonalMatrix)
        want = np.where(d == 0, 0.0, 1.0 / np.where(d == 0, 1.0, d))
        np.testing.assert_allclose(np.diagonal(pc.to_numpy(P)), want, rtol=1e-15)
    finally:
        pc._native._set_derived_cache(True)


@pytest.mark.timed
@pytest.mark.filterwarnings("ignore::pycauset.PyCausetDTypeWarning")
def test_bool_plus_and_minus_bool_count_eight_elements_at_a_time():
    # Bool + bool and bool - bool (int8 counts) took each bit out of its word one at
    # a time: n = 4000 17.4 ms on one thread, 3x NumPy's np.add(a, b, dtype=int8) on four. Now 8
    # bits become 8 bytes per table lookup. Values on every tail length and a transposed view.
    import time

    rng = np.random.default_rng(5)
    for shape in ((3, 1), (5, 63), (7, 64), (9, 65), (4, 131)):
        a, b = rng.integers(0, 2, shape).astype(bool), rng.integers(0, 2, shape).astype(bool)
        A, B = pc.matrix(a), pc.matrix(b)
        np.testing.assert_array_equal(pc.to_numpy(A + B), np.add(a, b, dtype=np.int8))
        np.testing.assert_array_equal(pc.to_numpy(A - B), np.subtract(a, b, dtype=np.int8))
        np.testing.assert_array_equal(pc.to_numpy(A.T - B.T), np.subtract(a.T, b.T, dtype=np.int8))
    pc._native._set_derived_cache(False)
    try:
        a, b = rng.integers(0, 2, (4000, 4000)).astype(bool), rng.integers(0, 2, (4000, 4000)).astype(bool)
        A, B = pc.matrix(a), pc.matrix(b)
        best = []
        for _ in range(3):
            t = time.perf_counter()
            A + B
            A - B
            best.append(time.perf_counter() - t)
        ref = []
        for _ in range(3):
            t = time.perf_counter()
            np.add(a, b, dtype=np.int8)
            np.subtract(a, b, dtype=np.int8)
            ref.append(time.perf_counter() - t)
        # (1.5x: CI's shared runners measured 5.6 ms against NumPy's 5.1; the defect was 3x.)
        assert min(best) < max(1.5 * min(ref), 0.004), (best, ref)
    finally:
        pc._native._set_derived_cache(True)


@pytest.mark.timed
def test_a_vector_fill_is_one_bulk_write():
    # Fill wrote element by element through Python objects: pc.ones(10**8, "int8")
    # 3 s, ~300x the matrix's fill.
    pc.ones(10, dtype="int8")
    t0 = time.perf_counter()
    v = pc.ones(10**7, dtype="int8")
    dt = time.perf_counter() - t0
    assert to_np(v[:5]).tolist() == [1] * 5 and int(pc.sum(v)) == 10**7
    assert dt < 0.1, dt
    w = pc.vector(np.zeros(4))
    w.fill(2.5)
    assert to_np(w).tolist() == [2.5] * 4
    u = pc.vector(np.zeros(3, np.int16)).T
    u.fill(7)
    assert to_np(u).tolist() == [[7, 7, 7]]


@pytest.mark.timed
def test_integer_column_sums_are_not_slower_than_numpy():
    a = np.random.default_rng(0).integers(-100, 100, (4000, 4000)).astype(np.int8)
    M = pc.matrix(a)
    pc.sum(M, axis=0)
    t0 = time.perf_counter()
    for _ in range(5):
        pc.sum(M, axis=0)
    ours = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(5):
        a.sum(axis=0)
    theirs = time.perf_counter() - t0
    assert ours < 1.5 * theirs, (ours, theirs)


@requires_lazy
@pytest.mark.timed
def test_a_causal_matrix_times_a_complex_vector_is_not_slower_than_two_real_products():
    # C @ v of a complex128 v took 20-40x the float64 product.
    rng = np.random.default_rng(6)
    n = 6000
    C = pc.causal_matrix(n, seed=4)
    xr = pc.vector(rng.standard_normal(n))
    xc = pc.vector(rng.standard_normal(n) + 1j * rng.standard_normal(n))

    def best(f):
        f()
        t = []
        for _ in range(5):
            t0 = time.perf_counter()
            f()
            t.append(time.perf_counter() - t0)
        return min(t)

    real, cplx = best(lambda: C @ xr), best(lambda: C @ xc)
    assert cplx <= 5 * real + 0.002, (cplx, real)


@pytest.mark.timed
def test_bits_times_int64_values_past_the_int64_bound_take_the_bit_kernel():
    # C @ v whose bound passes int64 read C's rows as int64 for 128-bit sums (22-84 s
    # at n = 150,000, the bit kernel 3). Now two int64 bit passes over the halves of v, exact.
    rng = np.random.default_rng(7)
    n = 6000
    C = pc.causal_matrix(n, seed=8)
    big = rng.integers(-(2**55), 2**55, n)
    small = pc.vector(rng.integers(-100, 100, n))

    def best(f):
        f()
        t = []
        for _ in range(5):
            t0 = time.perf_counter()
            f()
            t.append(time.perf_counter() - t0)
        return min(t)

    v = pc.vector(big)
    assert best(lambda: C @ v) <= 4 * best(lambda: C @ small) + 0.003
    exact = [sum(int(b) for b, s in zip(big, row) if s) for row in to_np(C[:40, :])]
    assert [int(y) for y in to_np(C @ v)[:40]] == exact
    with pytest.raises(OverflowError):
        C @ pc.vector(np.full(n, 2**62, np.int64))


@pytest.mark.timed
def test_slice_writes_into_vectors_and_bool_matrices_run_at_storage_speed():
    # v[0:n] = array went through a position list per element (int8, n = 1M:
    # 2.1 ms, NumPy 0.035 ms); a bool vector or a block of a bool matrix packed bit by bit
    # (11 ms / 18 ms). A contiguous run is now copied a row run at a time (words for bits).
    import time

    def best(f):
        times = []
        for _ in range(7):
            t = time.perf_counter()
            f()
            times.append(time.perf_counter() - t)
        return min(times)

    n = 4_000_000
    rng = np.random.default_rng(3)
    for dt in ("int8", "bool", "float64"):
        src = (rng.random(n) < 0.5) if dt == "bool" else rng.integers(-100, 100, n).astype(dt)
        v, ref = pc.zeros(n, dtype=dt), np.zeros(n, dtype=dt)
        v[3:n - 5] = src[3:n - 5]
        ref[3:n - 5] = src[3:n - 5]
        np.testing.assert_array_equal(np.asarray(v), ref)
        mine = best(lambda: v.__setitem__(slice(0, n), src))
        theirs = best(lambda: ref.__setitem__(slice(0, n), src))
        assert mine < 20 * theirs + 2e-3, (dt, mine, theirs)  # 60-300x NumPy before

    m, ref = pc.zeros((2000, 2000), dtype="bool"), np.zeros((2000, 2000), bool)
    block = rng.random((1500, 1337)) < 0.5
    m[7:1507, 13:1350] = block
    ref[7:1507, 13:1350] = block
    m[100, 5:70] = True
    ref[100, 5:70] = True
    np.testing.assert_array_equal(np.asarray(m), ref)
    mine = best(lambda: m.__setitem__((slice(7, 1507), slice(13, 1350)), block))
    theirs = best(lambda: ref.__setitem__((slice(7, 1507), slice(13, 1350)), block))
    assert mine < 20 * theirs + 2e-3, (mine, theirs)


@pytest.mark.timed
def test_block_writes_into_packed_structured_matrices_do_not_go_through_python_objects():
    # S[0:500, 1000:2000] = 0.5 took 66 ms (NumPy 0.23 ms): every element was read
    # into a Python object (its old value, for all-or-nothing) and written from one. The value
    # now converts once and is written typed; all or nothing still holds.
    import time

    n = 2000
    s = pc.SymmetricMatrix(n, dtype="float64")
    block = np.arange(500 * 1000, dtype=np.float64).reshape(500, 1000)
    s[0:500, 1000:2000] = block
    np.testing.assert_array_equal(to_np(s[1000:2000, 0:500]), block.T)  # the mirror
    start = time.perf_counter()
    s[0:500, 1000:2000] = 0.5
    s[0:500, 1000:2000] = block
    t = pc.TriangularMatrix(n, dtype="float32", has_diagonal=True)
    t[0:500, 1000:2000] = block
    assert time.perf_counter() - start < 0.1  # 66 ms each before, about 12 ms now
    assert t[499, 1999] == block[499, 999] and t[1000, 0] == 0

    a = pc.AntiSymmetricMatrix(4, dtype="int32")
    a[0, 1:4] = [1, 2, 3]
    with pytest.raises(ValueError):
        a[0:2, 0:2] = np.ones((2, 2))  # a nonzero diagonal: nothing written
    np.testing.assert_array_equal(to_np(a)[0], [0, 1, 2, 3])
    tri = pc.TriangularMatrix(4, dtype="int64", has_diagonal=True)
    with pytest.raises(ValueError):
        tri[0:2, 0:2] = np.array([[1, 2], [3, 4]])  # (1, 0) is below: nothing written
    assert not np.any(to_np(tri))


@pytest.mark.timed
def test_integer_and_storage_tier_arithmetic_on_windows_is_not_many_times_the_plain_case():
    """int8 W + W on a 4000 x 4000 window took 68 ms (NumPy 1.9; the same values
    copied out, 1 ms): the strided kernel read 64 columns per call and merged the result's extremes
    per piece. uint8 + uint8 (a storage-tier dtype, computed in int16) copied both operands into
    int16 first: 11.7 ms, NumPy 2.7. Now within a few times the plain int8 case."""
    import time

    rng = np.random.default_rng(370)
    a = rng.integers(-5, 6, (2000, 2000)).astype(np.int8)
    m = pc.matrix(a)
    w = m[1:, 1:]
    plain = pc.matrix(a[1:, 1:].copy())
    u = pc.matrix(a[1:, 1:].astype(np.uint8) % 6)

    def best(f):
        out = 1e9
        for _ in range(5):
            t = time.perf_counter()
            f()
            out = min(out, time.perf_counter() - t)
        return out

    base = best(lambda: plain + plain)
    np.testing.assert_array_equal(np.asarray(w + w), a[1:, 1:] + a[1:, 1:])
    np.testing.assert_array_equal(np.asarray(u * u), (a[1:, 1:].astype(np.uint8) % 6) ** 2)
    assert best(lambda: w + w) < 8 * base + 0.002
    assert best(lambda: w * w) < 8 * base + 0.002
    assert best(lambda: u + u) < 10 * base + 0.003


@pytest.mark.timed
def test_complex_vector_sum_and_norms_are_not_many_times_numpy():
    """The sum of a complex vector applied the view rule per element (deciding the
    factor's case each time; 10^5 complex128 0.8 ms, NumPy 0.04), and norm(z, 1) / norm(z, inf)
    took |z| on one thread (10^6: 14 ms, NumPy 1.7). Same values (the span form of the rule, the
    same pairwise order; the hypot in parallel blocks)."""
    import time

    rng = np.random.default_rng(371)
    z = rng.standard_normal(10**6) + 1j * rng.standard_normal(10**6)
    v = pc.vector(z)

    def best(f):
        out = 1e9
        for _ in range(5):
            t = time.perf_counter()
            f()
            out = min(out, time.perf_counter() - t)
        return out

    np.testing.assert_allclose(complex(pc.sum(v)), z.sum(), rtol=1e-12)
    np.testing.assert_allclose(pc.norm(v, 1), np.linalg.norm(z, 1), rtol=1e-12)
    assert best(lambda: pc.sum(v)) < 1.5 * best(lambda: z.sum()) + 0.0005
    assert best(lambda: pc.norm(v, 1)) < 5 * best(lambda: np.linalg.norm(z, 1)) + 0.001


@pytest.mark.timed
def test_bool_block_writes_from_a_bool_matrix_and_strided_bool_writes_are_word_copies():
    """M[:, :] = P of two 2000 x 2000 bool matrices took 15 ms (NumPy 0.3): the value
    was copied through int64 rows; M[:, ::2] = b[:, ::2] set one bit at a time on one thread (14 ms,
    NumPy 0.9). Same values."""
    import time

    rng = np.random.default_rng(374)
    a = rng.random((70, 130)) < 0.5
    b = rng.random((70, 130)) < 0.5
    m = pc.matrix(a)
    m[:, :] = pc.matrix(b)
    np.testing.assert_array_equal(np.asarray(m), b)
    m2 = pc.matrix(a)
    m2[::-1, :] = m2  # aliased: the value is copied first
    np.testing.assert_array_equal(np.asarray(m2), a[::-1])
    for rows, cols in ((slice(None), slice(None, None, 2)), (slice(1, None, 3), slice(None, None, -3)),
                       (slice(None, None, -1), [129, 0, 129, 64])):
        ref = a.copy()
        val = rng.random(ref[rows][:, cols].shape) < 0.5
        out = pc.matrix(a)
        ref[rows][:, cols]  # (shape only)
        r_idx = np.arange(70)[rows]
        ref[np.ix_(r_idx, np.asarray(np.arange(130)[cols]))] = val
        out[rows, cols] = pc.matrix(val) if isinstance(cols, list) else val
        np.testing.assert_array_equal(np.asarray(out), ref)

    def best(f):
        out = 1e9
        for _ in range(5):
            t = time.perf_counter()
            f()
            out = min(out, time.perf_counter() - t)
        return out

    big_a = rng.random((2000, 2000)) < 0.5
    big_b = rng.random((2000, 2000)) < 0.5
    big = pc.matrix(big_a)
    src = pc.matrix(big_b)
    ref = big_a.copy()
    whole = best(lambda: ref.__setitem__((slice(None), slice(None)), big_b))
    strided = best(lambda: ref.__setitem__((slice(None), slice(None, None, 2)), big_b[:, ::2]))
    assert best(lambda: big.__setitem__((slice(None), slice(None)), src)) < 5 * whole + 0.001
    assert best(lambda: big.__setitem__((slice(None), slice(None, None, 2)), big_b[:, ::2])) < 6 * strided + 0.001


@pytest.mark.timed
def test_a_vector_slice_write_does_not_copy_the_vector():
    """Every slice, index-array or mask write into a dense vector went through its
    1 x n row, a second holder of the storage, so the write gate copied the whole vector first:
    v[0:2] = 1 of 10^7 float64 11.6 ms (NumPy 0.0004), the same write into a 1 x n matrix
    0.001 ms. A copy, an exported array or a value read from the vector keeps copy on write."""
    import time

    def best(f, k=7):
        out = []
        for _ in range(k):
            s = time.perf_counter()
            f()
            out.append(time.perf_counter() - s)
        return min(out)

    small = pc.vector(np.zeros(16))
    big = pc.vector(np.zeros(10**7))
    t_small = best(lambda: small.__setitem__(slice(0, 2), 1.0))
    t_big = best(lambda: big.__setitem__(slice(0, 2), 1.0))
    assert t_big < 20 * t_small + 0.0002
    v = pc.vector(np.arange(6.0))
    c, e, s = v.copy(), np.asarray(v), v * 2
    v[0:2] = 9
    v[[4]] = 8
    np.testing.assert_array_equal(np.asarray(v), [9, 9, 2, 3, 8, 5])
    for kept in (np.asarray(c), e, np.asarray(s) / 2):
        np.testing.assert_array_equal(kept, np.arange(6.0))
    v[0:3] = v[3:6]
    np.testing.assert_array_equal(np.asarray(v), [3, 8, 5, 3, 8, 5])
    assert v.sum() == 32 and v.max() == 8


@pytest.mark.timed
def test_a_transposed_matrix_against_a_broadcast_line_reads_in_storage_order():
    """A.T + col and A.T < col of int8 at n = 1500 read A down its columns: 8.4 and
    3.5 ms, NumPy 0.22 and 0.21. Now (A op col.T).T. Same values (7,200 cases against the old
    route)."""
    import time

    def best(f, k=7):
        out = []
        for _ in range(k):
            s = time.perf_counter()
            f()
            out.append(time.perf_counter() - s)
        return min(out)

    rng = np.random.default_rng(385)
    a = rng.integers(-5, 6, (1500, 1500)).astype(np.int8)
    col = rng.integers(-5, 6, (1500, 1)).astype(np.int8)
    big, line = pc.matrix(a), pc.matrix(col)
    np.testing.assert_array_equal(np.asarray(big.T + line), a.T + col)
    np.testing.assert_array_equal(np.asarray(line.T < big.T), col.T < a.T)
    assert best(lambda: big.T + line) < 10 * best(lambda: a.T + col) + 0.0005
    assert best(lambda: big.T < line) < 10 * best(lambda: a.T < col) + 0.0005


@pytest.mark.timed
def test_unsigned_comparisons_through_transposed_and_scaled_views_cost_as_plain():
    """An unsigned operand compares in its compute dtype, converted first; a transposed
    one was converted in its read order and a scaled one element by element, so uint8 `M.T.any()`
    at n = 2000 took 13 ms (`M.any()` 1.1, NumPy 0.16) and `(2 * M).all(axis=1)` 9 ms."""
    import time

    def best(f, k=5):
        f()
        out = []
        for _ in range(k):
            s = time.perf_counter()
            f()
            out.append(time.perf_counter() - s)
        return min(out)

    x = np.arange(2000 * 2000, dtype=np.uint64).reshape(2000, 2000).astype(np.uint8)
    M = pc.matrix(x)
    S = 2 * M
    plain = best(lambda: M != 0)
    assert best(lambda: M.T != 0) < 4 * plain + 0.0005
    assert best(lambda: S != 0) < 4 * plain + 0.0005
    assert np.array_equal(np.asarray(M.T != 0), x.T != 0)
    assert np.array_equal(np.asarray(S < 3), 2 * x.astype(np.int64) < 3)
    assert np.array_equal(np.asarray((2 * M).astype("int16")), 2 * x.astype(np.int16))


@pytest.mark.timed
def test_axis_reductions_of_diagonal_and_identity_matrices_read_n_values():
    """`any(axis)` / `all(axis)` sum `D != 0` (a bool diagonal) along the axis, and the
    integer and bool diagonal matrix-vector product read all n^2 elements (identity(8000, int8)
    .any(axis=0) 79 ms, NumPy on the dense eye 4.9); complex diagonal and identity axis sums too
    (complex64 identity at n = 8000 121 ms, the real one 0.03)."""
    import time

    def best(f, k=3):
        f()
        out = []
        for _ in range(k):
            s = time.perf_counter()
            f()
            out.append(time.perf_counter() - s)
        return min(out)

    def cost(n):
        identity = pc.identity(n, dtype="int8")
        d = pc.diag(np.ones(n, np.int8))
        c = pc.identity(n, dtype="complex64")
        return (best(lambda: identity.any(axis=0)), best(lambda: d.all(axis=1)),
                best(lambda: pc.sum(c, axis=0)))

    for small, big in zip(cost(500), cost(8000)):
        assert big < 40 * small + 0.002
    d = np.array([3, 0, -2], np.int8)
    D = pc.diag(d)
    assert np.asarray(D.any(axis=0)).tolist() == [True, False, True]
    assert np.asarray(D.all(axis=1)).tolist() == [False, False, False]
    assert np.asarray(pc.vector([1, 2, 3]) @ D).tolist() == [3, 0, -6]
    c = np.array([complex(np.inf, 0), complex(-0.0, -0.0), 1 + 2j], np.complex128)
    got = np.asarray(pc.sum(pc.diag(c), axis=0))
    assert np.array_equal(got, np.diag(c).sum(axis=0)) and not np.isnan(got[0])
    assert np.signbit(got[1].real) == np.signbit(np.diag(c).sum(axis=0)[1].real)


@pytest.mark.timed
def test_vector_p_norms_take_their_powers_in_parallel_blocks():
    """A vector norm of ord other than None / 2 / inf / 0 took a pow per element on one
    thread: 10^6 float32 ord 3 19 ms, ord 1 2.4, NumPy 1.8. The blocks are fixed by the length,
    so the value does not depend on the thread count."""
    import math
    import time

    def best(f, k=9):
        f()
        out = []
        for _ in range(k):
            s = time.perf_counter()
            f()
            out.append(time.perf_counter() - s)
        return min(out)

    x = np.random.default_rng(0).normal(size=10**6).astype(np.float32)
    v = pc.vector(x)
    # Against NumPy's own ord 3 (abs(x) ** 3 summed: 2.3 ms here), not PyCauset's ord 1: since
    # PR 357 ord 1 is a lane sum (0.15 ms, was 2.4), and pow per element costs more than that.
    # One thread's pow per element (19 ms) still fails.
    assert best(lambda: pc.norm(v, 3)) < 4 * best(lambda: np.linalg.norm(x, 3)) + 0.0005
    exact = math.fsum(np.abs(x.astype(np.float64)) ** 3) ** (1 / 3)
    assert abs(pc.norm(v, 3) - exact) <= 1e-14 * exact


@pytest.mark.timed
def test_integer_structure_checks_read_the_storage_in_tiles():
    """Whether an integer matrix is (anti)symmetric was read through int64 rows and
    columns: int8 at n = 3000 28 ms, so a float antisymmetric astype("int8") (which checks the
    cast values before packing them back) took 34-47 ms, NumPy's cast 2.5-4.7."""
    import time

    def best(f, k=5):
        f()
        out = []
        for _ in range(k):
            s = time.perf_counter()
            f()
            out.append(time.perf_counter() - s)
        return min(out)

    n = 3000
    u = np.triu(np.random.default_rng(0).normal(size=(n, n)) * 10, 1).astype(np.float32)
    D = pc.matrix(u - u.T)
    Di = D.astype("int8")
    check = best(lambda: pc._native._has_structure(Di, "antisymmetric", 0.0, 0.0))
    assert check < 4 * best(lambda: D.astype("int8")) + 0.001
    A = pc.antisymmetric(u - u.T)
    r = A.astype("int8")
    assert type(r).__name__ == "AntiSymmetricMatrix"
    assert np.array_equal(np.asarray(r), (u - u.T).astype(np.int8))
    x = np.asarray(Di).copy()
    x[n - 1, 5] += 1
    assert not pc._native._has_structure(pc.matrix(x), "antisymmetric", 0.0, 0.0)
    assert pc._native._has_structure(pc.matrix(x + x.T), "symmetric", 0.0, 0.0)


@pytest.mark.timed
def test_half_precision_and_diagonal_exports_cost_about_a_dense_export():
    """np.asarray of a float16 identity, diagonal, triangle or symmetric matrix took
    31-42 ms at n = 3000 (each element rounded in software after a double-precision pass), a
    complex_float16 one 79-140 ms, a uint8 identity 6.5 ms (np.eye 0.5); a dense float16 export
    takes 0.8 ms, a dense complex_float16 one 11."""
    import time

    def best(f, k=3):
        f()
        out = []
        for _ in range(k):
            s = time.perf_counter()
            f()
            out.append(time.perf_counter() - s)
        return min(out)

    n = 3000
    ones = np.ones((n, n))
    for dt, bar in (("complex_float16", 4),):
        dense = pc.matrix(ones).astype(dt)
        t_dense = best(lambda: np.asarray(dense))
        S = pc.symmetric(ones).astype(dt)
        assert best(lambda: np.asarray(S)) < bar * max(t_dense, 0.004) + 0.002
    for dt in ("float16", "uint8", "float32"):
        identity = pc.identity(n, dtype=dt)
        assert best(lambda: np.asarray(identity)) < 6 * best(lambda: np.eye(n, dtype=dt)) + 0.002
    d = np.array([1.5, -0.0, np.inf], np.float16)
    assert np.asarray(pc.diag(d)).tobytes() == np.diag(d).tobytes()
    # Structural zeros are +0.0 under every view (#125), where NumPy's -np.diag(d) has -0.0.
    assert np.array_equal(np.asarray(-pc.diag(d)), -np.diag(d)) and not np.signbit(np.asarray(-pc.diag(d))[0, 1])


@pytest.mark.timed
def test_a_diagonal_cast_to_a_real_or_uint64_dtype_reads_n_values():
    """A complex diagonal's astype into a real dtype, a float one's into uint64, and
    a complex view's (factor, conjugation) in its own dtype wrote the matrix out n x n and
    packed it again (complex128 at n = 4000 21 ms, 0.01 now; at n = 10^5 it asked for an 80 GB
    file)."""
    import time

    def best(f):
        t = []
        for _ in range(5):
            s = time.perf_counter()
            f()
            t.append(time.perf_counter() - s)
        return min(t)

    D = pc.diag(np.arange(4000) * (1 + 1j))
    F = pc.diag(np.arange(4000.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        U = pc.diag((np.arange(4000) % 200).astype(np.uint8))
        cases = ((D, "float32"), (D.conj(), "int32"), (3 * D, "float64"), (F, "uint64"), (-F, "uint64"),
                 (D.conj(), "complex128"), (0.5 * D, "complex128"), (3 * U, "uint8"), (U, "uint8"))
        for M, dt in cases:
            r = M.astype(dt)
            assert type(r).__name__ == "DiagonalMatrix" and r.dtype == dt
            assert np.array_equal(np.asarray(r), np.asarray(M).astype(dt))
            assert best(lambda: M.astype(dt)) < 0.004


@pytest.mark.timed
def test_a_causal_interval_is_one_pass_over_a_row_and_a_column():
    """CausalSet.interval(x, y) intersected the sorted index lists of future(x) and
    past(y): 15-23x NumPy's `flatnonzero(C[x] & C[:, y])` at n = 1000."""
    import time

    c = pc.spacetime.MinkowskiDiamond(2).sprinkle(1000, seed=4962)
    C = np.asarray(c.C)
    rng = np.random.default_rng(4963)
    for x, y in zip(rng.integers(0, 1000, 50).tolist(), rng.integers(0, 1000, 50).tolist()):
        got = c.interval(x, y)
        assert np.array_equal(got, np.flatnonzero(C[x] & C[:, y])) and got.dtype == np.intp

    def best(f):
        t = []
        for _ in range(7):
            s = time.perf_counter()
            for _ in range(50):
                f()
            t.append(time.perf_counter() - s)
        return min(t) / 50

    assert best(lambda: c.interval(100, 900)) < 8 * best(lambda: np.flatnonzero(C[100] & C[:, 900])) + 30e-6


@pytest.mark.timed
def test_norms_of_scaled_diagonal_and_identity_matrices_read_n_values():
    """A norm of a single-precision or half diagonal / identity under a factor wrote
    it out n x n (complex64 3 D at n = 12000: +1.1 GB, 0.9 s); ord 2 / -2 / nuc ran the SVD of
    the n x n matrix (6 s at n = 4000), fro of a half or scaled integer one read n^2 elements."""
    import time

    n = 3000
    v = np.arange(n) % 7 + 1.0
    mats = []
    for dt in ("float32", "complex64", "float16", "int8", "bool", "float64"):
        D = pc.diag(pc.vector(v.astype(dt)))
        mats += [D, pc.identity(n, dtype=dt)]
        if dt != "bool":
            mats += [3 * D, 0.1 * D, 3 * pc.identity(n, dtype=dt)]
    for M in mats:
        d = np.diag(np.asarray(M)).astype(np.complex128)
        for o in (None, "fro", 1, -1, np.inf, -np.inf, 2, -2, "nuc"):
            s = time.perf_counter()
            got = pc.norm(M, o)
            assert time.perf_counter() - s < 0.01, (M, o)
            a = np.abs(d)
            want = {None: np.sqrt(np.sum(a * a)), "fro": np.sqrt(np.sum(a * a)), 2: a.max(), -2: a.min(),
                    "nuc": a.sum()}.get(o, a.max() if o in (1, np.inf) else a.min())
            assert got == pytest.approx(want, rel=1e-6), (M, o)


@pytest.mark.timed
def test_a_diagonal_times_a_vector_reads_x_once():
    """D @ x copied x twice and read d through the accessor: complex128 at
    n = 10^6 16 ms, NumPy's d * x 2.5; an integer one checked each product's range."""
    import time

    def best(f):
        t = []
        for _ in range(7):
            s = time.perf_counter()
            f()
            t.append(time.perf_counter() - s)
        return min(t)

    n = 10**6
    d = (np.arange(n) % 5 + 1) * (1 - 1j)
    x = np.ones(n, np.complex128) * 2j
    D, X = pc.diag(pc.vector(d)), pc.vector(x)
    assert np.array_equal(np.asarray(D @ X), d * x) and np.array_equal(np.asarray(X @ D.conj()), x * np.conj(d))
    assert best(lambda: D @ X) < 4 * best(lambda: d * x) + 0.0005
    # An integer diagonal: each product's range was checked one by one (int32 37 ms, NumPy 0.55);
    # now once from the operands' ranges.
    di = (np.arange(n) % 5).astype(np.int32)
    Di, Xi = pc.diag(pc.vector(di)), pc.vector(np.ones(n, np.int32))
    assert np.array_equal(np.asarray(Di @ Xi), di.astype(np.int32))
    assert best(lambda: Di @ Xi) < 30 * best(lambda: di * np.ones(n, np.int32)) + 0.003


@pytest.mark.timed
def test_a_bool_or_half_diagonal_compared_with_a_scalar_reads_n_values():
    """A bool, float16 or complex32 diagonal compared with a scalar (`D == 1`, a
    diagonal result) was written out as n x n bits and packed again: 125 GB at n = 10^6 (a
    MemoryError), 20000: 50 MB and ~0.1 s."""
    import time

    n = 20000
    d = np.arange(n) % 3
    for D in (pc.diag(pc.vector(d == 1)), pc.diag(pc.vector(d.astype(np.float16))),
              pc.diag(pc.vector(d.astype(np.complex64))).astype("complex_float16")):
        values = np.asarray(D.diagonal())
        for k, want in ((1, values == 1), (0.5, values >= 0.5)):
            s = time.perf_counter()
            r = D == k if k == 1 else D >= k
            assert time.perf_counter() - s < 0.02
            assert type(r).__name__ == "DiagonalMatrix" and np.array_equal(np.asarray(r.diagonal()), want)


@pytest.mark.timed
def test_a_diagonal_of_another_dtype_than_the_vector_multiplies_in_o_n():
    """D @ x and x @ D with a diagonal of another dtype than the result (int64, bool,
    uint8 or float16 times float64, float64 times complex128, complex32 times float64) read n rows
    of n elements: 150-450 ms at n = 16000, NumPy's d * x 0.02."""
    n = 16000
    for dd, xd in ((np.float16, np.float64), (np.int64, np.float64), (bool, np.float64), (np.uint8, np.float64),
                   (np.float64, np.complex128), (np.uint64, np.float32)):
        dv, xv = (np.arange(n) % 3).astype(dd), (np.arange(n) % 7).astype(xd)
        D, X = pc.diag(pc.vector(dv)), pc.vector(xv)
        np.testing.assert_allclose(np.asarray(D @ X), dv * xv)
        np.testing.assert_allclose(np.asarray(X @ D), xv * dv)
        t = time.perf_counter()
        D @ X
        X @ D
        assert time.perf_counter() - t < 0.03, (dd, xd)
    # Half results (float16 D @ float16 x, float16 D.sum(axis)) take the same O(n) route: 47-50 ms.
    hv = (np.arange(n) % 3).astype(np.float16)
    H, Y = pc.diag(pc.vector(hv)), pc.vector(np.ones(n, np.float16))
    np.testing.assert_array_equal(np.asarray(H @ Y), hv)
    np.testing.assert_array_equal(np.asarray(H.sum(axis=0)), hv)
    t = time.perf_counter()
    H @ Y
    H.sum(axis=0)
    assert time.perf_counter() - t < 0.03


@pytest.mark.timed
def test_a_scalar_overflow_raises_before_any_copy():
    """uint64 D * 2 (2^64) and D * D raised OverflowError only after writing the
    diagonal out as n x n values (n = 8000: 0.6-1.2 GB, a third of a second)."""
    U = pc.diag(pc.vector(np.full(8000, 2**63, dtype=np.uint64)))
    for f in (lambda: U * U, lambda: U * 2):
        t = time.perf_counter()
        with pytest.raises(OverflowError):
            f()
        assert time.perf_counter() - t < 0.02


@pytest.mark.timed
def test_a_large_mask_on_a_structured_matrix_reads_it_once():
    """A 2-D bool mask selecting much of a symmetric or triangular matrix gathered
    element by element: 10-14x NumPy (3000 x 3000, every position: 204 ms, NumPy 17). A mask
    selecting at least a 64th of the matrix is read in the access planner's pieces, a band of rows
    at a time, and its points picked from them (points_pieces, Gather.cpp)."""
    rng = np.random.default_rng(1)
    a = rng.standard_normal((3000, 3000))
    s = a + a.T
    S = pc.symmetric(s)
    mask = np.ones(s.shape, bool)

    def best(f):
        f()
        b = 1e9
        for _ in range(3):
            t = time.perf_counter()
            f()
            b = min(b, time.perf_counter() - t)
        return b

    np.testing.assert_array_equal(np.asarray(S[mask]), s[mask])
    assert pc._debug_last_kernel_trace() == "gather_points.pieces"
    assert best(lambda: S[mask]) < 7 * best(lambda: s[mask]) + 0.01


@pytest.mark.timed
def test_top_k_of_an_in_ram_matrix_is_never_much_slower_than_every_eigenpair():
    """k of about n / 20 or more on a stored matrix was 10-90x slower than the full solve (n = 1500,
    k = 400: 7.1 s against 0.56) and ignored Ctrl-C until it ended. Such k now take the dense
    solve; an iterative solve stops at Ctrl-C between its steps."""
    import _thread
    import threading

    X = np.random.default_rng(0).standard_normal((1500, 1500))
    S = pc.matrix(X + X.T)
    t = time.perf_counter()
    pc.eigvalsh(S)
    full = time.perf_counter() - t
    t = time.perf_counter()
    pc.eigvalsh(S, k=400)
    assert time.perf_counter() - t < 3 * full + 0.5
    Y = np.random.default_rng(1).standard_normal((3000, 3000))
    T = pc.matrix(Y + Y.T)
    threading.Timer(0.3, _thread.interrupt_main).start()
    t = time.perf_counter()
    with pytest.raises(KeyboardInterrupt):
        for _ in range(20):
            pc.eigvalsh(T, k=15, tol=1e-12)
    assert time.perf_counter() - t < 2.5


@pytest.mark.timed
def test_loading_a_causal_set_does_not_scan_its_matrix_element_by_element(tmp_path):
    """The maintainer (Windows notes, 2026-12-11): loading a causal set of 100,000 elements took
    67 s (sprinkling it 1.6 s, loading its bare matrix 0.2 s). The causal-set constructor's input
    check (added with pc.causet(C) the same day) read the bit matrix element by element (5 s at
    n = 30,000); a strictly upper bit-packed causal matrix needs no scan (n reads at most, for a
    stored diagonal)."""
    c = pc.causet(pc.spacetime.MinkowskiDiamond(2).sprinkle(30000, seed=2).C.copy(), validate=False)  # stored bits
    t = time.perf_counter()
    assert pc._native._causal_input_check(c.C) == (False, False)
    assert time.perf_counter() - t < 0.05
    path = tmp_path / "c.pycauset"
    pc.save(c, path)
    t = time.perf_counter()
    loaded = pc.load(path, verify=False)
    assert time.perf_counter() - t < 1.0
    assert loaded.n == 30000 and np.array_equal(np.asarray(loaded.C[:40, :40]), np.asarray(c.C[:40, :40]))
    # The check's answers where it matters: a diagonal, a transposed (lower) matrix.
    T = pc.causal_matrix(np.triu(np.ones((5, 5), bool), 1))
    assert pc._native._causal_input_check(T) == (False, False)
    assert pc._native._causal_input_check(T.T)[1]
    with pytest.raises(ValueError, match="below the diagonal"):
        pc.causet(T.T)


@pytest.mark.timed
@requires_lazy  # (eager, C @ C is computed before the Ctrl-C is set: the save alone can be quick)
def test_ctrl_c_stops_a_path_count_product_between_rows(tmp_path):
    """The maintainer (Windows notes, 2026-12-11): Ctrl-C during a save of a lazy C @ C at
    n = 100,000 took 30+ s to act. The path-count kernel split the rows in 256 fixed chunks and
    stopped only between them (a chunk: ~30 s of one thread there); it checks the operation's
    stop flag every row now (core::stop_flag)."""
    import _thread
    import threading

    c = pc.spacetime.MinkowskiDiamond(2).sprinkle(20000, seed=1)
    A = c.C @ c.C  # lazy: computed by the save
    timer = threading.Timer(0.5, _thread.interrupt_main)
    timer.start()
    t = time.perf_counter()
    try:
        with pytest.raises(KeyboardInterrupt):
            pc.save(A, tmp_path / "cc.pycauset")
    finally:
        timer.cancel()
        timer.join()
    assert time.perf_counter() - t < 1.5


@pytest.mark.timed
@requires_lazy  # (eager, C @ C is a plain product before the save: no "computing a lazy result")
def test_the_progress_line_names_the_phase_and_never_goes_back(tmp_path, capsys):
    """The maintainer (Windows notes, 2026-12-11): saving a lazy C @ C showed "saving" while it
    computed the product, the bar jumped (each engine call of the save drew its own 0-100% under
    one name), no estimate showed for a minute without saying why, and after Ctrl-C the bar kept
    ticking below the "stopping" notice. Each phase is named now (core::OperationPhase), the
    fraction never goes back within one, "estimating time left..." stands in until an estimate
    exists, and nothing is drawn after Ctrl-C."""

    native = pc._native
    native._set_progress_after(0.0)
    native._set_watch_from_elements(0.0)
    try:
        # each phase long enough to be drawn (the printer redraws every 0.4 s)
        c = pc.spacetime.MinkowskiDiamond(2).sprinkle(16000, seed=1)
        capsys.readouterr()
        pc.save(c.C @ c.C, tmp_path / "cc.pycauset")
        err = capsys.readouterr().err
        pc.load(tmp_path / "cc.pycauset")
        err_load = capsys.readouterr().err
    finally:
        native._set_progress_after(5.0)
        native._set_watch_from_elements(262144.0)
    lines = [ln for ln in err.split("\r") if ln.startswith("pycauset ")]
    labels = {re.match(r"pycauset (.*?)\s+\[", ln).group(1) for ln in lines}
    # (The writing phase is drawn when it lasts past the printer's 0.4 s redraw; here it is short.)
    assert "save: computing a lazy result" in labels and all(lb.startswith("save: ") for lb in labels), labels
    assert err_load == "" or "checking the checksum" in err_load  # the checksum is off by default: empty
    for label in labels:
        shares = [int(m) for ln in lines if ln.startswith(f"pycauset {label} ")
                  for m in re.findall(r"\]\s+(\d+)%", ln)]
        assert shares == sorted(shares), (label, shares)
    assert all(("left" in ln) or ("unknown" in ln) for ln in lines)  # an estimate, or says why not


@pytest.mark.timed
def test_solve_and_inv_keep_pace_with_numpy_at_large_n():
    """solve and inv ran 3.2x NumPy at n = 9,000 (34 s against 10.5; 1.6x at 6,000): the
    triangular solves after the LU ran in panels of 256 right-hand sides for Ctrl-C, and
    OpenBLAS's right-sided ?trsm divides its work over those rows (27 GFLOP/s against 200 on
    all of them). Now block substitution along the triangle (?gemm updates): 0.8x NumPy, with
    Ctrl-C still seen within about half a second."""
    import time

    n = 5000
    rng = np.random.default_rng(0)
    a = rng.standard_normal((n, n))
    A = pc.matrix(a)
    pc.inv(pc.matrix(a[:500, :500]))  # warm the threads
    t = time.perf_counter()
    X = pc.inv(A)
    ours = time.perf_counter() - t
    t = time.perf_counter()
    ref = np.linalg.inv(a)
    theirs = time.perf_counter() - t
    assert np.abs(np.asarray(X) - ref).max() <= 1e-9 * np.abs(ref).max()
    assert ours < 1.3 * theirs, (ours, theirs)


@pytest.mark.timed
def test_strided_numpy_import_is_one_copy():
    """pc.matrix(A.T) and pc.vector(v[::-1]) copied the array twice: np.ascontiguousarray in
    Python (one thread), then the engine's copy, whose tiled parallel transpose never saw a
    stride. 4.8 ms against NumPy's 4.5 for A.T at n = 1024, 1.2 against 0.6 for v[::-1]
    (10^6); one copy: 0.5 and 0.3 ms."""
    rng = np.random.default_rng(0)
    a = rng.standard_normal((1024, 1024))
    v = rng.standard_normal(10**6)

    def best(f):
        ts = []
        for _ in range(9):
            t = time.perf_counter()
            f()
            ts.append(time.perf_counter() - t)
        return min(ts)

    np.testing.assert_array_equal(to_np(pc.matrix(a.T)), a.T)
    np.testing.assert_array_equal(to_np(pc.vector(v[::-1])), v[::-1])
    assert best(lambda: pc.matrix(a.T)) < 0.5 * best(lambda: np.ascontiguousarray(a.T)) + 0.0005
    assert best(lambda: pc.vector(v[::-1])) < 1.0 * best(lambda: np.array(v[::-1], copy=True)) + 0.0002


@pytest.mark.timed
@requires_lazy  # (eager: C - C.T written out, n^2 bytes)
def test_P3a_the_sweep_plan_is_made_once_per_chart():
    """perf.md P3a: every pass of a 2D product from points redid the chart's binary searches and
    near-cone pair tests (37% of a pass at 10^6). The plan is kept with the chart: later passes
    cost well under the first (n = 3 * 10^5: 205 ms each before; 210 then 85 ms after)."""
    n = 300_000
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=1).C
    P = C - C.T
    X = np.random.default_rng(1).standard_normal((n, 4))
    times, outs = [], []
    for _ in range(4):
        t = time.perf_counter()
        outs.append(np.asarray(pc._native._matrix_block_multiply(P, X)))
        times.append(time.perf_counter() - t)
    for o in outs[1:]:
        np.testing.assert_array_equal(o, outs[0])
    assert min(times[1:]) < 0.7 * times[0], times
