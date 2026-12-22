"""Index results (math/Gather.hpp index_positions): nonzero, argwhere, flatnonzero, where(c) and
A[mask] for masks of any class, against NumPy; empty results, vectors, views, file-backed results."""
import pycauset as pc

import numpy as np
import pytest


def to_np(x):
    return np.asarray(pc.to_numpy(x))


def check_all(m, ref):
    for got, want in zip(pc.nonzero(m), np.nonzero(ref)):
        assert str(got.dtype) == "int64"
        np.testing.assert_array_equal(to_np(got), want)
    assert len(pc.nonzero(m)) == ref.ndim
    np.testing.assert_array_equal(to_np(pc.argwhere(m)), np.argwhere(ref))
    np.testing.assert_array_equal(to_np(pc.flatnonzero(m)), np.flatnonzero(ref))
    for got, want in zip(pc.where(m), np.where(ref)):
        np.testing.assert_array_equal(to_np(got), want)


def test_classes_views_and_dtypes():
    rng = np.random.default_rng(1)
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(300, seed=3).C
    c = to_np(C)
    cases = [C, C.T, C[5:200, 17:290], C.T[3:100, 0:250], C + C.T, C - C.T, 2 * C, C * 0.5]
    a = rng.integers(-2, 3, size=(130, 70))
    for dt in ("int8", "uint16", "int64", "float16", "float32", "complex64", "complex128"):
        cases.append(pc.matrix(a, dtype=dt))
    cases += [pc.matrix(a.astype(float)).T * 2.5, pc.symmetric(np.triu(a[:70]) + np.triu(a[:70], 1).T),
              pc.diag(pc.vector([0.0, 1.0, 0.0, -3.0])), pc.identity(5), pc.matrix(a) > 0, (pc.matrix(a) > 0).T]
    for m in cases:
        check_all(m, to_np(m))
    assert len(pc.nonzero(C)[0]) == pc.sum(C) == int(c.sum())


def test_special_values():
    x = np.array([[0.0, -0.0, np.nan], [np.inf, 0.0, 1e-300]])
    check_all(pc.matrix(x), x)
    z = np.array([[0, 1j, 0], [1 + 0j, 0, 0]])
    check_all(pc.matrix(z), z)


def test_empty_and_vectors():
    for shape in ((0, 0), (0, 4), (4, 0), (3, 3)):
        check_all(pc.zeros(shape), np.zeros(shape))
    assert pc.argwhere(pc.zeros((3, 3))).shape == (0, 2)
    v = pc.vector([0, 5, 0, 7, 0])
    check_all(v, np.array([0, 5, 0, 7, 0]))
    assert pc.argwhere(v).shape == (2, 1)
    # A (1, n) row: two index vectors (v.T is v, one).
    assert len(pc.nonzero(v.T)) == 1
    r, c = pc.nonzero(v.reshape(1, -1))
    np.testing.assert_array_equal(to_np(r), [0, 0])
    np.testing.assert_array_equal(to_np(c), [1, 3])
    np.testing.assert_array_equal(to_np(v.nonzero()[0]), [1, 3])
    check_all(pc.vector(np.zeros(0)), np.zeros(0))


def test_where_forms():
    m = pc.matrix([[0, 1], [2, 0]])
    np.testing.assert_array_equal(to_np(pc.where(m, 1, 2)), [[2, 1], [1, 2]])  # the three-argument form
    with pytest.raises(ValueError):
        pc.where(m, 1)
    check_all(np.array([[0, 3], [0, 0]]), np.array([[0, 3], [0, 0]]))  # array-likes are imported


def test_masks_of_any_class():
    rng = np.random.default_rng(4)
    a = rng.standard_normal((90, 90))
    m = pc.matrix(a)
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(90, seed=2).C
    masks = [C, C.T, (C + C.T) > 0, pc.symmetric(np.ones((90, 90))) > 0.5, pc.identity(90) > 0,
             pc.matrix(a > 0).T]
    for mask in masks:
        want = to_np(mask).astype(bool)
        np.testing.assert_array_equal(to_np(m[mask]), a[want])
        s = pc.symmetric(np.triu(a) + np.triu(a, 1).T)
        np.testing.assert_array_equal(to_np(s[mask]), to_np(s)[want])
        x = pc.matrix(a)
        x[mask] = 0.0
        w = a.copy()
        w[want] = 0.0
        np.testing.assert_array_equal(to_np(x), w)
    # a mask sharing the target's storage
    b = pc.matrix(a > 0)
    b[b] = False
    assert not to_np(b).any()
    # a PyCauset bool vector selects too, read where it is
    v = pc.vector(np.arange(10.0))
    np.testing.assert_array_equal(to_np(v[v > 4]), np.arange(5.0, 10.0))
    np.testing.assert_array_equal(to_np(m[pc.vector(a[:, 0] > 0), :]), a[a[:, 0] > 0, :])
    with pytest.raises(IndexError):
        _ = v[pc.vector(np.ones(3, dtype=bool))]
    # a diagonal target, few positions: each touched row read once (no element reads)
    d = pc.diag(pc.vector(np.arange(1.0, 9.0)))
    pc._native._debug_kernel_log_start()
    got = d[d > 3]
    assert "gather_rows_points" in pc._native._debug_kernel_log_stop()
    np.testing.assert_array_equal(to_np(got), np.arange(4.0, 9.0))


def test_tool_routes():
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(200, seed=1).C
    for m, kernel in ((C, "index.bit_triangle"), (C.T, "index.bit_words"),
                      (pc.matrix(np.eye(4)) > 0, "index.dense_bits"), (pc.matrix(np.eye(4)), "index.nonzero_rows")):
        pc._native._debug_kernel_log_start()
        pc.nonzero(m)
        assert kernel in pc._native._debug_kernel_log_stop(), kernel


def test_band_by_band():
    """Operands longer than one band (32 MiB of bit words) are read a band at a time, the two
    passes alike: a transposed bit matrix (values::bit_words) and a non-bool one (!= 0)."""
    n = 1 << 20
    b = pc.zeros((40, n), dtype="bool")
    pos = [(0, 3), (7, 419430), (39, 419431), (12, 900000), (5, n - 1)]
    for i, j in pos:
        b[i, j] = True
    want = sorted((j, i) for i, j in pos)
    r, c = pc.nonzero(b.T)  # 2^20 rows of 1 word: 419,430 rows a band
    assert list(zip(to_np(r).tolist(), to_np(c).tolist())) == want
    x = pc.zeros((5_000_000, 1), dtype="int8")
    for k in (0, 4_194_303, 4_194_304, 4_999_999):
        x[k, 0] = 3
    np.testing.assert_array_equal(to_np(pc.flatnonzero(x)), [0, 4_194_303, 4_194_304, 4_999_999])


def test_file_backed_results():
    threshold = pc._native._set_thread_placement(-1)
    try:
        pc._native._set_thread_placement(1024)
        live = set(pc._native._live_temp_files())
        C = pc.spacetime.MinkowskiDiamond(2).sprinkle(400, seed=5).C
        rows, cols = pc.nonzero(C)
        aw = pc.argwhere(C)
        new = set(pc._native._live_temp_files()) - live
        assert new, "a result above the threshold is file-backed"
        c = to_np(C)
        np.testing.assert_array_equal(to_np(rows), np.nonzero(c)[0])
        np.testing.assert_array_equal(to_np(cols), np.nonzero(c)[1])
        np.testing.assert_array_equal(to_np(aw), np.argwhere(c))
    finally:
        pc._native._set_thread_placement(threshold)


def test_count_matches_sum():
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(1000, seed=7).C
    assert pc._native._index_positions(C, "count") == pc.sum(C)
