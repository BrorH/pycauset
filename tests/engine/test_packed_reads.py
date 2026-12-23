"""Packed storage read by its stored rows (catalog 566, 571, 598, 601): a principal window of a packed
matrix is copied from its stored rows' first values in its own class, its diagonals are read by
their pages only, and a dense result or a gathered run of rows of the symmetric family reads it by
mirror tiles, in RAM and from a file alike. Values equal NumPy exactly, views included."""

import pycauset as pc  # before NumPy

import numpy as np
import pytest

native = pc._native


def _packed(kind, n, dtype, file):
    rng = np.random.default_rng(11)
    a = rng.integers(-9, 9, (n, n)).astype(dtype)
    if np.iscomplexobj(a):
        a = (a + 1j * rng.integers(-9, 9, (n, n))).astype(dtype)
    previous = native._set_thread_placement(1 if file else 0)
    try:
        if kind == "symmetric":
            ref = a + a.T
            return pc.symmetric(ref), ref
        if kind == "antisymmetric":
            ref = a - a.T
            return pc.antisymmetric(ref), ref
        if kind == "hermitian":
            ref = a + a.conj().T
            return pc.hermitian(ref), ref
        ref = np.triu(a)
        return pc.triu(pc.matrix(a)), ref
    finally:
        native._set_thread_placement(previous)


CASES = [("symmetric", np.float64), ("symmetric", np.float32), ("antisymmetric", np.float64),
         ("hermitian", np.complex128), ("hermitian", np.complex64), ("triangular", np.float64)]


@pytest.mark.parametrize("file", [False, True], ids=["ram", "file"])
@pytest.mark.parametrize("kind,dtype", CASES + [("symmetric", np.uint16), ("triangular", np.int32)])
def test_principal_windows_of_packed_storage_keep_the_class(kind, dtype, file):
    n = 301
    M, ref = _packed(kind, n, dtype, file)
    views = [(M, ref), (M * 2.5, ref * 2.5)]
    if kind != "triangular":  # a transposed triangle is not packed as a window (a lower one)
        views += [(M.T, ref.T)]
    if np.iscomplexobj(ref):
        views += [(M.conj(), ref.conj())]
    for V, r in views:
        for sl in (slice(0, n // 2), slice(n // 3, n), slice(5, n - 7), slice(n - 1, n)):
            W = V[sl, sl]
            assert native._debug_last_kernel_trace() == "gather.packed_principal_window"
            assert type(W) is type(M)
            np.testing.assert_array_equal(np.asarray(W), r[sl, sl])


@pytest.mark.parametrize("file", [False, True], ids=["ram", "file"])
@pytest.mark.parametrize("kind,dtype", CASES + [("symmetric", np.uint16)])
def test_diagonals_of_packed_storage(kind, dtype, file):
    n = 2600  # past one chunk of runs (1,024) asked for ahead
    M, ref = _packed(kind, n, dtype, file)
    for V, r in ((M, ref), (M * 2.5, ref * 2.5), (M.T, ref.T)):
        assert np.asarray(pc.trace(V)) == np.trace(r)
        for k in (0, 1, -3, n - 2):
            np.testing.assert_array_equal(np.asarray(pc.diagonal(V, k)), np.diagonal(r, k))


WINDOWS = [(slice(None), slice(0, 200)), (slice(200, None), slice(None)), (slice(37, 351), slice(90, 400)),
           (slice(0, 180), slice(220, 400)), (slice(220, 400), slice(0, 180)), (slice(3, 395), slice(2, 398))]


@pytest.mark.parametrize("file", [False, True], ids=["ram", "file"])
@pytest.mark.parametrize("kind,dtype", CASES)
def test_a_window_of_packed_storage_times_a_vector_reads_it_where_it_is_used(kind, dtype, file):
    # S[R, C] @ x by the packed kernel over the stored rows the window reaches: NumPy's values, no
    # term outside the window (a stored inf there, times x's zero, would be nan).
    n = 400
    M, ref = _packed(kind, n, dtype, file)
    if kind != "triangular":
        M[399, 398] = np.inf
        ref[399, 398] = np.inf
        mirror = {"hermitian": np.conj(ref[399, 398]), "antisymmetric": -np.inf}
        ref[398, 399] = mirror.get(kind, np.inf)
    rng = np.random.default_rng(3)
    views = [(M, ref)] + ([(M.T, ref.T)] if kind != "hermitian" else [])
    for V, r in views:
        for rs, cs in WINDOWS:
            W, w = V[rs, cs], r[rs, cs]
            x = rng.integers(-5, 5, w.shape[1]).astype(dtype)
            got = np.asarray(W @ pc.vector(x))
            # (Smaller windows are gathered; so is a view with a factor, the antisymmetric M.T.)
            if np.isfinite(w).all() and w.size >= 1 << 16 and (V is M or kind != "antisymmetric"):
                assert native._debug_last_kernel_trace() == "cpu.matvec.packed_window"
            with np.errstate(all="ignore"):
                np.testing.assert_allclose(got, w @ x, rtol=1e-5 if dtype in (np.float32, np.complex64) else 1e-12)
            xl = rng.integers(-5, 5, w.shape[0]).astype(dtype)
            with np.errstate(all="ignore"):
                np.testing.assert_allclose(np.asarray(pc.vector(xl) @ W), xl @ w,
                                           rtol=1e-5 if dtype in (np.float32, np.complex64) else 1e-12)
            np.testing.assert_array_equal(np.asarray(W), w)  # realized: the same values


@pytest.mark.parametrize("file", [False, True], ids=["ram", "file"])
@pytest.mark.parametrize("kind,dtype", [c for c in CASES if c[0] != "triangular"] + [("symmetric", np.int8),
                                                                                       ("symmetric", np.float16)])
def test_a_dense_result_of_the_symmetric_family_reads_it_by_mirror_tiles(kind, dtype, file):
    # Catalog 598: the symmetric family's whole rows gather their lower part down its stored
    # columns (a page of every stored row per tile of rows: where(S > 1, S, 0) or T + S of a 4.2 GB
    # file past the memory read it 35 times). Under a dense result it is read by square blocks, a
    # band of rows at a time, every block's runs asked for first: blocks above, across and below
    # the diagonal (n = 1,300: three bands of 512), each view.
    n = 1300
    M, ref = _packed(kind, n, dtype, file)
    rng = np.random.default_rng(5)
    d = rng.integers(-9, 9, (n, n)).astype(dtype)
    D = pc.matrix(d)
    views = [(M, ref), (M.T, ref.T), (M * 2, ref * 2)]
    if np.iscomplexobj(ref):
        views += [(M.conj(), ref.conj())]
    for V, r in views:
        np.testing.assert_array_equal(np.asarray(V + D), r + d)
        np.testing.assert_array_equal(np.asarray(D.T - V), d.T - r)
        cond = (pc.real(V) if np.iscomplexobj(ref) else V) > 2
        want = np.where((r.real if np.iscomplexobj(r) else r) > 2, r, 0)
        np.testing.assert_array_equal(np.asarray(pc.where(cond, V, 0)), want)


@pytest.mark.parametrize("file", [False, True], ids=["ram", "file"])
@pytest.mark.parametrize("kind,dtype", CASES + [("symmetric", np.int8), ("symmetric", np.float16)])
def test_runs_of_rows_of_the_symmetric_family_are_gathered_by_mirror_tiles(kind, dtype, file):
    # Catalog 601: a gather (flip, a reversed or stepped-by-one slice, a window that is not
    # principal) of the symmetric family read each selected row whole, its lower part a value of
    # every stored row (flip(S) of a 4.2 GB file past the memory read 481 GB and had not finished
    # in 600 s; a reversed row is a run of one). Runs of rows and columns, either way, are read in
    # the access planner's pieces: above, across and below the diagonal (n = 1,300), each view, a
    # transposed dense matrix and a triangle's transpose too.
    n = 1300
    M, ref = _packed(kind, n, dtype, file)
    d = np.random.default_rng(3).integers(-9, 9, (n, 700)).astype(dtype)
    views = [(M, ref), (M.T, ref.T), (M * 2, ref * 2), (pc.matrix(d).T, d.T)]
    if np.iscomplexobj(ref):
        views += [(M.conj(), ref.conj())]
    for k, (V, r) in enumerate(views):
        F = pc.flip(V)
        # (A triangle's own rows are its stored rows; its transpose and a transposed dense matrix
        # are read in the planner's pieces.)
        assert native._debug_last_kernel_trace() == ("gather_rows" if kind == "triangular" and k in (0, 2)
                                                     else "gather_rows.pieces")
        np.testing.assert_array_equal(np.asarray(F), np.flip(r))
        np.testing.assert_array_equal(np.asarray(pc.flipud(V)), np.flipud(r))
        np.testing.assert_array_equal(np.asarray(pc.fliplr(V)), np.fliplr(r))
        np.testing.assert_array_equal(np.asarray(V[::-1, 3:600]), r[::-1, 3:600])
        np.testing.assert_array_equal(np.asarray(V[100:1250, 7:650]), r[100:1250, 7:650])


@pytest.mark.parametrize("file", [False, True], ids=["ram", "file"])
@pytest.mark.parametrize("kind,dtype", [c for c in CASES if c[0] != "triangular"] + [("symmetric", np.float16)])
def test_rows_and_columns_of_the_symmetric_family_in_any_order_are_gathered_by_mirror_tiles(kind, dtype, file):
    # Catalog 602: rows in any other order (a permutation, random rows, repeats) were read alone,
    # each a value of every stored row (S[p] of a 4.2 GB file past the memory: a freeze). They are
    # taken sorted, in bands of rows read in the planner's pieces (a gap wider than a page of values
    # in a file, a cache line in memory, ends a band); columns in any order too, and S[:, p] reads
    # whole rows.
    n = 1300
    M, ref = _packed(kind, n, dtype, file)
    rng = np.random.default_rng(4)
    sels = [rng.permutation(n), rng.integers(0, n, 2 * n), np.sort(rng.choice(n, 90, replace=False)),
            np.array([n - 1, 0, 700, 700, 5]), np.arange(0, n, 37)[::-1]]
    for V, r in [(M, ref), (M.T, ref.T), (M * 2, ref * 2)]:
        for p in sels:
            np.testing.assert_array_equal(np.asarray(V[p]), r[p])
            assert native._debug_last_kernel_trace() == "gather_rows.pieces"
            np.testing.assert_array_equal(np.asarray(V[:, p]), r[:, p])
            np.testing.assert_array_equal(np.asarray(V[p][:, p[:50]]), r[p][:, p[:50]])


@pytest.mark.parametrize("file", [False, True], ids=["ram", "file"])
def test_rows_of_a_bool_symmetric_matrix_in_any_order_are_gathered_by_tiles(file):
    # Catalog 602 for bool: rows in any other order than a run were read element by element, a
    # byte of every stored row per selected row. They are read in the planner's pieces, taken
    # sorted, with columns in any order, either way along a run, or all.
    n = 1300
    rng = np.random.default_rng(14)
    a = rng.random((n, n)) > 0.5
    ref = a | a.T
    previous = native._set_thread_placement(1 if file else 0)
    try:
        B = pc.symmetric(ref)
    finally:
        native._set_thread_placement(previous)
    for p in [rng.permutation(n), rng.integers(0, n, 2 * n), np.sort(rng.choice(n, 90, replace=False)),
              np.array([n - 1, 0, 700, 700, 5])]:
        for c in [slice(None), slice(None, None, -1), slice(3, 1250)]:
            np.testing.assert_array_equal(np.asarray(B[p, c]), ref[p, c])
            if len(p) * 16 < n:  # (a sixteenth or more with a run of columns: the whole copy)
                assert native._debug_last_kernel_trace() == "bit_words.pieces"
        np.testing.assert_array_equal(np.asarray(B[p][:, p]), ref[p][:, p])


@pytest.mark.parametrize("file", [False, True], ids=["ram", "file"])
def test_runs_of_rows_of_a_bool_symmetric_matrix_are_gathered_by_tiles(file):
    # Catalog 601 for bool: flip(B) of a 4.2 GB bool symmetric file past the memory read 366 GB
    # in 600 s, element by element (a byte of every stored row per selected row). Runs of rows
    # and columns, either way, are read whole once (a sixteenth or more of the matrix: its stored
    # rows in order, the mirror in the result's bits) or in the planner's pieces, as every dtype's.
    n = 1300
    rng = np.random.default_rng(13)
    a = rng.random((n, n)) > 0.6
    ref = a | a.T
    previous = native._set_thread_placement(1 if file else 0)
    try:
        B = pc.symmetric(ref)
    finally:
        native._set_thread_placement(previous)
    for got, want in ((pc.flip(B), np.flip(ref)), (pc.fliplr(B), np.fliplr(ref)), (B[::-1, ::-1], ref[::-1, ::-1]),
                      (B[100:1250, 7:650], ref[100:1250, 7:650]), (B[1200:30:-1, 600:3:-1], ref[1200:30:-1, 600:3:-1])):
        np.testing.assert_array_equal(np.asarray(got), want)
    pc.flip(B)
    assert native._debug_last_kernel_trace() == "bit_words.symmetric"
    B[1200:1100:-1, 600:3:-1]
    assert native._debug_last_kernel_trace() == "bit_words.pieces"


@pytest.mark.parametrize("file", [False, True], ids=["ram", "file"])
@pytest.mark.parametrize("strict", [False, True], ids=["diag", "strict"])
def test_bit_triangles_and_their_transposes_read_zeros_not_mirrors(strict, file):
    # A bit triangle's unstored half is structural zeros (its layout is `zeros`, never the symmetric
    # family's folded one: tests/test_access_layout.cpp), its transpose a lower triangle.
    n = 203
    t = np.triu(np.random.default_rng(3).random((n, n)) < 0.4, 1 if strict else 0)
    previous = native._set_thread_placement(1 if file else 0)
    try:
        C = native._pack_as(pc.matrix(t, dtype="bool"), "triangular", not strict)
    finally:
        native._set_thread_placement(previous)
    x = np.arange(n) % 7 - 3
    for M, m in ((C, t), (C.T, t.T)):
        np.testing.assert_array_equal(np.asarray(M), m)
        for sl in (slice(0, n // 2), slice(n // 3, n), slice(5, n - 7)):
            np.testing.assert_array_equal(np.asarray(M[sl, 2:n - 1]), m[sl, 2:n - 1])
        np.testing.assert_array_equal(np.asarray(M.sum(axis=0)), m.sum(axis=0))
        np.testing.assert_array_equal(np.asarray(M.sum(axis=1)), m.sum(axis=1))
        np.testing.assert_array_equal(np.asarray(M @ pc.vector(x)), m.astype(np.int64) @ x)
        np.testing.assert_array_equal(np.asarray(M + pc.matrix(m.T.astype(np.int32))), m + m.T.astype(np.int32))
