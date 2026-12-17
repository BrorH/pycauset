"""Block-matrix regressions."""
from __future__ import annotations

import warnings

import pycauset as pc
from pycauset._internal.blockmatrix import BlockMatrix

import numpy as np
import pytest

from tests.conftest import to_np


def _grid(a):
    return pc.matrix([[pc.matrix(a)]])


def test_3_10_C1_block_results_feed_other_block_ops():
    """Review 3.10 C-1: ThunkBlock had no operators: (L @ R) @ R, (L + R) + R raised TypeError."""

    a = np.array([[1.0, 2.0], [3.0, 4.0]])
    b = np.array([[0.5, -1.0], [2.0, 1.0]])
    L, R = _grid(a), _grid(b)
    cases = [
        (lambda: (L @ R) @ R, a @ b @ b), (lambda: L @ (R @ R), a @ (b @ b)),
        (lambda: (L + R) + R, a + b + b), (lambda: (L @ R) + R, a @ b + b),
        (lambda: pc.matmul(L @ R, R), a @ b @ b),
    ]
    for f, want in cases:
        np.testing.assert_allclose(np.asarray(f()), want)
    x = L @ R
    np.asarray(x)  # evaluated before reuse
    np.testing.assert_allclose(np.asarray(x @ R), a @ b @ b)


def test_3_10_C1_writes_two_operations_down_do_not_reach_a_result():
    """Value semantics through a chain: the inner result is a snapshot, so the outer one is too."""
    a = pc.matrix(np.eye(2))
    L = pc.matrix([[a]])
    y = (L @ L) @ L
    z = (L @ L) @ L
    np.asarray(y)  # one evaluated before the write, one not
    a[0, 0] = 5.0
    np.testing.assert_array_equal(np.asarray(y), np.eye(2))
    np.testing.assert_array_equal(np.asarray(z), np.eye(2))


def test_3_10_C7_numpy_operands_use_the_block_operators():
    """Review 3.10 C-7: ndarray @ bm computed in NumPy; pc.add(bm, bm) densified."""

    a = np.arange(4.0).reshape(2, 2)
    L = _grid(a)
    for got, want in ((np.ones((2, 2)) @ L, np.ones((2, 2)) @ a), (np.ones((2, 2)) + L, 1 + a),
                      (pc.add(L, L), a + a), (pc.multiply(L, L), a * a)):
        assert isinstance(got, BlockMatrix), type(got)
        np.testing.assert_allclose(np.asarray(got), want)


@pytest.mark.parametrize("op", ["add", "sub", "mul", "div"])
def test_3_10_C2_elementwise_with_different_partitions(op):
    """Review 3.10 C-2: grids with different partitions failed in 7 of 8 cases; R + L gave Python
    tiles that exported as an object array."""
    f = {"add": lambda x, y: x + y, "sub": lambda x, y: x - y, "mul": lambda x, y: x * y,
         "div": lambda x, y: x / y}[op]
    a = np.arange(1.0, 17.0).reshape(4, 4)
    c = np.full((4, 4), 2.0)
    A, C = pc.matrix(a), pc.matrix(c)
    L = pc.matrix([[A[:, :2], A[:, 2:]]])
    R = pc.matrix([[C]])
    for got, want in ((f(L, R), f(a, c)), (f(R, L), f(c, a))):
        arr = np.asarray(got)
        assert arr.dtype == np.float64 and arr.shape == (4, 4)
        np.testing.assert_allclose(arr, want)


@pytest.mark.parametrize("leaf", ["dense", "diagonal", "identity", "symmetric", "causal"])
def test_3_10_C3_refined_matmul_stays_in_the_engine(leaf):
    """Review 3.10 C-3: each cut tile of a refined product was exported to NumPy and imported
    again (export ceiling, RAM), and cut structured leaves raised NotImplementedError."""
    from pycauset._internal import export_guard

    n = 4
    x = np.arange(1.0, 1.0 + n * n).reshape(n, n)
    leaves = {
        "dense": (lambda: pc.matrix(x), x),
        "diagonal": (lambda: pc.diag(np.array([1.0, 2.0, 3.0, 4.0])), np.diag([1.0, 2.0, 3.0, 4.0])),
        "identity": (lambda: pc.IdentityMatrix(n), np.eye(n)),
        "symmetric": (lambda: pc.symmetric(x + x.T), x + x.T),
        "causal": (lambda: pc.causal_matrix(np.triu(np.ones((n, n), bool), 1)), np.triu(np.ones((n, n)), 1)),
    }
    make, ref = leaves[leaf]
    G = pc.matrix([[make()]])
    X = pc.matrix(x)
    split = pc.matrix([[X[:2, :]], [X[2:, :]]])
    before = export_guard.export_count
    got = G @ split
    out = np.asarray(got)
    assert export_guard.export_count - before <= 1  # the final np.asarray only
    np.testing.assert_allclose(out, ref @ x)


def test_3_10_C4_block_results_use_the_grids_dtype():
    """Review 3.10 C-4: tiles promoted on their own, so an int8 tile wrapped (-56) where NumPy on
    the assembled matrices gives 200, and an int8 product overflowed where the grid is float32."""
    a8 = pc.matrix(np.full((2, 2), 100, np.int8))
    f32 = pc.matrix(np.ones((2, 2), np.float32))
    L = pc.matrix([[a8, f32]])
    assert L.dtype == "float32"
    np.testing.assert_array_equal(np.asarray(L + L), np.asarray(L) + np.asarray(L))
    G = pc.matrix([[f32, a8]]) @ pc.matrix([[f32], [a8]])
    assert G.dtype == "float32"
    np.testing.assert_allclose(np.asarray(G), np.full((2, 2), 20002.0))
    c = pc.matrix(np.ones((2, 2), np.complex128))
    Z = pc.matrix([[c, f32]])
    assert Z.dtype == "complex_float32"  # the engine's rule (narrowest float precision)
    assert np.asarray(Z + Z).dtype == np.complex64
    b = pc.matrix(np.ones((2, 2), bool))
    i = pc.matrix(np.full((2, 2), 3, np.int16))
    B = pc.matrix([[b, i]])
    np.testing.assert_array_equal(np.asarray(B * B), np.asarray(B) * np.asarray(B))


def test_3_10_C6_block_exports_go_through_the_one_guard():
    """allow_huge did not reach thunk tiles, thunk tiles were not counted against the ceiling,
    and copy=False returned a copy (NumPy 2's protocol raises)."""
    from pycauset._internal import export_guard
    from pycauset._internal.blockmatrix import BlockMatrix

    a = pc.matrix(np.ones((4, 4)))
    b = pc.matrix(np.full((4, 4), 2.0))
    product = BlockMatrix([[a, a]]) @ BlockMatrix([[b], [b]])  # one 4 x 4 thunk tile: 128 bytes
    grid = BlockMatrix([[a, b]])  # 256 bytes
    old = export_guard.get_max_bytes()
    try:
        export_guard.set_max_bytes(100)
        for obj in (product, grid, product.get_block(0, 0)):
            with pytest.raises(MemoryError, match="ceiling"):
                np.asarray(obj)
            assert pc.to_numpy(obj, allow_huge=True).shape == obj.shape
        np.testing.assert_array_equal(pc.to_numpy(product, allow_huge=True), np.full((4, 4), 16.0))
        export_guard.set_max_bytes(200)
        with pytest.raises(MemoryError, match="ceiling"):
            np.asarray(BlockMatrix([[product, product]]))  # two 128-byte thunk tiles
    finally:
        export_guard.set_max_bytes(old)
    for obj in (product, grid, product.get_block(0, 0)):
        with pytest.raises(ValueError, match="copy"):
            np.asarray(obj, copy=False)
    np.testing.assert_array_equal(
        np.asarray(grid, dtype=np.float32), np.hstack([np.ones((4, 4)), np.full((4, 4), 2.0)])
    )


def test_3_10_C8_scalars_negation_transposes_slices_and_indices():
    """bm * 2, -bm, bm.T, bm[0:2, 0:2], bm[-1, -1] and np.int64 indices raised."""
    a = np.arange(16.0).reshape(4, 4)
    bm = BlockMatrix([[pc.matrix(a[:2, :2]), pc.matrix(a[:2, 2:])], [pc.matrix(a[2:, :2]), pc.matrix(a[2:, 2:])]])
    for got, ref in ((bm * 2, a * 2), (2 * bm, 2 * a), (bm + 1, a + 1), (1 - bm, 1 - a), (bm / 2, a / 2),
                     (-bm, -a), (bm.T, a.T), (bm.H, a.T), (bm.conj(), a), (bm[1:3, 0:3], a[1:3, 0:3]),
                     ((bm * 2) @ bm.T, (a * 2) @ a.T)):
        assert isinstance(got, BlockMatrix) and got.shape == ref.shape
        np.testing.assert_allclose(np.asarray(got), ref)
    assert bm[-1, -1] == a[-1, -1] and bm[np.int64(1), 0] == a[1, 0]
    assert bm.refine_partitions(row_partitions=[0, np.int64(1), 2, 4]).row_partitions == [0, 1, 2, 4]
    i8 = BlockMatrix([[pc.matrix(np.arange(4, dtype=np.int8).reshape(2, 2))]])
    assert (i8 * 2).dtype == "int8" and (i8 + 1.5).dtype == "float64"  # the engine's scalar rules
    with pytest.raises(TypeError, match="vector"):
        bm @ pc.vector([1.0, 2.0, 3.0, 4.0])
    with pytest.raises(TypeError):
        bm[0:4:2, 0:4]
    # A cut tile of a structured leaf is the engine's slice of just the tile.
    D = pc.diag([1.0, 2.0, 3.0, 4.0])
    g = BlockMatrix([[D]]).refine_partitions(row_partitions=[0, 1, 4], col_partitions=[0, 3, 4])
    np.testing.assert_allclose(np.asarray(g + g), 2 * np.diag([1.0, 2.0, 3.0, 4.0]))


def test_3_10_C5_nested_and_flat_grids_snapshot_their_leaves_alike():
    """A nested grid's leaves and a cut tile of one are snapshots as a flat grid's are (a nested
    product computed with a value written after creation while the flat one raised)."""
    b = pc.matrix(np.eye(2))
    for wrap in (lambda x: x, lambda x: BlockMatrix([[x]])):
        a = pc.matrix(np.ones((2, 2)))
        out = BlockMatrix([[wrap(a)]]) @ BlockMatrix([[b]])
        a[0, 0] = 100.0
        assert out[0, 0] == 1.0
    a = pc.matrix(np.ones((4, 4)))
    g = BlockMatrix([[BlockMatrix([[a]])]]).refine_partitions(row_partitions=[0, 2, 4], col_partitions=[0, 4])
    out = g * 2
    a[3, 3] = 5.0
    assert out[3, 3] == 2.0


def test_3_10_C9_every_grid_saves_and_loads(tmp_path):
    """Views of nested grids and of thunks, ndarray leaves and complex_float16 views could not be
    saved (np.empty with dtype 'mixed' / 'thunk'; 'not a PyCauset matrix')."""
    a, b = pc.matrix(np.arange(16.0).reshape(4, 4)), pc.matrix(np.eye(4))
    grids = [
        BlockMatrix([[BlockMatrix([[a]])]]).refine_partitions(row_partitions=[0, 1, 4], col_partitions=[0, 4]),
        BlockMatrix([[(BlockMatrix([[a]]) @ BlockMatrix([[b]])).get_block(0, 0)]]).refine_partitions(
            row_partitions=[0, 2, 4], col_partitions=[0, 4]
        ),
        BlockMatrix([[np.arange(4.0).reshape(2, 2)]]),
        BlockMatrix(
            [[pc.diag([1.0, 2, 3, 4]), pc.causal_matrix(np.triu(np.ones((4, 4), bool), 1))]]
        ).refine_partitions(row_partitions=[0, 2, 4], col_partitions=[0, 2, 4, 6, 8]),
        BlockMatrix([[pc.matrix(np.array([[1 + 1j, 2], [3, 4j]]), dtype="complex_float16")]]).refine_partitions(
            row_partitions=[0, 1, 2], col_partitions=[0, 2]
        ),
    ]
    for k, g in enumerate(grids):
        p = tmp_path / f"g{k}.pycauset"
        pc.save(g, p)
        h = pc.load(p)
        assert isinstance(h, BlockMatrix) and h.dtype == g.dtype
        np.testing.assert_allclose(np.asarray(h), np.asarray(g))


def test_3_10_C8_comparisons_are_element_wise():
    """Review 3.10 C-8: `bm == bm` was Python identity (True) and `<` raised; NumPy compares
    element by element. Grids with different partitions and dtypes, and scalars."""
    a = pc.matrix(np.array([[1.0, 2.0], [3.0, 4.0]]))
    b = pc.matrix(np.array([[4, 3], [2, 1]], dtype=np.int32))
    left = BlockMatrix([[a, b], [b, a]])
    right = BlockMatrix([[pc.matrix(np.full((4, 1), 2.5)), pc.matrix(np.arange(12).reshape(4, 3) % 4, dtype="int32")]])
    L, R = pc.to_numpy(left, allow_huge=True), pc.to_numpy(right, allow_huge=True)
    for name, op in (("==", lambda x, y: x == y), ("!=", lambda x, y: x != y), ("<", lambda x, y: x < y),
                     ("<=", lambda x, y: x <= y), (">", lambda x, y: x > y), (">=", lambda x, y: x >= y)):
        r = op(left, right)
        assert isinstance(r, BlockMatrix) and r.dtype == "bool", name
        np.testing.assert_array_equal(pc.to_numpy(r, allow_huge=True), op(L, R), err_msg=name)
        np.testing.assert_array_equal(pc.to_numpy(op(left, 2), allow_huge=True), op(L, 2), err_msg=name)
    np.testing.assert_array_equal(pc.to_numpy(left == left.T, allow_huge=True), L == L.T)
    with pytest.raises(TypeError):
        hash(left)
    with pytest.raises(ValueError, match="ambiguous"):
        bool(left)


@pytest.mark.parametrize("dt", ["bool", "int8", "uint64", "float16", "float64", "complex_float16", "complex128"])
def test_grid_selections_read_rows_in_bulk(dt):
    # A grid selection (slices with steps, or a slice with an index array) was read
    # element by element through the accessor (C[::2, ::2] of a 4000 causal matrix: 60 ms); now
    # each selected row once through the typed reader (views applied), its columns written
    # straight into the result. Against NumPy, every class the atlas builds, views included.
    from tests.atlas import atlas as A

    old = A.N
    try:
        A.N = 70
        for st in ("dense", "triangular", "causal", "symmetric", "antisymmetric", "diagonal", "identity"):
            try:
                X = A.build(st, dt, A.reference(st, dt, 5), 5)
            except A.Unavailable:  # (not every class has every dtype)
                continue
            for V in (X, X.T) + ((X * 2,) if dt != "bool" else ()):
                v = np.asarray(V)
                for key in ((slice(None, None, 2), slice(1, None, 3)), (slice(3, 68), slice(None, None, -2)),
                            (slice(0, 70, 5), [3, 1, 4, 1, 59])):
                    got = np.asarray(V[key])
                    want = v[key]
                    assert got.shape == want.shape and np.array_equal(got, want, equal_nan=True), (st, key)
    finally:
        A.N = old


def test_a_grid_of_numpy_arrays_is_refused_in_words():
    # pc.matrix of a grid of 2-D NumPy arrays raised NumPy's "cannot reshape array of size 8
    # into shape (1,2)" (blocks of different sizes: "inhomogeneous shape"; beside a PyCauset
    # matrix: "mixes matrices and scalars"); a grid of 1 x 1 arrays was squeezed into a matrix.
    a = np.ones((2, 2))
    for grid in ([[a, a]], [[a, np.ones((2, 3))]], [[a, pc.matrix(a)]], [[np.ones((1, 1)), np.ones((1, 1))]]):
        with pytest.raises(TypeError, match="grid of NumPy arrays"):
            pc.matrix(grid)
    with pytest.raises(TypeError, match="1-D or 2-D"):
        pc.matrix([[np.ones(2), np.ones(2)]])
    assert np.array_equal(to_np(pc.matrix([[np.float64(1), np.int8(2)]])), [[1.0, 2.0]])  # NumPy scalars stay


def test_block_indices_out_of_range_name_the_grid():
    # get_block / set_block out of range raised Python's "list index out of range".
    a = pc.matrix(np.eye(2))
    B = pc.matrix(((a, a), (a, a)))
    for r, c in ((5, 5), (2, 0), (0, -3)):
        with pytest.raises(IndexError, match="2 x 2 block grid"):
            B.get_block(r, c)
        with pytest.raises(IndexError, match="2 x 2 block grid"):
            B.set_block(r, c, a)
    assert B.get_block(-1, -1) is a


def test_block_grids_with_empty_blocks():
    # A block column's width 0 meant "not yet seen": a 2 x 0 block above a 2 x 3 one passed as
    # a column of width 3 (element reads then raised); a grid with an empty block row was
    # accepted and its transpose refused ("block widths must be positive"); a refinement
    # looked up an empty last block past the end of the grid (IndexError in G @ G.T).
    a = np.arange(6.0).reshape(2, 3)
    z, t = pc.matrix(np.zeros((2, 0))), pc.matrix(a)
    with pytest.raises(ValueError, match="inconsistent widths"):
        pc.matrix(((z, t), (t, t)))
    G = pc.matrix(((z, t),))
    assert G.shape == (2, 3) and G[1, 0] == 3.0
    np.testing.assert_array_equal(to_np(G.T @ G), a.T @ a)
    e = pc.matrix(np.zeros((0, 2)))
    Y = pc.matrix(((e,), (pc.matrix(np.ones((2, 2))),)))
    np.testing.assert_array_equal(to_np(Y @ Y.T), np.full((2, 2), 2.0))
    W = pc.matrix(((t, z), (pc.matrix(np.zeros((0, 3))), pc.matrix(np.zeros((0, 0))))))  # empty last row and column
    assert W.shape == (2, 3)
    np.testing.assert_array_equal(to_np(W @ W.T), a @ a.T)
    np.testing.assert_array_equal(to_np(pc.matrix(a) @ W.T), a @ a.T)
    np.testing.assert_array_equal(to_np(W + W), 2 * a)
    with pytest.raises(ValueError, match="at least one row and one column"):
        pc.matrix(((e,),))


def test_every_function_refuses_a_block_matrix_alike():
    # svd, svdvals, solve and lstsq densified a BlockMatrix through np.asarray while the other
    # functions refuse it (it may be larger than RAM); outer, cross and vecdot flattened it.
    a, o = pc.matrix(np.eye(2) * 2), pc.matrix(np.zeros((2, 2)))
    B = pc.matrix(((a, o), (o, a)))
    I4, b = pc.matrix(np.eye(4)), pc.matrix(np.ones((4, 1)))
    for call in (lambda: pc.svd(B), lambda: pc.svdvals(B), lambda: pc.solve(B, b), lambda: pc.solve(I4, B),
                 lambda: pc.lstsq(B, b), lambda: pc.lstsq(I4, B)):
        with pytest.raises(TypeError, match="does not take a BlockMatrix"):
            call()
    for f in (pc.outer, pc.cross, pc.vecdot):
        with pytest.raises(TypeError, match="expected a vector"):
            f(B, B)


def test_block_matrix_results_pickle_and_deep_copy():
    # A result grid's blocks are thunks (a closure and a lock): pickle and deepcopy raised.
    import copy
    import pickle

    A = pc.matrix([[1.0, 2.0], [3.0, 4.0]])
    BM = pc.matrix(((A, A), (A, A)))
    for P in (BM @ BM, BM + BM, 2 * BM, BM.T, -BM):
        for R in (pickle.loads(pickle.dumps(P)), copy.deepcopy(P)):
            assert type(R) is type(P)
            np.testing.assert_array_equal(np.asarray(R), np.asarray(P))


def test_a_float_block_grid_reads_its_leaves_in_its_dtype():
    # A grid of float64 and float32 leaves is float32 (the engine's promotion) and
    # exported so, but element reads, comparisons and a slice of float64 leaves used each leaf's
    # own values (BM[0, 0] 0.1 where the grid has 0.10000000149). The leaves are cast on
    # construction.

    from pycauset._internal.blockmatrix import BlockMatrix

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a, b = np.full((2, 2), 0.1), np.full((2, 2), 0.1, np.float32)
        BM = BlockMatrix([[pc.matrix(a), pc.matrix(b)], [pc.matrix(b), pc.matrix(a)]])
        X = np.asarray(BM)
        assert BM.dtype == "float32" and X.dtype == np.float32
        assert BM[0, 0] == float(np.float32(0.1))
        assert np.asarray(BM == pc.matrix(X)).all()
        assert BM[0:2, 0:2].dtype == "float32"
        C = BlockMatrix([[pc.matrix(a.astype(np.complex128)), pc.matrix(b.astype(np.complex64))]])
        assert C.dtype == "complex_float32" and C[0, 0] == complex(np.complex64(0.1))


def test_a_causal_set_and_a_block_matrix_print_their_values():
    """print(c) of a causal set printed only its summary line, print(B) of a
    block matrix only its block layout; now the values as NumPy prints them (repr unchanged)."""
    from pycauset._internal.blockmatrix import BlockMatrix

    c = pc.causet(n=100, seed=1)
    assert str(c) == repr(c) + "\n" + str(np.asarray(c.C).astype(np.uint8))  # 1 / 0
    B = BlockMatrix([[pc.matrix(np.eye(2)), pc.matrix(np.ones((2, 2)))],
                     [pc.matrix(np.zeros((2, 2))), pc.matrix(np.eye(2))]])
    assert str(B) == str(np.asarray(B)) and repr(B).startswith("BlockMatrix(shape=(4, 4)")
