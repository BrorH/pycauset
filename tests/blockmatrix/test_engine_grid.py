"""The block matrix as an engine class (documentation/dev/design/BLOCK_MATRICES.md §6): a grid of
leaves read through the value reader, element-wise operations and products lowered onto the
leaves, persistence as container sections. The atlas's `block` rows check every operation against
NumPy; these check what is particular to the grid."""
from __future__ import annotations

import copy
import pickle

import pycauset as pc
from pycauset import BlockMatrix

import numpy as np
import pytest


def _causal(n: int, seed: int = 0) -> tuple[object, np.ndarray]:
    a = np.triu(np.random.default_rng(seed).integers(0, 2, (n, n)).astype(bool), 1)
    return pc.causal_matrix(a), a


def _mixed_grid():
    """A causal matrix, an identity, a diagonal and a dense block: four classes, two dtypes."""
    C, c = _causal(5)
    D = np.diag([1.0, 2.0, 3.0])
    X = np.arange(15.0).reshape(3, 5)
    G = BlockMatrix([[C, pc.matrix(X.T)], [pc.matrix(X), pc.diag([1.0, 2.0, 3.0])]])
    return G, np.block([[c.astype(float), X.T], [X, D]])


def test_a_grid_is_an_engine_matrix_and_keeps_its_leaves():
    G, g = _mixed_grid()
    assert isinstance(G, pc.MatrixBase) and G.dtype == "float64" and G.shape == (8, 8)
    assert G.row_partitions == [0, 5, 8] and G.col_partitions == [0, 5, 8]
    np.testing.assert_array_equal(np.asarray(G), g)
    # Leaves keep their class and dtype: the causal block stays bits in a float64 grid.
    assert isinstance(G.get_block(0, 0), pc.TriangularMatrix) and G.get_block(0, 0).dtype == "bool"
    # A map with f(0) = 0 keeps every leaf's class; a product block by block.
    H = 2 * G
    assert isinstance(H, BlockMatrix) and isinstance(H.get_block(1, 1), pc.DiagonalMatrix)
    np.testing.assert_array_equal(np.asarray(H), 2 * g)
    np.testing.assert_allclose(np.asarray(G @ G), g @ g)
    np.testing.assert_allclose(np.asarray(G @ pc.vector(np.arange(8.0))), g @ np.arange(8.0))
    np.testing.assert_allclose(np.asarray(pc.vector(np.arange(8.0)) @ G), np.arange(8.0) @ g)


def test_every_function_reads_a_grid_through_the_value_reader():
    G, g = _mixed_grid()
    S = G + G.T
    s = g + g.T
    assert pc.sum(G) == g.sum() and pc.max(G) == g.max() and pc.trace(G) == np.trace(g)
    np.testing.assert_allclose(pc.norm(G), np.linalg.norm(g))
    np.testing.assert_allclose(np.sort(np.asarray(pc.eigvalsh(S))), np.sort(np.linalg.eigvalsh(s)))
    np.testing.assert_allclose(pc.det(G + 10 * pc.identity(8)), np.linalg.det(g + 10 * np.eye(8)))
    np.testing.assert_allclose(np.asarray(np.exp(G)), np.exp(g))


def test_value_semantics():
    a = pc.matrix(np.ones((2, 2)))
    G = BlockMatrix([[a, a]])
    a[0, 0] = 5.0  # the grid holds its own copy (on write) of each leaf
    assert G[0, 0] == 1.0
    H = G * 1
    G[0, 1] = 7.0  # a write into the grid's leaf: no other holder sees it
    assert G[0, 1] == 7.0 and H[0, 1] == 1.0 and a[0, 1] == 1.0
    leaf = G.get_block(0, 0)
    leaf[1, 1] = 9.0
    assert G[1, 1] == 1.0
    G.set_block(0, 1, pc.matrix(np.full((2, 2), 3.0)))
    assert G[0, 3] == 3.0 and H[0, 3] == 1.0
    with pytest.raises(ValueError, match="shape"):
        G.set_block(0, 0, pc.matrix(np.ones((3, 3))))


def test_views_windows_and_refinement():
    G, g = _mixed_grid()
    for V, v in ((G.T, g.T), (G[2:7, 1:6], g[2:7, 1:6]), (G.T[1:4, :], g.T[1:4, :]), ((G * 2.5).T, (g * 2.5).T)):
        assert isinstance(V, BlockMatrix)
        np.testing.assert_array_equal(np.asarray(V), v)
    R = G.refine_partitions(row_partitions=[0, 2, 5, 8], col_partitions=[0, 2, 5, 8])
    assert R.row_partitions == [0, 2, 5, 8] and R.block_rows == 3 and R.block_cols == 3
    np.testing.assert_array_equal(np.asarray(R), g)
    # A principal part of a causal leaf is a causal matrix.
    assert isinstance(R.get_block(0, 0), pc.TriangularMatrix) and R.get_block(0, 0).dtype == "bool"
    with pytest.raises(ValueError, match="refinement"):
        G.refine_partitions(row_partitions=[0, 4, 8])


def test_nested_grids_and_mixed_partitions():
    G, g = _mixed_grid()
    N = BlockMatrix([[G, pc.matrix(np.ones((8, 1)))]])
    assert isinstance(N.get_block(0, 0), BlockMatrix)
    n = np.hstack([g, np.ones((8, 1))])
    np.testing.assert_array_equal(np.asarray(N), n)
    # Different partitions refine to their common one; a dense operand is cut at it.
    K = BlockMatrix([[pc.matrix(n[:3])], [pc.matrix(n[3:])]])
    np.testing.assert_array_equal(np.asarray(N - K), n - n)
    np.testing.assert_array_equal(np.asarray(N + pc.matrix(n)), 2 * n)


def test_save_load_pickle(tmp_path):
    G, g = _mixed_grid()
    N = BlockMatrix([[G.T, pc.matrix(np.ones((8, 1)))]], dtype="float32")
    for X in (G, N, G[1:6, 2:8]):
        p = tmp_path / "g.pycauset"
        pc.save(X, p)
        for Y in (pc.load(p), pickle.loads(pickle.dumps(X)), copy.deepcopy(X), X.copy()):
            assert isinstance(Y, BlockMatrix) and Y.dtype == X.dtype
            assert Y.row_partitions == X.row_partitions and Y.col_partitions == X.col_partitions
            np.testing.assert_array_equal(np.asarray(Y), np.asarray(X))
    pc.save(G, tmp_path / "c.pycauset")
    assert pc.load(tmp_path / "c.pycauset").get_block(0, 0).dtype == "bool"  # the causal leaf saved as bits


def test_a_grid_dtype_reads_its_leaves_in_it():
    i8 = pc.matrix(np.array([[100, -100]], dtype=np.int8))
    f32 = pc.matrix(np.array([[0.1, 0.2]], dtype=np.float32))
    G = BlockMatrix([[i8, f32]])
    assert G.dtype == "float32" and G[0, 0] == 100.0
    # An operation computes each block in the grid's dtype: no int8 wrap where the grid is float32.
    np.testing.assert_array_equal(np.asarray(G * 2), np.array([[200, -200, 0.2, 0.4]], dtype=np.float32))
    with pytest.raises(ValueError, match="promote"):
        BlockMatrix([[f32]], dtype="int8")


def test_a_grids_symmetry_is_read_from_its_tiles_for_the_top_k_solvers():
    """blocks-ooc.md item 2: the exact (anti)symmetry question behind every top-k eigen call is
    answered tile pair by tile pair. An antisymmetric grid was "not antisymmetric" (only dense
    matrices were read), so it took general Arnoldi: eigenvalues with rounding in their real parts."""
    rng = np.random.default_rng(5)
    a, b, c = (rng.standard_normal((n, n)) for n in (40, 40, 40))
    k1, k2 = a - a.T, c - c.T
    G = pc.BlockMatrix([[pc.matrix(k1), pc.matrix(b)], [pc.matrix(-b.T), pc.matrix(k2)]])
    w = np.asarray(pc.eigvals_arnoldi(G, 4))
    assert np.all(w.real == 0.0)  # the antisymmetric solver: purely imaginary pairs
    full = np.block([[k1, b], [-b.T, k2]])
    ref = np.sort(np.abs(np.linalg.eigvals(full).imag))[::-1][:4]
    np.testing.assert_allclose(np.sort(np.abs(w.imag))[::-1], ref, rtol=1e-8)
    S = pc.BlockMatrix([[pc.matrix(a + a.T), pc.matrix(b)], [pc.matrix(b.T), pc.matrix(c + c.T)]])
    sym = np.block([[a + a.T, b], [b.T, c + c.T]])
    ref = np.sort(np.abs(np.linalg.eigvalsh(sym)))[::-1][:3]
    np.testing.assert_allclose(np.sort(np.abs(np.asarray(pc.eigvalsh(S, k=3))))[::-1], ref, rtol=1e-8)
    # A pair that differs only in the last bit is not symmetric (exact, no tolerance).
    b2 = b.T.copy()
    b2[3, 7] = np.nextafter(b2[3, 7], 1.0)
    S2 = pc.BlockMatrix([[pc.matrix(a + a.T), pc.matrix(b)], [pc.matrix(b2), pc.matrix(c + c.T)]])
    with pytest.raises(ValueError, match="symmetric"):
        pc.eigvalsh(S2, k=3)


def test_a_complex_grid_reaches_the_top_k_solvers_leaf_by_leaf():
    """Two causal sets joined with pc.zeros blocks (workflow hunt, part 2): the top-k solvers made
    one dense real copy of the whole complex grid (7.2 GB at 30,000) and iterated on it, 20x the
    parts' time. Each leaf now becomes real in its class: the Pauli-Jordan leaves stay closures
    over their bits, and the grid's values equal the joined matrix's."""
    from pycauset.spacetime import MinkowskiDiamond

    D1 = MinkowskiDiamond(2).sprinkle(60, seed=1).pauli_jordan()
    D2 = MinkowskiDiamond(2).sprinkle(40, seed=2).pauli_jordan()
    U = pc.block([[D1, pc.zeros((60, 40), dtype="complex128")], [pc.zeros((40, 60), dtype="complex128"), D2]])
    full = np.block([[pc.to_numpy(D1), np.zeros((60, 40))], [np.zeros((40, 60)), pc.to_numpy(D2)]])
    pc._native._debug_kernel_log_start()
    try:
        w = np.asarray(pc.eigvalsh(U, k=4))
    finally:
        log = pc._native._debug_kernel_log_stop()
    assert any(e.startswith("cpu.matvec.bit_closure") for e in log), log
    ref = np.sort(np.linalg.eigvalsh(full))[[0, 1, -2, -1]]
    np.testing.assert_allclose(np.sort(w), ref, rtol=1e-8, atol=1e-10)
    # One factor for the whole grid: real values (a complex grid of real leaves) work as real ones;
    # a real leaf beside an imaginary one is both, refused as for one matrix.
    rng = np.random.default_rng(3)
    a = rng.standard_normal((30, 30))
    R = pc.block([[pc.matrix((a + a.T).astype(complex)), pc.zeros((30, 20), dtype="complex128")],
                  [pc.zeros((20, 30), dtype="complex128"), pc.identity(20, dtype="complex128")]])
    r = np.block([[a + a.T, np.zeros((30, 20))], [np.zeros((20, 30)), np.eye(20)]])
    np.testing.assert_allclose(np.sort(np.asarray(pc.eigvalsh(R, k=3))),
                               np.sort(np.linalg.eigvalsh(r)[np.argsort(-np.abs(np.linalg.eigvalsh(r)))[:3]]),
                               rtol=1e-8)
    M = pc.block([[D1, pc.zeros((60, 30), dtype="complex128")],
                  [pc.zeros((30, 60), dtype="complex128"), pc.matrix((a + a.T).astype(complex))]])
    with pytest.raises(TypeError, match="all real or all imaginary"):
        pc.eigvalsh(M, k=2)


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.complex128])
def test_a_grid_product_adds_its_terms_into_one_tile(dtype):
    """G @ G: each block's dense terms add into one tile (?gemm with beta 1), the leaves (windows
    of one matrix) read where they are stored; a block with another class's term adds its
    products in place. Values as NumPy's product of the assembled matrices."""
    rng = np.random.default_rng(3)
    a = rng.standard_normal((9, 9)).astype(dtype)
    if np.iscomplexobj(a):
        a = a + 1j * rng.standard_normal((9, 9))
    A = pc.matrix(a)
    G = BlockMatrix([[A[:4, :4], A[:4, 4:]], [A[4:, :4], A[4:, 4:]]])
    tol = 1e-4 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(np.asarray(G @ G), a @ a, rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(G @ G.T), a @ a.T, rtol=tol, atol=tol)
    # a causal leaf in one block row: that row's products added in place
    C, c = _causal(4, 1)
    H = BlockMatrix([[C, A[:4, 4:]], [A[4:, :4], A[4:, 4:]]])
    h = np.block([[c.astype(dtype), a[:4, 4:]], [a[4:, :4], a[4:, 4:]]])
    np.testing.assert_allclose(np.asarray(H @ G), h @ a, rtol=tol, atol=tol)
    # 2 * leaf: a factor takes the term-by-term route
    K = BlockMatrix([[2 * A[:4, :4], A[:4, 4:]], [A[4:, :4], A[4:, 4:]]])
    k = a.copy()
    k[:4, :4] *= 2
    np.testing.assert_allclose(np.asarray(K @ G), k @ a, rtol=tol, atol=tol)


def test_an_integer_grid_product_adds_in_place():
    rng = np.random.default_rng(4)
    a = rng.integers(-3, 4, (7, 7)).astype(np.int32)
    A = pc.matrix(a)
    G = BlockMatrix([[A[:3, :3], A[:3, 3:]], [A[3:, :3], A[3:, 3:]]])
    np.testing.assert_array_equal(np.asarray(G @ G), a.astype(np.int64) @ a)


@pytest.mark.parametrize("dtype", ["int64", "float32", "float64", "complex128", "bool"])
def test_a_mask_selecting_few_elements_of_a_grid_reads_them_from_the_leaves(dtype):
    # A few selected elements of a large grid go element by element; a grid is no typed class,
    # so that path raised "no block matrix of dtype ..." (the expression fuzz, F4).
    a = np.random.default_rng(1).uniform(-1, 1, (85, 85))
    x = a > 0 if dtype == "bool" else (a * 10).astype(dtype)
    g = BlockMatrix([[pc.matrix(x[:28])], [pc.matrix(x[28:])]])
    few = np.arange(85 * 85).reshape(85, 85) % 997 == 0
    np.testing.assert_array_equal(np.asarray(g[pc.matrix(few)]), x[few])
    np.testing.assert_array_equal(np.asarray(g[few]), x[few])


def _leaf_of(structure, dtype):
    rng = np.random.default_rng(3)
    a = rng.integers(-4, 5, (3, 3)).astype(dtype)
    if np.issubdtype(np.dtype(dtype), np.complexfloating):
        a = a + 1j * rng.integers(-4, 5, (3, 3))
    if structure == "dense":
        return pc.matrix(a), a
    if structure == "triangular":
        t = np.triu(a)
        return pc.triu(pc.matrix(a)), t
    if structure == "skew_hermitian":
        full = a - a.conj().T
        m = pc.SkewHermitianMatrix(3, dtype=dtype)
        for i in range(3):
            for j in range(i, 3):
                m[i, j] = full[i, j]
        return m, full
    full = {"symmetric": a + a.T, "antisymmetric": a - a.T, "hermitian": a + a.conj().T}[structure]
    return getattr(pc, structure)(pc.matrix(full)), full


@pytest.mark.parametrize(
    "structure, dtype",
    [("dense", "float64"), ("triangular", "float64"), ("symmetric", "int64"), ("antisymmetric", "int64"),
     ("antisymmetric", "complex128"), ("hermitian", "complex128"), ("skew_hermitian", "complex128")],
)
def test_a_grids_transpose_is_each_leafs_own(structure, dtype):
    # A leaf class that ignores the transposed flag (the symmetric family) transposes by its own
    # rule (antisymmetric: -A, Hermitian: conj(A)); the grid took the flag and kept them as they were.
    m, a = _leaf_of(structure, dtype)
    g = pc.hstack([m, 2 * m])
    want = np.hstack([a, 2 * a])
    for got, ref in ((g.T, want.T), (g.H, want.conj().T), ((3 * g).T, 3 * want.T), (g.T.T, want),
                     (g.T[1:5, 1:3], want.T[1:5, 1:3]), (g.conj().T, want.conj().T)):
        np.testing.assert_array_equal(np.asarray(got), ref)
    np.testing.assert_array_equal(np.asarray(g.T @ np.ones(3)), want.T @ np.ones(3))


def test_an_empty_window_of_a_grid_takes_every_operation():
    # An empty window's position is the end of its axis; the block found there was one past the
    # grid's blocks, so -B[1:, :] and B[1:, :] - B[:-1, :] read a leaf that does not exist and
    # segfaulted (the expression fuzz; pc.diff(B, axis=0) reaches it).
    a = pc.matrix(np.array([[3]], np.uint8))
    g = pc.hstack([a, a])
    for got, shape in ((-g[1:, :], (0, 2)), (g[1:, :] - g[:-1, :], (0, 2)), (g[:, 2:] * 2, (1, 0)),
                       (abs(g[1:, :]), (0, 2)), (g[1:, :].copy(), (0, 2))):
        assert np.asarray(got).shape == shape
    x = np.arange(24.0).reshape(6, 4)
    v = pc.vstack([pc.matrix(x[:3]), pc.matrix(x[3:])])
    for r0 in range(7):
        for r1 in range(r0, 7):
            np.testing.assert_array_equal(np.asarray(v[r0:r1, :] * 2 - v[r0:r1, :]), x[r0:r1])
            np.testing.assert_array_equal(np.asarray(v[:, r0 % 5:r1 % 5] + 1), x[:, r0 % 5:r1 % 5] + 1)


@pytest.mark.parametrize("make", [lambda B: B + B.T, lambda B: B * B.T, lambda B: B & B.T,
                                  lambda B: pc.maximum(B, B.T)])
def test_a_write_into_a_grid_changes_one_element_whatever_its_leaf_class(make):
    """A leaf's class is the grid's storage: B + B.T has symmetric diagonal leaves, and a write
    into one makes it dense first rather than writing its mirror too (bug hunt 13)."""
    a = np.arange(1, 37, dtype=np.int64).reshape(6, 6)
    B = BlockMatrix([[pc.matrix(a[:3, :3]), pc.matrix(a[:3, 3:])], [pc.matrix(a[3:, :3]), pc.matrix(a[3:, 3:])]])
    S = make(B)
    ref = np.asarray(S).copy()
    S[2, 0] = -4
    ref[2, 0] = -4
    np.testing.assert_array_equal(np.asarray(S), ref)


def test_a_write_below_a_causal_leaf_or_into_an_identity_leaf():
    C = pc.causal_matrix(np.triu(np.ones((4, 4), dtype=bool), 1))
    G = BlockMatrix([[C, pc.identity(4, dtype="bool")]])
    ref = np.asarray(G).copy()
    G[1, 0] = True
    G[0, 5] = True
    ref[1, 0] = ref[0, 5] = True
    np.testing.assert_array_equal(np.asarray(G), ref)


def test_a_write_into_a_grid_takes_the_grids_dtype_not_its_leafs():
    """The int8 leaf of a float64 grid holds 0.5 and 300 once written (NumPy's cast is the grid's)."""
    G = BlockMatrix([[pc.matrix(np.arange(4, dtype=np.int8).reshape(2, 2)), pc.matrix(np.ones((2, 2)))]])
    ref = np.asarray(G).copy()
    for v in (0.5, 2.5, 300):
        G[0, 1] = v
        ref[0, 1] = v
        np.testing.assert_array_equal(np.asarray(G), ref)
    H = BlockMatrix([[pc.matrix(np.eye(2, dtype=bool)), pc.matrix(np.ones((2, 2), dtype=complex))]])
    ref = np.asarray(H).copy()
    for v in (1j, 7):
        H[0, 1] = v
        ref[0, 1] = v
        np.testing.assert_array_equal(np.asarray(H), ref)


@pytest.mark.parametrize("dtype", ["bool", "float64"])
def test_a_grid_with_a_1x1_triangle_leaf_multiplies(dtype):
    """The disjoint union of causal sets, one of a single element: G @ G raised "a result other
    than the call's was written into the destination" (a 1 x 1 sum of leaf products, catalog 626)."""
    C1 = pc.causal_matrix(1, seed=1) if dtype == "bool" else pc.TriangularMatrix(1, dtype=dtype, has_diagonal=True)
    if dtype != "bool":
        C1[0, 0] = 2.0
    C2 = pc.causal_matrix(2, seed=3) if dtype == "bool" else pc.TriangularMatrix(2, dtype=dtype, has_diagonal=True)
    for rows in (((C1, pc.zeros((1, 1), dtype=dtype)), (pc.zeros((1, 1), dtype=dtype), C1)),
                 ((C2, pc.zeros((2, 1), dtype=dtype)), (pc.zeros((1, 2), dtype=dtype), C1))):
        G = pc.block([list(r) for r in rows])
        g = np.asarray(G)
        np.testing.assert_array_equal(np.asarray(G @ G), g @ g)


def test_none_and_zero_are_zero_blocks_that_hold_no_storage():
    """A joined set's off-diagonal blocks as pc.zeros cost their full size (3.2 GB at 20,000 x
    10,000). None in pc.block / pc.matrix (and 0 in pc.matrix) is the zero block its row and column
    size: a 0-scaled identity, no storage, read as that class by every operation."""
    from pycauset.spacetime import MinkowskiDiamond

    D1 = MinkowskiDiamond(2).sprinkle(60, seed=1).pauli_jordan()
    D2 = MinkowskiDiamond(2).sprinkle(40, seed=2).pauli_jordan()
    U = pc.block([[D1, None], [None, D2]])
    full = np.block([[pc.to_numpy(D1), np.zeros((60, 40))], [np.zeros((40, 60)), pc.to_numpy(D2)]])
    np.testing.assert_array_equal(pc.to_numpy(U), full)
    x = np.arange(100.0) + 1j
    np.testing.assert_allclose(pc.to_numpy(U @ pc.vector(x)), full @ x, rtol=1e-12)
    ref = np.sort(np.linalg.eigvalsh(full))[[0, 1, -2, -1]]
    np.testing.assert_allclose(np.sort(np.asarray(pc.eigvalsh(U, k=4))), ref, rtol=1e-8, atol=1e-10)
    # pc.matrix takes 0 as well; a zero block is writable (its leaf becomes stored).
    A, B = np.arange(6.0).reshape(2, 3), np.ones((4, 4))
    M = pc.matrix([[pc.matrix(A), 0], [None, pc.matrix(B)]])
    np.testing.assert_array_equal(pc.to_numpy(M), np.block([[A, np.zeros((2, 4))], [np.zeros((4, 3)), B]]))
    M[0, 4] = 7.0
    assert pc.to_numpy(M)[0, 4] == 7.0 and pc.to_numpy(M).sum() == A.sum() + B.sum() + 7.0
    # A zero block takes its size from its row and its column.
    with pytest.raises(ValueError, match="zero block"):
        pc.block([[None, None], [pc.matrix(A), pc.matrix(np.ones((2, 4)))]])
    # In pc.block a scalar 0 stays NumPy's 1 x 1 block.
    assert pc.block([[pc.matrix([[1.0]]), 0]]).shape == (1, 2)


def test_a_zero_block_keeps_its_dtype_class_and_structural_zeros():
    """Review of the zero blocks (PR 565): a None block beside bool blocks (two causal matrices)
    was int8 (identity * 0 promotes bool); 2 * U, U / 2, U.copy(), U.real and U.imag wrote every
    zero block out dense (4.7 GB at 20,000 + 10,000); and against inf / nan the zero block read its
    hidden identity diagonal (U @ x gave nan on some rows, not others). A zero block is a
    structural zero: 0 times anything is 0 there, as for a triangle's empty part."""
    from pycauset.spacetime import MinkowskiDiamond

    C1 = MinkowskiDiamond(2).sprinkle(50, seed=1).causal_matrix
    C2 = MinkowskiDiamond(2).sprinkle(30, seed=2).causal_matrix
    J = pc.block([[C1, None], [None, C2]])
    assert J.dtype == "bool"
    np.testing.assert_array_equal(pc.to_numpy(J), np.block([[pc.to_numpy(C1), np.zeros((50, 30), bool)],
                                                           [np.zeros((30, 50), bool), pc.to_numpy(C2)]]))
    assert pc.matrix([[C1, np.float64(0)], [None, C2]]).dtype == "bool"

    A = pc.identity((40, 40), dtype="complex128") * (1 + 2j)
    B = pc.identity((20, 20), dtype="complex128") * 3
    U = pc.block([[A, None], [None, B]])
    full = pc.to_numpy(U)
    for name, f, ref in [("2*U", lambda: 2 * U, 2 * full), ("U/2", lambda: U / 2, full / 2), ("copy", U.copy, full),
                         ("real", lambda: U.real, full.real), ("imag", lambda: U.imag, full.imag)]:
        R = f()
        assert type(R.get_block(0, 1)).__name__ == "IdentityMatrix", name
        np.testing.assert_array_equal(pc.to_numpy(R), ref)

    # 0 against inf / nan in a zero block, wherever its (hidden) diagonal falls.
    a, b = np.random.default_rng(1).random((4, 4)), np.random.default_rng(2).random((3, 3))
    V = pc.block([[pc.matrix(a), None], [None, pc.matrix(b)]])
    x = np.ones(7)
    x[5] = np.inf
    np.testing.assert_array_equal(pc.to_numpy(V @ pc.vector(x)), np.r_[a @ x[:4], b @ x[4:]])
    np.testing.assert_array_equal(pc.to_numpy(pc.vector(x) @ V), np.r_[x[:4] @ a, x[4:] @ b])
    M = np.ones((7, 2))
    M[5, 0] = np.nan
    np.testing.assert_array_equal(pc.to_numpy(V @ pc.matrix(M)), np.r_[a @ M[:4], b @ M[4:]])
    W = pc.to_numpy(V * np.inf)
    assert np.all(W[:4, 4:] == 0) and np.all(W[4:, :4] == 0)
    for sh in [(3, 3), (4, 3), (3, 4)]:
        Z = pc.identity(sh) * 0
        E = np.full(sh, np.inf)
        assert np.all(pc.to_numpy(Z @ pc.matrix(E.T)) == 0) and np.all(pc.to_numpy(pc.vector(E[:, 0]) @ Z) == 0)
        assert np.all(pc.to_numpy(Z * pc.matrix(E)) == 0) and np.all(pc.to_numpy(Z * np.nan) == 0)
