"""What a grid's block structure buys (math/BlockOps.hpp): zero blocks (an identity of factor 0,
no storage) that products skip and cut makes, the grid as the eigensolvers' block operator, and
the linear algebra of a block triangle from its diagonal blocks. Every value against NumPy on the
assembled matrix."""
from __future__ import annotations

import numpy as np
import pytest

import pycauset as pc
from pycauset import BlockMatrix


def _zero(r: int, c: int):
    return 0 * pc.identity((r, c))


def _is_zero_block(m) -> bool:
    return isinstance(m, pc.IdentityMatrix) and m.scalar == 0


def _dense(n: int, seed: int, shift: float = 0.0) -> tuple[object, np.ndarray]:
    a = np.random.default_rng(seed).standard_normal((n, n)) + shift * np.eye(n)
    return pc.matrix(a), a


def _causal(n: int, seed: int = 0) -> tuple[object, np.ndarray]:
    a = np.triu(np.random.default_rng(seed).integers(0, 2, (n, n)).astype(bool), 1)
    return pc.causal_matrix(a), a


# ------------------------------------------------------------------ zero blocks


def test_a_product_of_block_diagonal_grids_keeps_zero_blocks():
    A, a = _dense(4, 0)
    B, b = _dense(3, 1)
    G = BlockMatrix([[A, _zero(4, 3)], [_zero(3, 4), B]])
    g = np.block([[a, np.zeros((4, 3))], [np.zeros((3, 4)), b]])
    P = G @ G
    assert isinstance(P, BlockMatrix)
    assert _is_zero_block(P.get_block(0, 1)) and _is_zero_block(P.get_block(1, 0))
    np.testing.assert_allclose(np.asarray(P), g @ g, rtol=1e-13, atol=1e-13)
    # The zero blocks stay zero blocks through an element-wise map with f(0) = 0.
    np.testing.assert_allclose(np.asarray(G @ G @ G), g @ g @ g, rtol=1e-12, atol=1e-12)


@pytest.mark.xfail(strict=True, reason="the identity product rule A @ (s I) = s A drops the row's inf * 0 "
                   "terms for any identity, grid or not (pre-existing; reported to the bug catalog)")
def test_a_zero_block_times_a_non_finite_value_is_nan_as_numpy():
    a = np.array([[1.0, np.inf], [2.0, 3.0]])
    G = BlockMatrix([[pc.matrix(a), _zero(2, 2)], [_zero(2, 2), pc.matrix(a)]])
    g = np.block([[a, np.zeros((2, 2))], [np.zeros((2, 2)), a]])
    with np.errstate(invalid="ignore"):
        want = g @ g
    np.testing.assert_array_equal(np.asarray(G @ G), want)


def test_a_cut_below_a_causal_matrix_is_a_zero_block():
    C, c = _causal(8, 3)
    G = BlockMatrix([[C]]).refine_partitions([0, 4, 8], [0, 4, 8])
    assert _is_zero_block(G.get_block(1, 0))
    assert not _is_zero_block(G.get_block(0, 1))
    np.testing.assert_array_equal(np.asarray(G), c)
    v = np.arange(8.0)
    np.testing.assert_allclose(np.asarray(G @ pc.vector(v)), c.astype(float) @ v)


def test_a_cut_off_a_diagonal_is_a_zero_block():
    D = pc.diag([1.0, 2.0, 3.0, 4.0])
    G = BlockMatrix([[D]]).refine_partitions([0, 2, 4], [0, 2, 4])
    assert _is_zero_block(G.get_block(0, 1)) and _is_zero_block(G.get_block(1, 0))
    np.testing.assert_array_equal(np.asarray(G), np.diag([1.0, 2.0, 3.0, 4.0]))


# ------------------------------------------------------------------ the grid as an operator


def test_top_k_eigenvalues_of_a_symmetric_grid():
    rng = np.random.default_rng(5)
    s = rng.standard_normal((60, 60))
    s = s + s.T
    t = rng.standard_normal((40, 40))
    t = t + t.T
    G = BlockMatrix([[pc.matrix(s), _zero(60, 40)], [_zero(40, 60), pc.matrix(t)]])
    g = np.block([[s, np.zeros((60, 40))], [np.zeros((40, 60)), t]])
    got = np.sort(np.abs(np.asarray(pc.eigvalsh(G, k=4))))
    want = np.sort(np.abs(np.linalg.eigvalsh(g)))[-4:]
    np.testing.assert_allclose(got, want, rtol=1e-8)


def test_top_k_eigenvalues_of_an_off_diagonal_grid():
    """The Hermitian dilation [[0, A], [A^T, 0]]: its eigenvalues are +- the singular values."""
    a = np.random.default_rng(6).standard_normal((50, 30))
    A = pc.matrix(a)
    G = BlockMatrix([[_zero(50, 50), A], [A.T, _zero(30, 30)]])
    got = np.sort(np.asarray(pc.eigvalsh(G, k=4)))
    sv = np.linalg.svd(a, compute_uv=False)[:2]
    np.testing.assert_allclose(np.sort(np.abs(got)), np.sort(np.concatenate([sv, sv])), rtol=1e-8)


# ------------------------------------------------------------------ block triangles


def _triangle(kind: str):
    A, a = _dense(5, 10, 4.0)
    B, b = _dense(3, 11, 4.0)
    C, c = _dense(4, 12, 4.0)
    X, x = pc.matrix(np.arange(15.0).reshape(5, 3) / 7), np.arange(15.0).reshape(5, 3) / 7
    Y, y = pc.matrix(np.ones((3, 4))), np.ones((3, 4))
    z = np.zeros
    if kind == "diagonal":
        G = BlockMatrix([[A, _zero(5, 3), _zero(5, 4)], [_zero(3, 5), B, _zero(3, 4)], [_zero(4, 5), _zero(4, 3), C]])
        g = np.block([[a, z((5, 3)), z((5, 4))], [z((3, 5)), b, z((3, 4))], [z((4, 5)), z((4, 3)), c]])
    elif kind == "upper":
        G = BlockMatrix([[A, X, _zero(5, 4)], [_zero(3, 5), B, Y], [_zero(4, 5), _zero(4, 3), C]])
        g = np.block([[a, x, z((5, 4))], [z((3, 5)), b, y], [z((4, 5)), z((4, 3)), c]])
    else:
        G = BlockMatrix([[A, _zero(5, 3), _zero(5, 4)], [X.T, B, _zero(3, 4)], [_zero(4, 5), Y.T, C]])
        g = np.block([[a, z((5, 3)), z((5, 4))], [x.T, b, z((3, 4))], [z((4, 5)), y.T, c]])
    return G, g


@pytest.mark.parametrize("kind", ["diagonal", "upper", "lower"])
def test_the_linear_algebra_of_a_block_triangle(kind):
    G, g = _triangle(kind)
    np.testing.assert_allclose(pc.det(G), np.linalg.det(g), rtol=1e-12)
    sign, logabs = pc.slogdet(G)
    want_sign, want_log = np.linalg.slogdet(g)
    assert sign == want_sign
    np.testing.assert_allclose(logabs, want_log, rtol=1e-12)
    rhs = np.random.default_rng(1).standard_normal((12, 2))
    np.testing.assert_allclose(np.asarray(pc.solve(G, pc.matrix(rhs))), np.linalg.solve(g, rhs), rtol=1e-11, atol=1e-12)
    inv = pc.inv(G)
    assert isinstance(inv, BlockMatrix)
    np.testing.assert_allclose(np.asarray(inv), np.linalg.inv(g), rtol=1e-11, atol=1e-12)
    ev = np.asarray(pc.eigvals(G))
    np.testing.assert_allclose(np.sort_complex(ev), np.sort_complex(np.linalg.eigvals(g)), rtol=1e-10, atol=1e-10)


def test_a_block_diagonal_inverse_is_the_grid_of_the_inverses():
    G, g = _triangle("diagonal")
    inv = pc.inv(G)
    assert _is_zero_block(inv.get_block(0, 1)) and _is_zero_block(inv.get_block(2, 0))


def test_a_singular_diagonal_block_raises_as_numpy():
    A, _ = _dense(3, 2, 4.0)
    G = BlockMatrix([[A, _zero(3, 2)], [_zero(2, 3), pc.matrix(np.ones((2, 2)))]])
    assert pc.det(G) == 0.0
    with pytest.raises(Exception, match="(?i)singular"):
        pc.inv(G)
    with pytest.raises(Exception, match="(?i)singular"):
        pc.solve(G, pc.matrix(np.ones((5, 1))))


def test_a_full_grid_keeps_the_general_route():
    A, a = _dense(4, 7, 3.0)
    B, b = _dense(4, 8, 3.0)
    G = BlockMatrix([[A, B], [B, A]])
    g = np.block([[a, b], [b, a]])
    np.testing.assert_allclose(pc.det(G), np.linalg.det(g), rtol=1e-11)
    np.testing.assert_allclose(np.asarray(pc.inv(G)), np.linalg.inv(g), rtol=1e-10, atol=1e-12)


# ------------------------------------------------------------------ 0 in a grid, writes


def test_a_zero_in_a_grid_is_a_zero_block_sized_by_its_row_and_column():
    A, a = _dense(3, 20)
    B = pc.matrix(np.ones((2, 4), dtype=np.int8))
    G = pc.matrix([[A, 0], [0, B]])
    assert isinstance(G, BlockMatrix) and G.dtype == "float64" and G.shape == (5, 7)
    assert _is_zero_block(G.get_block(0, 1)) and _is_zero_block(G.get_block(1, 0))
    np.testing.assert_array_equal(np.asarray(G), np.block([[a, np.zeros((3, 4))], [np.zeros((2, 3)), np.ones((2, 4))]]))
    # The int8 block keeps the grid int8 beside zeros alone.
    assert pc.matrix([[B, 0], [0, B]]).dtype == "int8"


def test_a_zero_in_a_grid_needs_a_matrix_in_its_row_and_column():
    A, _ = _dense(3, 21)
    with pytest.raises(ValueError, match="0 block"):
        pc.matrix([[A, 0], [0, 0]])
    with pytest.raises(TypeError):
        pc.matrix([[A, 1], [1, A]])


@pytest.mark.parametrize("make", [lambda B: B + B.T, lambda B: B * B.T, lambda B: pc.maximum(B, B.T)])
def test_a_write_into_a_grid_changes_one_element_whatever_its_leaf_class(make):
    a = np.arange(1, 37, dtype=np.int64).reshape(6, 6)
    B = BlockMatrix([[pc.matrix(a[:3, :3]), pc.matrix(a[:3, 3:])], [pc.matrix(a[3:, :3]), pc.matrix(a[3:, 3:])]])
    S = make(B)
    ref = np.asarray(S).copy()
    S[2, 0] = -4
    ref[2, 0] = -4
    np.testing.assert_array_equal(np.asarray(S), ref)


def test_a_write_into_a_zero_block_or_below_a_causal_block():
    C, c = _causal(4, 9)
    G = pc.matrix([[C, 0], [0, C]])
    ref = np.asarray(G).astype(bool).copy()
    G[5, 0] = True
    G[1, 0] = True
    ref[5, 0] = ref[1, 0] = True
    np.testing.assert_array_equal(np.asarray(G), ref)
