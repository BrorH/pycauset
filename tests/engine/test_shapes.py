"""Shape and construction functions (shapes.py): reshape / ravel / flatten, item and the scalar
conversions, triu / tril / tri / eye / full, arange / linspace, flips, and the joins
(concatenate / hstack / vstack / block as BlockMatrix grids). NumPy is the oracle."""
from __future__ import annotations

import pycauset as pc

import numpy as np
import pytest

A_REF = np.arange(1, 13, dtype=np.int64).reshape(3, 4)


def _np(x):
    return np.asarray(pc.to_numpy(x))


# ---------------------------------------------------------------- reshape, ravel, item

@pytest.mark.parametrize("shape", [(4, 3), (2, 6), (-1, 2), (12,), -1, 12, (1, -1), (12, 1)])
def test_reshape_values_and_class(shape):
    A = pc.asarray(A_REF)
    r = pc.reshape(A, shape)
    ref = A_REF.reshape(shape)
    assert r.shape == ref.shape
    assert type(r).__name__ == ("DenseVector" if ref.ndim == 1 else "DenseMatrix")
    assert r.dtype == "int64"
    np.testing.assert_array_equal(_np(r), ref)


def test_reshape_method_forms_and_views():
    A = pc.asarray(A_REF)
    np.testing.assert_array_equal(_np(A.reshape(6, 2)), A_REF.reshape(6, 2))
    np.testing.assert_array_equal(_np(A.reshape((6, 2))), A_REF.reshape(6, 2))
    np.testing.assert_array_equal(_np(A.T.reshape(-1)), A_REF.T.reshape(-1))  # the view's C order
    np.testing.assert_array_equal(_np((A * 3)[1:, 1:3].reshape(2, 2)), (A_REF * 3)[1:, 1:3].reshape(2, 2))
    v = pc.vector([1.0, 2.0, 3.0, 4.0])
    np.testing.assert_array_equal(_np(v.reshape(2, 2)), [[1.0, 2.0], [3.0, 4.0]])


def test_reshape_structured_and_bits():
    C = pc.causal_matrix(np.triu(np.ones((5, 5), bool), 1))
    np.testing.assert_array_equal(_np(C.reshape(1, 25)), np.triu(np.ones((5, 5), bool), 1).reshape(1, 25))
    S = pc.symmetric(np.array([[1.0, 2.0], [2.0, 3.0]]))
    np.testing.assert_array_equal(_np(S.ravel()), [1.0, 2.0, 2.0, 3.0])
    b = pc.vector(np.arange(70) % 3 == 0)
    np.testing.assert_array_equal(_np(b.reshape(7, 10)), (np.arange(70) % 3 == 0).reshape(7, 10))
    assert pc.identity(3).flatten().dtype == "float64"


@pytest.mark.parametrize("shape, message", [
    ((5,), "cannot reshape array of size 12 into shape (5,)"),
    ((-1, -1), "can only specify one unknown dimension"),
    ((5, -1), "cannot reshape array of size 12 into shape (5,newaxis)"),
    ((2, 2, 3), "vectors and matrices only"),
    ((-2, 3), "negative dimensions not allowed"),
])
def test_reshape_errors(shape, message):
    with pytest.raises(ValueError, match=message.replace("(", r"\(").replace(")", r"\)")):
        pc.reshape(pc.asarray(A_REF), shape)
    with pytest.raises(ValueError):
        pc.reshape(pc.asarray(A_REF), (3, 4), order="F")


def test_ravel_of_a_vector_is_itself():
    v = pc.vector([1, 2, 3])
    assert pc.ravel(v) is v
    assert pc.ravel(v.T).shape == (3,)
    f = v.flatten()
    assert f is not v
    f[0] = 9
    assert v[0] == 1


def test_item():
    A = pc.asarray(A_REF)
    assert A.item(5) == A_REF.item(5) and A.item(-1) == A_REF.item(-1)
    assert A.item(2, 1) == A_REF.item(2, 1) and A.item((2, 1)) == A_REF.item(2, 1)
    assert type(A.item(0)) is int
    assert pc.matrix([[2.5]]).item() == 2.5
    assert pc.vector([4, 5]).item(1) == 5
    with pytest.raises(ValueError, match="size 1"):
        A.item()
    with pytest.raises(IndexError, match="out of bounds for size 12"):
        A.item(12)
    with pytest.raises(IndexError, match="axis 1 with size 4"):
        A.item(0, 4)
    with pytest.raises(ValueError, match="incorrect number of indices"):
        A.item(0, 1, 2)


def test_scalar_conversions_of_one_element():
    assert float(pc.matrix([[2.5]])) == 2.5
    assert int(pc.vector([7])) == 7
    assert complex(pc.matrix([[1 + 2j]])) == 1 + 2j
    assert float(pc.vector([True])) == 1.0
    assert int(pc.matrix([[2.9]])) == 2
    with pytest.raises(TypeError, match="only length-1 arrays"):
        float(pc.vector([1.0, 2.0]))
    with pytest.raises(TypeError):
        float(pc.matrix([[1 + 2j]]))  # as Python's float(complex)
    with pytest.raises(ValueError):
        int(pc.vector([float("nan")]))


def test_reshape_file_backed():
    threshold = pc._native._set_thread_placement(1024)
    try:
        A = pc.asarray(np.arange(4096.0).reshape(64, 64))
        r = A.reshape(32, 128)
        assert r.backing_file not in ("", ":memory:")
        np.testing.assert_array_equal(_np(r), np.arange(4096.0).reshape(32, 128))
        v = pc.ravel(A)
        np.testing.assert_array_equal(_np(v), np.arange(4096.0))
        np.testing.assert_array_equal(_np(pc.triu(A, 3)), np.triu(np.arange(4096.0).reshape(64, 64), 3))
    finally:
        pc._native._set_thread_placement(threshold)


# ---------------------------------------------------------------- triangles, eye, full

@pytest.mark.parametrize("k", [-3, -1, 0, 1, 2, 5])
@pytest.mark.parametrize("dtype", ["bool", "int8", "uint16", "float16", "float64", "complex_float32"])
def test_triu_tril(k, dtype):
    ref = (np.arange(1, 37).reshape(6, 6) % 4).astype(pc.to_numpy(pc.zeros(1, dtype=dtype)).dtype)
    M = pc.matrix(ref, dtype=dtype)
    for f, nf, keeps in ((pc.triu, np.triu, (0, 1)), (pc.tril, np.tril, (0, -1))):
        r = f(M, k)
        np.testing.assert_array_equal(_np(r), nf(ref, k))
        assert r.dtype == dtype
        assert type(r).__name__ == ("TriangularMatrix" if k in keeps else "DenseMatrix")


def test_triu_rectangular_and_vectors():
    A = pc.asarray(A_REF)
    for k in (-1, 0, 1):
        np.testing.assert_array_equal(_np(pc.triu(A, k)), np.triu(A_REF, k))
        np.testing.assert_array_equal(_np(pc.tril(A, k)), np.tril(A_REF, k))
    assert type(pc.triu(A)).__name__ == "DenseMatrix"
    with pytest.raises(ValueError, match="2-D"):
        pc.triu(pc.vector([1, 2]))
    np.testing.assert_array_equal(_np(pc.triu(pc.vector([1, 2]).reshape(1, -1), 1)), [[0, 2]])


@pytest.mark.parametrize("n, m, k", [(3, None, 0), (3, None, -1), (3, 5, 1), (4, 2, -2), (3, None, 2)])
def test_tri(n, m, k):
    r = pc.tri(n, m, k, dtype="int8")
    np.testing.assert_array_equal(_np(r), np.tri(n, m, k, dtype=np.int8))
    assert type(r).__name__ == ("TriangularMatrix" if m is None and k in (0, -1) else "DenseMatrix")
    assert pc.tri(2).dtype == "float64"


@pytest.mark.parametrize("n, m, k", [(3, None, 0), (2, 4, 0), (3, None, 1), (4, 3, -2), (3, None, 7)])
def test_eye(n, m, k):
    r = pc.eye(n, m, k=k)
    np.testing.assert_array_equal(_np(r), np.eye(n, m, k))
    assert r.dtype == "float64"
    assert type(r).__name__ == ("IdentityMatrix" if k == 0 else "DenseMatrix")


def test_full():
    np.testing.assert_array_equal(_np(pc.full((2, 3), 7)), np.full((2, 3), 7))
    assert pc.full((2, 3), 7).dtype == np.full((2, 3), 7).dtype  # NumPy's dtype for the value
    assert pc.full(3, 0.5).dtype == "float64" and pc.full(3, 1j).dtype == "complex_float64"
    assert pc.full(3, True).dtype == "bool"
    assert pc.full(4, 2, dtype="int8").dtype == "int8"
    with pytest.raises(TypeError, match="scalar"):
        pc.full(3, [1, 2, 3])


# ---------------------------------------------------------------- arange, linspace

@pytest.mark.parametrize("args, kw", [
    ((5,), {}), ((1, 7, 2), {}), ((10, 0, -3), {}), ((1, 2, 0.1), {}), ((0, 1, 0.3), {"dtype": "int64"}),
    ((0, 5), {"dtype": "float32"}), ((0.5, 100.5, 0.7), {"dtype": "float32"}), ((0, 1000), {"dtype": "float16"}),
    ((0, 300), {"dtype": "int8"}), ((250, 260), {"dtype": "uint8"}), ((5, 1), {}), ((0, 2j, 0.5j), {}),
    ((np.float32(1), 3), {}), ((0, 3, 1), {"dtype": np.complex128}),
])
def test_arange(args, kw):
    with np.errstate(all="ignore"):
        ref = np.arange(*args, **kw)
    r = pc.arange(*args, **kw)
    assert r.dtype == ref.dtype
    np.testing.assert_array_equal(_np(r), ref)


def test_arange_errors_and_bool():
    with pytest.raises(ZeroDivisionError):
        pc.arange(0, 5, 0)
    with pytest.raises(TypeError, match="booleans"):
        pc.arange(3, dtype=bool)
    np.testing.assert_array_equal(_np(pc.arange(2, dtype=bool)), np.arange(2, dtype=bool))


@pytest.mark.parametrize("args, kw", [
    ((0, 1), {}), ((0, 1, 5), {}), ((0, 1, 5), {"endpoint": False}), ((-3.3, 7.1, 13), {}),
    ((0, 10, 7), {"dtype": "int64"}), ((np.float32(0), np.float32(1), 11), {}), ((1, 1, 4), {}),
    ((0, 1, 1), {}), ((0, 1, 0), {}), ((0, 1 + 1j, 5), {}), ((-5, 5, 6), {"dtype": "int8"}),
])
def test_linspace(args, kw):
    ref = np.linspace(*args, **kw)
    r = pc.linspace(*args, **kw)
    assert r.dtype == ref.dtype
    np.testing.assert_array_equal(_np(r), ref)


def test_linspace_retstep_and_errors():
    y, step = pc.linspace(0, 1, 5, retstep=True)
    ry, rstep = np.linspace(0, 1, 5, retstep=True)
    assert step == rstep
    np.testing.assert_array_equal(_np(y), ry)
    with pytest.raises(ValueError, match="must be non-negative"):
        pc.linspace(0, 1, -1)


# ---------------------------------------------------------------- flips

def test_flips_values_and_views():
    A = pc.asarray(A_REF)
    for f, nf in ((pc.flipud, np.flipud), (pc.fliplr, np.fliplr), (pc.flip, np.flip)):
        np.testing.assert_array_equal(_np(f(A)), nf(A_REF))
        np.testing.assert_array_equal(_np(f(A.T * 2)), nf(A_REF.T * 2))
        assert type(f(A)).__name__ == "DenseMatrix"
    np.testing.assert_array_equal(_np(pc.flip(A, 1)), np.flip(A_REF, 1))
    np.testing.assert_array_equal(_np(pc.flip(A, (0, 1))), np.flip(A_REF, (0, 1)))
    v = pc.vector([1, 2, 3])
    np.testing.assert_array_equal(_np(pc.flip(v)), [3, 2, 1])
    np.testing.assert_array_equal(_np(pc.flipud(v)), [3, 2, 1])
    assert pc.flip(v.T).shape == (3,)  # v.T is v, as NumPy's
    assert pc.flip(v.reshape(1, -1)).shape == (1, 3)
    C = pc.causal_matrix(np.triu(np.ones((4, 4), bool), 1))
    np.testing.assert_array_equal(_np(pc.flip(C)), np.flip(np.triu(np.ones((4, 4), bool), 1)))


def test_flip_errors():
    with pytest.raises(ValueError, match="Input must be >= 2-d."):
        pc.fliplr(pc.vector([1, 2]))
    with pytest.raises(np.exceptions.AxisError):
        pc.flip(pc.asarray(A_REF), 2)


# ---------------------------------------------------------------- joins

def test_concatenate_is_a_grid_without_copy():
    A = pc.asarray(A_REF)
    B = pc.identity(4, dtype="int64")
    G = pc.concatenate([A, B])
    assert type(G).__name__ == "BlockMatrix" and G.shape == (7, 4)
    assert G.block_rows == 2 and G.block_cols == 1
    assert type(G.get_block(1, 0)).__name__ == "IdentityMatrix"  # the leaf's class kept
    np.testing.assert_array_equal(_np(G), np.concatenate([A_REF, np.eye(4, dtype=np.int64)]))
    A[0, 0] = 100  # value semantics: the grid holds its own clone
    assert G[0, 0] == 1
    assembled = G.copy()
    np.testing.assert_array_equal(_np(assembled), _np(G))


def test_concatenate_axis_and_stacks():
    A = pc.asarray(A_REF)
    np.testing.assert_array_equal(_np(pc.concatenate([A, A], axis=1)), np.concatenate([A_REF, A_REF], axis=1))
    np.testing.assert_array_equal(_np(pc.concatenate([A, A], axis=-1)), np.concatenate([A_REF, A_REF], axis=-1))
    np.testing.assert_array_equal(_np(pc.hstack([A, A.T[:3, :]])), np.hstack([A_REF, A_REF.T[:3, :]]))
    np.testing.assert_array_equal(_np(pc.vstack([A, A])), np.vstack([A_REF, A_REF]))
    v, w = pc.vector([1, 2, 3, 4]), pc.vector([5, 6, 7, 8])
    np.testing.assert_array_equal(_np(pc.vstack([v, w])), np.vstack([[1, 2, 3, 4], [5, 6, 7, 8]]))
    h = pc.hstack([v, w])
    assert type(h).__name__ == "DenseVector"
    np.testing.assert_array_equal(_np(h), np.arange(1, 9))
    np.testing.assert_array_equal(_np(pc.concatenate([A, A], axis=None)), np.concatenate([A_REF, A_REF], axis=None))
    np.testing.assert_array_equal(_np(pc.concatenate([np.ones((1, 4)), A])), np.concatenate([np.ones((1, 4)), A_REF]))


@pytest.mark.parametrize("d1, d2", [("int8", "uint8"), ("bool", "int16"), ("float32", "int64"), ("int32", "float16"),
                                     ("float64", "complex_float64"), ("uint8", "float16")])
def test_concatenate_promotes_as_numpy(d1, d2):
    a, b = pc.ones((2, 2), dtype=d1), pc.ones((1, 2), dtype=d2)
    ref = np.concatenate([_np(a), _np(b)])
    assert pc.concatenate([a, b]).dtype == ref.dtype


def test_concatenate_promotes_as_pycauset_where_it_differs():
    # The grid's dtype is the engine's promotion (Differences from NumPy: small dtypes stay small,
    # no integer dtype holds uint64 and int64).
    a = pc.ones((1, 2), dtype="float64")
    assert pc.concatenate([a, pc.ones((1, 2), dtype="complex_float32")]).dtype == "complex_float32"
    with pytest.raises(ValueError, match="uint64 and int64"):
        pc.concatenate([pc.ones((1, 2), dtype="uint64"), pc.ones((1, 2), dtype="int64")])


def test_concatenate_errors():
    A = pc.asarray(A_REF)
    with pytest.raises(ValueError, match="need at least one array to concatenate"):
        pc.concatenate([])
    with pytest.raises(ValueError, match="along dimension 1, the array at index 0 has size 4 and the array at index 1 "
                                         "has size 3"):
        pc.concatenate([A, pc.zeros((2, 3))])
    with pytest.raises(ValueError, match="same number of dimensions"):
        pc.concatenate([A, pc.vector([1, 2, 3, 4])])
    with pytest.raises(np.exceptions.AxisError):
        pc.concatenate([A, A], axis=2)
    with pytest.raises(np.exceptions.AxisError):
        pc.concatenate([pc.vector([1]), pc.vector([2])], axis=1)


def test_block():
    A = pc.asarray(A_REF)
    I4 = pc.identity(4, dtype="int64")
    Z = pc.zeros((3, 4), dtype="int64")
    G = pc.block([[A, Z], [I4, I4]])
    assert type(G).__name__ == "BlockMatrix" and (G.block_rows, G.block_cols) == (2, 2)
    np.testing.assert_array_equal(_np(G), np.block([[A_REF, np.zeros((3, 4))], [np.eye(4), np.eye(4)]]))
    # Rows with different column boundaries: a grid of row grids.
    H = pc.block([[A, pc.zeros((3, 2), dtype="int64")], [pc.ones((1, 6), dtype="int64")]])
    ref = np.block([[A_REF, np.zeros((3, 2), np.int64)], [np.ones((1, 6), np.int64)]])
    assert H.shape == ref.shape
    np.testing.assert_array_equal(_np(H), ref)
    np.testing.assert_array_equal(_np(pc.block([[1, 2], [3, 4]])), np.block([[1, 2], [3, 4]]))
    np.testing.assert_array_equal(_np(pc.block([pc.vector([1, 2]), pc.vector([3])])), [1, 2, 3])
    np.testing.assert_array_equal(_np(pc.block([A, A])), np.block([A_REF, A_REF]))
    with pytest.raises(ValueError, match="cannot be empty"):
        pc.block([])
    with pytest.raises(ValueError, match="List depths are mismatched"):
        pc.block([A, [A]])
    with pytest.raises(ValueError, match="along dimension 0"):
        pc.block([[A, pc.zeros((2, 2))]])
