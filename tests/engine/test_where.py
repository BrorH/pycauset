"""pc.where(c, x, y) and pc.clip with matrix bounds: the zip family's N-operand loop (B9).

NumPy is the oracle for values and dtypes; the classes follow the N-operand structure rule.
"""

import pycauset as pc

import numpy as np
import pytest

DTYPES = ("bool", "int8", "uint8", "int16", "int32", "int64", "uint64", "float16", "float32", "float64",
          "complex64", "complex128")


def _values(dtype, shape, seed):
    rng = np.random.default_rng(seed)
    if dtype == "bool":
        return rng.random(shape) < 0.5
    if dtype.startswith("complex"):
        return (rng.integers(-5, 6, shape) + 1j * rng.integers(-5, 6, shape)).astype(dtype)
    if dtype.startswith("uint"):
        return rng.integers(0, 9, shape).astype(dtype)
    return rng.integers(-5, 6, shape).astype(dtype)


def _same(got, want):
    g = np.asarray(got)
    assert g.dtype == want.dtype, (got.dtype, want.dtype)
    assert np.array_equal(g, want, equal_nan=True)


@pytest.mark.parametrize("dx", DTYPES)
@pytest.mark.parametrize("dy", ("bool", "int8", "uint16", "float32", "complex128"))
def test_where_values_and_dtypes_are_numpys(dx, dy):
    c = _values("bool", (9, 70), 1)
    x, y = _values(dx, (9, 70), 2), _values(dy, (9, 70), 3)
    X, Y = pc.matrix(x), pc.matrix(y)
    # PyCauset's promotion (maximum's): float32 with float64 is float32, uint64 with int8 int64.
    dtype = np.asarray(pc.maximum(X, Y)).dtype if dx != "bool" or dy != "bool" else np.bool_
    _same(pc.where(pc.matrix(c), X, Y), np.where(c, x, y).astype(dtype))


def test_where_broadcasts_and_takes_scalars():
    c = _values("bool", (6, 1), 4)
    x = np.arange(6 * 5, dtype=np.float32).reshape(6, 5)
    y = np.arange(5, dtype=np.float32)[None, :] * -1
    _same(pc.where(pc.matrix(c), pc.matrix(x), pc.matrix(y)), np.where(c, x, y))
    _same(pc.where(pc.matrix(c), pc.matrix(x), 0.5), np.where(c, x, np.float32(0.5)))
    xi = x.astype(np.int8)
    _same(pc.where(pc.matrix(c), 3, pc.matrix(xi)), np.where(c, np.int8(3), xi))
    _same(pc.where(pc.matrix(c), 1, 2.5), np.where(c, 1, 2.5))
    _same(pc.where(pc.matrix(c), 1, 2), np.where(c, 1, 2))
    _same(pc.where(True, pc.matrix(x), 0.0), np.where(True, x, np.float32(0)))
    v = pc.where(pc.vector(np.array([True, False, True])), 1.0, pc.vector(np.array([5.0, 6.0, 7.0])))
    assert isinstance(v, pc.VectorBase)
    assert np.array_equal(np.asarray(v), [1.0, 6.0, 1.0])
    with pytest.raises(ValueError, match="broadcast"):
        pc.where(pc.matrix(np.ones((3, 4), bool)), pc.matrix(np.ones((3, 5))), 0)
    with pytest.raises(ValueError, match="both or neither"):
        pc.where(pc.matrix(c), pc.matrix(x))


def test_where_condition_counts_by_truth_value():
    c = np.array([[0.0, np.nan, -0.0, 2.0, 1e-300]])
    _same(pc.where(pc.matrix(c), 1.0, 0.0), np.where(c, 1.0, 0.0))
    z = np.array([[0j, 1j, 0.5 + 0j]])
    _same(pc.where(pc.matrix(z), 7, 8), np.where(z, 7, 8))


def test_where_on_a_causal_matrix_picks_two_values_and_keeps_its_triangle():
    n = 300
    bits = np.triu(np.random.default_rng(5).random((n, n)) < 0.3, 1)
    C = pc.causal_matrix(bits)
    r = pc.where(C, 2.5, 0.0)
    assert type(r).__name__ == "TriangularMatrix"
    _same(r, np.where(bits, 2.5, 0.0))
    r = pc.where(C, 1.0, -1.0)  # 0 where C is 0 no longer: dense
    assert type(r).__name__ == "DenseMatrix"
    _same(r, np.where(bits, 1.0, -1.0))
    _same(pc.where(C, True, False), np.where(bits, True, False))
    ones = np.ones((n, n), np.int16)
    _same(pc.where(C.T, 3, pc.matrix(ones)), np.where(bits.T, np.int16(3), ones))
    _same(pc.where(C, C.T, C), np.where(bits, bits.T, bits))  # bits picking bits: a bool result


def test_where_keeps_shared_zero_patterns_and_mirrors():
    t = np.triu(np.arange(1.0, 17.0).reshape(4, 4))
    T = pc._native._pack_as(pc.matrix(t), "triangular", True)
    c = np.random.default_rng(6).random((4, 4)) < 0.5
    r = pc.where(pc.matrix(c), T, 0.0)
    assert type(r).__name__ == "TriangularMatrix"
    _same(r, np.where(c, t, 0.0))
    assert type(pc.where(pc.matrix(c), T, T * 2)).__name__ == "TriangularMatrix"
    assert type(pc.where(pc.matrix(c), T, 1.0)).__name__ == "DenseMatrix"
    s = t + t.T
    S = pc._native._pack_as(pc.matrix(s), "symmetric")
    cs = c | c.T
    Cs = pc._native._pack_as(pc.matrix(cs), "symmetric")
    r = pc.where(Cs, S, S * 3)
    assert type(r).__name__ == "SymmetricMatrix"
    _same(r, np.where(cs, s, s * 3))
    assert type(pc.where(pc.matrix(c), S, S * 3)).__name__ == "DenseMatrix"  # c not symmetric
    d = np.diag([1.0, 2.0, 3.0, 4.0])
    D = pc._native._pack_as(pc.matrix(d), "diagonal")
    r = pc.where(pc.matrix(c), D, 0.0)
    assert type(r).__name__ == "DiagonalMatrix"
    _same(r, np.where(c, d, 0.0))


def test_where_widens_nothing_and_refuses_uint64_past_int64():
    x = np.array([[1, 2]], dtype=np.uint64)
    y = np.array([[-1, -2]], dtype=np.int64)
    c = np.array([[True, False]])
    r = pc.where(pc.matrix(c), pc.matrix(x), pc.matrix(y))
    assert r.dtype == "int64" and np.array_equal(np.asarray(r), [[1, -2]])  # NumPy: float64
    with pytest.raises(OverflowError):
        pc.where(pc.matrix(c), pc.matrix(np.array([[2**63, 0]], np.uint64)), pc.matrix(y))


def test_where_on_a_block_matrix_is_per_tile():
    a, o = pc.matrix(np.eye(2) * 2), pc.matrix(np.zeros((2, 2)))
    B = pc.matrix(((a, o), (o, a)))
    X = np.eye(4) * 2
    _same(pc.where(B, B, -1.0), np.where(X, X, -1.0))


def test_where_out_of_core(tmp_path):
    n = 600
    x = np.random.default_rng(7).random((n, n))
    previous, old_dir = pc._native._set_thread_placement(-1), pc._storage_root()
    pc.set_backing_dir(tmp_path)
    pc._native._set_thread_placement(1)  # every new matrix is file-backed
    try:
        X = pc.matrix(x)
        r = pc.where(X > 0.5, X, -X)
        assert r.backing_file.endswith(".pycauset-tmp")
        _same(r, np.where(x > 0.5, x, -x))
    finally:
        pc._native._set_thread_placement(previous)
        pc.set_backing_dir(old_dir)


@pytest.mark.parametrize("dtype", ("int8", "uint16", "int64", "float16", "float32", "float64", "complex128"))
def test_clip_with_matrix_bounds_is_numpys(dtype):
    a = _values(dtype, (7, 40), 8)
    lo, hi = _values(dtype, (7, 40), 9), _values(dtype, (1, 40), 10)
    _same(pc.clip(pc.matrix(a), pc.matrix(lo), pc.matrix(hi)), np.clip(a, lo, hi))
    _same(pc.clip(pc.matrix(a), pc.matrix(lo), 3), np.clip(a, lo, np.array(3, dtype)))
    _same(pc.clip(pc.matrix(a), 1, pc.matrix(hi)), np.clip(a, np.array(1).astype(dtype), hi))
    _same(pc.clip(pc.matrix(a), None, pc.matrix(hi)), np.clip(a, None, hi))


def test_clip_with_matrix_bounds_nan_bool_and_classes():
    a = np.array([[1.0, np.nan, -3.0, 7.0]])
    lo = np.array([[0.0, 0.0, np.nan, 8.0]])
    _same(pc.clip(pc.matrix(a), pc.matrix(lo), 2.0), np.clip(a, lo, 2.0))
    b = np.array([[True, False, True, False]])
    _same(pc.clip(pc.matrix(b), pc.matrix(~b), pc.matrix(b)), np.clip(b, ~b, b))
    t = np.triu(np.arange(1.0, 17.0).reshape(4, 4))
    T = pc._native._pack_as(pc.matrix(t), "triangular", True)
    r = pc.clip(T, -1.0, T * 0.5)
    assert type(r).__name__ == "TriangularMatrix"
    _same(r, np.clip(t, -1.0, t * 0.5))
    assert type(pc.clip(T, 1.0, T * 0.5)).__name__ == "DenseMatrix"
    s = t + t.T
    S = pc._native._pack_as(pc.matrix(s), "symmetric")
    r = pc.clip(S, 2.0, S * 0.5)
    assert type(r).__name__ == "SymmetricMatrix"
    _same(r, np.clip(s, 2.0, s * 0.5))


def test_clip_dtype_of_mixed_operands_does_not_depend_on_their_order():
    # float32 with float64 stays float32 (DType System.md) while float32 with int32 is float64: a
    # left fold of the three gave clip(f32, i32, f32) float32 and clip(f32, f32, i32) float64.
    f = np.array([[1.5, -2.0, 4.0]], np.float32)
    i = np.array([[1, 0, 2]], np.int32)
    g = np.array([[3.0, 3.0, 3.0]], np.float32)
    dtypes = {str(pc.clip(pc.matrix(x), pc.matrix(y), pc.matrix(z)).dtype)
              for x, y, z in ((f, i, g), (f, g, i), (g, f, i))}
    assert dtypes == {"float64"}
    # A Python scalar bound is weak against the matrices together, as NumPy's (NEP 50).
    _same(pc.clip(pc.matrix(f), pc.matrix(i), 3), np.clip(f, i, 3))
    b, u = np.array([[True, False, True]]), np.array([[2, 0, 1]], np.uint8)
    _same(pc.clip(pc.matrix(b), pc.matrix(u), 3), np.clip(b, u, 3))


@pytest.mark.parametrize("x, y", [(2.5, 0.0), (np.float32(2.5), 1), (2, np.int8(1))])
def test_where_of_a_vector_with_two_scalars_is_a_vector(x, y):
    # NumPy's (n,): the strong scalar was imported as a 1 x 1 matrix, so the result was a 1 x n
    # matrix (the atlas compared it after a reshape to NumPy's shape and passed it).
    c = np.array([0.0, 1.5, 0.0, -2.0])
    got = pc.where(pc.vector(c), x, y)
    want = np.where(c, x, y)
    assert got.shape == want.shape
    _same(got, want)
