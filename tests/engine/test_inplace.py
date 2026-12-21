"""In place and `out=` (memory plan step 9, catalog 526; python/pycauset/_internal/api/inplace.py,
core/Destination.hpp).

`A op= x` is `op(A, x, out=A)`: the result of the operator, written into A. The oracle is the
operator itself (the atlas checks it against NumPy): over every structure, dtype and view of the
atlas, A op= x either equals A op x bit for bit, in the same object, or raises (the result's
class, dtype or shape is not A's; a dense A takes any class) and leaves A unchanged. The matrix
a view was taken from keeps its values (copy on write). Where the element-wise families write
the result, they write it into A's own storage: no new storage.
"""

from __future__ import annotations

import operator

import pycauset as pc

import numpy as np
import pytest

from tests.atlas import atlas as A

native = pc._native
pytestmark = pytest.mark.filterwarnings("ignore")
MAT_STRUCTURES = [s for s in A.STRUCTURES if s not in ("vector", "unit_vector")]
VIEWS = ["plain", "T", "scaled_float", "conj", "window0", "lazy_sum"]
OPS = [
    ("add", operator.iadd, operator.add, True),
    ("sub", operator.isub, operator.sub, True),
    ("mul", operator.imul, operator.mul, True),
    ("truediv", operator.itruediv, operator.truediv, True),
    ("floordiv", operator.ifloordiv, operator.floordiv, True),
    ("or", operator.ior, operator.or_, True),
    ("add_scalar", operator.iadd, operator.add, False),
    ("mul_scalar", operator.imul, operator.mul, False),
    ("pow_scalar", operator.ipow, operator.pow, False),
]


def _values(m):
    return np.array(np.asarray(m))


def _same(x, y):
    x, y = _values(x), _values(y)
    return x.dtype == y.dtype and x.shape == y.shape and np.array_equal(x, y, equal_nan=x.dtype.kind in "fc")


def _fits(out, r):
    if not isinstance(r, (native.MatrixBase, native.VectorBase)) or r.dtype != out.dtype:
        return False
    if tuple(r.shape) != tuple(out.shape):
        return False
    return type(r) is type(out) or (isinstance(out, native.DenseMatrix) and isinstance(r, native.MatrixBase))


def _storage(m):
    return np.frombuffer(native._storage_buffer(m), dtype=np.uint8).__array_interface__["data"][0]


@pytest.mark.parametrize("structure", MAT_STRUCTURES)
def test_inplace_is_the_operator_written_into_the_matrix(structure):
    checked = raised = 0
    for dtype in A.DTYPES:
        for view in VIEWS:
            for k, (name, iop, op, pair) in enumerate(OPS):
                seed = 11 + 7 * k
                try:
                    base = A.build(structure, dtype, A.reference(structure, dtype, seed), seed)
                    x = A.VIEWS[view][0](base)
                    y = A.build(structure, dtype, A.reference(structure, dtype, seed + 1), seed + 1) if pair else 3
                except Exception:  # (an operand the atlas does not offer)
                    continue
                before, base_before = _values(x), _values(base)
                with np.errstate(all="ignore"):
                    try:
                        want = op(x, y)
                    except Exception as e:
                        with pytest.raises(type(e)):
                            iop(x, y)
                        continue
                    z = x
                    if not _fits(x, want):
                        with pytest.raises((TypeError, ValueError)):
                            z = iop(z, y)
                        assert z is x and _same(x, before), (structure, dtype, view, name)
                        raised += 1
                        continue
                    z = iop(z, y)
                where = (structure, dtype, view, name)
                window = native._is_subview(x)
                assert (z is x) or window, where
                assert _same(z, want), where
                assert type(z) is type(x), where
                if not window:
                    assert _same(x, want), where
                if view != "plain":
                    assert _same(base, base_before), where  # the view's source keeps its values
                checked += 1
    assert checked > 0
    print(structure, checked, "in place,", raised, "refused")


@pytest.mark.parametrize("dtype", ["float64", "float32", "int64", "int16", "complex_float64"])
@pytest.mark.parametrize("structure", ["dense", "triangular", "symmetric", "diagonal"])
def test_inplace_writes_into_the_matrix_storage(dtype, structure):
    m = A.build(structure, dtype, A.reference(structure, dtype, 3), 3)
    y = A.build(structure, dtype, A.reference(structure, dtype, 4), 4)
    p = _storage(m)
    want = m + y
    m += y
    assert _storage(m) == p and _same(m, want)
    want = m * 3
    m *= 3  # a factor: O(1), the same storage
    assert _storage(m) == p and _same(m, want)
    want = m - y
    m -= y  # the factor goes: the storage gets the values
    assert _storage(m) == p and _same(m, want) and complex(m.scalar) == 1


def test_inplace_bits_and_ints():
    rng = np.random.default_rng(5)
    C = pc.causal_matrix(np.triu(rng.random((300, 300)) < 0.3, 1))
    D = pc.causal_matrix(np.triu(rng.random((300, 300)) < 0.3, 1))
    p, want = _storage(C), C | D
    C |= D
    assert _storage(C) == p and _same(C, want)
    C &= D
    assert _same(C, want & D)
    i8 = pc.matrix(np.full((4, 4), 100, dtype=np.int8))
    with pytest.raises(TypeError, match="int16"):  # 200 needs int16: PyCauset widens, never wraps
        i8 += i8
    assert _same(i8, pc.matrix(np.full((4, 4), 100, dtype=np.int8)))
    i = pc.matrix(np.arange(9).reshape(3, 3))
    with pytest.raises(TypeError, match="float64"):  # NumPy's int += float raises too
        i += 1.5
    i += 1
    assert _same(i, pc.matrix(np.arange(9).reshape(3, 3) + 1))


def test_inplace_copy_on_write_and_aliases():
    a = np.arange(36.0).reshape(6, 6)
    M = pc.matrix(a)
    c = M.copy()
    same = M
    M += 1
    assert same is M and _same(M, pc.matrix(a + 1)) and _same(c, pc.matrix(a))
    M += M.T  # reads what another row writes: a new storage, taken by M
    assert _same(M, pc.matrix((a + 1) + (a + 1).T))
    M[0:2, 0:3] += 10  # a window: Python writes the result back
    w = (a + 1) + (a + 1).T
    w[0:2, 0:3] += 10
    assert _same(M, pc.matrix(w))


def test_inplace_read_only_raises_before_work():
    from pycauset.spacetime import MinkowskiDiamond

    C = MinkowskiDiamond(2).sprinkle(50, seed=1).C
    assert not C.writeable
    with pytest.raises(ValueError, match="read-only"):
        C |= C


def test_inplace_vectors():
    v = pc.vector(np.arange(5.0))
    w = v
    v += 1
    v *= 2
    assert w is v and np.array_equal(np.asarray(v), (np.arange(5.0) + 1) * 2)


def test_out_on_functions_and_ufuncs():
    rng = np.random.default_rng(2)
    a, b = rng.random((50, 50)), rng.random((50, 50))
    X, Y = pc.matrix(a), pc.matrix(b)
    out = pc.matrix(np.zeros((50, 50)))
    p = _storage(out)
    assert pc.exp(X, out=out) is out and _same(out, pc.exp(X)) and _storage(out) == p
    assert np.add(X, Y, out=out) is out and _same(out, X + Y) and _storage(out) == p
    assert np.exp(X, out=(out,)) is out and _same(out, pc.exp(X))
    assert pc.add(X, Y, out=out) is out and _same(out, X + Y)
    assert pc.maximum(X, Y, out=out) is out and _same(out, pc.maximum(X, Y))
    assert np.maximum(X, Y, out=out) is out
    with pytest.raises(TypeError, match="no casting"):
        pc.exp(X, out=pc.matrix(np.zeros((50, 50), dtype=np.float32)))
    with pytest.raises(ValueError, match="shape"):
        pc.exp(X, out=pc.matrix(np.zeros((5, 5))))
    with pytest.raises(TypeError, match="out="):
        pc.exp(X, out=np.zeros((50, 50)))
    with pytest.raises(TypeError):  # a dense result into a diagonal: no class but dense takes another's
        pc.exp(X, out=pc.diag(pc.vector(a[0])))
