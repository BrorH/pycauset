"""Pickling (multiprocessing, joblib, copy.deepcopy) carries the storage as stored: never the
dense logical matrix (hidden.md 2: a diagonal at n = 5000 pickled 200 MB, the lazy iΔ 256 MB)."""
import copy
import pickle
import warnings

import pycauset as pc
from pycauset._internal.context import native as _native

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _lazy():
    """Bit views exist (PYCAUSET_LAZY=0 writes C - C.T and the Pauli-Jordan operator out)."""
    before = _native._get_lazy()
    _native._set_lazy(True)
    yield
    _native._set_lazy(before)


def _same(a, b):
    assert type(a) is type(b)
    assert str(a.dtype) == str(b.dtype)
    x, y = np.asarray(a), np.asarray(b)
    assert x.shape == y.shape and x.dtype == y.dtype
    np.testing.assert_array_equal(x, y)
    # Bit for bit, signed zeros and nan payloads included.
    assert x.tobytes() == y.tobytes()


def _causet(n=1200):
    """A causal set of stored bits (a sprinkle's, copied: a sprinkle itself holds points)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pc.PyCausetPerformanceWarning)
        bits = pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=3).C.copy()
    return pc.causet(bits, validate=False)


@pytest.mark.parametrize("protocol", [4, 5])
def test_pickles_are_the_size_of_the_storage(protocol):
    n = 3000
    c = _causet(n)
    bits = n * n // 16  # the strict triangle's bits, about n^2 / 16 bytes
    cases = {
        "diagonal": (pc.diag(np.arange(n, dtype=float)), 8 * n),
        "identity": (3 * pc.identity(n), 0),
        "causal": (c.C, bits),
        "pauli_jordan": (c.pauli_jordan(), bits),
        "C - C.T": (c.C - c.C.T, bits),
        "0.5 * C": (0.5 * c.C, bits),
    }
    for name, (obj, stored) in cases.items():
        size = len(pickle.dumps(obj, protocol=protocol))
        assert size < 1.2 * stored + 4096, (name, size, stored)
        _same(obj, pickle.loads(pickle.dumps(obj, protocol=protocol)))


def test_a_lazy_bit_view_comes_back_lazy():
    c = _causet()
    for v in (c.pauli_jordan(), c.C + c.C.T, (2 * c.C).T, 1j * (c.C - c.C.T)):
        r = pickle.loads(pickle.dumps(v))
        assert _native._debug_is_closure(r)
        _same(v, r)
        _same(v, copy.deepcopy(v))


def test_a_written_bit_view_pickles_its_values():
    c = _causet(50)
    v = c.C - c.C.T
    v[0, 1] = 7
    r = pickle.loads(pickle.dumps(v))
    _same(v, r)
    assert r[0, 1] == 7 and r[1, 0] == -7


DTYPES = ["bool", "int8", "uint16", "int32", "int64", "float16", "float32", "float64", "complex64", "complex128"]


@pytest.mark.parametrize("dtype", DTYPES)
def test_every_class_and_view_round_trips_bit_for_bit(dtype):
    rng = np.random.default_rng(1)
    n = 9
    a = rng.integers(0, 3, (n, n)).astype(dtype) if dtype == "bool" or "int" in dtype else \
        (rng.standard_normal((n, n)) * 3).astype(dtype)
    a.flat[5] = -0.0 if a.dtype.kind in "fc" else a.flat[5]
    objs = [pc.matrix(a), pc.vector(a[0]), pc.diag(a[0]), pc.identity(n, dtype=dtype)]
    for structure in ("triangular", "symmetric", "antisymmetric", "hermitian", "skew_hermitian"):
        try:
            objs.append(_native._pack_as(pc.matrix(a), structure, True))
        except (TypeError, ValueError):
            pass
    views = []
    for o in objs:
        views += [o, o.T, o[1:4]]
        try:
            views.append(o * 2)
        except (TypeError, ValueError):
            pass
        if a.dtype.kind == "c":
            views.append(o.conj())
    for v in views:
        for protocol in (2, 5):
            _same(v, pickle.loads(pickle.dumps(v, protocol=protocol)))


def test_a_pickled_copy_is_independent():
    m = pc.diag(np.arange(4.0))
    r = copy.deepcopy(m)
    r[1, 1] = 9.0
    assert m[1, 1] == 1.0
    c = _causet(40)
    r = pickle.loads(pickle.dumps(c.C))
    assert r[0, 1] == c.C[0, 1]


def test_a_closed_matrix_does_not_pickle():
    m = pc.matrix(np.eye(3))
    m.close()
    with pytest.raises(ValueError, match="closed"):
        pickle.dumps(m)
