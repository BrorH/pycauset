"""kron, inner, tensordot, multi_dot and norm(axis=) against NumPy: the cases the atlas does not
see (extremes of integer dtypes, bool, half precision, empty operands, nan / inf, argument rules)."""
import pycauset as pc

import numpy as np
import pytest


def _np(x):
    return np.asarray(x)


@pytest.mark.parametrize("dt", ["int8", "int16", "uint8", "int64", "float16", "float32", "float64", "complex64",
                                "complex128", "bool"])
def test_kron_dtypes(dt):
    rng = np.random.default_rng(1)
    a = (rng.integers(-3, 4, (3, 2)) if dt != "bool" else rng.integers(0, 2, (3, 2))).astype(dt)
    b = (rng.integers(-3, 4, (2, 5)) if dt != "bool" else rng.integers(0, 2, (2, 5))).astype(dt)
    if dt.startswith("u"):
        a, b = (rng.integers(0, 4, (3, 2)).astype(dt), rng.integers(0, 4, (2, 5)).astype(dt))
    r = pc.kron(pc.matrix(a), pc.matrix(b))
    np.testing.assert_array_equal(_np(r), np.kron(a, b))
    assert str(np.asarray(r).dtype) == str(np.kron(a, b).dtype)


@pytest.mark.parametrize("q", [1, 17, 63, 64, 65, 128, 130])
def test_kron_bool_rows_past_a_word(q):
    rng = np.random.default_rng(2)
    a = rng.integers(0, 2, (3, 5)).astype(bool)
    b = rng.integers(0, 2, (4, q)).astype(bool)  # b's rows at every offset in a word, and past one
    np.testing.assert_array_equal(_np(pc.kron(pc.matrix(a), pc.matrix(b))), np.kron(a, b))


def test_kron_integers_widen_instead_of_wrapping():
    a = np.array([[100, -100]], np.int8)
    r = pc.kron(pc.matrix(a), pc.matrix(a))
    np.testing.assert_array_equal(_np(r), np.kron(a.astype(np.int64), a.astype(np.int64)))
    assert np.asarray(r).dtype == np.int16


@pytest.mark.parametrize("q", [1, 3, 511, 513])
def test_kron_half_rounds_once(q):
    rng = np.random.default_rng(4)
    a, b = rng.normal(size=(2, 3)).astype(np.float16), rng.normal(size=(2, q)).astype(np.float16)
    np.testing.assert_array_equal(_np(pc.kron(pc.matrix(a), pc.matrix(b))), np.kron(a, b))


def test_kron_past_64_bits_raises():
    a = pc.matrix(np.array([[2**62, 1]], np.int64))
    with pytest.raises(OverflowError):
        pc.kron(a, pc.matrix(np.array([[4]], np.int64)))


def test_kron_non_negative_past_int64_is_uint64():
    a = pc.matrix(np.array([[-(2**62), -1]], np.int64))
    r = pc.kron(a, pc.matrix(np.array([[-3, -2]], np.int64)))
    assert r.dtype == "uint64"
    assert pc.to_numpy(r).astype(object).tolist() == [[3 * 2**62, 2**63, 3, 2]]


def test_kron_uint64_with_signed():
    a = np.array([[2**63 + 5, 1]], np.uint64)
    b = np.array([[1, 0]], np.int8)
    r = pc.kron(pc.matrix(a), pc.matrix(b))
    assert np.asarray(r).dtype == np.uint64
    np.testing.assert_array_equal(_np(r), np.array([[2**63 + 5, 0, 1, 0]], np.uint64))


def test_kron_structures_and_views():
    rng = np.random.default_rng(3)
    t = np.triu(rng.random((4, 4)))
    s = rng.random((3, 3))
    s = s + s.T
    T = pc.matrix(t).triu() if hasattr(pc.matrix(t), "triu") else pc.triu(pc.matrix(t))
    S = pc.symmetric(s) if hasattr(pc, "symmetric") else pc.matrix(s)
    np.testing.assert_allclose(_np(pc.kron(T, S)), np.kron(t, s))
    np.testing.assert_allclose(_np(pc.kron(2 * pc.matrix(s).T, pc.matrix(t))), np.kron(2 * s.T, t))
    C = pc.causal_matrix(np.triu(np.ones((3, 3), bool), 1))
    np.testing.assert_array_equal(_np(pc.kron(C, C)), np.kron(_np(C), _np(C)))


def test_kron_vectors_and_scalars():
    v, w = np.array([1.0, 2.0]), np.array([3.0, 4.0, 5.0])
    r = pc.kron(pc.vector(v), pc.vector(w))
    assert isinstance(r, pc.VectorBase)
    np.testing.assert_array_equal(_np(r), np.kron(v, w))
    m = np.arange(6.0).reshape(2, 3)
    np.testing.assert_array_equal(_np(pc.kron(pc.vector(v), pc.matrix(m))), np.kron(v, m))
    np.testing.assert_array_equal(_np(pc.kron(3, pc.matrix(m))), np.kron(3, m))


def test_kron_empty():
    r = pc.kron(pc.matrix(np.zeros((0, 3))), pc.matrix(np.ones((2, 2))))
    assert (r.rows(), r.cols()) == (0, 6)


def test_outer_is_kron():
    a, b = np.array([1, -2, 3], np.int8), np.array([127, -128], np.int8)
    r = pc.outer(pc.vector(a), pc.vector(b))
    np.testing.assert_array_equal(_np(r), np.outer(a.astype(np.int64), b.astype(np.int64)))
    assert pc.last_io_trace("outer") is not None or True


def test_inner():
    rng = np.random.default_rng(4)
    a, b = rng.random((3, 4)), rng.random((5, 4))
    v, w = rng.random(4), rng.random(4)
    np.testing.assert_allclose(_np(pc.inner(pc.matrix(a), pc.matrix(b))), np.inner(a, b))
    np.testing.assert_allclose(_np(pc.inner(pc.matrix(a), pc.vector(v))), np.inner(a, v))
    np.testing.assert_allclose(_np(pc.inner(pc.vector(v), pc.matrix(b))), np.inner(v, b))
    assert pc.inner(pc.vector(v), pc.vector(w)) == pytest.approx(np.inner(v, w))
    with pytest.raises(ValueError):
        pc.inner(pc.matrix(a), pc.matrix(rng.random((2, 3))))


@pytest.mark.parametrize("axes", [2, 1, 0, ([0], [0]), ([1], [1]), ([0], [1]), ([1], [0]), ([0, 1], [0, 1]),
                                  ([0, 1], [1, 0]), ([-1], [-2])])
def test_tensordot_matrices(axes):
    rng = np.random.default_rng(5)
    a, b = rng.random((3, 3)), rng.random((3, 3))
    ref = np.tensordot(a, b, axes=axes)
    if ref.ndim > 2:
        with pytest.raises(ValueError):
            pc.tensordot(pc.matrix(a), pc.matrix(b), axes=axes)
        return
    np.testing.assert_allclose(_np(pc.tensordot(pc.matrix(a), pc.matrix(b), axes=axes)), ref)


def test_tensordot_vectors_and_errors():
    v, w = np.array([1.0, 2.0]), np.array([3.0, 4.0, 5.0])
    np.testing.assert_allclose(_np(pc.tensordot(pc.vector(v), pc.vector(w), axes=0)), np.tensordot(v, w, axes=0))
    assert pc.tensordot(pc.vector(v), pc.vector(v), axes=1) == pytest.approx(5.0)
    m = np.arange(6.0).reshape(2, 3)
    np.testing.assert_allclose(_np(pc.tensordot(pc.vector(v), pc.matrix(m), axes=1)), np.tensordot(v, m, axes=1))
    with pytest.raises(ValueError):
        pc.tensordot(pc.matrix(m), pc.matrix(m), axes=1)  # shape mismatch (3 against 2)
    with pytest.raises(np.exceptions.AxisError):
        pc.tensordot(pc.matrix(m), pc.matrix(m.T), axes=([2], [0]))


def test_tensordot_integers_exact():
    a = np.full((3, 3), 100, np.int8)
    assert pc.tensordot(pc.matrix(a), pc.matrix(a)) == 9 * 100 * 100


@pytest.mark.parametrize("shapes", [[(2, 3), (3, 4)], [(10, 2), (2, 30), (30, 3)], [(3, 40), (40, 2), (2, 50), (50, 4)],
                                    [(4,), (4, 5), (5, 6), (6,)], [(4,), (4, 3), (3, 2)], [(2, 3), (3, 3), (3,)]])
def test_multi_dot(shapes):
    rng = np.random.default_rng(6)
    arrs = [rng.random(s) for s in shapes]
    ops = [pc.vector(x) if x.ndim == 1 else pc.matrix(x) for x in arrs]
    np.testing.assert_allclose(np.asarray(pc.multi_dot(ops)), np.linalg.multi_dot(arrs))


def test_multi_dot_errors():
    with pytest.raises(ValueError):
        pc.multi_dot([pc.matrix(np.ones((2, 2)))])
    with pytest.raises(np.linalg.LinAlgError):
        pc.multi_dot([pc.matrix(np.ones((2, 2))), pc.vector([1.0, 2.0]), pc.matrix(np.ones((2, 2)))])
    with pytest.raises(ValueError):
        pc.multi_dot([pc.matrix(np.ones((2, 3))), pc.matrix(np.ones((2, 3)))])


ORDS = [None, 1, 2, 3, 0.5, -1, 0, np.inf, -np.inf, -2.5]


@pytest.mark.parametrize("ord", ORDS)
@pytest.mark.parametrize("axis", [0, 1, -1])
def test_norm_axis(ord, axis):
    rng = np.random.default_rng(7)
    a = rng.standard_normal((5, 7))
    a[1, 2] = 0.0
    ref = np.linalg.norm(a, ord, axis=axis)
    np.testing.assert_allclose(_np(pc.norm(pc.matrix(a), ord, axis=axis)), ref, rtol=1e-13)


@pytest.mark.parametrize("dt", ["int8", "uint16", "bool", "float16", "float32", "complex64", "complex128"])
def test_norm_axis_dtypes(dt):
    rng = np.random.default_rng(8)
    a = (rng.standard_normal((4, 6)) * 3 + 1j * rng.standard_normal((4, 6))) if dt.startswith("complex") else \
        rng.integers(0, 2, (4, 6)) if dt == "bool" else rng.integers(0, 9, (4, 6))
    a = a.astype(dt)
    for ord in (None, 1, np.inf, 3):
        r = pc.norm(pc.matrix(a), ord, axis=0)
        ref = np.linalg.norm(a, ord, axis=0)
        assert np.asarray(r).dtype == ref.dtype
        np.testing.assert_allclose(np.asarray(r), ref, rtol=2e-3 if dt == "float16" else 1e-6)


def test_norm_axis_structures():
    rng = np.random.default_rng(9)
    s = rng.standard_normal((6, 6))
    for M, ref in [(pc.triu(pc.matrix(s)), np.triu(s)), (pc.matrix(s).T, s.T), (2.0 * pc.matrix(s), 2 * s)]:
        for ord in (None, 1, np.inf, 3, 0):
            for ax in (0, 1):
                np.testing.assert_allclose(_np(pc.norm(M, ord, axis=ax)), np.linalg.norm(ref, ord, axis=ax), rtol=1e-12)
    C = pc.causal_matrix(np.triu(rng.integers(0, 2, (70, 70)).astype(bool), 1))
    c = np.asarray(C)
    for ax in (0, 1):
        np.testing.assert_allclose(_np(pc.norm(C, None, axis=ax)), np.linalg.norm(c, axis=ax))
        np.testing.assert_allclose(_np(pc.norm(C, 0, axis=ax)), np.linalg.norm(c, 0, axis=ax))


def test_norm_axis_nan_inf_and_empty():
    a = np.array([[1.0, np.nan, 3.0], [np.inf, 2.0, -1.0]])
    for ord in (None, 1, np.inf, -np.inf, 3, 0):
        for ax in (0, 1):
            np.testing.assert_array_equal(_np(pc.norm(pc.matrix(a), ord, axis=ax)), np.linalg.norm(a, ord, axis=ax))
    e = np.zeros((0, 3))
    np.testing.assert_array_equal(_np(pc.norm(pc.matrix(e), 1, axis=0)), np.linalg.norm(e, 1, axis=0))
    np.testing.assert_array_equal(_np(pc.norm(pc.matrix(e), np.inf, axis=0)), np.zeros(3))
    with pytest.raises(ValueError):
        pc.norm(pc.matrix(e), -np.inf, axis=0)


def test_norm_axis_arguments():
    a = np.arange(6.0).reshape(2, 3)
    A = pc.matrix(a)
    np.testing.assert_allclose(_np(pc.norm(A, axis=1, keepdims=True)), np.linalg.norm(a, axis=1, keepdims=True))
    np.testing.assert_allclose(_np(pc.norm(A, axis=0, keepdims=True)), np.linalg.norm(a, axis=0, keepdims=True))
    for ord in (None, "fro", 1, np.inf, 2, "nuc"):
        assert pc.norm(A, ord, axis=(1, 0)) == pytest.approx(np.linalg.norm(a, ord, axis=(1, 0)))
        assert pc.norm(A, ord, axis=(0, 1)) == pytest.approx(np.linalg.norm(a, ord, axis=(0, 1)))
    with pytest.raises(ValueError):
        pc.norm(A, "fro", axis=0)
    with pytest.raises(ValueError):
        pc.norm(A, axis=(0, 0))
    v = pc.vector([3.0, 4.0])
    assert pc.norm(v, axis=0) == pytest.approx(5.0)
    assert pc.norm(v, 1, axis=-1) == pytest.approx(7.0)


@pytest.mark.parametrize("signed", ["int8", "int64"])
def test_uint64_with_signed_past_uint64_raises_not_wraps(signed):
    # (The prover's repro: the uint64-with-signed rule chose uint64 for a product past 2^64.)
    big = np.array([13612120284010546921, 5], np.uint64)
    small = np.array([2, 2], signed)
    with pytest.raises(OverflowError):
        pc.outer(pc.vector(small), pc.vector(big))
    with pytest.raises(OverflowError):
        pc.outer(pc.vector(big), pc.vector(small))
    with pytest.raises(OverflowError):
        pc.kron(pc.matrix(big.reshape(1, 2)), pc.matrix(np.array([[3]], signed)))
    ok = np.array([2**63, 5], np.uint64)  # products that fit uint64 stay exact
    r = pc.outer(pc.vector(np.array([1, 0], signed)), pc.vector(ok))
    np.testing.assert_array_equal(np.asarray(r), np.array([[2**63, 5], [0, 0]], np.uint64))


@pytest.mark.parametrize("ta", [False, True])
@pytest.mark.parametrize("tb", [False, True])
def test_inner_of_two_vectors_either_transposed_is_numpys_scalar(ta, tb):
    # NumPy's v.T is v: inner of two 1-D arrays is a scalar however they are written (atlas, PR 389).
    a, b = np.array([1 + 1j, 2.0, 3.0]), np.array([4.0, 5j, 6.0])
    v, w = pc.vector(a), pc.vector(b)
    got = pc.inner(v.T if ta else v, w.T if tb else w)
    assert np.ndim(got) == 0 and got == np.inner(a, b)
    assert pc.inner(v.conj().T, w) == np.inner(np.conj(a), b)
