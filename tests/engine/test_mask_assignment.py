"""M[mask] = value and v[mask] = value: the mask's own bits walked as the values are written, NumPy the oracle."""

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import pinned_room

nat = pc._native

N = 203
RNG = np.random.default_rng(1)
X = RNG.integers(-50, 50, (N, N))
MASK = RNG.random((N, N)) < 0.3
DTYPES = ["bool", "int8", "uint16", "int64", "float16", "float32", "float64", "complex64", "complex128"]


def _masks(m):
    """The same mask in every form that is read in another way."""
    bits = pc.matrix(m)
    return {
        "numpy": m,
        "numpy, strided": np.repeat(m, 2, axis=1)[:, ::2],
        "numpy, by columns": np.asfortranarray(m),
        "bits": bits,
        "transposed bits": pc.matrix(m.T).T,
        "pending comparison": pc.matrix(m.astype("float64")) > 0.5,
    }


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
def test_every_mask_form_writes_as_numpy(dtype, turned):
    x = X.astype(dtype)
    count = int(MASK.sum())
    values = [np.asarray(1, dtype)[()], RNG.integers(0, 2, count).astype(dtype), np.ones(1, dtype)]
    for form, mask in _masks(MASK).items():
        for value in values:
            a = pc.matrix(x.T).T if turned else pc.matrix(x)
            kept = a.T
            want = x.copy()
            a[mask] = value
            want[MASK] = value
            np.testing.assert_array_equal(np.asarray(a), want, err_msg=form)
            np.testing.assert_array_equal(np.asarray(kept), x.T, err_msg=f"{form}: a view that shared the storage")


@pytest.mark.parametrize("value", [True, False])
@pytest.mark.parametrize("key", ["itself", "its transpose", "a view of it"])
def test_a_mask_that_is_the_target(key, value):
    a = pc.matrix(MASK)
    mask = {"itself": a, "its transpose": a.T, "a view of it": a.T.T}[key]
    want = MASK.copy()
    want[MASK.T if key == "its transpose" else MASK] = value
    a[mask] = value
    np.testing.assert_array_equal(np.asarray(a), want)


def _strict_upper(x):
    return np.triu(x, 1)


CLASSES = {
    "diagonal": (lambda x: pc.diag(np.diag(x).copy()), lambda x: np.diag(np.diag(x)),
                 lambda m: m & np.eye(N, dtype=bool)),
    "triangular": (lambda x: pc.triu(pc.matrix(x)), np.triu, np.triu),
    "causal": (lambda x: pc.causal_matrix(_strict_upper(x != 0)), lambda x: _strict_upper(x != 0), _strict_upper),
    "symmetric": (lambda x: (lambda a: a + a.T)(pc.matrix(x)), lambda x: x + x.T, lambda m: m | m.T),
}


@pytest.mark.parametrize("name", CLASSES)
def test_a_structured_class_takes_a_mask(name):
    make, dense, allowed = CLASSES[name]
    x = X.astype("float64")
    inside = allowed(MASK)
    for form, mask in _masks(inside).items():
        m, want = make(x), np.asarray(dense(x)).copy()
        kept = m.T
        m[mask] = 1
        want[inside] = 1
        np.testing.assert_array_equal(np.asarray(m), want, err_msg=form)
        np.testing.assert_array_equal(np.asarray(kept), np.asarray(dense(x)).T)
        values = want[inside]  # (its own values are mirrors of each other)
        m[mask] = values
        np.testing.assert_array_equal(np.asarray(m), want, err_msg=form)


@pytest.mark.parametrize("name", ["diagonal", "triangular", "causal", "symmetric"])
def test_a_refused_mask_write_changes_nothing(name):
    """A value the class cannot hold at a later position: nothing before it is written (each class checks every value
    first; a diagonal matrix wrote element by element and took its elements back)."""
    m = CLASSES[name][0](X.astype("float64"))
    before = np.asarray(m).copy()
    count = int(MASK.sum())
    with pytest.raises(ValueError):
        m[pc.matrix(MASK)] = np.ones(count) if name != "symmetric" else np.arange(count, dtype="float64")
    np.testing.assert_array_equal(np.asarray(m), before)
    with pytest.raises(ValueError, match="broadcast"):
        m[MASK] = np.ones(count + 1)
    np.testing.assert_array_equal(np.asarray(m), before)


@pytest.mark.parametrize("as_vector", [False, True])
@pytest.mark.parametrize("dtype", ["bool", "int16", "float64"])
def test_a_vectors_mask(dtype, as_vector):
    n = 300_001  # (a row longer than a piece of a mask)
    x = RNG.integers(0, 3, n).astype(dtype)
    m = RNG.random(n) < 0.4
    key = pc.vector(m) if as_vector else m
    v = pc.vector(x)
    for value in (1, RNG.integers(0, 2, int(m.sum())).astype(dtype)):
        v[key] = value
        x[m] = value
        np.testing.assert_array_equal(np.asarray(v), x)
    w = 2 * pc.vector(x.astype("float64"))
    w[key] = 7.0
    want = 2 * x.astype("float64")
    want[m] = 7.0
    np.testing.assert_array_equal(np.asarray(w), want)
    with pytest.raises(ValueError):
        v[key] = np.ones(int(m.sum()) + 1, dtype)


@pytest.mark.parametrize("bits", [False, True])
def test_a_mask_write_makes_no_positions(bits):
    """Catalog 882: the two positions of every element written, 16 bytes each, were made first (twice)."""
    n = 1500
    x = np.ones((n, n))
    mask = x > 0
    with pinned_room(1 << 30):
        a, m = pc.matrix(x), pc.matrix(mask) if bits else mask
        nat._debug_kernel_log_start()
        try:
            a[m] = 2.0
        finally:
            log = nat._debug_kernel_log_stop()
    plans = [line for line in log if line.startswith("plan: ")]
    assert plans and not any("positions" in line for line in log), log
    assert (np.asarray(a) == 2.0).all()


@pytest.mark.parametrize("make", [lambda x: pc.matrix(x), lambda x: pc.matrix(x).T, lambda x: pc.matrix(x)[3:90, 5:77],
                                  lambda x: pc.triu(pc.matrix(x)), lambda x: (lambda a: a + a.T)(pc.matrix(x)),
                                  lambda x: (lambda a: a - a.T)(pc.matrix(x)), lambda x: pc.diag(np.diag(x).copy())])
@pytest.mark.parametrize("dtype", ["int8", "float32", "float64", "complex64"])
def test_a_write_into_a_scaled_view_keeps_its_other_values(make, dtype):
    """The view's factor is folded into its storage by the shared conversion before the write."""
    source = make(X.astype(dtype))
    factor = 3 if dtype == "int8" else (1 - 2j) if dtype == "complex64" else 2.5
    view = source * factor
    want = np.asarray(view).copy()
    before = np.asarray(source).copy()
    view[2, 2] = 0
    want[2, 2] = 0
    np.testing.assert_array_equal(np.asarray(view), want)
    view[4:5, 4:5] = 0
    want[4:5, 4:5] = 0
    np.testing.assert_array_equal(np.asarray(view), want)
    np.testing.assert_array_equal(np.asarray(source), before)
