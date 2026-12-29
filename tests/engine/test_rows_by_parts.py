"""The shared row reader gives blocks of rows and parts of rows (math/ViewRead.hpp read_rows): a gather of
long rows reads and holds the parts it needs, never a whole row a thread (catalog 875), and one of
short rows reads them many at a time. Values against NumPy, scratch against the plan's own count."""
import pycauset as pc

import numpy as np
import pytest

LONG = 150_001  # (past the 65,536 values a gather reads of a row at once)
RAGGED = {"run": np.arange(70, LONG - 13), "step": np.arange(5, LONG, 7),
          "far": np.array([0, 3, 90_000, 90_001, LONG - 1]),
          "back": np.arange(LONG - 1, -1, -1), "repeated": np.array([9, 9, 140_000, 9])}


def to_np(x):
    return np.asarray(pc.to_numpy(x))


def data(dtype, shape):
    rng = np.random.default_rng(5)
    x = rng.integers(0, 2 if dtype == "bool" else 9, shape)
    x[rng.random(shape) < 0.3] = 0
    x = x.astype(dtype)
    return x + 1j * x[..., ::-1] if np.dtype(dtype).kind == "c" else x


@pytest.mark.parametrize("dtype", ["bool", "int8", "uint64", "float16", "float32", "float64", "complex64"])
def test_long_rows(dtype):
    a = data(dtype, (3, LONG))
    A = pc.matrix(a)
    shuffled = np.random.default_rng(1).permutation(LONG)
    for m, ref in ((A, a), (A.T, a.T), (A.conj(), a.conj())):
        np.testing.assert_array_equal(to_np(m.flatten()), ref.flatten())
        np.testing.assert_array_equal(to_np(m.reshape(LONG, 3)), ref.reshape(LONG, 3))
    for cols in (*RAGGED.values(), shuffled):
        np.testing.assert_array_equal(to_np(A[:, cols]), a[:, cols])
        np.testing.assert_array_equal(to_np(A.T[cols]), a.T[cols])
        np.testing.assert_array_equal(to_np(A[np.full(len(cols), 1), cols]), a[1, cols])
    for got, want in zip(pc.nonzero(A), np.nonzero(a)):
        np.testing.assert_array_equal(to_np(got), want)
    if dtype != "bool":
        np.testing.assert_array_equal(to_np((A * 3).flatten()), (a * np.asarray(3, a.dtype)).flatten())


@pytest.mark.parametrize("shape", [(200_000, 1), (50_001, 3), (2_000, 70)])
@pytest.mark.parametrize("dtype", ["bool", "int16", "float16", "float64"])
def test_short_rows(dtype, shape):
    a = data(dtype, shape)
    A = pc.matrix(a)
    rows = np.sort(np.random.default_rng(2).integers(0, shape[0], 5_000))
    np.testing.assert_array_equal(to_np(A.flatten()), a.flatten())
    np.testing.assert_array_equal(to_np(A.reshape(1, -1)), a.reshape(1, -1))
    np.testing.assert_array_equal(to_np(A[rows]), a[rows])
    np.testing.assert_array_equal(to_np(pc.flatnonzero(A)), np.flatnonzero(a))


def classes():
    n = 260
    x = data("float64", (n, n))
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=4).C
    s = np.triu(x) + np.triu(x, 1).T
    yield from {
        "triangle": pc.triu(pc.matrix(x)), "strict": pc.triu(pc.matrix(x), 1), "lower": pc.triu(pc.matrix(x)).T,
        "negated": -2.0 * pc.triu(pc.matrix(x)), "infinite": float("inf") * pc.triu(pc.matrix(x)),
        "symmetric": pc.symmetric(pc.matrix(s)), "antisymmetric": pc.antisymmetric(pc.matrix(x - x.T)),
        "hermitian": pc.hermitian(pc.matrix(s + 1j * (x - x.T))), "diagonal": pc.diag(pc.vector(x[0])),
        "identity": -3 * pc.identity(n), "causal": C, "causal T": C.T, "k C": 2.5 * C, "k C T": (3 * C).T,
        "closure": C + C.T, "anti closure": C - C.T, "window": pc.matrix(x)[3:, 5:201],
    }.items()


@pytest.mark.parametrize("name, m", list(classes()))
def test_parts_of_rows_of_every_class(name, m):
    """A part of a row of each class (its stored part, its zeros, its mirrored part, its diagonal)."""
    with np.errstate(invalid="ignore"):
        a = to_np(m)
    nr, nc = a.shape
    for lo, hi in ((0, 1), (0, nc), (63, 130), (nc - 3, nc), (100, 101)):
        np.testing.assert_array_equal(to_np(m[:, np.arange(lo, hi)]), a[:, lo:hi])
        np.testing.assert_array_equal(to_np(m[2:nr, lo:hi].flatten()), a[2:nr, lo:hi].flatten())
    i, j = np.random.default_rng(3).integers(0, min(nr, nc), (2, 700))
    np.testing.assert_array_equal(to_np(m[i, j]), a[i, j])
    for got, want in zip(pc.nonzero(m), np.nonzero(a)):
        np.testing.assert_array_equal(to_np(got), want)


@pytest.mark.parametrize("dtype", ["float64", "int32"])
def test_rows_past_the_cache(dtype):
    """A result larger than the processor's cache is read through a buffer (Gather.cpp rows_into; a triangle's
    rows were 1.2x slower written in two parts): a triangle's rows, picked, stepped, repeated, a flatten."""
    n = 4_000
    a = np.triu(data(dtype, (n, n)))
    A = pc.triu(pc.matrix(a))
    picked = np.sort(np.random.default_rng(2).permutation(n)[: n - 7])
    for rows in (picked, picked[::-1], np.arange(0, n, 1), np.repeat(np.arange(0, n, 2), 2)):
        np.testing.assert_array_equal(to_np(A[rows]), a[rows])
    np.testing.assert_array_equal(to_np(A[picked, 3:-5]), a[picked, 3:-5])
    np.testing.assert_array_equal(to_np(A.flatten()), a.ravel())


def scratch_of(f):
    pc._native._plan_scratch(True)
    out = f()
    r = pc._native._plan_scratch(False)
    return max(r["peak"], r["unplanned"]), out  # (nonzero makes no plan)


def test_a_long_row_takes_no_whole_row_of_scratch(tmp_path):
    """Catalog 875: 16 whole rows a thread were taken (82 GB for 30M values on 20 threads)."""
    n = 3_000_000
    path = str(tmp_path / "v.pycauset")
    pc.save(pc.vector(np.arange(n, dtype="float64")), path)
    v = pc.load(path)
    row = n * 8
    for f in (lambda: v.flatten(), lambda: v.reshape(1000, -1), lambda: (2.5 * v).flatten(),
              lambda: v.reshape(1, -1).flatten()):
        peak, out = scratch_of(f)
        assert float(to_np(out).ravel()[-1]) in (n - 1.0, 2.5 * (n - 1))
        assert peak < row, f"{peak / row:.1f} rows of scratch"
    f16 = pc.matrix(np.ones((1, n), "float16"))
    assert scratch_of(lambda: f16.flatten())[0] < row
    threads = pc.get_num_threads()
    # (its bits, and a block a thread)
    assert scratch_of(lambda: pc.nonzero(v))[0] < row + threads * (16 * 4096 * 8 + 4096)
