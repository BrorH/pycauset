"""Random compositions against NumPy. The atlas checks each operation on
every dtype x structure x view; this checks chains of them: expressions of depth 1-3 over an
int32, a float triangular, a float symmetric, an int32 diagonal and a complex matrix, with scalar
factors, divisions, transposes, negation, identity shifts, conjugation, windows (including
stepped ones) and the four binary operators, including two views of one result (`x op f(x)`).
Same values and dtype as NumPy, or both raise. (The causal matrix is left out: bool + bool counts
in PyCauset, F-013, where NumPy computes a logical or.)"""

from __future__ import annotations

import random
import warnings

import pycauset as pc

import numpy as np
import pytest

from tests import value_bounds

native = pc._native
B = np.triu(np.arange(1, 26).reshape(5, 5) % 3 + 1)


def _np_sources():
    return {"A": (np.arange(25).reshape(5, 5) % 4 - 1).astype(np.int32), "T": B.astype(float),
            "S": (B + B.T).astype(float), "D": np.diag(np.diag(B)).astype(np.int32),
            "Z": (np.arange(25).reshape(5, 5) % 3 + 1j).astype(np.complex128)}


def _pc_sources():
    return {"A": pc.matrix(np.arange(25).reshape(5, 5) % 4 - 1, dtype="int32"),
            "T": native._pack_as(pc.matrix(B.astype(float)), "triangular", True),
            "S": native._pack_as(pc.matrix((B + B.T).astype(float)), "symmetric"),
            "D": pc.diag(pc.diagonal(pc.matrix(B, dtype="int32"))),
            "Z": pc.matrix(np.arange(25).reshape(5, 5) % 3 + 1j, dtype="complex_float64")}


def _eye(lib, x):
    return pc.IdentityMatrix(x.shape[0]) if lib == "pc" else np.eye(x.shape[0])


UNARY = [("2*", lambda x, L: 2 * x), ("0.5*", lambda x, L: 0.5 * x), ("/3", lambda x, L: x / 3),
         (".T", lambda x, L: x.T), ("-", lambda x, L: -x), ("+I", lambda x, L: x + _eye(L, x)),
         ("I-", lambda x, L: _eye(L, x) - x), ("conj", lambda x, L: x.conj()), ("*-1.5", lambda x, L: x * -1.5),
         ("+1", lambda x, L: x + 1), ("[1:4,1:4]", lambda x, L: x[1:4, 1:4]), ("[::2,::2]", lambda x, L: x[::2, ::2]),
         ("[1:,:-1]", lambda x, L: x[1:, :-1])]
BINARY = [("+", lambda x, y: x + y), ("-", lambda x, y: x - y), ("*", lambda x, y: x * y), ("@", lambda x, y: x @ y),
          ("&", lambda x, y: x & y), ("|", lambda x, y: x | y), ("^", lambda x, y: x ^ y)]


def _expression(rng, depth):
    if depth == 0:
        k = rng.choice("ATSDZ")
        return (lambda s, L: s[k]), k
    if rng.random() < 0.5:
        f, name = _expression(rng, depth - 1)
        uname, u = rng.choice(UNARY)
        return (lambda s, L: u(f(s, L), L)), f"{uname}({name})"
    f, name = _expression(rng, depth - 1)
    bname, b = rng.choice(BINARY)
    if rng.random() < 0.5:  # two views of one result
        uname, u = rng.choice(UNARY)

        def shared(s, L):
            x = f(s, L)
            return b(x, u(x, L))
        return shared, f"x={name}: x {bname} {uname}(x)"
    g, name2 = _expression(rng, depth - 1)
    return (lambda s, L: b(f(s, L), g(s, L))), f"({name}) {bname} ({name2})"


def _sweep(seed, count):
    rng = random.Random(seed)
    bad = []
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        for _ in range(count):
            f, name = _expression(rng, rng.choice([1, 2, 3]))
            try:
                want = np.asarray(f(_np_sources(), "np"))
            except Exception as e:
                want = e
            try:
                got = np.asarray(pc.to_numpy(f(_pc_sources(), "pc"), allow_huge=True))
            except Exception as e:
                got = e
            if isinstance(want, Exception) or isinstance(got, Exception):
                if isinstance(want, Exception) != isinstance(got, Exception):
                    bad.append((name, repr(want)[:60], repr(got)[:60]))
            elif got.dtype != want.dtype or got.shape != want.shape or not np.allclose(
                    got, want, rtol=1e-9, atol=1e-9, equal_nan=True):
                bad.append((name, str(want.dtype), str(got.dtype)))
    return bad


@pytest.mark.parametrize("seed", [5, 9, 13])
def test_random_compositions_match_numpy(seed):
    bad = _sweep(seed, 1500)
    assert not bad, bad[:10]


def test_random_compositions_match_numpy_file_backed():
    previous = pc._native._set_thread_placement(64)  # every 5 x 5 result in a file (force_disk's 1 KiB is above them)
    try:
        assert pc.matrix(np.ones((5, 5))).backing_file != ":memory:"
        bad = _sweep(17, 600)
    finally:
        pc._native._set_thread_placement(previous)
    assert not bad, bad[:10]


def _spectrum(x):
    """Eigenvalues in a canonical order: sorted by real, then imaginary part, both rounded to
    1e-9 of the largest (sort_complex on the raw values orders a purely imaginary spectrum by its
    round-off real parts, ~1e-17, which differ between two correct solvers)."""
    z = np.asarray(x, dtype=complex).ravel()
    scale = max(1.0, float(np.abs(z).max())) if z.size else 1.0
    return z[np.lexsort((np.round(z.imag / scale, 9), np.round(z.real / scale, 9)))]


REDUCERS = {
    "det": (lambda a: np.linalg.det(a), lambda m: pc.det(m)),
    "slogdet": (lambda a: np.linalg.slogdet(a)[1], lambda m: pc.slogdet(m)[1]),
    "trace": (lambda a: np.trace(a), lambda m: pc.trace(m)),
    "sum": (lambda a: np.sum(a), lambda m: pc.sum(m)),
    "fro": (lambda a: np.linalg.norm(a), lambda m: pc.norm(m)),
    "norm1": (lambda a: np.linalg.norm(a, 1), lambda m: pc.norm(m, 1)),
    "norm2": (lambda a: np.linalg.norm(a, 2), lambda m: pc.norm(m, 2)),
    "inv": (lambda a: np.linalg.inv(a), lambda m: pc.to_numpy(pc.inv(m))),
    "solve": (lambda a: np.linalg.solve(a, np.arange(a.shape[0]) + 1.0),
              lambda m: pc.to_numpy(pc.solve(m, pc.vector(np.arange(m.shape[0]) + 1.0)))),
    "eigvals": (lambda a: _spectrum(np.linalg.eigvals(a)), lambda m: _spectrum(pc.to_numpy(pc.eigvals(m)))),
    "svdvals": (lambda a: np.linalg.svd(a, compute_uv=False), lambda m: pc.to_numpy(pc.svd(m)[1])),
    "rank": (lambda a: np.linalg.matrix_rank(a), lambda m: pc.matrix_rank(m)),
    "pinv": (lambda a: np.linalg.pinv(a), lambda m: pc.to_numpy(pc.pinv(m))),
    "matvec": (lambda a: a @ (np.arange(a.shape[1]) - 1.5),
               lambda m: pc.to_numpy(m @ pc.vector(np.arange(m.shape[1]) - 1.5))),
}
NEEDS_REGULAR = {"det", "slogdet", "inv", "solve", "eigvals", "rank", "pinv"}


def _close(x, y):
    x, y = np.asarray(x, dtype=complex), np.asarray(y, dtype=complex)
    if x.shape != y.shape:
        return False
    scale = max(1.0, float(np.nanmax(np.abs(y))) if y.size else 1.0)
    return np.allclose(x, y, rtol=1e-6, atol=1e-8 * scale, equal_nan=True)


@pytest.mark.parametrize("seed", [21, 23])
def test_linear_algebra_of_random_compositions_matches_numpy(seed):
    """det, slogdet, trace, sum, norms, inv, solve, eigvals, singular values, rank, pinv and
    matvec of the composed views, twice each (the second call may come from the derived-value
    cache). Ill-conditioned inputs (cond > 1e8) are skipped for the functions that need a
    regular matrix: both libraries return round-off there."""
    rng = random.Random(seed)
    bad = []
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        for _ in range(1200):
            f, name = _expression(rng, rng.choice([1, 2, 3]))
            rname = rng.choice(list(REDUCERS))
            np_fn, pc_fn = REDUCERS[rname]
            try:
                a = np.asarray(f(_np_sources(), "np"))
                if rname in NEEDS_REGULAR and (a.shape[0] != a.shape[1] or np.linalg.cond(a) > 1e8):
                    continue
                want = np.asarray(np_fn(a))
            except Exception as e:
                want = e
            try:
                m = f(_pc_sources(), "pc")
                got, again = np.asarray(pc_fn(m)), np.asarray(pc_fn(m))
            except Exception as e:
                got = again = e
            if isinstance(want, Exception) or isinstance(got, Exception):
                if isinstance(want, Exception) != isinstance(got, Exception):
                    bad.append((rname, name, repr(want)[:50], repr(got)[:50]))
            elif not _close(got, want) or not _close(again, want):
                bad.append((rname, name))
    assert not bad, bad[:10]


# The causal matrix, against NumPy with C as int32: bool arithmetic counts in PyCauset (F-013), so
# its views and closures (k * C, C +- C.T, I - C, K - K.T, ...) have int32 C's values. Negation of
# C raises (as NumPy's of a bool array); those expressions are left out.
_CB = np.triu((np.arange(36).reshape(6, 6) * 7 % 5) < 2, 1)


def _causal_expression(rng, depth):
    if depth == 0:
        return (lambda s, L: s), "C"
    if rng.random() < 0.5:
        f, name = _causal_expression(rng, depth - 1)
        uname, u = rng.choice(UNARY[:10])
        return (lambda s, L: u(f(s, L), L)), f"{uname}({name})"
    f, name = _causal_expression(rng, depth - 1)
    bname, b = rng.choice(BINARY)
    uname, u = rng.choice(UNARY[:10])
    if rng.random() < 0.7:  # two views of one result: K - K.T, x + x.T, ...

        def shared(s, L):
            x = f(s, L)
            return b(x, u(x, L))
        return shared, f"x={name}: x {bname} {uname}(x)"
    g, name2 = _causal_expression(rng, depth - 1)
    return (lambda s, L: b(f(s, L), g(s, L))), f"({name}) {bname} ({name2})"


@pytest.mark.parametrize("seed", [31, 37])
def test_causal_compositions_match_numpy_counting(seed):
    rng = random.Random(seed)
    bad = []
    compared = 0
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        for _ in range(1500):
            f, name = _causal_expression(rng, rng.choice([1, 2, 3]))
            rname = rng.choice([None] * 6 + list(REDUCERS))
            try:
                a = np.asarray(f(_CB.astype(np.int32), "np"))
                if rname in NEEDS_REGULAR and (a.shape[0] != a.shape[1] or np.linalg.cond(a) > 1e8):
                    continue
                want = a if rname is None else np.asarray(REDUCERS[rname][0](a))
            except Exception:
                continue
            try:
                m = f(pc.causal_matrix(_CB), "pc")
                got = pc.to_numpy(m, allow_huge=True) if rname is None else REDUCERS[rname][1](m)
                got = np.asarray(got)
            except TypeError as e:  # NumPy's class for -bool
                if "negation of a bit/bool matrix" in str(e):
                    continue
                raise
            compared += 1
            if not _close(got, want):
                bad.append((rname, name))
    assert compared > 700 and not bad, (compared, bad[:10])


# Vectors (their own element, view and product paths): an int32, a float64 (with a zero, so
# divisions make infinities) and a complex vector, a matrix for the products.
def _vector_sources(lib):
    a = (np.arange(6) % 4 - 1).astype(np.int32)
    f = np.linspace(-2, 3, 6)
    z = (np.arange(6) % 3 + 1j * np.arange(6)).astype(np.complex128)
    m = (np.arange(36).reshape(6, 6) % 5 - 2).astype(float)
    if lib == "np":
        return {"a": a, "f": f, "z": z, "M": m}
    return {"a": pc.vector(a), "f": pc.vector(f), "z": pc.vector(z), "M": pc.matrix(m)}


VECTOR_UNARY = [("2*", lambda x: 2 * x), ("0.5*", lambda x: 0.5 * x), ("/3", lambda x: x / 3), ("-", lambda x: -x),
                ("conj", lambda x: x.conj()), ("+1", lambda x: x + 1), ("*-3", lambda x: x * -3),
                ("[1:5]", lambda x: x[1:5]), ("[::2]", lambda x: x[::2]), ("[::-1]", lambda x: x[::-1])]
VECTOR_BINARY = [("+", lambda x, y: x + y), ("-", lambda x, y: x - y), ("*", lambda x, y: x * y),
                 ("/", lambda x, y: x / y)]
VECTOR_REDUCERS = {
    "values": (lambda x, s: x, lambda x, s: pc.to_numpy(x)),
    "sum": (lambda x, s: np.sum(x), lambda x, s: pc.sum(x)),
    "dot": (lambda x, s: np.dot(x, x), lambda x, s: pc.dot(x, x)),
    "norm": (lambda x, s: np.linalg.norm(x), lambda x, s: pc.norm(x)),
    "M@v": (lambda x, s: s["M"][: len(x), : len(x)] @ x, lambda x, s: pc.to_numpy(s["M"][: len(x), : len(x)] @ x)),
    "v@M": (lambda x, s: x @ s["M"][: len(x), : len(x)], lambda x, s: pc.to_numpy(x @ s["M"][: len(x), : len(x)])),
    "element": (lambda x, s: x[len(x) // 2], lambda x, s: x[len(x) // 2]),
}


def _vector_expression(rng, depth):
    if depth == 0:
        k = rng.choice("afz")
        return (lambda s: s[k]), k
    if rng.random() < 0.5:
        f, name = _vector_expression(rng, depth - 1)
        uname, u = rng.choice(VECTOR_UNARY)
        return (lambda s: u(f(s))), f"{uname}({name})"
    f, name = _vector_expression(rng, depth - 1)
    g, name2 = _vector_expression(rng, depth - 1)
    bname, b = rng.choice(VECTOR_BINARY)
    return (lambda s: b(f(s), g(s))), f"({name}) {bname} ({name2})"


@pytest.mark.parametrize("seed,threshold", [(2, None), (5, 64)])
def test_vector_compositions_match_numpy(seed, threshold):
    """Values, dtypes and reductions of random vector expressions against NumPy, including
    infinities and nans from division by zero (found: the norm of a complex vector with an
    infinite element was nan; complex views multiplied infinities as std::complex does)."""
    previous = pc._native._set_thread_placement(-1)
    if threshold is not None:
        pc._native._set_thread_placement(threshold)
    rng = random.Random(seed)
    bad = []
    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            for _ in range(2000):
                f, name = _vector_expression(rng, rng.choice([1, 2, 3]))
                rname = rng.choice(list(VECTOR_REDUCERS))
                np_fn, pc_fn = VECTOR_REDUCERS[rname]
                try:
                    s = _vector_sources("np")
                    want = np.asarray(np_fn(f(s), s))
                except Exception as e:
                    want = e
                try:
                    s = _vector_sources("pc")
                    got = np.asarray(pc_fn(f(s), s))
                except Exception as e:
                    got = e
                if isinstance(want, Exception) or isinstance(got, Exception):
                    if isinstance(want, Exception) != isinstance(got, Exception):
                        bad.append((rname, name, repr(want)[:50], repr(got)[:50]))
                    continue
                if rname == "values" and got.dtype != want.dtype:
                    bad.append((rname, name, str(want.dtype), str(got.dtype)))
                elif rname == "dot" and not np.all(np.isfinite(want)):
                    # A dot with infinities is BLAS's ?dotu on both sides, and how a BLAS kernel
                    # combines complex infinities is unspecified (macOS arm64 gave inf where x86
                    # gives nan): NumPy's own answer depends on its BLAS. Only the
                    # non-finite components must agree.
                    wc, gc = np.asarray(want, dtype=complex), np.asarray(got, dtype=complex)
                    for part in (np.real, np.imag):
                        w, g = part(wc), part(gc)
                        finite_w, finite_g = np.isfinite(w), np.isfinite(g)
                        if not np.array_equal(finite_w, finite_g) or not np.allclose(
                                np.where(finite_w, w, 0), np.where(finite_g, g, 0), rtol=1e-9, atol=1e-9):
                            bad.append((rname, name))
                            break
                elif got.shape != want.shape or not np.allclose(
                        np.asarray(got, dtype=complex), np.asarray(want, dtype=complex), rtol=1e-9, atol=1e-9,
                        equal_nan=True):
                    bad.append((rname, name))
    finally:
        pc._native._set_thread_placement(previous)
    assert not bad, bad[:10]


INT_DTYPES = ["int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"]
BOUNDARY_OPS = {
    "a+b": lambda x, y: x + y, "a-b": lambda x, y: x - y, "a*b": lambda x, y: x * y, "-a": lambda x, y: -x,
    "a*2": lambda x, y: x * 2, "a+1": lambda x, y: x + 1, "a-1": lambda x, y: x - 1, "a.T*3": lambda x, y: x.T * 3,
    "3*(2*a)": lambda x, y: 3 * (2 * x), "a&b": lambda x, y: x & y, "a^b": lambda x, y: x ^ y, "~a": lambda x, y: ~x,
    "a<b": lambda x, y: x < y, "a==b": lambda x, y: x == y,
}


@pytest.mark.parametrize("dtype", INT_DTYPES)
def test_integer_boundaries(dtype):
    """Area 3.6 item 12 (boundary cells): every pair of min, min + 1, -1 / 0, 0, 1, max - 1, max of
    each integer dtype under the element-wise operations. + - * (between two matrices, with a
    scalar) and negation are exact with the bounds-chosen dtype (no wrapping; past 64
    bits OverflowError); the rest as NumPy. Sums are exact Python ints (F-051), where NumPy wraps (uint64)."""
    info = np.iinfo(dtype)
    vals = np.array([info.min, info.min + 1, -1 if info.min < 0 else 0, 0, 1, info.max - 1, info.max], dtype=dtype)
    a = np.tile(vals, (7, 1))
    b = a.T.copy()
    m, n = pc.matrix(a), pc.matrix(b)
    scalar = {"-a": ("neg", 0, a), "a*2": ("*", 2, a), "a+1": ("+", 1, a), "a-1": ("-", 1, a),
              "a.T*3": ("*", 3, a.T)}
    for name, f in BOUNDARY_OPS.items():
        if name in scalar or name == "3*(2*a)":
            if name == "3*(2*a)":
                dt1, v1 = value_bounds.expected_scalar("*", a, 2, dtype)
                want_dt, exact = (dt1, None) if v1 is None else value_bounds.expected_scalar("*", v1, 3, dt1)
            else:
                sop, k, src = scalar[name]
                want_dt, exact = value_bounds.expected_scalar(sop, src, k, dtype)
            if exact is None:
                with pytest.raises(OverflowError):
                    f(m, n)
                continue
            got = to_np_any(f(m, n))
            assert str(got.dtype) == want_dt and np.array_equal(got.astype(object), exact), (dtype, name)
            continue
        if name in ("a+b", "a-b", "a*b"):
            resolver = {"a+b": "add", "a-b": "subtract", "a*b": "elementwise_multiply"}[name]
            promised = pc._debug_resolve_promotion(resolver, dtype, dtype)["result_dtype"]
            want_dt, exact = value_bounds.expected(name[1], promised, a, b, dtype, dtype)
            if exact is None:
                with pytest.raises(OverflowError):
                    f(m, n)
                continue
            got = to_np_any(f(m, n))
            assert str(got.dtype) == want_dt and np.array_equal(got.astype(object), exact), (dtype, name)
            continue
        with np.errstate(all="ignore"):
            want = np.asarray(f(a, b))
        got = to_np_any(f(m, n))
        assert got.dtype == want.dtype and np.array_equal(got, want), (dtype, name)
    assert pc.sum(m) == int(a.astype(object).sum())


def to_np_any(x):
    return np.asarray(pc.to_numpy(x, allow_huge=True))


@pytest.mark.parametrize("view", ["window", "transpose", "factor", "int_window"])
def test_an_exported_view_is_its_written_out_storage_and_independent(view):
    # Catalog 560: np.asarray of a view wrote it out, then copied that into a new array (twice
    # its size). The array now owns the written-out storage: right values, its own memory.
    rng = np.random.default_rng(3)
    a = rng.random((40, 30)) if view != "int_window" else rng.integers(-9, 9, (40, 30)).astype(np.int32)
    A = pc.matrix(a)
    V, want = {"window": (A[3:20, 2:25], a[3:20, 2:25]), "transpose": (A.T, a.T),
               "factor": (2.5 * A, 2.5 * a), "int_window": (A[:10], a[:10])}[view]
    x = np.asarray(V)
    assert x.dtype == want.dtype and np.array_equal(x, want)
    x[0, 0] = 99
    assert np.array_equal(np.asarray(V), want) and np.array_equal(np.asarray(A), a)
    del V
    assert x[0, 0] == 99 and np.array_equal(x[1:], want[1:])
