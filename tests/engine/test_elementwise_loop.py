"""Element-wise maths on the once-through loop (documentation/dev/design/STREAM_FAMILY.md, "Steps without a running
value"): every way the loop cuts a result, against NumPy, and the exact 64-bit integers against Python's."""
import operator
import time

import pycauset as pc

import numpy as np
import pytest

OPS = {"add": operator.add, "multiply": operator.mul, "less": operator.lt, "maximum": None}
DTYPES = ("bool", "int8", "uint16", "int32", "int64", "float16", "float32", "float64", "complex64", "complex128")


def values(rng, dtype, shape):
    if dtype == "bool":
        return rng.random(shape) < 0.4
    x = rng.integers(0, 9, shape)
    return (x + 1j * rng.integers(0, 3, shape) if dtype.startswith("complex") else x).astype(dtype)


def same(got, want):
    got = np.asarray(got)
    assert got.shape == want.shape
    np.testing.assert_array_equal(got, want)


# Rows of at most 64 values are stepped many at a time; the widths are both sides of that and of a word of bits.
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("cols", [1, 3, 63, 64, 65, 200])
def test_broadcasts_of_short_and_long_rows(dtype, cols):
    rng = np.random.default_rng(cols)
    a = values(rng, dtype, (301, cols))
    A = pc.matrix(a)
    for shape in ((301, cols), (1, cols), (301, 1), (1, 1)):
        b = values(rng, dtype, shape)
        B = pc.matrix(b)
        wide = a.astype("int64") if dtype in ("bool", "int8") else a
        same(A + B, wide + b)
        same(B * A, b * a)
        same(A == B, a == b)
        if not dtype.startswith("complex"):
            same(pc.maximum(A, B), np.maximum(a, b))
            same(pc.where(A > B, A, B), np.where(a > b, a, b))


@pytest.mark.parametrize("n", [40, 130])
@pytest.mark.parametrize("dtype", ["bool", "int32", "float64"])
def test_windows_transposes_and_factors(dtype, n):
    rng = np.random.default_rng(n)
    big = values(rng, dtype, (n + 9, n + 9))
    b = values(rng, dtype, (n, n))
    W, w = pc.matrix(big)[3:n + 3, 5:n + 5], big[3:n + 3, 5:n + 5]
    B = pc.matrix(b)
    one = np.int64(1) if dtype == "bool" else 1
    same(W + B.T, w * one + b.T)
    same(W.T <= B, w.T <= b)
    same(W * 2 + B, w * 2 + b * one)
    same(pc.where(W > B.T, B, W), np.where(w > b.T, b, w))


# A bool result of symmetric operands is computed above its diagonal and mirrored, for two operands as for three.
@pytest.mark.parametrize("n", [33, 65, 200])
@pytest.mark.parametrize("dtype", ["bool", "int32", "float64"])
def test_symmetric_operands_are_mirrored(dtype, n):
    rng = np.random.default_rng(n)

    def sym():
        x = np.triu(values(rng, dtype, (n, n)))
        s = np.triu(x) | np.triu(x, 1).T if dtype == "bool" else x + np.triu(x, 1).T
        return s, pc.symmetric(s)

    (a, A), (b, B), (c, C) = sym(), sym(), sym()
    same(A < B, a < b)
    same(A != 1, a != 1)
    m, M = c > 0, C > 0
    same(M, m)
    if dtype == "bool":
        same(pc.where(A, B, C), np.where(a, b, c))
        same(pc.where(A, True, C), np.where(a, True, c))


# --- the exact 64-bit integers: past int64 or uint64 a result is right or raises, whatever holds the operands ------

I64, U64 = (-(2**63), 2**63 - 1), (0, 2**64 - 1)


def exact(op, a, b):
    """The result as Python integers, and the dtype it fits (None: it raises)."""
    want = op(np.asarray(a).astype(object), np.asarray(b).astype(object))
    lo, hi = min(want.ravel()), max(want.ravel())
    return want, "int64" if I64[0] <= lo and hi <= I64[1] else "uint64" if lo >= 0 and hi <= U64[1] else None


def check_exact(op, A, B, a, b):
    want, dtype = exact(op, a, b)
    if dtype is None:
        with pytest.raises(OverflowError):
            pc.materialize(op(A, B))
        return None
    r = pc.materialize(op(A, B))
    got = np.asarray(r)
    assert got.dtype.kind in "iu" and np.array_equal(got.astype(object), want), (type(A), type(B), op)
    return r


@pytest.mark.parametrize("n", [3, 70])
@pytest.mark.parametrize("op", [operator.add, operator.sub, operator.mul])
def test_exact_64_bit_results(op, n):
    top = {operator.add: 2**62, operator.sub: 2**62, operator.mul: 2**31}[op]
    rng = np.random.default_rng(n)
    for hi_a, hi_b in ((top, top), (4 * top - 1, top), (4 * top - 1, 4 * top - 1), (2 * top, 1)):
        for signed in (True, False):
            t = np.int64 if signed else np.uint64
            cap = (I64 if signed else U64)[1]
            for shape in ((n, n), (1, n), (n, 1), (1, 1)):
                a = rng.integers(0, min(hi_a, cap), (n, n), dtype=t, endpoint=True)
                b = rng.integers(0, min(hi_b, cap), shape, dtype=t, endpoint=True)
                a[0, 0] = min(hi_a, cap)
                A, B = pc.matrix(a), pc.matrix(b)
                check_exact(op, A, B, a, b)
                check_exact(op, B, A, b, a)
                check_exact(op, A.T, B, a.T, np.broadcast_to(b, (n, n)))
                if signed:
                    check_exact(op, pc.matrix(-a), B, -a, b)


def test_a_range_that_needs_a_sign_but_values_that_do_not():
    """The bounds [-1, 2**63 + 1] fit neither type; the values fit uint64 (catalog 350)."""
    a, b = np.array([[2**63 + 1, 0]], "uint64"), np.array([[1, 0]], "uint64")
    r = check_exact(operator.sub, pc.matrix(a), pc.matrix(b), a, b)
    assert r.dtype == "uint64"
    a = np.array([[-5, 2**62], [7, 0]], "int64")
    b = np.array([[5, 2**63], [2**63, 0]], "uint64")
    check_exact(operator.add, pc.matrix(a), pc.matrix(b), a, b)


@pytest.mark.parametrize("kind", ["tri", "strict", "sym", "anti", "diag"])
@pytest.mark.parametrize("op", [operator.add, operator.sub, operator.mul])
def test_exact_64_bit_results_of_structured_operands(op, kind):
    n = 9
    rng = np.random.default_rng(5)
    x = np.triu(rng.integers(1, 2**62, (n, n)))
    s = np.triu(x, 1)
    make = {
        "tri": (x, pc.triu),
        "strict": (s, lambda m: pc.triu(m, 1)),
        "sym": (x + s.T, pc.symmetric),
        "anti": (s - s.T, pc.antisymmetric),
        "diag": (np.diag(np.diag(x)), lambda m: pc.diag(pc.diagonal(m))),
    }
    a, build = make[kind]
    A = build(pc.matrix(a))
    b = np.sign(a) * (3 if op is operator.mul else 2**62)
    B = build(pc.matrix(b))
    for P, p, Q, q in ((A, a, B, b), (A.T, a.T, B.T, b.T), (A, a, B.T, b.T), (A, a, pc.matrix(b), b)):
        check_exact(op, P, Q, p, q)


@pytest.mark.parametrize("cls", ["diagonal", "triangular"])
def test_a_1x1_packed_matrix_has_no_zero_to_ask_about(cls):
    """0 - k decides the class of D - k off the diagonal: a 1 x 1 D has nothing there, and 0 - (2**63 + 5) fits no
    type."""
    D = pc._native._pack_as(pc.matrix(np.array([[2**63 + 10]], dtype="uint64")), cls, True)
    K = pc.matrix(np.array([[2**63 + 5]], dtype="uint64"))
    assert int((D - K)[0, 0]) == 5
    assert int((K - D)[0, 0]) == -5
    with pytest.raises(OverflowError):  # (a 2 x 2 one has: -(2**63 + 5) is an element of the result)
        pc._native._pack_as(pc.matrix(np.diag(np.array([2**63 + 10] * 2, dtype="uint64"))), cls, True) - K


def test_the_least_int64_in_an_antisymmetric_result():
    """-2**63 has no int64 negative: an antisymmetric class, which stores one of x and -x, cannot hold it."""
    x = np.array([[0, -(2**62)], [2**62, 0]], "int64")
    A = pc.antisymmetric(pc.matrix(x))
    with pytest.raises(OverflowError):  # (its mirror is +2**63)
        pc.materialize(A + A)
    y = np.array([[0, 2**62 - 1], [-(2**62) + 1, 0]], "int64")
    same(A - pc.antisymmetric(pc.matrix(y)), x - y)


def test_identities_whose_sum_a_double_rounds():
    """2**53 - 1 and 2 are doubles and their sum is not: the factor became 2**53."""
    n = 4
    e = np.eye(n, dtype=np.int64)
    for p, q in ((2**53 - 1, 2), (2**53, 1), (2**53 - 1, 1), (2**52, 2**52 + 1), (-(2**53) + 1, -2)):
        a, b = pc.identity(n, dtype="int64") * p, pc.identity(n, dtype="int64") * q
        same(a + b, e * (p + q))
        same(a - b * -1, e * (p + q))


def test_an_overflow_leaves_the_destination_as_it_was():
    a = np.full((40, 40), 2**62, "int64")
    a[39, 39] = 2**63 - 1
    A, out = pc.matrix(a), pc.zeros((40, 40), dtype="uint64")
    B = pc.matrix(np.full((40, 40), -1, "int64"))
    with pytest.raises((OverflowError, TypeError)):
        pc.multiply(pc.matrix(a.astype("uint64")), A, out=out)
    assert not np.asarray(out).any()
    same(A * B, -a)


def test_the_exact_64_bit_loop_copies_no_operand():
    """uint64 - uint64 past int64 copied both operands whole, in no plan (2 x 32 MB here)."""
    a = np.full((2000, 2000), 2**63 + 5, "uint64")
    A, B = pc.matrix(a), pc.matrix(a - 3)
    pc._native._plan_scratch(True)
    r = pc.materialize(A - B)
    meter = pc._native._plan_scratch(False)
    same(r, np.full(a.shape, 3))
    assert meter["unplanned"] <= 1 << 20 and meter["over"] <= 1 << 20 and meter["peak"] <= 8 << 20, meter


@pytest.mark.parametrize("n", [1, 2, 31, 66, 130])
@pytest.mark.parametrize("dtype", ["int32", "float32", "float64", "complex128"])
def test_rows_that_are_one_stored_run(n, dtype):
    """A packed row beside its zeros and its constant diagonal, into the class kept and into a dense result."""
    rng = np.random.default_rng(n)
    a = values(rng, dtype, (n, n))
    up = np.triu(a, 1)
    A = pc.matrix(a)
    pack = pc._native._pack_as
    cases = {
        "triangle": (pack(A, "triangular", True), np.triu(a)),
        "strict": (pack(A, "triangular", False), up),
        "symmetric": (pack(A, "symmetric", False), np.triu(a) + up.T),
        "antisymmetric": (pc.antisymmetric(pc.matrix(up - up.T)), up - up.T),
        "identity": (pc.identity(n, dtype=dtype), np.eye(n, dtype=dtype)),
    }
    for name, (M, x) in cases.items():
        for P, y in ((M, x), (M.T, x.T), (M * 3, x * 3)):
            same(P + 1, y + 1)
            same(P == 0, y == 0)
            same(pc.isnan(P), np.isnan(y))
            same(np.exp(P), np.exp(y)) if dtype == "float64" and name == "identity" else None
            same(P.astype("complex128"), y.astype("complex128"))
        same(M + A, x + a)
        same(M + M, x + x)


def stored_kinds(rng, dtype, n):
    """(name, matrix, values) of every class that stores rows of this dtype."""
    a = values(rng, dtype, (n, n))
    up, A, pack = np.triu(a, 1), pc.matrix(a), pc._native._pack_as
    yield "dense", A, a
    yield "triangle", pack(A, "triangular", True), np.triu(a)
    yield "strict", pack(A, "triangular", False), up
    yield "diagonal", pack(A, "diagonal", False), np.diag(np.diag(a))
    yield "identity", pc.identity(n, dtype=dtype), np.eye(n, dtype=dtype)
    if dtype == "bool":
        C = pc.causal_matrix(up)
        yield "closure", C + C.T, (up | up.T).astype("int8")
        yield "symmetric", pack(pc.matrix(up | up.T), "symmetric", False), up | up.T
        return
    yield "symmetric", pack(A, "symmetric", False), np.triu(a) + up.T
    yield "antisymmetric", pc.antisymmetric(pc.matrix(up - up.T)), up - up.T
    if dtype.startswith("complex"):
        h = up + up.conj().T
        yield "hermitian", pack(pc.matrix(h), "hermitian", False), h


@pytest.mark.parametrize("n", [1, 31, 66, 130])
@pytest.mark.parametrize("dtype", ["bool", "int32", "float32", "float64", "complex128"])
def test_every_stored_kind_by_the_short_way_and_the_cut_one(n, dtype):
    """How a row lies is asked once a call (Lie) and at each cut (piece_of): a kind only one of them knew would give
    wrong values. One operand and an answer a row take the first, a dense operand beside it the second."""
    rng = np.random.default_rng(n)
    b = values(rng, "float64", (n, n))
    B = pc.matrix(b)
    for name, M, x in stored_kinds(rng, dtype, n):
        for P, y in ((M, x), (M.T, x.T), (M * 2, x * (np.int64(2) if x.dtype == bool else x.dtype.type(2)))):
            wide = y.astype("complex128" if dtype.startswith("complex") else "float64")
            short = np.asarray(P.astype(wide.dtype.name))
            cut = np.asarray(P.astype(wide.dtype.name) + B) - b
            np.testing.assert_array_equal(short, wide, err_msg=name)
            np.testing.assert_array_equal(cut, wide, err_msg=name)
            np.testing.assert_array_equal(np.asarray(P + B), (wide + b).astype(np.asarray(P + B).dtype), err_msg=name)
            np.testing.assert_array_equal(np.asarray(pc.sum(P, axis=1)), wide.sum(axis=1), err_msg=name)


@pytest.mark.parametrize("dtype", ["int8", "uint8", "int16", "uint16", "int32", "uint32"])
def test_an_extreme_anywhere_in_a_row_widens_the_result(dtype):
    """The pass that measures an integer's extremes compares in another signedness: both ends of the dtype count."""
    info = np.iinfo(dtype)
    for at in (0, 1, 15, 16, 33, 69):
        for v, k in ((info.max, 1), (info.min, -1)):
            a = np.full((3, 70), 5, dtype)
            a[2, at] = v
            r = pc.materialize(pc.matrix(a) + k)
            assert np.array_equal(pc.to_numpy(r).astype(object), a.astype(object) + k), (v, at, r.dtype)


# --- the waits ---------------------------------------------------------------------------------------------------


def best(f, k=5):
    out = []
    for _ in range(k):
        s = time.perf_counter()
        f()
        out.append(time.perf_counter() - s)
    return min(out)


@pytest.mark.timed
@pytest.mark.parametrize("dtype", ["bool", "int32", "float64"])
def test_a_column_plus_one_value_costs_about_a_row_plus_one_value(dtype):
    """A bool column of a million values plus a 1 x 1 matrix took 358 ms, NumPy 0.5: a row of one value was cut,
    looked up and stepped by itself. The same values as one row are the measure."""
    rng = np.random.default_rng(1)
    a = values(rng, dtype, (1_000_000, 1))
    one = values(rng, dtype, (1, 1))
    col, row, k = pc.matrix(a), pc.matrix(a.T), pc.matrix(one)
    pc.materialize(col + k)
    for f in (operator.add, operator.lt, lambda x, y: pc.where(x > y, x, y)):
        assert best(lambda f=f: pc.materialize(f(col, k))) < 20 * best(lambda f=f: pc.materialize(f(row, k))) + 0.05


@pytest.mark.timed
def test_a_tall_matrix_with_a_broadcast_line_costs_about_a_wide_one():
    rng = np.random.default_rng(2)
    a = values(rng, "bool", (250_000, 4))
    A, B = pc.matrix(a), pc.matrix(a.reshape(500, 2000))
    for shape, wide in (((1, 4), (1, 2000)), ((250_000, 1), (500, 1))):
        b, w = pc.matrix(values(rng, "bool", shape)), pc.matrix(values(rng, "bool", wide))
        assert best(lambda b=b: pc.materialize(A + b)) < 20 * best(lambda w=w: pc.materialize(B + w)) + 0.02


# ---- one operand (the map family)



@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(301, 1), (301, 3), (301, 64), (301, 65), (3, 40000), (90, 90), (700, 700)])
def test_one_operand_by_every_cut(dtype, shape):
    a = values(np.random.default_rng(shape[1]), dtype, shape)
    A = pc.matrix(a)
    k = np.float32(1) if dtype == "float16" else a.dtype.type(1)
    two = np.int64(2) if dtype == "bool" else 2 * k
    for X, x in ((A, a), (A.T, a.T), (A[1:, :], a[1:, :]), (A * 2, a * two)):
        same(pc.isfinite(X), np.isfinite(x))
        same(pc.logical_not(X), np.logical_not(x))
        same(X + 1, x + np.int64(1) if x.dtype == bool else x + 1)
        for to in ("int32", "float16", "float32", "float64", "complex128"):
            if dtype.startswith("complex") and not to.startswith("complex"):
                continue
            same(X.astype(to), x.astype(to))


def test_a_copy_keeps_every_bit_of_half_precision():
    """A signalling nan's payload too: the stored bytes, not a trip through single precision."""
    bits = np.arange(1 << 16, dtype=np.uint16)
    for shape in ((256, 256), (4096, 16), (1, 65536), (65536, 1)):
        a = bits.reshape(shape).view(np.float16)
        for got in (pc.matrix(a).astype("float16"), pc._native._pack_as(pc.matrix(a), "dense", False)):
            np.testing.assert_array_equal(np.asarray(got).view(np.uint16), a.view(np.uint16))


@pytest.mark.parametrize("n", [5, 64, 300])
@pytest.mark.parametrize("dtype", ["int32", "float16", "float64", "complex128"])
def test_a_diagonal_into_a_dense_result(dtype, n):
    """n values over what f gives off the diagonal, with one operand and with a 1 x 1 one beside it."""
    d = values(np.random.default_rng(n), dtype, (n,)) + 1
    d = d.astype(dtype)
    D, x = pc._native._pack_as(pc.matrix(np.diag(d)), "diagonal", False), np.diag(d)
    I, e = pc.IdentityMatrix(n, dtype=dtype) * 3, np.eye(n, dtype=dtype) * 3
    one = np.full((1, 1), 2, dtype)
    for X, y in ((D, x), (I, e)):
        same(X + 1, y + 1)
        same(X + pc.matrix(one), y + one)
        same(pc._native._pack_as(X, "dense", False), y)
        same(X * 2, y * 2)
        if dtype == "float64":
            same(pc.floor(X), y)  # (a diagonal stays one)
            same(pc.cos(X), np.cos(y))
    shifted = D + pc.matrix(one)
    assert int(pc.max(shifted.real if dtype.startswith("complex") else shifted)) == int(d.real.max()) + 2


@pytest.mark.parametrize("kind", ["diagonal", "triangular", "symmetric", "identity"])
def test_an_integer_and_a_scalar_past_int64_keep_the_class(kind):
    n, k = 70, 2**63
    if kind == "identity":
        X, x = pc.IdentityMatrix(n, dtype="uint64"), np.eye(n, dtype=object)
    else:
        a = np.random.default_rng(3).integers(0, 2, (n, n))
        X = pc._native._pack_as(pc.matrix(a.astype("uint64")), kind, kind == "triangular")
        x = np.asarray(X).astype(object)
    got = X * k
    assert type(got).__name__ in (type(X).__name__, "DiagonalMatrix")
    assert str(got.dtype) == "uint64"
    assert (np.asarray(got).astype(object) == x * k).all()
    with pytest.raises(OverflowError):
        X * 2**63 * 2 if kind == "identity" else (X + 1) * 2**64


def test_a_column_costs_about_a_row_with_one_operand():
    a = np.random.default_rng(1).random((1_000_000, 1))
    tall, wide = pc.matrix(a), pc.matrix(a.T.copy())

    def best(x):
        t = []
        for _ in range(9):
            t0 = time.perf_counter()
            (x + 1.5).astype("float32")
            t.append(time.perf_counter() - t0)
        return min(t)

    best(wide)
    assert best(tall) < 6 * best(wide) + 0.002


# A stored row of one to four values, or all of them in one: turned, in memory and from a file.
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(1, 1), (9000, 1), (1, 9000), (9000, 3), (3, 9000), (9001, 4)])
def test_turned_narrow_matrices(tmp_path, dtype, shape):
    x = values(np.random.default_rng(4), dtype, shape)
    path = str(tmp_path / "x.pycauset")
    pc.save(pc.matrix(x), path)
    for m in (pc.matrix(x), pc.load(path)):
        same(m.T.copy(), x.T)
        same(m.T.astype("complex128"), x.T.astype("complex128"))
        same(m.T + m.T, x.T + x.T if dtype not in ("bool", "int8") else x.T.astype("int64") * 2)
        same(m.T == m.T, x.T == x.T)
        if dtype != "float16":  # (its sums are rounded in another order than NumPy's)
            same(pc.sum(m.T, axis=0), np.sum(x.T, axis=0))
            same(pc.sum(m.T, axis=1), np.sum(x.T, axis=1))
            same(pc.sum(m.T), np.sum(x))
        if dtype != "bool":
            same((2 * m).T.copy(), np.asarray(2 * m).T)
        if dtype.startswith("complex"):
            same(pc.conj(m.T).copy(), np.conj(x.T))


@pytest.mark.timed
def test_a_turned_narrow_matrix_costs_about_a_plain_one():
    rng = np.random.default_rng(5)

    def best(m):
        times = []
        for _ in range(30):
            start = time.perf_counter()
            pc.materialize(m.copy())
            times.append(time.perf_counter() - start)
        return min(times)

    for shape in ((1 << 20, 1), (1 << 18, 4)):
        m = pc.matrix(rng.random(shape))
        assert best(m.T) < 3 * best(m) + 1e-3, shape
