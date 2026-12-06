"""C ± Cᵀ closure views over causal bits (LAZY.md L2b).

`C + C.T` and `C - C.T` (C a causal matrix) are computed on read from C's bits. The rule
(LAZY.md section 2): indistinguishable from the eager result except for speed and memory.
Every consumer is compared with the same expression evaluated eagerly (`_set_lazy(False)`)
and with NumPy.
"""
from __future__ import annotations

import contextlib

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import requires_lazy, to_np

native = pc._native
N = 23


@contextlib.contextmanager
def eager():
    previous = native._get_lazy()
    native._set_lazy(False)
    try:
        yield
    finally:
        native._set_lazy(previous)


EXPRS = {
    "C+C.T": (lambda c: c + c.T, lambda a: a + a.T),
    "C-C.T": (lambda c: c - c.T, lambda a: a - a.T),
    "C.T-C": (lambda c: c.T - c, lambda a: a.T - a),
    "C.T+C": (lambda c: c.T + c, lambda a: a.T + a),
}

CONSUMERS = {
    "to_numpy": lambda m: to_np(m),
    "getitem": lambda m: np.array([[m[i, j] for j in range(N)] for i in range(N)]),
    "T": lambda m: to_np(m.T),
    "neg": lambda m: to_np(-m),
    "times3": lambda m: to_np(3 * m),
    "plus1": lambda m: to_np(m + 1),
    "plus_dense": lambda m: to_np(m + pc.matrix(np.ones((N, N), dtype=np.int32))),
    "matvec_float": lambda m: to_np(m @ pc.vector(np.linspace(-1, 1, N))),
    "matvec_int": lambda m: to_np(m @ pc.vector(np.arange(N, dtype=np.int32))),
    "matmul_float": lambda m: to_np(m @ pc.matrix(np.eye(N) * 2.0)),
    "sum": lambda m: complex(pc.sum(m)).real,
    "trace": lambda m: pc.trace(m),
    "materialize": lambda m: to_np(pc.materialize(m)),
}


@pytest.fixture(scope="module")
def causal():
    c = pc.causal_matrix(N, seed=11)
    return c, to_np(c).astype(np.int32)


@requires_lazy
@pytest.mark.parametrize("expr", list(EXPRS))
def test_closure_is_lazy_and_structured(expr, causal):
    c, a = causal
    m = EXPRS[expr][0](c)
    assert m.is_lazy and m.dtype == "int8"  # bool +- bool counts in int8 (PLAN F1.4b, session 12)
    expected_cls = pc.SymmetricMatrix if "+" in expr else pc.AntiSymmetricMatrix
    assert type(m) is expected_cls
    with eager():
        e = EXPRS[expr][0](c)
    assert not e.is_lazy and type(e) is expected_cls


@pytest.mark.parametrize("expr", list(EXPRS))
@pytest.mark.parametrize("consumer", list(CONSUMERS))
def test_closure_consumers_match_eager_and_numpy(expr, consumer, causal):
    c, a = causal
    pc_expr, np_expr = EXPRS[expr]
    got = CONSUMERS[consumer](pc_expr(c))
    with eager():
        ref = CONSUMERS[consumer](pc_expr(c))
    np.testing.assert_allclose(np.asarray(got, dtype=float), np.asarray(ref, dtype=float), rtol=1e-12, atol=1e-12)
    if consumer == "to_numpy":
        np.testing.assert_array_equal(got, np_expr(a))


@requires_lazy
def test_closure_matvec_uses_the_bits(causal):
    c, a = causal
    d = c - c.T
    native._debug_clear_kernel_trace()
    y = d @ pc.vector(np.ones(N))
    assert native._debug_last_kernel_trace() == "cpu.matvec.bit_closure"
    np.testing.assert_allclose(to_np(y), (a - a.T) @ np.ones(N))


def test_arnoldi_on_closure_matches_dense(causal):
    c, a = causal
    d = c - c.T
    w = np.sort_complex(to_np(pc.eigvals_arnoldi(d, 4, 16, 1e-10)))
    ref = np.linalg.eigvals((a - a.T).astype(float))
    ref = ref[np.argsort(-np.abs(ref), kind="stable")][:4]
    np.testing.assert_allclose(np.sort(np.abs(w)), np.sort(np.abs(ref)), rtol=1e-8)


def test_writes_materialize_in_place_and_never_leak(causal):
    c, a = causal
    d = c - c.T
    e = c - c.T
    d[0, 2] = 5
    assert d[0, 2] == 5 and d[2, 0] == -5
    np.testing.assert_array_equal(to_np(e), a - a.T)  # sibling closure unaffected
    np.testing.assert_array_equal(to_np(c).astype(np.int32), a)  # source unaffected


def test_source_mutation_does_not_leak_into_closure():
    c = pc.causal_matrix(8, seed=2)
    a = to_np(c).astype(np.int32)
    d = c - c.T
    c[0, 7] = not bool(c[0, 7])
    np.testing.assert_array_equal(to_np(d), a - a.T)


def test_closure_save_load(causal, tmp_path):
    c, a = causal
    d = c - c.T
    p = tmp_path / "d.pycauset"
    pc.save(d, p)
    loaded = pc.load(p)
    assert type(loaded) is pc.AntiSymmetricMatrix and loaded.dtype == "int8"
    np.testing.assert_array_equal(to_np(loaded), a - a.T)


SCALAR_OPS = {
    "0.5*": (lambda m: 0.5 * m, lambda x: 0.5 * x),
    "-2.5*": (lambda m: m * -2.5, lambda x: x * -2.5),
    "1j*": (lambda m: 1j * m, lambda x: 1j * x),
    "(0.5-2j)*": (lambda m: (0.5 - 2j) * m, lambda x: (0.5 - 2j) * x),
    "+1": (lambda m: m + 1, lambda x: x + 1),
    "-0.5": (lambda m: m - 0.5, lambda x: x - 0.5),
    "/3": (lambda m: m / 3, lambda x: x / 3),
    "2*": (lambda m: 2 * m, lambda x: 2 * x),
}


@pytest.mark.parametrize("expr", ["C+C.T", "C-C.T"])
@pytest.mark.parametrize("op", list(SCALAR_OPS))
def test_closure_scalar_ops_have_the_eager_class(expr, op, causal):
    """Review session 10 (LAZY.md section 2): a scalar operation on a closure that is not an
    integer view came out dense while the eager result kept its structure (0.5 * (C - C.T),
    (C + C.T) + 1). It is computed on the packed form now: the eager class and values."""
    c, a = causal
    pc_expr, np_expr = EXPRS[expr]
    f, g = SCALAR_OPS[op]
    got = f(pc_expr(c))
    with eager():
        want = f(pc_expr(c))
    assert type(got) is type(want) and got.dtype == want.dtype, (type(got), type(want))
    np.testing.assert_array_equal(to_np(got), to_np(want))
    np.testing.assert_allclose(to_np(got), g(np_expr(a)), rtol=1e-15)


def test_complex_multiples_of_real_symmetric_matrices_keep_the_structure(causal):
    """A scalar multiple of a real symmetric / antisymmetric matrix is complex symmetric /
    antisymmetric for any scalar: 1j * (C - C.T) (the Pauli-Jordan operator up to a real factor)
    and 1j * S of a float64 symmetric matrix were dense."""
    c, a = causal
    k = 1j * (c - c.T)
    assert type(k) is pc.AntiSymmetricMatrix and k.dtype == "complex_float64"
    np.testing.assert_array_equal(to_np(k), 1j * (a - a.T))
    s = pc.symmetric(np.array([[1.0, 2.0], [2.0, -3.0]]))
    z = s * (2 - 1j)
    assert type(z) is pc.SymmetricMatrix and z.dtype == "complex_float64"
    np.testing.assert_array_equal(to_np(z), np.array([[1.0, 2.0], [2.0, -3.0]]) * (2 - 1j))
    h = pc.hermitian(np.array([[1.0, 1j], [-1j, 2.0]]))
    assert type(h * 1j) is not pc.HermitianMatrix  # a Hermitian matrix times 1j is not Hermitian (3.2 C-4)


# Float64 closures (review session 10, PLAN L2): a real scalar times or divided by a closure is
# a float64 closure over the same bits, not n^2/2 float64 values. 0.5 * (C - C.T) is the 2D
# Pauli-Jordan function; the Sorkin-Johnston construction diagonalises i times it.
INF, NAN = float("inf"), float("nan")
FLOAT_EXPRS = {
    "0.5*(C-C.T)": lambda c: 0.5 * (c - c.T),
    "(C+C.T)/3": lambda c: (c + c.T) / 3,
    "-0.25*(C.T-C)": lambda c: -0.25 * (c.T - c),
    "((C-C.T)*0.5)/3": lambda c: ((c - c.T) * 0.5) / 3,
    "((C+C.T)*0.1)*3": lambda c: ((c + c.T) * 0.1) * 3,
    "(3*(C+C.T))*0.1": lambda c: (3 * (c + c.T)) * 0.1,
    "(0.5*(C-C.T)).T": lambda c: (0.5 * (c - c.T)).T,
    "-(0.5*(C-C.T))": lambda c: -(0.5 * (c - c.T)),
    "((C-C.T)/7)/2": lambda c: ((c - c.T) / 7) / 2,
    "(C-C.T)*-0.0": lambda c: (c - c.T) * -0.0,
    "(C-C.T)*inf": lambda c: (c - c.T) * INF,  # nan diagonal: dense, as eager (not a closure)
    "(C+C.T)*nan": lambda c: (c + c.T) * NAN,
    "(C+C.T)/0": lambda c: (c + c.T) / 0,
}


def _same_bits(x, y):
    """Equal including signed zeros and nan positions."""
    x, y = np.asarray(x), np.asarray(y)
    return np.array_equal(x, y, equal_nan=True) and np.array_equal(np.signbit(x), np.signbit(y))


@requires_lazy
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("expr", list(FLOAT_EXPRS))
def test_float_closures_are_views_with_the_eager_values(expr, causal):
    c, _ = causal
    got = FLOAT_EXPRS[expr](c)
    with eager():
        want = FLOAT_EXPRS[expr](c)
    assert native._debug_is_closure(got) == (expr != "(C-C.T)*inf"), type(got)
    assert type(got) is type(want) and got.dtype == want.dtype == "float64"
    assert _same_bits(to_np(got), to_np(want)), expr
    assert _same_bits([[got[i, j] for j in range(N)] for i in range(N)], to_np(want))
    assert _same_bits(to_np(pc.materialize(got)), to_np(want))


FLOAT_CONSUMERS = {
    "T": lambda m: to_np(m.T),
    "neg": lambda m: to_np(-m),
    "times3": lambda m: to_np(3 * m),
    "div3": lambda m: to_np(m / 3),
    "plus1": lambda m: to_np(m + 1),
    "plus_dense": lambda m: to_np(m + pc.matrix(np.ones((N, N)))),
    "matvec": lambda m: to_np(m @ pc.vector(np.linspace(-1, 1, N))),
    "vecmat": lambda m: to_np(pc.vector(np.linspace(-1, 1, N)) @ m),
    "matmul": lambda m: to_np(m @ pc.matrix(np.eye(N) * 2.0)),
    "sum": lambda m: complex(pc.sum(m)).real,
    "trace": lambda m: pc.trace(m),
    "norm": lambda m: pc.norm(m),
}


@pytest.mark.parametrize("expr", ["0.5*(C-C.T)", "(C+C.T)/3", "((C+C.T)*0.1)*3", "(0.5*(C-C.T)).T"])
@pytest.mark.parametrize("consumer", list(FLOAT_CONSUMERS))
def test_float_closure_consumers_match_eager(expr, consumer, causal):
    c, _ = causal
    got = FLOAT_CONSUMERS[consumer](FLOAT_EXPRS[expr](c))
    with eager():
        ref = FLOAT_CONSUMERS[consumer](FLOAT_EXPRS[expr](c))
    np.testing.assert_allclose(np.asarray(got, dtype=float), np.asarray(ref, dtype=float), rtol=1e-12, atol=1e-12)


@requires_lazy
def test_float_closure_matvec_uses_the_bits(causal):
    c, a = causal
    d = 0.5 * (c - c.T)
    native._debug_clear_kernel_trace()
    y = d @ pc.vector(np.ones(N))
    assert native._debug_last_kernel_trace() == "cpu.matvec.bit_closure"
    np.testing.assert_allclose(to_np(y), 0.5 * (a - a.T) @ np.ones(N))
    ref = np.sort(np.abs(np.linalg.eigvals(0.5 * (a - a.T).astype(float))))[-4:]
    w = np.sort(np.abs(to_np(pc.eigvals_arnoldi(d, 4, 16, 1e-10))))  # Lanczos on the bit matvec
    np.testing.assert_allclose(w, ref, rtol=1e-8)
    w = np.sort(np.abs(to_np(pc.eigvals_skew(d, 4))))  # dense LAPACK on a written-out copy
    np.testing.assert_allclose(w, ref, rtol=1e-8)
    assert native._debug_is_closure(d) and d.is_lazy  # the closure itself is never written out


def test_float_closure_writes_materialize_in_place_and_never_leak(causal):
    c, a = causal
    d = 0.5 * (c - c.T)
    e = 0.5 * (c - c.T)
    d[0, 2] = 5.25
    assert d[0, 2] == 5.25 and d[2, 0] == -5.25 and not d.is_lazy
    np.testing.assert_array_equal(to_np(e), 0.5 * (a - a.T))
    np.testing.assert_array_equal(to_np(c).astype(np.int32), a)
    s = (c + c.T) * 0.1 * 3  # a factor view: the write folds it
    s[1, 1] = 2.0
    ref = (a + a.T) * 0.1 * 3
    ref[1, 1] = 2.0
    np.testing.assert_allclose(to_np(s), ref, rtol=1e-15)


def test_float_closures_cache_by_value(causal):
    """The derived-value cache key of a float64 closure holds its cell values: 0.5 * S and
    0.25 * S share C's storage and the factor 1."""
    c, a = causal
    s = a + a.T
    w1 = to_np(pc.eigvalsh(0.5 * (c + c.T)))
    w2 = to_np(pc.eigvalsh(0.25 * (c + c.T)))
    np.testing.assert_allclose(w1, np.linalg.eigvalsh(0.5 * s), atol=1e-12)
    np.testing.assert_allclose(w2, np.linalg.eigvalsh(0.25 * s), atol=1e-12)


def test_float_closure_save_load(causal, tmp_path):
    c, a = causal
    d = 0.5 * (c - c.T)
    p = tmp_path / "d.pycauset"
    pc.save(d, p)
    loaded = pc.load(p)
    assert type(loaded) is pc.AntiSymmetricMatrix and loaded.dtype == "float64"
    np.testing.assert_array_equal(to_np(loaded), 0.5 * (a - a.T))


# Cast views (review session 10, PLAN L1): k * C and C / k of a causal matrix are int32 / float64
# triangular views over C's bits (1/32 or 1/64 of the packed result's memory). 0.5 * C is the
# 2D retarded propagator.
CAST_EXPRS = {
    "2*C": (lambda c: 2 * c, True),
    "C*3": (lambda c: c * 3, True),
    "0.5*C": (lambda c: 0.5 * c, True),
    "C/3": (lambda c: c / 3, True),
    "C/2": (lambda c: c / 2, True),
    "-0.5*C": (lambda c: -0.5 * c, True),
    "C.T*2": (lambda c: c.T * 2, True),
    "(2*C).T": (lambda c: (2 * c).T, True),
    "2.5*C.T": (lambda c: 2.5 * c.T, True),
    "-(2*C)": (lambda c: -(2 * c), True),
    "-(0.5*C)": (lambda c: -(0.5 * c), True),
    "(2*C)*0.5": (lambda c: (2 * c) * 0.5, True),
    "(2*C)*3": (lambda c: (2 * c) * 3, True),
    "(-2*C)/3": (lambda c: (-2 * c) / 3, True),
    "(0.5*C)/3": (lambda c: (0.5 * c) / 3, True),
    "(0.5*C)*4": (lambda c: (0.5 * c) * 4, True),
    "(C*0.1)*3": (lambda c: (c * 0.1) * 3, True),
    "C*-0.0": (lambda c: c * -0.0, True),
    # Below the diagonal a structural zero (R1.md §8: 0 times inf is 0 there): the view,
    # triangular as eager; a stored False times inf is nan (VERIFY 198).
    "C*inf": (lambda c: c * INF, True),
    "C/0": (lambda c: c / 0, False),
    "(2*C)+1": (lambda c: (2 * c) + 1, False),
    "(0.5*C)-1": (lambda c: (0.5 * c) - 1, False),
}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("expr", list(CAST_EXPRS))
def test_cast_views_have_the_eager_class_and_values(expr, causal):
    c, _ = causal
    f, lazy = CAST_EXPRS[expr]
    got = f(c)
    with eager():
        want = f(c)
    if native._get_lazy():
        assert native._debug_is_closure(got) == lazy, type(got)
    assert type(got) is type(want) and got.dtype == want.dtype, (type(got), type(want), got.dtype, want.dtype)
    assert _same_bits(to_np(got), to_np(want)), expr
    assert _same_bits([[got[i, j] for j in range(N)] for i in range(N)], to_np(want))
    m, mw = pc.materialize(got), pc.materialize(want)
    assert type(m) is type(mw) and _same_bits(to_np(m), to_np(mw))


CAST_CONSUMERS = dict(FLOAT_CONSUMERS)
CAST_CONSUMERS.update({
    "minus_T": lambda m: to_np(m - m.T),
    "plus_causal": lambda m: to_np(m + pc.causal_matrix(N, seed=3)),
    "matmul_self": lambda m: to_np(m @ m),
    "solve": lambda m: to_np(pc.solve(m + pc.IdentityMatrix(N), pc.matrix(np.ones((N, 2))))),
    "bitwise_and": lambda m: to_np(m & 1) if m.dtype == "int32" else 0,
})


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("expr", ["2*C", "0.5*C", "C/3", "C.T*2", "(2*C)*0.5", "(C*0.1)*3"])
@pytest.mark.parametrize("consumer", list(CAST_CONSUMERS))
def test_cast_view_consumers_match_eager(expr, consumer, causal):
    c, _ = causal
    f = CAST_EXPRS[expr][0]
    got = CAST_CONSUMERS[consumer](f(c))
    with eager():
        ref = CAST_CONSUMERS[consumer](f(c))
    np.testing.assert_allclose(np.asarray(got, dtype=float), np.asarray(ref, dtype=float), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("expr", ["2*C", "0.5*C", "C.T*2"])
def test_cast_view_results_keep_the_eager_class(expr, causal):
    c, _ = causal
    f = CAST_EXPRS[expr][0]
    ops = {"+T": lambda m: m + m, "@": lambda m: m @ m, "-T": lambda m: m - m.T, "*": lambda m: m * m}
    for name, op in ops.items():
        got = op(f(c))
        with eager():
            want = op(f(c))
        assert type(got) is type(want) and got.dtype == want.dtype, (expr, name, type(got), type(want))


def test_cast_view_writes_materialize_in_place_and_never_leak(causal):
    c, a = causal
    k = 0.5 * c
    k2 = 0.5 * c
    k[0, 2] = 7.25
    assert k[0, 2] == 7.25 and not k.is_lazy
    with pytest.raises(ValueError):
        k[3, 1] = 1.0  # below the diagonal of an upper triangular matrix
    np.testing.assert_array_equal(to_np(k2), 0.5 * a)
    np.testing.assert_array_equal(to_np(c).astype(np.int32), a)
    t = (2 * c).T
    t[2, 0] = 9
    ref = (2 * a).T
    ref[2, 0] = 9
    np.testing.assert_array_equal(to_np(t), ref)


def test_cast_views_cache_by_value():
    """2 * T and 3 * T share T's storage with the factor 1: the derived-value cache key holds
    the cell values."""
    b = np.triu(np.arange(36).reshape(6, 6) % 3 != 1)
    np.fill_diagonal(b, True)
    t = pc._native._pack_as(pc.matrix(b), "triangular", True)
    assert t.dtype == "bool" and type(t) is pc.TriangularMatrix
    i2, i3 = to_np(pc.inv(2 * t)), to_np(pc.inv(3 * t))
    np.testing.assert_allclose(i2, np.linalg.inv(2.0 * b), atol=1e-12)
    np.testing.assert_allclose(i3, np.linalg.inv(3.0 * b), atol=1e-12)


def test_cast_view_save_load(causal, tmp_path):
    c, a = causal
    for m, ref in ((0.5 * c, 0.5 * a), ((2 * c).T, 2 * a.T)):
        p = tmp_path / "k.pycauset"
        pc.save(m, p)
        loaded = pc.load(p)
        assert type(loaded) is pc.TriangularMatrix and loaded.dtype == m.dtype
        np.testing.assert_array_equal(to_np(loaded), ref)


@requires_lazy
@pytest.mark.parametrize("expr", ["0.5*C", "2*C", "C.T*2", "(0.5*C)*4", "C/3"])
def test_cast_view_matvec_uses_the_bits(expr, causal):
    """k * C @ x is L * (C @ x) over the bits (through the structured block reader it unpacked
    every bit: 14x slower than the eager packed product at n = 4000)."""
    c, a = causal
    m = CAST_EXPRS[expr][0](c)
    x = np.linspace(-1, 1, N)
    native._debug_clear_kernel_trace()
    y = m @ pc.vector(x)
    assert native._debug_last_kernel_trace() == "cpu.matvec.bit_scaled"
    np.testing.assert_allclose(to_np(y), to_np(m) @ x, rtol=1e-13, atol=1e-13)
    native._debug_clear_kernel_trace()
    yt = pc.vector(x) @ m
    assert native._debug_last_kernel_trace() == "cpu.matvec.bit_scaled"
    np.testing.assert_allclose(to_np(yt), x @ to_np(m), rtol=1e-13, atol=1e-13)


# Diagonal shifts (review session 10, PLAN L2): C + cI, C - cI and cI +- C of a strict causal C
# are cast views with a diagonal value. I - C is the matrix whose inverse counts chains.
SHIFT_EXPRS = {
    "C+I": lambda c: c + pc.IdentityMatrix(N),
    "I-C": lambda c: pc.IdentityMatrix(N) - c,
    "C-2I": lambda c: c - 2 * pc.IdentityMatrix(N),
    "-2I-C": lambda c: -2 * pc.IdentityMatrix(N) - c,
    "C+I_int": lambda c: c + pc.IdentityMatrix(N, dtype="int32"),
    "I_int-C": lambda c: pc.IdentityMatrix(N, dtype="int32") - c,
    "C.T+I": lambda c: c.T + pc.IdentityMatrix(N),
    "0.5*(C+I)": lambda c: 0.5 * (c + pc.IdentityMatrix(N)),
    "(I-C)/3": lambda c: (pc.IdentityMatrix(N) - c) / 3,
    "-(I-C)": lambda c: -(pc.IdentityMatrix(N) - c),
}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("expr", list(SHIFT_EXPRS))
def test_shifts_have_the_eager_class_and_values(expr, causal):
    c, _ = causal
    f = SHIFT_EXPRS[expr]
    got = f(c)
    with eager():
        want = f(c)
    if native._get_lazy():
        assert native._debug_is_closure(got), type(got)
    assert type(got) is type(want) and got.dtype == want.dtype, (type(got), type(want), got.dtype, want.dtype)
    assert got.is_transposed() == want.is_transposed()
    assert _same_bits(to_np(got), to_np(want)), expr
    assert _same_bits([[got[i, j] for j in range(N)] for i in range(N)], to_np(want))
    m, mw = pc.materialize(got), pc.materialize(want)
    assert type(m) is type(mw) and _same_bits(to_np(m), to_np(mw))


SHIFT_CONSUMERS = {
    "inv": lambda m: to_np(pc.inv(m)),
    "solve": lambda m: to_np(pc.solve(m, pc.matrix(np.ones((N, 2))))),
    "matvec": lambda m: to_np(m @ pc.vector(np.linspace(-1, 1, N))),
    "vecmat": lambda m: to_np(pc.vector(np.linspace(-1, 1, N)) @ m),
    "matmul": lambda m: to_np(m @ m),
    "det": lambda m: pc.det(m),
    "trace": lambda m: pc.trace(m),
    "sum": lambda m: complex(pc.sum(m)).real,
    "plus_dense": lambda m: to_np(m + pc.matrix(np.ones((N, N)))),
}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("expr", ["C+I", "I-C", "C-2I", "I_int-C", "C.T+I", "(I-C)/3"])
@pytest.mark.parametrize("consumer", list(SHIFT_CONSUMERS))
def test_shift_consumers_match_eager(expr, consumer, causal):
    c, _ = causal
    got = SHIFT_CONSUMERS[consumer](SHIFT_EXPRS[expr](c))
    with eager():
        ref = SHIFT_CONSUMERS[consumer](SHIFT_EXPRS[expr](c))
    np.testing.assert_allclose(np.asarray(got, dtype=float), np.asarray(ref, dtype=float), rtol=1e-10, atol=1e-10)


@requires_lazy
def test_shift_matvec_uses_the_bits_and_inverse_counts_chains(causal):
    c, a = causal
    m = pc.IdentityMatrix(N) - c
    x = np.linspace(-1, 1, N)
    native._debug_clear_kernel_trace()
    y = m @ pc.vector(x)
    assert native._debug_last_kernel_trace() == "cpu.matvec.bit_scaled"
    np.testing.assert_allclose(to_np(y), (np.eye(N) - a) @ x, rtol=1e-13, atol=1e-13)
    chains = np.linalg.inv(np.eye(N) - a)  # sum of C^k: the number of chains between elements
    np.testing.assert_allclose(to_np(pc.inv(m)), chains, rtol=1e-9)
    assert native._debug_is_closure(m)


def test_shift_writes_materialize_in_place(causal):
    c, a = causal
    m = c + pc.IdentityMatrix(N)
    m[3, 3] = 5.0
    m[0, 1] = -1.5
    ref = a + np.eye(N)
    ref[3, 3], ref[0, 1] = 5.0, -1.5
    np.testing.assert_array_equal(to_np(m), ref)
    np.testing.assert_array_equal(to_np(c).astype(np.int32), a)


# K - K.T of a cast view K = k * C (review session 10, PLAN L2): the retarded minus the advanced
# propagator is a closure over C's bits, with the eager antisymmetric result's values.
def _k_minus_kt(k):
    return k - k.T


def _kt_minus_k(k):
    return k.T - k


VIEW_CLOSURES = {
    "K-K.T, K=0.5C": lambda c: _k_minus_kt(0.5 * c),
    "K.T-K, K=0.5C": lambda c: _kt_minus_k(0.5 * c),
    "K-K.T, K=2C": lambda c: _k_minus_kt(2 * c),
    "K-K.T, K=-0.5C": lambda c: _k_minus_kt(-0.5 * c),
    "K-K.T, K=C/3": lambda c: _k_minus_kt(c / 3),
    "K-K.T, K=3*(2C)": lambda c: _k_minus_kt(3 * (2 * c)),
}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("make", [lambda c: 0.5 * c, lambda c: 2 * c, lambda c: c + pc.IdentityMatrix(N)],
                         ids=["0.5C", "2C", "C+I"])
def test_two_evaluations_of_a_cast_view_are_two_matrices(make, causal):
    """(0.5 * C) - (0.5 * C).T: two separate results (two storages when eager), not K - K.T. The
    cast views share C's storage; their evaluation identity keeps the class the eager one."""
    c, _ = causal
    for op in (lambda x, y: x - y.T, lambda x, y: x + y.T):
        got = op(make(c), make(c))
        with eager():
            want = op(make(c), make(c))
        assert type(got) is type(want), (type(got), type(want))
        np.testing.assert_array_equal(to_np(got), to_np(want))
        k = make(c)
        got = op(k, k)
        with eager():
            k2 = make(c)
            want = op(k2, k2)
        assert type(got) is type(want), (type(got), type(want))


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("expr", list(VIEW_CLOSURES))
def test_view_differences_are_closures_with_the_eager_values(expr, causal):
    c, _ = causal
    f = VIEW_CLOSURES[expr]
    got = f(c)
    with eager():
        want = f(c)
    if native._get_lazy():
        assert native._debug_is_closure(got), type(got)
    assert type(got) is type(want) is pc.AntiSymmetricMatrix and got.dtype == want.dtype
    assert _same_bits(to_np(got), to_np(want)), expr
    for consumer in ("matvec", "vecmat", "sum", "times3", "T", "matmul", "norm"):
        g = (FLOAT_CONSUMERS | CONSUMERS)[consumer]
        x = g(got)
        with eager():
            y = g(f(c))
        np.testing.assert_allclose(np.asarray(x, dtype=float), np.asarray(y, dtype=float), rtol=1e-12, atol=1e-12)
    w = np.sort(np.abs(to_np(pc.eigvals_arnoldi(got, 4, 16, 1e-10))))
    np.testing.assert_allclose(w, np.sort(np.abs(np.linalg.eigvals(to_np(want).astype(float))))[-4:], rtol=1e-8)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("n", [1, 2, 7, 64, 65, 130])
def test_integer_cast_view_sums_are_exact_popcounts(n):
    """sum(k * C), sum(C + I) of integer cast views is a popcount of C's bits (it unpacked every
    bit: 5x the eager time). The same exact Python int as the eager result, wrapping included
    ((2 * C) * 2**30: each element wraps in int32 as NumPy's)."""
    c = pc.causal_matrix(n, seed=5)
    exprs = [lambda c: 2 * c, lambda c: -3 * (2 * c), lambda c: c + pc.IdentityMatrix(n, dtype="int32"),
             lambda c: (pc.IdentityMatrix(n, dtype="int32") - c) * 5, lambda c: (2 * c).T,
             lambda c: (2 * c) * 2**30]
    for f in exprs:
        got = pc.sum(f(c))
        with eager():
            want = pc.sum(f(c))
        assert isinstance(got, int) and got == want, (got, want)


# --- complex closures (PLAN L2, session 11): k (C +- C^T) with a complex k, the Pauli-Jordan
# operator i a (C - C^T), over C's bits (it was a packed complex128 copy: 16 bytes per element).
COMPLEX_EXPRS = {
    "1j*(C-C.T)": lambda c: 1j * (c - c.T),
    "0.5j*(C-C.T)": lambda c: 0.5j * (c - c.T),
    "1j*(0.5*(C-C.T))": lambda c: 1j * (0.5 * (c - c.T)),
    "(C+C.T)*(1+2j)": lambda c: (c + c.T) * (1 + 2j),
    "(1j*(C-C.T))/3": lambda c: (1j * (c - c.T)) / 3,
    "(1j*(C-C.T))*2": lambda c: (1j * (c - c.T)) * 2,
    "(1j*(C-C.T)).conj()": lambda c: (1j * (c - c.T)).conj(),
    "(1j*(C-C.T)).T": lambda c: (1j * (c - c.T)).T,
    "(1j*(C-C.T)).H": lambda c: (1j * (c - c.T)).H,
}


def _same_complex_bits(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return _same_bits(x.real, y.real) and _same_bits(x.imag, y.imag)


@requires_lazy
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("expr", list(COMPLEX_EXPRS))
def test_complex_closures_are_views_with_the_eager_values(expr, causal):
    c, _ = causal
    got = COMPLEX_EXPRS[expr](c)
    with eager():
        want = COMPLEX_EXPRS[expr](c)
    assert native._debug_is_closure(got) and got.is_lazy, expr
    assert type(got) is type(want) and got.dtype == want.dtype == "complex_float64"
    assert _same_complex_bits(to_np(got), to_np(want)), expr
    assert _same_complex_bits([[got[i, j] for j in range(N)] for i in range(N)], to_np(want))
    # Materialized: the same values (the sign of a zero real part in the mirrored half depends on
    # whether a factor is applied before or after the mirror, for eager views too).
    np.testing.assert_array_equal(to_np(pc.materialize(got)), to_np(want))


COMPLEX_CONSUMERS = {
    "neg": lambda m: to_np(-m),
    "times3": lambda m: to_np(3 * m),
    "plus1": lambda m: to_np(m + 1),
    "plus_dense": lambda m: to_np(m + pc.matrix(np.ones((N, N)))),
    "matvec_real": lambda m: to_np(m @ pc.vector(np.linspace(-1, 1, N))),
    "matvec_complex": lambda m: to_np(m @ pc.vector(np.linspace(-1, 1, N) + 0.5j)),
    "vecmat": lambda m: to_np(pc.vector(np.linspace(-1, 1, N)) @ m),
    "matmul": lambda m: to_np(m @ pc.matrix(np.eye(N) * 2.0)),
    "sum": lambda m: complex(pc.sum(m)),
    "trace": lambda m: complex(pc.trace(m)),
    "norm": lambda m: pc.norm(m),
    "eigvalsh": lambda m: np.sort(to_np(pc.eigvalsh(m))) if np.allclose(to_np(m), to_np(m).conj().T) else 0.0,
}


@pytest.mark.parametrize("expr", ["1j*(C-C.T)", "0.5j*(C-C.T)", "(C+C.T)*(1+2j)", "(1j*(C-C.T)).conj()"])
@pytest.mark.parametrize("consumer", list(COMPLEX_CONSUMERS))
def test_complex_closure_consumers_match_eager(expr, consumer, causal):
    c, _ = causal
    got = COMPLEX_CONSUMERS[consumer](COMPLEX_EXPRS[expr](c))
    with eager():
        ref = COMPLEX_CONSUMERS[consumer](COMPLEX_EXPRS[expr](c))
    np.testing.assert_allclose(np.asarray(got, dtype=complex), np.asarray(ref, dtype=complex), rtol=1e-12, atol=1e-12)


@requires_lazy
def test_pauli_jordan_matvec_uses_the_bits(causal):
    c, a = causal
    pj = 0.5j * (c - c.T)  # i a (C - C^T), a = 1/2 (2D)
    assert native._storage_bytes(pj) == native._storage_bytes(c)  # the bits, nothing else
    native._debug_clear_kernel_trace()
    x = np.linspace(-1, 1, N) + 0.25j
    y = pj @ pc.vector(x)
    assert native._debug_last_kernel_trace() == "cpu.matvec.complex_closure"
    np.testing.assert_allclose(to_np(y), (0.5j * (a - a.T)) @ x, rtol=1e-12, atol=1e-12)
    ref = np.sort(np.linalg.eigvalsh(0.5j * (a - a.T)))
    np.testing.assert_allclose(np.sort(to_np(pc.eigvalsh(pj))), ref, atol=1e-10)
    assert native._debug_is_closure(pj)  # never written out


def test_complex_closure_save_load(causal, tmp_path):
    c, a = causal
    pj = 0.5j * (c - c.T)
    pc.save(pj, tmp_path / "pj.pycauset")
    back = pc.load(tmp_path / "pj.pycauset")
    np.testing.assert_array_equal(to_np(back), 0.5j * (a - a.T))
