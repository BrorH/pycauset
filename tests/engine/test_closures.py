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
    assert m.is_lazy and m.dtype == "int32"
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
    assert type(loaded) is pc.AntiSymmetricMatrix and loaded.dtype == "int32"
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
