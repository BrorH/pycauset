"""The plan makes its call's storage (core::Plan::make): what a cost declared, once, and nothing beside it.

The rule at run time is the I/O check's: under a loop family's plan a storage of 1 MiB or more that the plan did not
make is a breach ("undeclared"), and tests/conftest.py fails any test that causes one. New storage that a call says it
writes whole comes filled with a pattern in every test (conftest too), so a value or a padding byte left out shows.
"""

import re

import pycauset as pc

import numpy as np
import pytest

nat = pc._native
N = 1024


def _plans(fn):
    """fn's result and, for each plan it made, the new bytes of its results."""
    nat._debug_kernel_log_start()
    try:
        out = fn()
    finally:
        log = nat._debug_kernel_log_stop()
    return out, [int(m[1]) for line in log if (m := re.search(r"^plan: .*; result (\d+);", line))]


def _ones(dtype="float64", n=N):
    return pc.matrix(np.ones((n, n), dtype=dtype))


def test_a_storage_is_made_once_and_only_if_declared():
    a = _ones(n=8)
    with pytest.raises(RuntimeError, match="was made already"):
        nat._debug_io_plant("made_twice", a)
    with pytest.raises(RuntimeError, match="did not declare"):
        nat._debug_io_plant("not_declared", a)


@pytest.mark.skipif(not nat._io_ledger_checking(), reason="the I/O check is off")
def test_a_storage_beside_the_plan_is_a_breach():
    nat._debug_io_plant("undeclared", _ones())
    assert any(b.startswith("undeclared: ") for b in nat._io_ledger_breaches())
    nat._debug_io_plant("undeclared", _ones(n=8))  # (under 1 MiB nothing is asked)
    assert not nat._io_ledger_breaches()


@pytest.mark.parametrize("call", ["out", "in_place"])
def test_a_result_written_into_a_destination_declares_no_new_storage(call):
    a, b, c = _ones(), _ones(), _ones()

    def run():
        nonlocal a
        if call == "out":
            return pc.add(a, b, out=c)
        a += b
        return a

    out, planned = _plans(run)
    assert planned == [0]
    assert np.array_equal(np.asarray(out), np.full((N, N), 2.0))


def test_an_operand_read_elsewhere_keeps_the_result_out_of_its_storage():
    """A += A.T reads what it would have written: new storage, declared as such."""
    x = np.arange(N * N, dtype="float64").reshape(N, N)
    a = pc.matrix(x)

    def run():
        nonlocal a
        a += a.T

    _, planned = _plans(run)
    assert x.nbytes in planned
    assert np.array_equal(np.asarray(a), x + x.T)


def test_an_operand_written_out_as_bits_does_not_go_into_the_destination():
    """M ^= S of a bool symmetric S: S's bits are a matrix of M's own class and shape, and M is still to be read."""
    rng = np.random.default_rng(3)
    m = rng.random((700, 700)) < 0.5
    t = rng.random((700, 700)) < 0.5
    s = t | t.T
    M, S = pc.matrix(m), pc.symmetric(s)
    assert np.array_equal(np.asarray(pc.logical_xor(M, S, out=M)), m ^ s)
    assert np.array_equal(np.asarray(M), m ^ s)


OPS = ("sum", "prod", "max", "min", "ptp", "any", "all", "argmax", "argmin", "count_nonzero", "nansum", "nanmean")


@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("dtype", ["float32", "int16", "uint64"])
def test_a_long_axis_reduction_declares_its_vector(op, dtype):
    x = np.ones((1 << 18, 3), dtype=dtype)

    def run():
        m = pc.matrix(x)
        return getattr(m, op)(axis=1) if hasattr(m, op) else getattr(pc, op)(m, axis=1)

    got, planned = _plans(run)
    assert np.array_equal(np.asarray(got), getattr(np, op)(x, axis=1))
    stored = len(nat._storage_buffer(got))
    assert stored < (1 << 20) or any(p >= stored for p in planned), planned


def test_a_diagonal_does_not_plan_the_whole_matrix():
    """It reads n elements: a plan over all of the matrix's bytes nearly doubled a call of 3 microseconds."""
    a = np.arange(512.0 * 512).reshape(512, 512)
    m = pc.matrix(a)
    got, planned = _plans(lambda: pc.diag(m))
    assert np.array_equal(np.asarray(got), np.diag(a)) and planned == []


def test_a_closures_mirrored_bits_are_declared():
    n = 4096
    c = pc.causal_matrix(np.triu(np.ones((n, n), dtype=bool), 1))
    s = c + c.T
    x = pc.matrix(np.full((n, n), 0.5, dtype="float32"))
    assert np.array_equal(np.asarray(s > x), ~np.eye(n, dtype=bool))


def _past_memory_cases():
    """Calls whose steps write a temporary of their own: the mirrored half of C + C.T, a symmetric matrix's bits."""
    n = 1501
    rng = np.random.default_rng(5)
    c = np.triu(rng.random((n, n)) < 0.3, 1)
    d = rng.random((n, n))
    b = rng.random((n, n)) < 0.5
    s = b | b.T
    k = (c | c.T).astype("float64")
    C, D, B, S = pc.causal_matrix(c), pc.matrix(d), pc.matrix(b), pc.symmetric(s)

    def in_place(m, op, x):
        m = m.copy()
        return op(m, x)

    return {
        "multiply": (lambda: (C + C.T) * D, k * d),
        "cumsum": (lambda: pc.cumsum(C + C.T, axis=1), np.cumsum(k, axis=1)),
        "or": (lambda: S | B, s | b),
        "xor": (lambda: B ^ S, b ^ s),
        "triu": (lambda: pc.triu(S), np.triu(s)),
        "in place": (lambda: in_place(D, lambda m, x: m.__imul__(x), C + C.T), d * k),
        "sum of a product": (lambda: pc.sum(D @ D, axis=1), (d @ d).sum(axis=1)),
    }


@pytest.mark.parametrize("call", ["multiply", "cumsum", "or", "xor", "triu", "in place", "sum of a product"])
@pytest.mark.parametrize("mib", [1, 4, 20])
def test_a_step_that_writes_its_own_temporary_is_not_refused_past_the_memory(call, mib):
    fn, want = _past_memory_cases()[call]
    limit = pc.get_memory_limit()
    pc.set_memory_limit(mib << 20)
    try:
        got = pc.materialize(fn())
    finally:
        pc.set_memory_limit(limit)
    np.testing.assert_allclose(np.asarray(got), want, rtol=1e-12)
