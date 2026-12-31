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


def test_a_closures_mirrored_bits_are_declared():
    n = 4096
    c = pc.causal_matrix(np.triu(np.ones((n, n), dtype=bool), 1))
    s = c + c.T
    x = pc.matrix(np.full((n, n), 0.5, dtype="float32"))
    assert np.array_equal(np.asarray(s > x), ~np.eye(n, dtype=bool))
