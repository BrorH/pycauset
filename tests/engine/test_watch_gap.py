"""A long operation can be stopped (LAYER_ENFORCEMENT.md, run.long; core/LongRun.hpp, watch_record).

How long a loop runs is not in its source, so no count of the source finds a long serial loop that
never looks for Ctrl-C. Here every core operation of the operator table (core/Operators.inc) runs at a
size that takes about half a second on this machine, and the engine's own record says how long it went
without a look. Work done outside the watcher altogether (a call that never entered it) counts as one
stretch without a look. The bound is a share of the run, with a floor for a busy machine: a loop that
never looks is one stretch as long as itself, on any machine.

KNOWN lists the operations that go too long today, with the reason. It only shrinks: one that comes
within the bound fails (strict) until it leaves the list.
"""
import functools
import time

import pycauset as pc

import numpy as np
import pytest

nat = pc._native
ENOUGH = 0.5  # seconds: long enough that a loop without a look stands out from the noise
FLOOR, SHARE = 0.2, 0.35


@functools.cache
def dense(n):
    return pc.matrix(np.random.default_rng(n).standard_normal((n, n)) + n * np.eye(n))


@functools.cache
def symmetric(n):
    a = np.random.default_rng(n).standard_normal((n, n))
    return pc.symmetric(pc.matrix(a + a.T + 4 * n * np.eye(n)))


@functools.cache
def skew(n):
    a = np.random.default_rng(n).standard_normal((n, n))
    return pc.matrix(a - a.T)


@functools.cache
def triangle(n):
    return pc.triangular(dense(n))


@functools.cache
def causet(n):
    return pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=11)


@functools.cache
def order(n):
    return causet(n).C


@functools.cache
def vector(n):
    return pc.vector(np.random.default_rng(n).standard_normal(n))


def fresh(n):
    """A set with nothing derived kept from an earlier call."""
    return pc.CausalSet(matrix=order(n).copy(), validate=False)


def saved(n, path):
    file = path / f"{n}.pycauset"
    if not file.exists():
        pc.save(dense(n), str(file))
    return str(file)


# label: (its first size, its largest size, the call at size n). The size grows until the call takes ENOUGH.
CASES = {
    "Cholesky decomposition": (2000, 12000, lambda n, _: pc.cholesky(symmetric(n))),
    "LU decomposition": (2000, 12000, lambda n, _: pc.lu_factor(dense(n))),
    "Pauli-Jordan matrix": (4000, 32000, lambda n, _: pc.materialize(pc.pauli_jordan(causet(n)))),
    "causal matrix": (8000, 128000, lambda n, _: pc.causal_matrix(n, seed=3)),
    "causal set": (8000, 128000, lambda n, _: pc.causet(matrix=order(n))),
    "compute k": (1000, 12000, lambda n, _: pc.compute_k(order(n), 1.5)),
    "determinant": (2000, 12000, lambda n, _: pc.det(dense(n) + 0.0)),
    "dot product": (1 << 22, 1 << 27, lambda n, _: pc.dot(vector(n), vector(n))),
    "eigenpairs (skew)": (1000, 8000, lambda n, _: pc.eig_skew(skew(n), 8)),
    "eigenvalues": (500, 6000, lambda n, _: pc.eigvalsh(symmetric(n))),
    "eigenvalues (skew)": (1000, 8000, lambda n, _: pc.eigvals_skew(skew(n), 8)),
    "eigenvalues and vectors": (500, 4000, lambda n, _: pc.eigh(symmetric(n))),
    "interval abundances": (2000, 32000, lambda n, _: fresh(n).interval_abundances()),
    "inverse": (1000, 8000, lambda n, _: pc.inv(dense(n))),
    "largest eigenvalues": (1000, 8000, lambda n, _: pc.eigvals_arnoldi(dense(n), 6)),
    "layers": (4000, 64000, lambda n, _: fresh(n).layers()),
    "linear solve": (2000, 12000, lambda n, _: pc.solve(dense(n) + 0.0, vector(n))),
    "links": (4000, 64000, lambda n, _: fresh(n).links()),
    "load": (4000, 16000, lambda n, path: pc.load(saved(n, path), verify=True)),
    "log-determinant": (2000, 12000, lambda n, _: pc.slogdet(dense(n) + 0.0)),
    "longest chain": (4000, 64000, lambda n, _: fresh(n).longest_chain()),
    "matrix product": (1000, 8000, lambda n, _: pc.materialize(dense(n) @ dense(n))),
    "matrix-vector product": (4000, 16000, lambda n, _: pc.materialize(dense(n) @ vector(n))),
    "myrheim meyer dimension": (8000, 128000, lambda n, _: fresh(n).myrheim_meyer_dimension()),
    "relation fraction": (8000, 128000, lambda n, _: fresh(n).relation_fraction()),
    "save": (4000, 16000, lambda n, path: pc.save(dense(n), str(path / "out.pycauset"))),
    "sprinkle": (1 << 18, 1 << 25, lambda n, _: pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=5)),
    "triangular solve": (4000, 16000, lambda n, _: pc.solve_triangular(triangle(n), dense(n))),
    "vector-matrix product": (4000, 16000, lambda n, _: pc.materialize(vector(n) @ dense(n))),
}
NO_CASE = {"build": "opens the drawing page: its engine work is the causal set's, under that label"}
KNOWN = {}


def test_every_core_operation_has_a_case():
    core = {label for label, tier, *_ in nat._operators() if tier == "core"}
    assert core == set(CASES) | set(NO_CASE)


@pytest.fixture(autouse=True)
def nothing_kept():
    """Every call does its work again: a kept inverse or determinant would answer the second one."""
    nat._set_derived_cache(False)
    yield
    nat._set_derived_cache(True)


def longest_stretch(fn):
    """The seconds a call took, and its longest stretch without a look for Ctrl-C."""
    nat._watch_record(True)
    t0 = time.perf_counter()
    fn()
    wall = time.perf_counter() - t0
    r = nat._watch_record(True)
    return wall, max(r["longest_gap"], wall - r["seconds"])


@pytest.mark.timed
@pytest.mark.parametrize("label", list(CASES))
def test_it_looks_for_ctrl_c_while_it_runs(label, tmp_path, request):
    if label in KNOWN:
        request.applymarker(pytest.mark.xfail(reason=KNOWN[label], strict=True))
    n, most, call = CASES[label]
    call(n, tmp_path)  # (the operands made, the threads started)
    while True:
        wall, stretch = longest_stretch(lambda: call(n, tmp_path))
        if wall >= ENOUGH or 2 * n > most:
            break
        n *= 2
        call(n, tmp_path)
    if stretch > max(FLOOR, SHARE * wall):  # (a busy machine: the better of two)
        wall, stretch = min((wall, stretch), longest_stretch(lambda: call(n, tmp_path)), key=lambda r: r[1])
    for made in (dense, symmetric, skew, triangle, causet, order, vector):
        made.cache_clear()
    assert stretch <= max(FLOOR, SHARE * wall), (
        f"{label} (n = {n}): {stretch:.2f} s of {wall:.2f} s without a look for Ctrl-C: run its loop through "
        "ParallelFor, or call long_run_check_interrupt() between its pieces"
    )


def test_the_record_sees_a_call_that_never_looks():
    """(The meter itself: time outside the watcher is a stretch without a look.)"""
    wall, stretch = longest_stretch(lambda: time.sleep(0.3))
    assert stretch >= 0.29 and wall - stretch < 0.05
