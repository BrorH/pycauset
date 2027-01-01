"""The plan makes its call's storage (core::Plan::make): what a cost declared, once, and nothing beside it.

The rule at run time is the I/O check's: under a loop family's plan a storage of 1 MiB or more that the plan did not
make is a breach ("undeclared"), and tests/conftest.py fails any test that causes one. New storage that a call says it
writes whole comes filled with a pattern in every test (conftest too), so a value or a padding byte left out shows.
"""

import contextlib
import inspect
import os
import re
import warnings

import pycauset as pc
from pycauset._internal.api.inplace import into

import numpy as np
import pytest

from tests.conftest import eager, pinned_room
from tests.engine import test_operation_routes as routes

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


def _solver_cases():
    """Every factorization, solve, eigen problem and matrix function, and NumPy's values from what it returns."""
    rng = np.random.default_rng(7)
    n = 512
    a = rng.normal(size=(n, n)) / np.sqrt(n) + 2.0 * np.eye(n)
    s = a + a.T
    p = a @ a.T
    b = rng.normal(size=(n, n))
    A, S, P, B = pc.matrix(a), pc.matrix(s), pc.matrix(p), pc.matrix(b)
    T = pc.triu(A)
    npa = np.asarray

    def lu():
        q, l, u = pc.lu(A)
        return (npa(l) @ npa(u))[npa(q)], a

    def lu_wide():
        q, l, u = pc.lu(pc.matrix(np.hstack([a, b])))
        return (npa(l) @ npa(u))[npa(q)], np.hstack([a, b])

    def qr():
        q, r = pc.qr(A)
        return npa(q) @ npa(r), a

    def svd():
        u, w, vt = pc.svd(A)
        return (npa(u) * npa(w)) @ npa(vt), a

    def eigh():
        w, v = pc.eigh(S)
        return npa(s @ npa(v)), npa(v) * npa(w)

    def eig():
        w, v = pc.eig(A)
        return a @ npa(v), npa(v) * npa(w)

    def topk():
        w, v = pc.eigh(S, k=4)
        return s @ npa(v), npa(v) * npa(w)

    def cholesky():
        l = npa(pc.cholesky(P))
        return l @ l.T, p

    def sqrtm():
        r = npa(pc.sqrtm(A))
        return r @ r, a

    return {
        "lu": lu, "lu wide": lu_wide, "qr": qr, "svd": svd, "eigh": eigh, "eig": eig, "eigh k": topk,
        "cholesky": cholesky, "sqrtm": sqrtm,
        "inv": lambda: (npa(pc.inv(A)) @ a, np.eye(n)),
        "inv symmetric": lambda: (npa(pc.inv(S)) @ s, np.eye(n)),
        "inv triangle": lambda: (npa(pc.inv(T)) @ np.triu(a), np.eye(n)),
        "solve": lambda: (a @ npa(pc.solve(A, B)), b),
        "solve triangle": lambda: (np.triu(a) @ npa(pc.solve(T, B)), b),
        "lstsq": lambda: (a @ npa(pc.lstsq(A, B)), b),
        "logm expm": lambda: (npa(pc.expm(pc.logm(A))), a),
        "expm triangle": lambda: (npa(pc.expm(T)) @ npa(pc.expm(-1.0 * T)), np.eye(n)),
        "pinv": lambda: (npa(pc.pinv(A)) @ a, np.eye(n)),
    }


@pytest.mark.parametrize("call", ["lu", "lu wide", "qr", "svd", "eigh", "eig", "eigh k", "cholesky", "sqrtm", "inv",
                                  "inv symmetric", "inv triangle", "solve", "solve triangle", "lstsq", "logm expm",
                                  "expm triangle", "pinv"])
@pytest.mark.parametrize("slab_mib", [0, 1])
def test_a_solver_makes_its_storage_through_its_plan(call, slab_mib):
    # (The fill pattern shows a value left unwritten, conftest a storage of 1 MiB made beside the plan; 1 MiB
    # slabs: the slab routes, several slabs of 2 MB.)
    before = nat._set_slab_bytes(slab_mib << 20) if slab_mib else None
    try:
        got, want = _solver_cases()[call]()
    finally:
        if slab_mib:
            nat._set_slab_bytes(before)
    np.testing.assert_allclose(got, want, atol=1e-7)


@pytest.mark.parametrize("call, slab_mib, mib", [
    ("lu", 1, 20), ("lu wide", 1, 20), ("inv", 1, 20), ("solve", 1, 20), ("cholesky", 1, 20),
    ("lu", 0, 12), ("inv", 0, 18), ("qr", 0, 16),
])
def test_a_solver_runs_near_its_least_memory(call, slab_mib, mib):
    # The storages of 2 MB beside what the routine holds and the file writer's stripes: what does not fit goes to files.
    f = _solver_cases()[call]
    before = nat._set_slab_bytes(slab_mib << 20) if slab_mib else None
    try:
        with pinned_room(mib << 20):
            got, want = f()
    finally:
        if slab_mib:
            nat._set_slab_bytes(before)
    np.testing.assert_allclose(got, want, atol=1e-7)


def test_an_inverse_near_its_limit_keeps_its_result_rather_than_its_identity():
    """The identity is swept more than the result, so it was kept first; the result's file writer then had no room and
    the call was refused, 17 MB above what it needs."""
    n = 1500
    a = np.random.default_rng(3).standard_normal((n, n))
    A = pc.matrix(a)
    with pinned_room(58 << 20):
        x = pc.inv(A)
    np.testing.assert_allclose(np.asarray(x) @ a, np.eye(n), atol=1e-7)


def _product_cases():
    """Every way a product makes storage: its result, an operand's copy, digits, 128-bit sums, bits by columns."""
    n = 1301
    rng = np.random.default_rng(6)
    d = rng.random((n, n))
    e = rng.integers(-(1 << 25), 1 << 25, (n, n))  # (sums past 2^53: the digits)
    i = rng.integers(-9, 9, (n, n), dtype="int32")
    b = rng.random((n, n)) < 0.5
    c = np.triu(b, 1)
    s = b | b.T
    h = rng.integers(0, 8, (n, n)).astype("float16")
    v = rng.random(n)
    g = rng.integers(0, 5, n)
    D, E, I, B, C, S, H, V, G = (pc.matrix(d), pc.matrix(e), pc.matrix(i), pc.matrix(b), pc.causal_matrix(c),
                                 pc.symmetric(s),
                                 pc.matrix(h), pc.vector(v), pc.vector(g))
    T = pc.triu(D)
    # 1301^2 of 2^25-sized values: exact in Python's integers through two halves.
    lo, hi = e & 0xFFFF, e >> 16
    ee = (hi.astype("float64") @ e).astype("int64") * 65536 + (lo.astype("float64") @ e).astype("int64")
    w, small = rng.random((37, 41)), rng.random((40, 30))
    return {
        "A.T @ A": (lambda: D.T @ D, d.T @ d),
        "digits": (lambda: E @ E, ee),
        "integer panels": (lambda: I @ I, i.astype("int64") @ i),
        "integer with float": (lambda: I @ D, i @ d),
        "bits": (lambda: B @ B, b.astype("int64") @ b),
        "causal bits": (lambda: C @ C, c.astype("int64") @ c),
        "bits with float": (lambda: B @ D, b.astype("float64") @ d),
        "half precision": (lambda: H @ H, (h.astype("float32") @ h.astype("float32")).astype("float16")),
        "triangles": (lambda: T @ T, np.triu(d) @ np.triu(d)),
        "thin": (lambda: I @ pc.matrix(d[:, :4]), i @ d[:, :4]),
        "vector": (lambda: I @ V, i @ v),
        "bool symmetric vector": (lambda: S @ G, s.astype("int64") @ g),
        "closure vector": (lambda: (C + C.T) @ G, (c | c.T).astype("int64") @ g),
        "closure block": (lambda: (C - C.T) @ pc.matrix(d[:, :9]), (c.astype("float64") - c.T) @ d[:, :9]),
        "kron": (lambda: pc.kron(pc.matrix(w), pc.matrix(small)), np.kron(w, small)),
        "trace": (lambda: pc.trace(D @ D), np.trace(d @ d)),
        "power": (lambda: pc.matrix_power(D, 3), d @ d @ d),
    }


@pytest.mark.parametrize("mib", [1, 20, None])
def test_a_product_declares_what_it_makes(mib):
    """In memory and past it: nothing refused, and (the I/O check) nothing made beside the plans."""
    cases = _product_cases()
    limit = pc.get_memory_limit()
    if mib is not None:
        del cases["triangles"]  # (its three dense blocks are working memory: refused where they do not fit)
        if os.environ.get("PYCAUSET_LAZY") == "0":
            # Eager, its powers go to files past the shared writer, before this test too (the bug list, 31 December).
            del cases["power"]
    for call, (fn, want) in cases.items():
        if mib is not None:
            pc.set_memory_limit(mib << 20)
        try:
            got = pc.materialize(fn()) if call != "trace" else fn()
        finally:
            pc.set_memory_limit(limit)
        rtol = 1e-3 if call == "half precision" else 1e-10
        np.testing.assert_allclose(np.asarray(got), want, rtol=rtol, err_msg=call)


@pytest.mark.parametrize("right", ["another", "itself", "its transpose"])
def test_a_product_is_never_written_over_its_operand(right):
    """X @= Y: X is read whole while the result is written."""
    rng = np.random.default_rng(8)
    x, y = rng.random((300, 300)), rng.random((300, 300))
    X, Y = pc.matrix(x), pc.matrix(y)
    by, want = {"another": (Y, x @ y), "itself": (X, x @ x), "its transpose": (X.T, x @ x.T)}[right]
    X @= by
    assert np.allclose(np.asarray(X), want, rtol=1e-12)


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


def _indexing_cases():
    """Indexing, masks, nonzero, imports and the constructors: what each makes is 1 MiB or more."""
    n = 1100
    rng = np.random.default_rng(12)
    a, b = rng.integers(0, 90, (n, n)).astype(float), rng.random((n, n)) < 0.4
    t, u = np.triu(a), np.triu(b, 1)
    p, q = rng.permutation(n), rng.permutation(n)
    rows, cols = rng.integers(0, n, 3 * n * 60), rng.integers(0, n, 3 * n * 60)
    A, B, T, U = pc.matrix(a), pc.matrix(b), pc.triu(pc.matrix(a)), pc.triu(pc.matrix(b), 1)

    def assigned(index, values):
        x = a.copy()
        x[index] = values
        return x

    def assign(index, values):
        x = pc.matrix(a)
        x[index] = values
        return x

    return {
        "rows": (lambda: A[p], a[p]),
        "columns": (lambda: A[:, q], a[:, q]),
        "a grid": (lambda: A[np.ix_(p, q)], a[np.ix_(p, q)]),
        "a triangle's rows": (lambda: T[p], t[p]),
        "steps": (lambda: A[::-1, 1:], a[::-1, 1:]),
        "a flip": (lambda: pc.flip(T, 0), t[::-1]),
        "points": (lambda: A[rows, cols], a[rows, cols]),
        "a bool matrix's points": (lambda: U[rows, cols], u[rows, cols]),
        "a mask": (lambda: A[B], a[b]),
        "a NumPy mask": (lambda: A[b], a[b]),
        "nonzero": (lambda: pc.nonzero(B), np.nonzero(b)),
        "argwhere": (lambda: pc.argwhere(U), np.argwhere(u)),
        "flat positions": (lambda: pc.flatnonzero(A), np.flatnonzero(a)),
        "a reshape": (lambda: A.reshape(n // 2, 2 * n), a.reshape(n // 2, 2 * n)),
        "an import": (lambda: pc.matrix(a[::-1]), a[::-1]),
        "a vector's import": (lambda: pc.vector(a[:, ::2].ravel()), a[:, ::2].ravel()),
        "a list for an operand": (lambda: A + a.T, a + a.T),
        "zeros": (lambda: pc.zeros((n, n)), np.zeros((n, n))),
        "ones": (lambda: pc.ones((n, n)), np.ones((n, n))),
        "set rows": (lambda: assign(p, a[::-1]), assigned(p, a[::-1])),
        "set a mask": (lambda: assign(b, a[b] + 1), assigned(b, a[b] + 1)),
    }


@pytest.mark.parametrize("mib", [1, 20, None])
def test_indexing_imports_and_constructors_make_what_their_plans_declare(mib):
    """In memory and past it: nothing refused, and (the I/O check) nothing made beside the plans."""
    limit = pc.get_memory_limit()
    for call, (fn, want) in _indexing_cases().items():
        if mib is not None:
            pc.set_memory_limit(mib << 20)
        try:
            got = fn()
            got = [pc.materialize(x) for x in got] if isinstance(got, tuple) else pc.materialize(got)
        finally:
            pc.set_memory_limit(limit)
        for g, w in zip(got, want, strict=True) if isinstance(want, tuple) else [(got, want)]:
            np.testing.assert_array_equal(np.asarray(g), w, err_msg=call)


def test_nonzero_declares_exactly_what_it_found():
    """Counted first, under a plan of its own; then two vectors of that many positions, no more."""
    b = np.zeros((1500, 1500), bool)
    b[::3] = True
    found, plans = _plans(lambda: pc.nonzero(pc.matrix(b)))
    assert [len(f) for f in found] == [b.sum()] * 2
    assert plans[-1] == 2 * 8 * b.sum() and sum(plans[1:-1]) == 0  # (the import, the count, the results)


def test_a_masks_count_and_its_values_each_name_the_mask():
    """The mask is read twice, so both plans have it as an operand; the values' plan has the matrix too."""
    n = 3000
    a, mask = pc.ones((n, n)), pc.matrix(np.ones((n, n), bool))
    nat._debug_kernel_log_start()
    try:
        picked = a[mask]
    finally:
        log = nat._debug_kernel_log_stop()
    operands = [re.findall(r"operand (\d+) MB", line) for line in log if line.startswith("plan:")]
    assert len(picked) == n * n and operands == [["1"], ["72", "1"]], log


@pytest.mark.parametrize("call", ["sum", "std", "argmax", "max"])
def test_a_line_result_past_the_memory_is_written_by_the_shared_writer(call):
    """A vector of 2.4 MB at a limit of 1 MiB goes to a file: the I/O check names one written beside the writer."""
    a = np.random.default_rng(0).random((300_000, 2))
    A, limit = pc.matrix(a), pc.get_memory_limit()
    pc.set_memory_limit(1 << 20)
    try:
        got = pc.materialize(getattr(pc, call)(A, axis=1))
    finally:
        pc.set_memory_limit(limit)
    np.testing.assert_allclose(np.asarray(got), getattr(np, call)(a, axis=1), rtol=1e-14)


@pytest.mark.parametrize("make", [lambda: nat.TriangularMatrix(2**45, dtype="bool"),
                                  lambda: nat.DenseVector(2**63 - 1, dtype="int8"), lambda: pc.zeros((2**62, 4))])
def test_a_shape_past_what_can_be_addressed_is_refused_as_too_big(make):
    """Its byte count wraps in 64 bits: the one size rule refuses it before the plan reads the number."""
    with pytest.raises(ValueError, match="too big"):
        make()


@pytest.mark.parametrize("room", [40, 100, 200, 346])
def test_a_file_multiplied_again_and_again_is_not_read_again_while_it_fits(tmp_path, room):
    """A 128 MB file times a vector and times four columns, and a packed symmetric one of 64 MB times four columns (what
    the top eigenvalues past the memory do at every step), over and over: each call reads it at most once (its plan's
    pass), and where the room holds the file it stays in memory. (Its own plan's claim once counted against it: it was
    read back at every call with 200 MB of room, or let go at every pass in a 346 MB container.)"""
    n, calls, native = 4096, 5, pc._native
    a = np.random.default_rng(1).random((n, n))
    s = np.triu(a) + np.triu(a, 1).T
    np.save(tmp_path / "a.npy", a)
    pc.save(pc.symmetric(pc.matrix(s)), tmp_path / "s.pyc")
    m, packed = pc.load_npy(tmp_path / "a.npy"), pc.load(tmp_path / "s.pyc")
    limit = pc.get_memory_limit()
    native._set_pressure_override(0)  # (the room is what is tested, not the machine's other programs)
    try:
        for f, whole, size, x in ((m, a, a.nbytes, np.ones(n)), (m, a, a.nbytes, np.ones((n, 4))),
                                  (packed, s, n * (n + 1) // 2 * 8, np.ones((n, 4)))):
            v = pc.vector(x) if x.ndim == 1 else pc.matrix(x)
            held = native._memory_pressure()
            pc.set_memory_limit(held["process_private"] + held["process_file_resident"] + (room << 20))
            pc.materialize(f @ v)  # (the first read)
            slot = native._io_ledger_start()
            for _ in range(calls):
                got = pc.materialize(f @ v)
            read = sum(e["read"] for e in native._io_ledger_stop(slot) if e["size"] >= size)
            pc.set_memory_limit(limit)
            np.testing.assert_allclose(np.asarray(got), whole @ x, rtol=1e-12)
            assert read <= 1.02 * calls * size, (x.shape, read / size)  # (whole pages at the bands' edges)
            if room << 20 > size:
                assert read == 0, (x.shape, read / size)
    finally:
        pc.set_memory_limit(limit)
        native._set_pressure_override(-1)




def _takes_out(label):
    """Whether the operation's function has an `out=`."""
    fn = getattr(pc, label.replace(" ", "_"), None)
    try:
        return "out" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


class TestOperationsWithADestination:
    """Each operation of the operation table once more with a destination (what `out=` and `A += x` open): the values it
    gives without one, and its plans declare the destination's bytes less. In memory and, for the functions with an
    `out=`, with the destination in a file: the I/O check holds what each call reads, writes
    and makes to its plans (tests/conftest.py)."""

    N = 400  # (1.3 MB of float64: past the size under which a plan is not stated)

    @pytest.fixture(scope="class")
    @classmethod
    def operands(cls):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(routes, "N", cls.N)
            yield routes._operands()

    # (build is drawn in a browser page; past the memory, those a caller can give a destination.)
    @pytest.mark.parametrize("label, mib", [(label, mib) for label in sorted(set(routes.CASES) - {"build"})
                                            for mib in (None, 1) if not mib or _takes_out(label)])
    def test_the_values_and_the_plan(self, label, mib, operands, tmp_path, monkeypatch):
        monkeypatch.setattr(routes, "N", self.N)

        def call():
            nat._set_derived_cache(False)
            try:
                with eager(), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    return routes.CASES[label](operands, tmp_path)
            finally:
                nat._set_derived_cache(True)

        with pinned_room(mib << 20) if mib else contextlib.nullcontext():
            want, new = _plans(call)
            if not isinstance(want, nat.MatrixBase) or isinstance(want, nat.IdentityMatrix):
                pytest.skip(f"gives no matrix that can be written: {type(want).__name__}")
            values = np.array(want)
            # (A grid of blocks goes into a dense matrix.)
            out = pc.zeros(want.shape, dtype=want.dtype) if isinstance(want, nat.BlockMatrix) else want.copy()
            out[...] = out ^ out if out.dtype == np.bool_ else out - out
            assert not np.array(out).any()
            try:
                got, with_out = _plans(lambda: into(out, call, label))
            except RuntimeError as refused:
                # A step before the last took the destination: refused, never another step's values.
                assert "other than the call's was written into the destination" in str(refused)
                assert not _takes_out(label), "an operation with an `out=` writes its result there"
                return
        assert got is out
        np.testing.assert_array_equal(np.array(out), values)
        if _takes_out(label) and not isinstance(want, nat.BlockMatrix) and new:
            assert with_out == [*new[:-1], 0]


class TestAnAssignmentsStorage:
    """An assignment writes under a plan (PersistentObject::open_write): no new bytes, or the storage of its own it
    makes first where another object shares the matrix's; copied only where some stored bytes are not written."""

    X = np.arange(N * N, dtype="float64").reshape(N, N)
    BYTES = N * N * 8

    @staticmethod
    def _operands(fn):
        """The storages each plan of fn reads."""
        nat._debug_kernel_log_start()
        try:
            fn()
        finally:
            log = nat._debug_kernel_log_stop()
        return [line.count("operand ") for line in log if line.startswith("plan: ")]

    @pytest.mark.parametrize("through", ["itself", "its transpose", "a transpose that shares it"])
    def test_a_whole_write_copies_nothing(self, through):
        a = pc.matrix(self.X)
        held = a.T if through != "itself" else None  # (shares a's storage)
        target = a if through != "its transpose" else held
        if through == "its transpose":
            a = a.T  # (the other holder)

        def write():
            target[...] = 1.5

        _, new = _plans(write)
        assert new == ([0] if through == "itself" else [self.BYTES])
        assert (np.asarray(target) == 1.5).all()
        if held is not None:
            other = a if target is held else held
            np.testing.assert_array_equal(np.asarray(other), self.X.T)
            held = a if target is held else held
            again = target.T  # (shared once more)
            assert self._operands(write) == [0], "the storage being overwritten is no operand: it is not copied"
            assert (np.asarray(again) == 1.5).all()

    def test_a_write_in_part_declares_its_copy(self):
        a = pc.matrix(self.X)
        held = a.T

        def write():
            a[3:9] = -1.0

        assert self._operands(write) == [1]  # (the storage it leaves, read once)
        want = self.X.copy()
        want[3:9] = -1.0
        np.testing.assert_array_equal(np.asarray(a), want)
        np.testing.assert_array_equal(np.asarray(held), self.X.T)

    @pytest.mark.parametrize("value", ["a scalar", "a matrix", "the target itself", "a block of the target"])
    def test_a_preview_of_a_write_in_part_shows_its_copy(self, value):
        """A matrix was copied before it was assigned, and the preview stopped at that copy's plan: it showed no copy
        of the shared file. Read where it lies, the write's own plan is the first."""
        with pinned_room(1 << 20):
            a = pc.matrix(self.X)
            want, size = self.X.copy(), self.X.nbytes
            held = a[:, :]
            key = np.s_[:, :] if value == "the target itself" else np.s_[3:9]
            x = {"a scalar": -1.0, "a matrix": pc.matrix(self.X[20:26]), "the target itself": a,
                 "a block of the target": a[4:10]}[value]
            want[key] = np.asarray(x).copy()

            def write():
                a[key] = x

            if value in ("a scalar", "a matrix"):
                plan = nat._plan_preview(write, 1 << 20)
                assert plan["read"] >= size and plan["write"] >= size, plan["text"]
            write()
            np.testing.assert_array_equal(np.asarray(a), want)
            np.testing.assert_array_equal(np.asarray(held), self.X)

    def test_a_write_in_part_past_the_memory_reads_and_writes_the_file_once(self):
        """Plan against ledger: the copy is read by the stored-rows source and written by the shared writer, not through
        the new file's mapping (a 23 GB copy read 37 GB and wrote 40 on Windows); only the window is."""
        nat._set_explicit_reads(1, 1 << 20)
        try:
            with pinned_room(4 << 20):
                a = pc.matrix(self.X)
                held, old, size = a.T, nat._storage_key(a)[0], self.X.nbytes

                def write():
                    a[3:9] = -1.0

                plan = nat._plan_preview(write, 4 << 20)
                slot = nat._io_ledger_start()
                write()
                entries = {e["key"]: e for e in nat._io_ledger_stop(slot)}
                source, own = entries[old], entries[nat._storage_key(a)[0]]
                print(plan["text"], source, own, sep="\n")
                assert plan["read"] == plan["write"] == size
                # (A part of it that is in memory already, on Windows, is read there. A page at the edge of each piece.)
                assert source["route"] == "explicit" and source["put"] == 0
                assert size <= source["read"] + source["mapped_read"] <= size + 17 * 4096
                window = own["mapped_written"]
                assert own["written"] + 4096 >= size  # (the page beside the file's header: the mapping)
                assert 6 * self.X[0].nbytes <= window <= 6 * self.X[0].nbytes + 2 * 4096
                want = self.X.copy()
                want[3:9] = -1.0
                np.testing.assert_array_equal(np.asarray(a), want)
                np.testing.assert_array_equal(np.asarray(held), self.X.T)
        finally:
            nat._set_explicit_reads(1, 64 << 20)  # (the default)

    def test_a_window_written_into_a_file_reports_its_bytes(self, tmp_path):
        with pinned_room(1 << 20):
            a = pc.matrix(self.X)
            assert a.backing_file != ":memory:"
            slot = nat._io_ledger_start()
            a[100:600, :] = 2.0
            a[:, 5] = 3.0
            entries = nat._io_ledger_stop(slot)
        print(entries)
        # The rows' bytes, and a page for each value of the column.
        assert max(e["mapped_written"] for e in entries) == 500 * N * 8 + N * 4096

    @pytest.mark.parametrize("rows", [481, 512])
    @pytest.mark.parametrize("dtype", ["float64", "int8", "bool"])
    @pytest.mark.parametrize("key", [np.s_[100:400, :], np.s_[:, 5], np.s_[:, 0:10], np.s_[:, 100:1100],
                                     np.s_[100:200, 100:200], np.s_[::7, 3000:], np.s_[::7, ::2000],
                                     (np.arange(0, 500, 9), np.arange(0, 4000, 72))],
                             ids=lambda k: str(k)[:30])
    def test_a_windows_plan_and_report_are_the_pages_it_writes(self, key, dtype, rows):
        """One figure (WriteRun::disk_bytes): a narrow window was reported as a page a value (`A[:, :10]` as the whole
        file) and planned as its values (a column as 1/512 of its pages).
        481 rows: 30 pieces of 16 and a last one of one row, whose pages were counted as its bytes (4 threads; 512 on 20)."""
        shape = (rows, 4096) if dtype == "float64" else (rows, 32768)
        bits = {"float64": 64, "int8": 8, "bool": 1}[dtype]
        places = np.arange(shape[0] * shape[1]).reshape(shape)[key].ravel()
        pages = np.unique(places * bits // (8 * 4096)).size * 4096
        with pinned_room(1 << 20):
            a = pc.matrix(np.zeros(shape, dtype))
            if a.backing_file == ":memory:":
                pytest.skip("in memory")

            def write():
                a[key] = 1

            plan = nat._plan_preview(write, 1 << 20)
            slot = nat._io_ledger_start()
            write()
            entries = nat._io_ledger_stop(slot)
        reported = max(e["mapped_written"] for e in entries)
        planned = sum(st["write"] for st in plan["storages"]) if plan else None
        print(pages, reported, planned)
        assert reported * 0.77 - 4096 <= pages <= reported * 1.01 + 4096  # (the first and the last page may be cut)
        assert planned in (None, reported)
