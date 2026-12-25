"""The memory account checked against the machine (MEMORY_PLAN.md §10 step 1; core/MemoryPlan.hpp,
Plan::last_account).

While a call's governing plan lives, the process's private memory is sampled (every 5 ms, at the
plan's start and at its end) beside the engine's claims: Windows' commit charge (PrivateUsage) and
private working set, Linux's RssAnon. What the private memory grew past the claims' growth is memory
the account does not hold: the room every placement reads was too large by that much. The gate,
on the Linux and Windows runners: measured <= claimed + max(64 MiB, 3%), per call, over calls in
memory and past it (the scratch meter's operands: 72 MB matrices in 400 MB of room, 2 MB slabs).

The per-call cases run after OpenBLAS's per-thread buffers exist (the fixture's warm-up): those are
the process's, made once, and test_blas_buffers_are_in_the_account measures them on their own, in
a fresh process. KNOWN lists the cases that are not yet within, with the reason; it only shrinks.
"""
import os
import subprocess
import sys
import textwrap

import pycauset as pc

import numpy as np
import pytest

nat = pc._native
MB = 1 << 20
N = 3000


def _warm_blas():
    w = pc.matrix(np.random.default_rng(1).standard_normal((512, 512)) + 512 * np.eye(512))
    pc.materialize(w @ w)
    pc.inv(w)
    pc.eigvalsh(w @ w.T)


@pytest.fixture(scope="module", autouse=True)
def every_plan():
    nat._account_check(True)
    _warm_blas()
    try:
        yield
    finally:
        nat._account_check(False)


@pytest.fixture(scope="module")
def operands():
    rng = np.random.default_rng(0)
    a_ = rng.standard_normal((N, N)) + N * np.eye(N)
    s_ = a_ @ a_.T / N + np.eye(N)
    return {
        "a": pc.matrix(a_),
        "s": pc.matrix(s_),
        "b": pc.matrix(rng.standard_normal((N, N // 4))),
        "v": pc.vector(rng.standard_normal(N)),
    }


@pytest.fixture(scope="module")
def past_memory():
    """The same operands on disk, in 400 MB of room beside what the process holds."""
    psutil = pytest.importorskip("psutil")
    slab = nat._set_slab_bytes(2 << 20)
    limit = pc.get_memory_limit()
    rng = np.random.default_rng(0)
    a_ = rng.standard_normal((N, N)) + N * np.eye(N)
    s_ = a_ @ a_.T / N + np.eye(N)
    ops = {
        "a": pc.matrix(a_, storage="disk"),
        "s": pc.matrix(s_, storage="disk"),
        "b": pc.matrix(rng.standard_normal((N, N // 4)), storage="disk"),
        "v": pc.vector(rng.standard_normal(N)),
    }
    pc.set_memory_limit(psutil.Process().memory_info().rss + 400 * MB)
    try:
        yield ops
    finally:
        pc.set_memory_limit(limit)
        nat._set_slab_bytes(slab)


CASES = {
    "inverse": lambda o: pc.inv(o["a"]),
    "linear solve": lambda o: pc.solve(o["a"], o["b"]),
    "LU": lambda o: pc.lu_factor(o["a"]),
    "Cholesky": lambda o: pc.cholesky(o["s"]),
    "determinant": lambda o: pc.det(o["a"]),
    "eigvalsh": lambda o: pc.eigvalsh(o["s"]),
    "eigh": lambda o: pc.eigh(o["s"]),
    "svd": lambda o: pc.svd(o["a"]),
    "qr": lambda o: pc.qr(o["a"]),
    "matrix product": lambda o: pc.materialize(o["a"] @ o["a"]),
    "matrix-vector": lambda o: np.asarray(o["a"] @ o["v"]),
    "add": lambda o: pc.materialize(o["a"] + o["a"]),
    "astype": lambda o: pc.materialize(o["a"].astype("float32")),
    "gather": lambda o: pc.materialize(o["a"][np.arange(0, N, 3)]),
    "transpose + 0": lambda o: pc.materialize(o["a"].T + 0),
    "sum, axis 0": lambda o: np.asarray(pc.sum(o["a"], axis=0)),
    "cumsum, axis 1": lambda o: pc.materialize(pc.cumsum(o["a"], axis=1)),
}
# Past the memory: the calls with an out-of-core route (eigh, svd and qr refuse there or stay LAPACK).
PAST = ["inverse", "linear solve", "LU", "Cholesky", "determinant", "matrix product", "matrix-vector",
        "add", "astype", "gather", "transpose + 0", "sum, axis 0", "cumsum, axis 1"]

KNOWN = {}


def _check(name, run, ops, request):
    if name in KNOWN:
        request.applymarker(pytest.mark.xfail(reason=KNOWN[name], strict=True))
    nat._plan_account(True, True)
    result = run(ops)
    r = nat._plan_account(True)
    del result
    assert r["samples"] >= 1, f"{name}: no governing plan was watched"
    assert r["within"], (f"{name} ({r['op']}): {r['unaccounted'] / MB:.1f} MB of private memory past its claims "
                         f"(claimed {r['claimed'] / MB:.1f} MB, grown {r['grown'] / MB:.1f} MB, "
                         f"tolerance {r['tolerance'] / MB:.1f} MB)")
    assert r["within_resident"], f"{name}: {r['unaccounted_resident'] / MB:.1f} MB resident past its claims"


# In memory: the calls whose governing plan claims their memory there (the element-wise, gather,
# scan and axis-reduction entries make one only past the memory: entry_plan claims no work, and
# their bands are steps).
IN_MEMORY = ["inverse", "linear solve", "LU", "Cholesky", "determinant", "eigvalsh", "eigh", "svd", "qr",
             "matrix product", "transpose + 0"]


@pytest.mark.parametrize("name", IN_MEMORY)
def test_in_memory(operands, name, request):
    _check(name, CASES[name], operands, request)


@pytest.mark.parametrize("name", PAST)
def test_past_memory(past_memory, name, request):
    _check(name, CASES[name], past_memory, request)


def test_the_check_sees_memory_the_account_does_not_hold(operands):
    """(The check itself: memory another thread takes while a call runs is in no claim, and the
    sampler must see it: 256 MB of NumPy made 50 ms into an inverse.)"""
    import threading
    import time

    held = []
    done = threading.Event()

    def take():
        time.sleep(0.05)
        held.append(np.ones(32 * MB))  # (256 MB, touched)
        done.wait(30)

    t = threading.Thread(target=take)
    nat._plan_account(True, True)
    t.start()
    try:
        pc.inv(operands["a"])  # (0.3-1 s at N = 3000 on the runners)
    finally:
        done.set()
        t.join()
    r = nat._plan_account(True)
    assert r["samples"] >= 2 and r["claimed"] >= 60 * MB, r
    assert r["unaccounted"] >= 128 * MB and not r["within"], r  # (of the 256 MB: claims made meanwhile absorb some)


BLAS_PROBE = textwrap.dedent("""
    import numpy as np, pycauset as pc
    nat = pc._native
    nat._account_check(True)
    a = pc.matrix(np.random.default_rng(0).standard_normal((1500, 1500)) + 1500 * np.eye(1500))
    nat._plan_account(True, True)
    pc.materialize(a @ a)
    r = nat._plan_account(True)
    print(r["unaccounted"], r["claimed"], r["tolerance"], r["unaccounted_resident"])
""")


@pytest.mark.xfail(sys.platform == "win32", strict=False,
                   reason="OpenBLAS commits its per-thread buffers (about 23 MB a thread at the first "
                          "level-3 call, 17 more at the first LAPACK factorization) on Windows: commit "
                          "charge the account does not hold yet (PC, 2026-12-25: 0.8 GB at 20 threads)")
def test_blas_buffers_are_in_the_account():
    """OpenBLAS's per-thread buffers, made by the first BLAS call of a process, are the engine's
    memory: the first product's plan must hold them (on Linux only their touched part is private)."""
    env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(pc.__file__))))
    out = subprocess.run([sys.executable, "-c", BLAS_PROBE], capture_output=True, text=True, timeout=300, env=env)
    assert out.returncode == 0, out.stderr
    unaccounted, claimed, tolerance, resident = (int(x) for x in out.stdout.split()[-4:])
    assert unaccounted <= tolerance, (f"the first product took {unaccounted / MB:.1f} MB past its claims "
                                      f"(claimed {claimed / MB:.1f} MB; resident past them {resident / MB:.1f} MB)")
