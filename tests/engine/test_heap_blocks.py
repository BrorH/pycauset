"""Every large block the engine works in is one its plan counted (MEMORY_PLAN.md §3.8).

The pool's blocks of 128 KiB and more are the system's pages, and storage is a pool block or a file, so a block of
1 MiB and more that the engine takes from the C library's heap is memory no plan was asked for. A counter under
malloc (heap_shim.c) watches one call of every row of the operation table, in a process of its own.
"""
import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

LEAST = 1 << 20
PARTS = 3
counted = pytest.mark.skipif(sys.platform != "linux" or "libasan" in os.environ.get("LD_PRELOAD", ""),
                             reason="preloads glibc's malloc")
KEPT = "the points of a set"  # (the set's own, kept after the call: the block that shows the counter counts)


def _watched(part: int, log: str) -> None:
    """(The child: every PARTS-th operation, a line `label|block` each.)"""
    import pycauset as pc

    import numpy as np

    from tests.conftest import eager
    from tests.engine import test_operation_routes as table
    from tests.engine.test_scratch_grant import many_lines

    nat = pc._native
    nat._set_derived_cache(False)
    table.N = 700
    o = table._operands()
    u = np.arange(table.N**2, dtype="uint64").reshape(table.N, table.N)
    big, small = pc.matrix(u + 5), pc.matrix(u)
    at = np.arange(table.N)

    def masked(o, t):
        z = o.A.copy()
        z[o.P] = 0.0

    def listed(o, t):
        z = o.A.copy()
        z[:, list(at[::-1])] = o.B

    cases = {k: fn for k, fn in table.CASES.items() if fn is not table._drawn} | {
        "uint64 - uint64": lambda o, t: big - small,
        "A[i, j] by two lists": lambda o, t: o.A[at.repeat(table.N), np.tile(at, table.N)],
        "A[mask] = x": masked,
        "A[:, list] = B": listed,
    } | {k: lambda o, t, f=f: f() for k, f in many_lines().items()}
    watch = ctypes.CDLL(None).heap_watch
    watch.argtypes = ctypes.c_size_t, ctypes.c_char_p
    tmp = Path(log).parent
    for label in [KEPT, *sorted(cases)[part::PARTS]]:
        with open(log, "a") as f:
            f.write(f"in {label}\n")
        watch(LEAST, log.encode())
        with eager():
            cases[label](o, tmp) if label != KEPT else pc.spacetime.MinkowskiDiamond(2).sprinkle(1 << 17, seed=1)
        watch(0, log.encode())


def _solved(log: str) -> None:
    """(The child: a line `solver k|heap|granted|claimed` in bytes for the block eigenvalue solver.)"""
    import pycauset as pc

    import numpy as np

    nat = pc._native
    nat._set_eigen_general_route(2)  # (the block solver for a general matrix too)
    n = 4000
    a = np.random.default_rng(0).standard_normal((n, n)) + np.diag(np.linspace(0, 3000, n))
    order = pc.spacetime.MinkowskiDiamond(2).sprinkle(20000, seed=1).pauli_jordan()
    dense, symmetric = pc.matrix(a), pc.matrix(a + a.T)
    c = ctypes.CDLL(None)
    c.heap_watch.argtypes = ctypes.c_size_t, ctypes.c_char_p
    c.heap_most.restype = ctypes.c_size_t
    for name, solve in {"skew": lambda k: pc.eigvals_skew(order, k), "symmetric": lambda k: pc.eigvalsh(symmetric, k=k),
                        "general": lambda k: pc.eigvals_arnoldi(dense, k)}.items():
        for k in (1, 4, 10, 20):
            c.heap_watch(32 << 10, os.devnull.encode())  # (one column of the smaller matrices)
            c.heap_most()
            nat._plan_scratch(True)
            solve(k)
            c.heap_watch(0, os.devnull.encode())
            plan = nat._plan_scratch(False)
            with open(log, "a") as f:
                f.write(f"{name} {k}|{c.heap_most()}|{plan['peak']}|{plan['claimed']}\n")


@pytest.fixture
def watched(tmp_path):
    """Runs this file as a child under the counter: its log's lines."""
    cc = shutil.which("cc") or shutil.which("gcc")
    assert cc, "a C compiler, for the counter under malloc"
    shim, log = tmp_path / "heap_shim.so", tmp_path / "log"
    source = Path(__file__).with_name("heap_shim.c")
    subprocess.run([cc, "-shared", "-fPIC", "-O1", "-o", shim, source, "-ldl", "-lpthread"], check=True)
    env = dict(os.environ, LD_PRELOAD=str(shim), PYTHONPATH=os.pathsep.join(p for p in sys.path if p))


    def run(what) -> list[str]:
        child = [sys.executable, "-W", "ignore", __file__, str(what), str(log)]
        subprocess.run(child, check=True, env=env, timeout=600)
        return log.read_text().splitlines()

    return run


@counted
@pytest.mark.parametrize("part", range(PARTS))
def test_no_operation_takes_a_large_block_no_plan_counted(watched, part):
    found, label = {}, ""
    for line in watched(part):
        if line.startswith("in "):
            label = line[3:]
        else:
            found.setdefault(label, []).append(line)
    assert found.pop(KEPT, None), "the counter saw nothing"
    assert not found


@counted
def test_the_block_eigenvalue_solver_states_all_it_holds(watched):
    # Its blocks of n rows are Eigen's own, each too narrow for the test above: together 46 columns at k = 10, of
    # which its plan stated 26, and below 64 MB none. What it holds at one time, against the plan's claim (1 MiB:
    # the small buffers).
    past = {}
    lines = watched("solver")
    for line in lines:
        label, heap, granted, claimed = line.split("|")
        assert int(heap) > 0, "the counter saw nothing"
        if int(heap) + int(granted) > int(claimed) + LEAST:
            past[label] = (int(heap), int(granted), int(claimed))
    assert len(lines) == 12 and not past


if __name__ == "__main__":
    _solved(sys.argv[2]) if sys.argv[1] == "solver" else _watched(int(sys.argv[1]), sys.argv[2])
