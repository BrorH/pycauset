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
KEPT = "the points of a set"  # (the set's own, kept after the call: the block that shows the counter counts)


def _watched(part: int, log: str) -> None:
    """(The child: every PARTS-th operation, a line `label|block` each.)"""
    import pycauset as pc

    import numpy as np

    from tests.conftest import eager
    from tests.engine import test_operation_routes as table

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
    }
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


@pytest.mark.skipif(sys.platform != "linux" or "libasan" in os.environ.get("LD_PRELOAD", ""),
                    reason="preloads glibc's malloc")
@pytest.mark.parametrize("part", range(PARTS))
def test_no_operation_takes_a_large_block_no_plan_counted(tmp_path, part):
    cc = shutil.which("cc") or shutil.which("gcc")
    assert cc, "a C compiler, for the counter under malloc"
    shim, log = tmp_path / "heap_shim.so", tmp_path / "log"
    source = Path(__file__).with_name("heap_shim.c")
    subprocess.run([cc, "-shared", "-fPIC", "-O1", "-o", shim, source, "-ldl"], check=True)
    env = dict(os.environ, LD_PRELOAD=str(shim), PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    subprocess.run([sys.executable, "-W", "ignore", __file__, str(part), str(log)], check=True, env=env, timeout=600)
    found, label = {}, ""
    for line in log.read_text().splitlines():
        if line.startswith("in "):
            label = line[3:]
        else:
            found.setdefault(label, []).append(line)
    assert found.pop(KEPT, None), "the counter saw nothing"
    assert not found


if __name__ == "__main__":
    _watched(int(sys.argv[1]), sys.argv[2])
