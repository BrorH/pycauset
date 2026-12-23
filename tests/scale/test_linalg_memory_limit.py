"""The slab LU under a memory cgroup: it runs or refuses up front, never OOM-killed (catalog 658:
lu_factor / slogdet of n = 8,000 under 1 GB and n = 12,000-16,000 under 1.5 GB were SIGKILLed;
solve refused). Linux as root (the test makes the cgroup); a minute.
`PYTHONPATH=python python -m pytest tests/scale/test_linalg_memory_limit.py -q`"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.scale.test_memory_safety import _make_cgroup

ROOT = Path(__file__).resolve().parents[2]

CHILD = r"""
import os, sys
open(os.environ["CGROUP_PROCS"], "w").write(str(os.getpid()))
import pycauset as pc
import numpy as np
op, n = sys.argv[1], int(sys.argv[2])
pc.set_backing_dir(sys.argv[3])
pc._native._set_derived_cache(False)
A = pc.zeros((n, n), dtype=pc.float64)
rng = np.random.default_rng(0)
panel = max(1, (64 << 20) // (8 * n))
for r0 in range(0, n, panel):
    k = min(n, r0 + panel) - r0
    block = rng.random((k, n)) - 0.5
    block[np.arange(k), r0 + np.arange(k)] += 2 * np.sqrt(n)
    A[r0:r0 + k, :] = block
try:
    getattr(pc, op)(A) if op != "solve" else pc.solve(A, pc.matrix(np.ones((n, 1))))
    print("ran")
except MemoryError as e:
    print("refused:", e)
"""


@pytest.mark.skipif(not sys.platform.startswith("linux") or os.geteuid() != 0, reason="a memory cgroup (Linux, root)")
@pytest.mark.parametrize("op, n, limit", [("lu_factor", 8000, 1 << 30), ("lu_factor", 12000, 3 << 29),
                                          ("lu_factor", 16000, 3 << 29), ("slogdet", 12000, 3 << 29),
                                          ("solve", 12000, 3 << 29)])
def test_the_slab_lu_runs_or_refuses_under_a_cgroup(op, n, limit, tmp_path):
    cg = _make_cgroup(limit)
    if cg is None:
        pytest.skip("no memory cgroup could be made")
    procs, remove = cg
    try:
        env = dict(os.environ, CGROUP_PROCS=procs, PYTHONPATH=str(ROOT / "python"))
        r = subprocess.run([sys.executable, "-c", CHILD, op, str(n), str(tmp_path)], env=env, capture_output=True,
                           text=True, timeout=900)
    finally:
        remove()
    assert r.returncode == 0, f"exit {r.returncode} (-9 / 247: OOM-killed)\n{r.stderr[-2000:]}"
    assert r.stdout.startswith(("ran", "refused:")), r.stdout
