"""Set-bit counts (src/compute/cpu/Popcount.cpp, perf.md P1): every bit kernel counts through the
shared span helpers (AVX-512 VPOPCNTDQ / POPCNT / portable copies), never libgcc's software
popcount, and the counts are exact at every span length and tail."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import to_np

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(not sys.platform.startswith("linux") or shutil.which("objdump") is None, reason="objdump (Linux)")
def test_the_module_never_calls_the_software_popcount():
    so = pc._native.__file__
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "check_isa.py"), "--calls-only", so],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


# Spans of 0 to 40 words and every kind of tail: the masked last step of the AVX-512 copy (1-7
# words), the 16-word main loop and the bounded count's 32-word chunks.
SIZES = [1, 63, 64, 65, 127, 128, 129, 447, 448, 449, 511, 512, 513, 1000, 1024, 2049, 2560]


@pytest.mark.parametrize("n", SIZES)
def test_bit_dot_and_bit_products_count_exactly(n):
    rng = np.random.default_rng(n)
    a = rng.random(n) < 0.6
    b = rng.random(n) < 0.6
    va, vb = pc.vector(a), pc.vector(b)
    assert int(to_np(va @ vb).reshape(-1)[0]) == int(np.sum(a & b))
    m = min(n, 300)
    A = rng.random((m, n)) < 0.5
    B = rng.random((n, m)) < 0.5
    got = to_np(pc.matrix(A) @ pc.matrix(B))
    np.testing.assert_array_equal(got, A.astype(np.int64) @ B.astype(np.int64))
    assert int(pc.matrix(A).sum()) == int(A.sum())


@pytest.mark.parametrize("kmax", [0, 1, 3, 40])
def test_bounded_interval_counts_stop_at_the_bound_and_stay_exact(kmax):
    # Long intervals (2D, n = 1500: the widest span about 23 words) cut at small kmax.
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(1500, seed=5).C.copy()  # stored bits
    D = np.asarray(C).astype(np.int64)
    S = D @ D
    ref = np.bincount(S[D == 1], minlength=kmax + 1)[: kmax + 1]
    counts, _ = pc._native._order_family(C, "intervals", x=(kmax, 0))
    np.testing.assert_array_equal(counts, ref)
