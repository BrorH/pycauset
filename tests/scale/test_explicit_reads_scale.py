"""Explicit reads at scale (documentation/internals/Out of Core.md "Explicit reads").

A 120,000-element causal set (a ~1 GB file, about a minute): the scans read through explicit reads
return bitwise the values of the mapped route. Set PYCAUSET_LONG=1 to run it.
"""
from __future__ import annotations

import os
import sys

import pycauset as pc

import numpy as np
import pytest

from tests.engine.test_explicit_reads import _Explicit, _routes, _same, _scans

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="explicit reads are the Windows route in R1")


@pytest.mark.skipif(os.environ.get("PYCAUSET_LONG") is None, reason="scale: set PYCAUSET_LONG=1 (~1 min, 1 GB file)")
def test_explicit_reads_at_scale_match_the_mapped_route():
    with _Explicit():
        c = pc.spacetime.MinkowskiDiamond(2).sprinkle(120_000, seed=9)
        v = pc.vector(np.random.default_rng(9).standard_normal(120_000))
        on, off, log_on, _ = _routes(lambda: _scans(c.C, v))
        assert _same(on, off) and log_on == ["io.explicit"]
