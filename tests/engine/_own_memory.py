"""A child process whose resident memory is PyCauset's own, under the sanitizers too.

CI's ASan job (asan.yml) preloads libasan. The sanitizer keeps memory of its own resident that a
normal build's process does not have: freed blocks in its quarantine (up to quarantine_size_mb,
128 MB there) and a fake stack of about 11 MB per thread, touched page by page as the pool's workers
run (detect_stack_use_after_return). A test that measures what PyCauset gives back (resident size,
room under a limit) measured those instead: test_freed_ram_storage_goes_back_to_the_system grew
5-23 MB over three 20 MB results under ASan, and 0.1 MB with both off (2026-12-24). Such a test
runs its steps in a child with this environment: both off, the rest of the checking kept, so a
real leak still fails it.
"""
from __future__ import annotations

import os
import sys

SANITIZED = "libasan" in os.environ.get("LD_PRELOAD", "")


def own_memory_env() -> dict[str, str]:
    """os.environ for a child that imports this checkout's pycauset; under ASan, with no quarantine
    and no fake stacks (options later in ASAN_OPTIONS win)."""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    if SANITIZED:
        own = "quarantine_size_mb=0:detect_stack_use_after_return=0"
        env["ASAN_OPTIONS"] = f"{env['ASAN_OPTIONS']}:{own}" if env.get("ASAN_OPTIONS") else own
    return env
