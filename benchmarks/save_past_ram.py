"""pc.save of a float64 n x n matrix in a file, past the memory and in it (persistence.py; the payload
written through the shared writer, io::Stored: past the memory each stripe one explicit write).

    python benchmarks/save_past_ram.py --n 20000 --mem-limit 2G --dir /tmp/save
    python benchmarks/save_past_ram.py --n 4000 --repeat 5 --dir /tmp/save     # a file that fits

One row per save, as benchmarks/massive.py's (its measuring and memory-limit helpers): wall time
(the whole pc.save: payload, metadata, fsync, rename), peak private memory growth, bytes read and
written. Each row prints the saved payload's checksum (the bytes on disk, read back by a load):
a change of the write route must leave it unchanged. Every run is recorded in the benchmark
database (BENCHMARKS.md, "The database").
"""

from __future__ import annotations

import argparse
import gc
import os
import shutil
import sys
import warnings
from pathlib import Path


def main() -> int:
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    from benchdb import Run, add_arguments
    from massive import Measure, _parse_bytes, _relaunch_limited, gb

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20_000)
    ap.add_argument("--repeat", type=int, default=1, help="saves of the same matrix (one row each)")
    ap.add_argument("--mem-limit", help="run inside a memory cgroup (2G, 512M)")
    ap.add_argument("--engine-limit", help="pc.set_memory_limit (Windows, no cgroup): 24G")
    ap.add_argument("--dir", required=True, help="backing directory for the matrix and the saved file")
    add_arguments(ap)
    a = ap.parse_args()
    limit = _parse_bytes(a.mem_limit) if a.mem_limit else None
    if limit and os.environ.get("PYCAUSET_MASSIVE_CHILD") is None:
        status = _relaunch_limited(limit)
        if status is not None:
            return status
        print("[save_past_ram] no memory limit could be set: running unlimited", file=sys.stderr)
        limit = None
    if os.environ.get("PYCAUSET_MASSIVE_CHILD"):
        limit = int(os.environ["PYCAUSET_MASSIVE_CHILD"])
    if procs := os.environ.get("PYCAUSET_MASSIVE_CGROUP"):
        Path(procs).write_text(str(os.getpid()))  # before pycauset reads its memory budget

    import pycauset as pc  # noqa: I001 (before NumPy)
    import numpy as np
    import psutil

    warnings.simplefilter("ignore")
    pc._native._set_derived_cache(False)
    if a.engine_limit:
        pc.set_memory_limit(_parse_bytes(a.engine_limit))
    Measure._native = pc._native
    proc = psutil.Process()
    n = a.n
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    pc.set_backing_dir(d)
    vm = psutil.virtual_memory()
    rec = Run("save_past_ram", a, settings={"n": n, "memory_limit_bytes": limit, "ram_bytes": vm.total,
                                            "engine_limit": a.engine_limit})
    DB = 8 * n * n
    print(f"n = {n:,}: {gb(DB)} GB a matrix; job memory limit {gb(limit) if limit else 'none'} GB, "
          f"RAM {gb(vm.total)} GB; {d} ({gb(shutil.disk_usage(d).free)} GB free)")
    print(f"{'save':<6} {'seconds':>9} {'GB/s':>6} {'private GB':>11} {'read GB':>9} {'written GB':>11}  "
          "payload checksum")

    # The matrix, panel by panel: (i, j) -> a hash of (i, j) (no n x n NumPy array).
    panel = max(1, (64 << 20) // (8 * n))
    cols = np.arange(n, dtype=np.uint64)

    def noise(rows):
        h = ((rows[:, None] * np.uint64(n) + cols) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)
        return h.astype(np.float64) / float(1 << 24) - 0.5

    A = pc.zeros((n, n), dtype=pc.float64)
    for r0 in range(0, n, panel):
        A[r0:min(n, r0 + panel), :] = noise(np.arange(r0, min(n, r0 + panel), dtype=np.uint64))
    out = d / "saved.pycauset"
    for k in range(a.repeat):
        gc.collect()
        with Measure(proc) as m:
            pc.save(A, out)
        B = pc.load(out)
        checksum = format(int(pc._native._payload_checksum(B)), "016x")
        del B
        print(f"{k:<6} {m.seconds:9.2f} {DB / m.seconds / 1e9:6.2f} {gb(m.private):>11} {gb(m.read):>9} "
              f"{gb(m.written):>11}  {checksum}", flush=True)
        rec.add("save", m.seconds, group="save", params={"n": n, "repeat": k}, peak_private_bytes=m.private,
                read_bytes=m.read, written_bytes=m.written, result=checksum)
        rec.save()  # (after each row: a later one may be killed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
