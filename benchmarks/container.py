"""The panel routines over a saved file in a real container (a cgroup memory limit), recorded in the database.

    sudo python benchmarks/container.py                       # every case, at both limits
    sudo python benchmarks/container.py --cases h --limits fits

A container's limit is the machine's figure for PyCauset (MemoryGovernor reads it): this is the
case `set_memory_limit` cannot imitate. Each case's file is written once, outside the limit; each
row then runs in a fresh process inside a cgroup of the given size, the page cache dropped first,
and times --repeat passes after a first one (the median is the figure; the first pass reads the
file). Two limits per case: `fits` (the file and the process fit: the file should stay in memory
between passes) and `short` (it does not: panels are let go, a pass reads the file again).

Linux only, as root, cgroup v1 (memory controller) or v2. Each row prints a hash of its result's
bytes (a change of route must leave them unchanged).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

# name: (file MB, fits MB, short MB), the limits measured on PR 401 (handoff slot9-kernels-2).
CASES = {
    "sel": (288, 472, 210),  # x @ A[::-2, 1::2], float64 6000 x 6000
    "i8": (144, 367, 157),   # A.T @ x, int8 12000 x 12000, a float64 x
    "h": (128, 346, 147),    # v @ H, float16 8000 x 8000
    "ip": (144, 700, 300),   # A @ A, int32 6000 x 6000 (catalog 695: its panels took 256 MB whatever the room)
    "i64": (32, 700, 300),   # A @ A, int64 2000 x 2000 of values to 1e8 (catalog 696: the digit split)
}


def make(case: str, path: Path) -> None:
    import pycauset as pc

    import numpy as np

    rng = np.random.default_rng(11)
    if case == "sel":
        a = rng.standard_normal((6000, 6000))
    elif case == "i8":
        a = rng.integers(-9, 9, (12000, 12000)).astype(np.int8)
    elif case == "ip":
        a = rng.integers(-20, 21, (6000, 6000)).astype(np.int32)
    elif case == "i64":
        a = rng.integers(-10**8, 10**8, (2000, 2000)).astype(np.int64)
    else:
        a = rng.standard_normal((8000, 8000)).astype(np.float16)
    pc.save(pc.matrix(a), path)


def child(case: str, path: Path, repeat: int) -> None:
    import hashlib

    import pycauset as pc

    import numpy as np

    pc._native._set_derived_cache(False)
    A = pc.load(path)
    rng = np.random.default_rng(12)
    if case == "sel":
        S = A[::-2, 1::2]
        x = pc.vector(rng.standard_normal(S.shape[0]))
        fn = lambda: x @ S  # noqa: E731
    elif case == "i8":
        x = pc.vector(rng.standard_normal(A.shape[0]))
        fn = lambda: A.T @ x  # noqa: E731
    elif case in ("ip", "i64"):
        fn = lambda: A @ A  # noqa: E731
    else:
        x = pc.vector(rng.standard_normal(A.shape[0]).astype(np.float16))
        fn = lambda: x @ A  # noqa: E731

    def run():
        y = fn()
        y[0]  # (realized: a lazy product)
        return y

    t0 = time.perf_counter()
    y = run()
    first = time.perf_counter() - t0
    samples = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        run()
        samples.append(time.perf_counter() - t0)
    h = hashlib.sha1()  # (a block of rows at a time: the same hash, no whole export in the limit)
    for i in range(0, y.shape[0], 256):  # (a few MB: allowed past the export guard's room)
        h.update(np.ascontiguousarray(pc.to_numpy(y[i : i + 256], allow_huge=True)).tobytes())
    sha = h.hexdigest()[:12]
    print(json.dumps({"first": first, "samples": samples, "sha": sha}), flush=True)


def cgroup(name: str, limit: int) -> tuple[Path, str]:
    """A memory cgroup of `limit` bytes: its directory and the file a pid is written to."""
    v2 = Path("/sys/fs/cgroup/cgroup.controllers").exists()
    d = Path("/sys/fs/cgroup" if v2 else "/sys/fs/cgroup/memory") / name
    d.mkdir(exist_ok=True)
    if v2:
        (d / "memory.max").write_text(str(limit))
        (d / "memory.swap.max").write_text("0")
    else:
        (d / "memory.limit_in_bytes").write_text(str(limit))
        swap = d / "memory.memsw.limit_in_bytes"
        if swap.exists():
            try:
                swap.write_text(str(limit))
            except OSError:
                pass
    return d, "cgroup.procs"


def main() -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    from benchdb import Run, add_arguments

    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*", default=list(CASES), choices=list(CASES))
    ap.add_argument("--limits", nargs="*", default=["fits", "short"], choices=["fits", "short"])
    ap.add_argument("--repeat", type=int, default=7)
    ap.add_argument("--dir", default="/tmp/pycauset-container", help="where the cases' files are written")
    ap.add_argument("--child", nargs=2, metavar=("CASE", "PATH"), help=argparse.SUPPRESS)
    args, rest = ap.parse_known_args()
    if args.child:
        child(args.child[0], Path(args.child[1]), args.repeat)
        return
    add_arguments(ap)
    args = ap.parse_args()
    rec = Run("container", args, settings={"repeat": args.repeat})
    out = Path(args.dir)
    out.mkdir(parents=True, exist_ok=True)
    for case in args.cases:
        path = out / f"{case}.pycauset"
        if not path.exists():
            make(case, path)
        mb, fits, short = CASES[case]
        for which in args.limits:
            limit = (fits if which == "fits" else short) << 20
            d, procs = cgroup(f"pycauset-{case}-{which}", limit)
            subprocess.run(["sync"], check=True)
            Path("/proc/sys/vm/drop_caches").write_text("3")
            p = subprocess.Popen(
                [sys.executable, __file__, "--child", case, str(path), "--repeat", str(args.repeat)],
                stdout=subprocess.PIPE, text=True,
                preexec_fn=lambda d=d, procs=procs: (d / procs).write_text(str(os.getpid())),
            )
            got = json.loads(p.communicate()[0].strip().splitlines()[-1])
            if p.returncode:
                raise SystemExit(f"{case} {which}: the child exited with {p.returncode}")
            med = statistics.median(got["samples"])
            params = {"case": case, "limit": which, "limit_mb": limit >> 20, "file_mb": mb, "sha": got["sha"]}
            rec.add(f"{case} {which}", got["samples"], group="container", params=params)
            print(json.dumps({**params, "first_ms": round(got["first"] * 1e3, 1), "median_ms": round(med * 1e3, 1)}),
                  flush=True)
            try:
                d.rmdir()
            except OSError:
                pass
    rec.save()


if __name__ == "__main__":
    main()
