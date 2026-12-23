"""Dense linear algebra past the memory: lu_factor, solve, det / slogdet, inv, lu and cholesky of a
float64 n x n matrix in a file, by the slab factorizations (src/compute/ooc/SlabLu.cpp); qr, svd and
eigh by LAPACK in RAM, their factors written to their results (in a file when they do not fit).

    python benchmarks/linalg_past_ram.py --n 40000 --mem-limit 4G --dir /tmp/lin        # cloud
    python benchmarks/linalg_past_ram.py --n 100000 --dir D:/scratch                   # the PC (80 GB)
    python benchmarks/linalg_past_ram.py --n 20000 --ops solve cholesky --dir /tmp/lin   # in RAM

One row per operation, as benchmarks/massive.py's (its measuring and memory-limit helpers): wall
time, peak private memory growth, bytes of new files, bytes read and written, passes (read over
the operand's bytes). Each row also checks its answer at scale, with streamed matrix-vector
products only (no dense NumPy copy):
- solve: x = A^-1 b for b = A x0, the relative error |x - x0| / |x0|, and the residual
  |A x - b| / (|A| |x|) (|A| the Frobenius norm);
- inv: |inv(A) b - x0| / |x0|;
- lu: |(L (U v))[p] - A v| / |A v| (A = L[p] U);
- cholesky (of S, symmetric noise plus n I): |L (L^T v) - S v| / |S v|;
- slogdet: the sign and log|det| (no independent value at this size; equal on every route);
- qr: |Q (R v) - A v| / |A v|; svd: |U (s Vh v) - A v| / |A v|; eigh (of S): |V (w V^T v) - S v| / |S v|.

A is noise (a hash of (i, j), uniform in [-1/2, 1/2)) plus 2 sqrt(n) on the diagonal, so its
condition number stays small at every n. The derived-value cache is off: every row factors.
Every run is recorded in the benchmark database (BENCHMARKS.md, "The database").
"""

from __future__ import annotations

import argparse
import gc
import os
import shutil
import sys
import time
import warnings
from pathlib import Path

OPS = ["lu_factor", "solve", "slogdet", "inv", "lu", "cholesky", "qr", "svd", "eigh"]


def main() -> int:
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    from benchdb import Run, add_arguments
    from massive import Measure, _parse_bytes, _relaunch_limited, gb

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20_000)
    ap.add_argument("--ops", nargs="*", default=["solve", "cholesky"], help=f"of {' '.join(OPS)}")
    ap.add_argument("--nrhs", type=int, default=1, help="right-hand sides of the solve row")
    ap.add_argument("--mem-limit", help="run inside a memory cgroup (4G, 512M)")
    ap.add_argument("--engine-limit", help="pc.set_memory_limit (Windows, no cgroup): 24G")
    ap.add_argument("--slab-bytes", type=int, help="the slab size (default the engine's, 256 MiB)")
    ap.add_argument("--show-room", action="store_true",
                    help="print the engine's room, claims and memory reading before each call, and a refusal's whole text")
    ap.add_argument("--no-resident", action="store_true",
                    help="no write-behind resident parts (Windows): what the operands' kept pages cost the room")
    ap.add_argument("--dir", required=True, help="backing directory for the memory-mapped files")
    add_arguments(ap)
    a = ap.parse_args()
    unknown = set(a.ops) - set(OPS)
    if unknown:
        ap.error(f"unknown operations: {sorted(unknown)}")
    limit = _parse_bytes(a.mem_limit) if a.mem_limit else None
    if limit and os.environ.get("PYCAUSET_MASSIVE_CHILD") is None:
        status = _relaunch_limited(limit)
        if status is not None:
            return status
        print("[linalg_past_ram] no memory limit could be set: running unlimited", file=sys.stderr)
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
    if a.slab_bytes:
        pc._native._set_slab_bytes(a.slab_bytes)
    if a.no_resident:
        pc._native._set_io_hints(True, True, False)
    Measure._native = pc._native
    proc = psutil.Process()
    n = a.n
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    pc.set_backing_dir(d)
    vm = psutil.virtual_memory()
    rec = Run("linalg_past_ram", a, profile=a.profile if a.profile != "default" else "default",
              settings={"n": n, "nrhs": a.nrhs, "memory_limit_bytes": limit, "ram_bytes": vm.total,
                        "slab_bytes": a.slab_bytes or "default", "engine_limit": a.engine_limit,
                        "backing_dir_free_bytes": shutil.disk_usage(d).free})
    print(f"n = {n:,}: {gb(8 * n * n)} GB a matrix; job memory limit {gb(limit) if limit else 'none'} GB, "
          f"RAM {gb(vm.total)} GB; engine limit {gb(pc.get_memory_limit()) if pc.get_memory_limit() else 'none'} GB; "
          f"{d} ({gb(shutil.disk_usage(d).free)} GB free)")
    print(f"{'operation':<24} {'seconds':>9} {'private GB':>11} {'files GB':>9} {'read GB':>9} "
          f"{'written GB':>11} {'passes':>7}  check")

    DB = 8 * n * n

    def show_room(when):
        room, claimed = pc._native._memory_budget()
        p = pc._native._memory_pressure()
        keys = ("level", "available", "commit_room", "floor", "process_private", "process_file_resident", "resident",
                "held_dirty", "held_resident", "held_closing", "pending", "budget")
        print(f"  [{when}] room {room / 2**20:.0f} MiB, claimed {claimed / 2**20:.0f} MiB; " +
              ", ".join(f"{k} {p[k] / 2**20:.0f} MiB" if k != "level" else f"level {p[k]}" for k in keys), flush=True)

    def run(name, fn, check):
        gc.collect()
        if a.show_room:
            show_room(f"before {name}")
        with Measure(proc) as m:
            try:
                r = fn()
                result = None
            except MemoryError as e:
                r, result = None, f"MemoryError ({str(e)[:60]}...)"
                if a.show_room:
                    print(f"  [{name} refused] {e}", flush=True)
                    show_room(f"after {name}")
        if result is None:
            t0 = time.perf_counter()
            result = check(r)
            result += f" (checked in {time.perf_counter() - t0:.1f} s)"
        passes = m.read / DB
        print(f"{name:<24} {m.seconds:9.2f} {gb(m.private):>11} {gb(m.files):>9} {gb(m.read):>9} "
              f"{gb(m.written):>11} {passes:7.2f}  {result}", flush=True)
        rec.add(name, m.seconds, group="dense", params={"n": n}, peak_private_bytes=m.private, files_bytes=m.files,
                read_bytes=m.read, written_bytes=m.written, passes=round(passes, 3), result=result)
        return r

    # The operands, panel by panel (no n x n NumPy array).
    t0 = time.perf_counter()
    panel = max(1, (64 << 20) // (8 * n))
    cols = np.arange(n, dtype=np.uint64)

    def noise(rows, sym):
        i = rows[:, None]
        key = (np.minimum(i, cols) * np.uint64(n) + np.maximum(i, cols)) if sym else i * np.uint64(n) + cols
        h = (key * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)
        return h.astype(np.float64) / float(1 << 24) - 0.5

    need_a = any(o in a.ops for o in ("lu_factor", "solve", "slogdet", "inv", "lu", "qr", "svd"))
    A = pc.zeros((n, n), dtype=pc.float64) if need_a else None
    S = pc.zeros((n, n), dtype=pc.float64) if "cholesky" in a.ops or "eigh" in a.ops else None
    for r0 in range(0, n, panel):
        rows = np.arange(r0, min(n, r0 + panel), dtype=np.uint64)
        idx = np.arange(len(rows))
        if A is not None:
            block = noise(rows, False)
            block[idx, r0 + idx] += 2 * np.sqrt(n)
            A[r0:r0 + len(rows), :] = block
        if S is not None:
            block = noise(rows, True)
            block[idx, r0 + idx] += n
            S[r0:r0 + len(rows), :] = block
    print(f"{'  (operands made)':<24} {time.perf_counter() - t0:9.2f}", flush=True)

    rng = np.random.default_rng(2026)
    x0 = rng.standard_normal((n, a.nrhs))
    v = pc.vector(rng.standard_normal(n))
    norm = np.linalg.norm
    if A is not None:
        b = np.column_stack([np.asarray(A @ pc.vector(x0[:, j])) for j in range(a.nrhs)])
        fro = float(pc.norm(A))

    def check_solve(x):
        x = np.asarray(x).reshape(n, -1)
        r = np.column_stack([np.asarray(A @ pc.vector(x[:, j])) for j in range(x.shape[1])]) - b
        return f"error {norm(x - x0) / norm(x0):.2e}, residual {norm(r) / (fro * norm(x)):.2e}"

    if "lu_factor" in a.ops:
        run("lu_factor", lambda: pc.lu_factor(A), lambda r: f"{type(r[0]).__name__}")
    if "solve" in a.ops:
        run(f"solve (nrhs {a.nrhs})", lambda: pc.solve(A, pc.matrix(b)), check_solve)
    if "slogdet" in a.ops:
        run("slogdet", lambda: pc.slogdet(A), lambda r: f"sign {r[0]}, log|det| {r[1]:.12e}")
    if "inv" in a.ops:
        def check_inv(ai):
            x = np.asarray(ai @ pc.vector(b[:, 0]))
            return f"|inv(A) b - x0| / |x0| = {norm(x - x0[:, 0]) / norm(x0[:, 0]):.2e}"
        run("inv", lambda: pc.inv(A), check_inv)
    if "lu" in a.ops:
        def check_lu(r):
            p, lo, up = r
            lu_v = np.asarray(lo @ (up @ v))
            av = np.asarray(A @ v)
            return f"|(L U v)[p] - A v| / |A v| = {norm(lu_v[np.asarray(p)] - av) / norm(av):.2e}"
        run("lu", lambda: pc.lu(A), check_lu)
    if S is not None:
        def check_chol(lo):
            llv = np.asarray(lo @ (lo.T @ v))
            sv = np.asarray(S @ v)
            return f"|L L^T v - S v| / |S v| = {norm(llv - sv) / norm(sv):.2e}"
    if "cholesky" in a.ops:
        run("cholesky", lambda: pc.cholesky(S), check_chol)

    def check_product(apply, M):
        mv = np.asarray(M @ v)
        return f"|factors v - M v| / |M v| = {norm(np.asarray(apply()) - mv) / norm(mv):.2e}"
    if "qr" in a.ops:
        run("qr", lambda: pc.qr(A), lambda r: check_product(lambda: r[0] @ (r[1] @ v), A))
    if "svd" in a.ops:
        run("svd", lambda: pc.svd(A), lambda r: check_product(
            lambda: r[0] @ pc.vector(np.asarray(r[1]) * np.asarray(r[2] @ v)), A))
    if "eigh" in a.ops:
        run("eigh", lambda: pc.eigh(S), lambda r: check_product(
            lambda: r[1] @ pc.vector(np.asarray(r[0]) * np.asarray(r[1].T @ v)), S))
    rec.save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
