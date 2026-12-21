"""Massive matrices: dense, causal and block-grid workloads on operands larger than the memory.

    python benchmarks/massive.py --preset ci --dir /tmp/massive        # n = 20,000 under a 1 GB limit
    python benchmarks/massive.py --preset machine --dir D:/scratch     # n = 10^5 dense, 10^6 causal
    python benchmarks/massive.py --n 8000 --ops dense.sum grid.matvec --dir /tmp/m

One row per operation: wall time, the peak growth of the process's private (anonymous) memory,
the bytes of new backing files (`_files_created_bytes`, temporaries included), the bytes read
and written by the process (the operating system's counters; on Windows the system disk's,
`psutil.disk_io_counters`, since the process's own counters leave out a mapped file's page
faults, which are paging I/O: run it on an otherwise idle machine; catalog 536) and `passes`: the bytes read over
the bytes of the operands, which is the number of passes over the data once the operands do not
fit the memory (inside the limit, a page read twice is read from the disk twice). A call that
should refuse (dense LAPACK past the memory) records the time it took to refuse.

Workloads (blocks-ooc.md section 4):
- dense float64 n x n (files): `A + A`, `A + A.T`, `sum`, `sum(axis=1)`, `sum(A.T, axis=1)`, `A @ v`, `A @ A`,
  `eigvalsh(S, k)` of a symmetric S (noise plus a rank-k spike); `det` / `solve` / `inv` past
  the memory (the time to refuse);
- causal: `C @ v`, `sum(C, axis=1)`, `C & (C @ C)` (a lazy product first read inside another
  operation);
- block grids: block-diagonal of 4 causal matrices (`@ v`, `sum(axis=1)`), the Hermitian dilation
  [[0, C], [C^T, 0]] (top-k spectrum), a block-diagonal Pauli-Jordan grid (top-k spectrum);
  the dense matrix as a 2 x 2 grid (`@ v`, `G @ G`).

Presets:
- `ci`: n = 20,000 (3.2 GB dense operands), run in a memory cgroup of 1 GB when one can be made
  (as root, or through `systemd-run --scope`); otherwise unlimited, and the profile says so
  (`memory_limit_bytes`). The batch benchmark runs it (as root, for the cgroup).
- `machine`: n = 100,000 dense (80 GB) and 1,000,000 causal (62.5 GB of bits), no limit: the
  maintainer's NVMe. Dense `A @ A` (about 2 * 10^15 flops) only with `--ops dense.matmul`.

Every run is recorded in the benchmark database (BENCHMARKS.md, "The database").
"""

from __future__ import annotations

import argparse
import gc
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path

PRESETS = {
    "ci": {"n": 20_000, "n_causal": 20_000, "mem_limit": "1G", "k": 4, "op_timeout": 900,
           "skip": ["dense.matmul", "grid.matmul", "dense.add_transpose"]},
    "machine": {"n": 100_000, "n_causal": 1_000_000, "mem_limit": None, "k": 10,
                "skip": ["dense.matmul", "grid.matmul"]},
}
OPS = ["dense.add", "dense.add_transpose", "dense.sum", "dense.sum_axis", "dense.sum_axis_t", "dense.matvec",
       "dense.matmul",
       "dense.eigvalsh_k", "dense.det", "dense.solve", "dense.inv",
       "causal.matvec", "causal.sum_axis", "causal.lazy_and",
       "grid.diag_matvec", "grid.diag_sum_axis", "grid.dilation_k", "grid.pj_k", "grid.matvec", "grid.matmul"]


def _parse_bytes(s: str) -> int:
    units = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}
    s = s.strip().upper().rstrip("B")
    return int(float(s[:-1]) * units[s[-1]]) if s[-1] in units else int(s)


# ------------------------------------------------------------------- running under a memory limit
def _cgroup_procs(limit: int) -> tuple[str, callable] | None:
    """A memory cgroup of `limit` bytes to join (tests/scale/test_memory_safety.py's)."""
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))
    try:
        from tests.scale.test_memory_safety import _make_cgroup
    except Exception:  # noqa: BLE001 (no test tree: no cgroup)
        return None
    return _make_cgroup(limit)


def _relaunch_limited(limit: int) -> int | None:
    """Run this script again inside a memory limit; its exit status, or None where no limit
    can be set (the caller runs unlimited)."""
    env = dict(os.environ, PYCAUSET_MASSIVE_CHILD=str(limit))
    cg = _cgroup_procs(limit)
    if cg is not None:
        procs, remove = cg
        try:
            p = subprocess.Popen([sys.executable, *sys.argv], env=dict(env, PYCAUSET_MASSIVE_CGROUP=procs))
            return p.wait()
        finally:
            remove()
    if shutil.which("systemd-run"):
        user = [] if hasattr(os, "geteuid") and os.geteuid() == 0 else ["--user"]
        scope = ["systemd-run", *user, "--scope", "--quiet", "-p", f"MemoryMax={limit}", "-p", "MemorySwapMax=0"]
        if subprocess.run([*scope, "true"], capture_output=True).returncode == 0:
            return subprocess.run([*scope, "--setenv=PYCAUSET_MASSIVE_CHILD=" + str(limit), sys.executable, *sys.argv],
                                  env=env).returncode
    return None


# ------------------------------------------------------------------- measuring
def _private_bytes(proc) -> int:
    if sys.platform.startswith("linux"):
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("RssAnon:"):
                    return int(line.split()[1]) * 1024
    m = proc.memory_info()
    return getattr(m, "private", None) or getattr(m, "uss", None) or m.rss


class Measure:
    """Wall time, peak private memory growth, new files and I/O of one call."""

    def __init__(self, proc):
        self.proc = proc

    def __enter__(self):
        gc.collect()
        self.stop = threading.Event()
        self.base = _private_bytes(self.proc)
        self.peak = self.base
        self.files0 = self._native._files_created_bytes()
        self.io0 = self._io()
        self.t = threading.Thread(target=self._sample, daemon=True)
        self.t.start()
        self.t0 = time.perf_counter()
        return self

    def _io(self):
        # (Windows: GetProcessIoCounters counts ReadFile I/O only, so a mapped file's reads
        # read 0; the system disk's counters see them.)
        import psutil

        return psutil.disk_io_counters() if sys.platform == "win32" else self.proc.io_counters()

    def _sample(self):
        while not self.stop.wait(0.01):
            self.peak = max(self.peak, _private_bytes(self.proc))

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0
        self.stop.set()
        self.t.join()
        self.peak = max(self.peak, _private_bytes(self.proc))
        io = self._io()
        self.private = self.peak - self.base
        self.files = self._native._files_created_bytes() - self.files0
        self.read = io.read_bytes - self.io0.read_bytes
        self.written = io.write_bytes - self.io0.write_bytes
        return False


def gb(b: float) -> str:
    return f"{b / 1e9:8.2f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS))
    ap.add_argument("--n", type=int, help="dense side (default: the preset's)")
    ap.add_argument("--n-causal", type=int, help="causal set size (default: the preset's, else --n)")
    ap.add_argument("--k", type=int, help="eigenvalues of the top-k rows")
    ap.add_argument("--ops", nargs="*", help=f"operations (default: all but the preset's skips): {' '.join(OPS)}")
    ap.add_argument("--mem-limit", help="run inside a memory limit (1G, 512M); the ci preset's is 1G")
    ap.add_argument("--op-timeout", type=float, help="stop an operation after this many seconds (recorded as "
                    "stopped, its time a lower bound; the ci preset's is 900)")
    ap.add_argument("--dir", required=True, help="backing directory for the memory-mapped files")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from benchdb import Run, add_arguments

    add_arguments(ap)
    a = ap.parse_args()
    preset = PRESETS.get(a.preset, {})
    limit_s = a.mem_limit or preset.get("mem_limit")
    limit = _parse_bytes(limit_s) if limit_s else None
    if limit and os.environ.get("PYCAUSET_MASSIVE_CHILD") is None:
        status = _relaunch_limited(limit)
        if status is not None:
            return status
        print("[massive] no memory limit could be set (needs root or systemd-run --user): running unlimited",
              file=sys.stderr)
        limit = None
    if procs := os.environ.get("PYCAUSET_MASSIVE_CGROUP"):
        Path(procs).write_text(str(os.getpid()))  # before pycauset reads its memory budget

    import pycauset as pc  # noqa: I001 (before NumPy: its BLAS thread defaults must be set first)
    import numpy as np
    import psutil

    warnings.simplefilter("ignore")
    pc._native._set_derived_cache(False)
    Measure._native = pc._native
    proc = psutil.Process()

    n = a.n or preset.get("n", 20_000)
    nc = a.n_causal or preset.get("n_causal", n)
    k = a.k or preset.get("k", 4)
    ops = a.ops or [o for o in OPS if o not in preset.get("skip", [])]
    unknown = set(ops) - set(OPS)
    if unknown:
        ap.error(f"unknown operations: {sorted(unknown)}")
    if os.environ.get("PYCAUSET_MASSIVE_CHILD"):
        limit = int(os.environ["PYCAUSET_MASSIVE_CHILD"])
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    pc.set_backing_dir(d)
    vm = psutil.virtual_memory()
    rec = Run("massive", a, profile=a.profile if a.profile != "default" else (a.preset or "default"),
              settings={"n": n, "n_causal": nc, "k": k, "memory_limit_bytes": limit, "ram_bytes": vm.total,
                        "backing_dir_free_bytes": shutil.disk_usage(d).free})
    print(f"n = {n:,} dense, {nc:,} causal; memory limit {gb(limit) if limit else 'none'} GB, "
          f"RAM {gb(vm.total)} GB; backing dir {d} ({gb(shutil.disk_usage(d).free)} GB free)")
    print(f"{'operation':<36} {'seconds':>9} {'private GB':>11} {'files GB':>9} {'read GB':>9} "
          f"{'written GB':>11} {'passes':>7}  result")

    op_timeout = a.op_timeout or preset.get("op_timeout")

    class Stopped(Exception):
        pass

    def stop(*_):
        raise Stopped

    if op_timeout and hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, stop)

    def run(name, fn, operand_bytes, group):
        free = shutil.disk_usage(d).free
        with Measure(proc) as m:
            if op_timeout and hasattr(signal, "SIGALRM"):
                signal.setitimer(signal.ITIMER_REAL, op_timeout)
            try:
                r = fn()
                if isinstance(r, pc.MatrixBase):
                    r = pc.materialize(r)
                result = type(r).__name__
            except MemoryError as e:
                r, result = None, f"MemoryError ({str(e)[:40]}...)"
            except Stopped:  # (the engine stops at its next interrupt check, as for Ctrl-C)
                r, result = None, f"stopped after {op_timeout:g} s"
            finally:
                if op_timeout and hasattr(signal, "SIGALRM"):
                    signal.setitimer(signal.ITIMER_REAL, 0)
        passes = m.read / operand_bytes if operand_bytes else 0.0
        print(f"{name:<36} {m.seconds:9.2f} {gb(m.private):>11} {gb(m.files):>9} {gb(m.read):>9} "
              f"{gb(m.written):>11} {passes:7.2f}  {result}", flush=True)
        rec.add(name, m.seconds, group=group, params={"n": n if group != "causal" else nc},
                peak_private_bytes=m.private, files_bytes=m.files, read_bytes=m.read, written_bytes=m.written,
                passes=round(passes, 3), result=result, disk_free_bytes=free)
        return r

    rng = np.random.default_rng(2026)
    dense_ops = [o for o in ops if o.startswith("dense.") or o in ("grid.matvec", "grid.matmul")]
    A = S = None
    if dense_ops:
        need = 4 * 8 * n * n
        if need > shutil.disk_usage(d).free:
            print(f"dense rows skipped: they need ~{gb(need)} GB in {d}")
            dense_ops = []
        else:
            t0 = time.perf_counter()
            panel = max(1, (64 << 20) // (8 * n))
            # Noise plus a rank-k spike (k eigenvalues well apart from the rest, so the top-k row
            # measures passes over the data, not a slow clustered spectrum). The noise is a hash of
            # (i, j), and S's of the unordered pair, so S is made symmetric panel by panel (without
            # A + A^T, a transposed read: see dense.add_transpose).
            u = np.linalg.qr(rng.standard_normal((n, k)))[0] * (np.sqrt(n) * np.arange(2, k + 2))
            cols = np.arange(n, dtype=np.uint64)

            def noise(rows, sym):
                i = rows[:, None]
                key = (np.minimum(i, cols) * np.uint64(n) + np.maximum(i, cols)) if sym else i * np.uint64(n) + cols
                h = (key * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)
                return h.astype(np.float64) / float(1 << 24) - 0.5

            A = pc.zeros((n, n), dtype=pc.float64)
            S = pc.zeros((n, n), dtype=pc.float64) if "dense.eigvalsh_k" in ops else None
            for r0 in range(0, n, panel):
                rows = np.arange(r0, min(n, r0 + panel), dtype=np.uint64)
                A[r0:r0 + len(rows), :] = noise(rows, False)
                if S is not None:
                    S[r0:r0 + len(rows), :] = noise(rows, True) + u[r0:r0 + len(rows)] @ u.T
            print(f"{'  (dense operands made)':<36} {time.perf_counter() - t0:9.2f}")
    DB = 8 * n * n
    v = pc.vector(rng.standard_normal(n))
    if "dense.add" in ops and A is not None:
        run("dense A + A", lambda: A + A, 2 * DB, "dense")
    if "dense.sum" in ops and A is not None:
        run("dense sum", lambda: pc.sum(A), DB, "dense")
    if "dense.sum_axis" in ops and A is not None:
        run("dense sum(axis=1)", lambda: pc.sum(A, axis=1), DB, "dense")
    if "dense.sum_axis_t" in ops and A is not None:
        run("dense sum(A.T, axis=1)", lambda: pc.sum(A.T, axis=1), DB, "dense")
    if "dense.matvec" in ops and A is not None:
        run("dense A @ v", lambda: A @ v, DB, "dense")
    if "dense.add_transpose" in ops and A is not None:
        run("dense A + A.T", lambda: A + A.T, 2 * DB, "dense")
    if "dense.matmul" in ops and A is not None:
        run("dense A @ A", lambda: A @ A, 2 * DB, "dense")
    if "dense.eigvalsh_k" in ops and A is not None:
        pc._native._debug_kernel_log_start()
        try:
            run(f"dense eigvalsh(S, k={k})", lambda: pc.eigvalsh(S, k=k), DB, "dense")
        finally:
            log = pc._native._debug_kernel_log_stop()
        print(f"{'  products':<36} {sum(any(w in e for w in ('matvec', 'gemm', 'block')) for e in log):9d}")
        S = None
    for name, fn in (("dense.det", lambda: pc.det(A)), ("dense.solve", lambda: pc.solve(A, v)),
                     ("dense.inv", lambda: pc.inv(A))):
        if name in ops and A is not None:
            run(f"dense {name.split('.')[1]} (past RAM)", fn, DB, "dense")
    if A is not None and any(o in ops for o in ("grid.matvec", "grid.matmul")):
        h = n // 2
        G = pc.BlockMatrix([[A[:h, :h], A[:h, h:]], [A[h:, :h], A[h:, h:]]])
        if "grid.matvec" in ops:
            run("grid 2x2 dense @ v", lambda: G @ v, DB, "grid")
        if "grid.matmul" in ops:
            run("grid 2x2 dense @ itself", lambda: G @ G, 2 * DB, "grid")
        G = None
    A = None
    gc.collect()

    causal_ops = [o for o in ops if o.startswith(("causal.", "grid.diag", "grid.dilation", "grid.pj"))]
    if causal_ops:
        sp = pc.spacetime.MinkowskiDiamond(2)
        t0 = time.perf_counter()
        C = sp.sprinkle(nc, seed=2026).C
        print(f"{'  (causal matrix made)':<36} {time.perf_counter() - t0:9.2f}")
        CB = nc * (nc - 1) // 16
        vc = pc.vector(rng.standard_normal(nc))
        if "causal.matvec" in ops:
            run("causal C @ v", lambda: C @ vc, CB, "causal")
        if "causal.sum_axis" in ops:
            run("causal sum(C, axis=1)", lambda: pc.sum(C, axis=1), CB, "causal")
        if "causal.lazy_and" in ops:  # a lazy product read first inside another operation
            run("causal C & (C @ C)", lambda: C & (C @ C), CB, "causal")
        q = nc // 4
        if any(o.startswith("grid.diag") for o in ops):
            Cs = [sp.sprinkle(q, seed=10 + i).C for i in range(4)]
            Z = 0 * pc.identity([q, q], dtype=pc.bool_)
            Gd = pc.BlockMatrix([[Cs[i] if i == j else Z for j in range(4)] for i in range(4)])
            vq = pc.vector(rng.standard_normal(4 * q))
            if "grid.diag_matvec" in ops:
                run("grid diag(4 causal) @ v", lambda: Gd @ vq, 4 * q * q // 16, "grid")
            if "grid.diag_sum_axis" in ops:
                run("grid diag(4 causal) sum(axis=1)", lambda: pc.sum(Gd, axis=1), 4 * q * q // 16, "grid")
            Gd = Cs = None
        if "grid.dilation_k" in ops:
            Z = 0 * pc.identity([nc, nc], dtype=pc.float64)
            H = pc.BlockMatrix([[Z, C], [C.T, Z]])
            run(f"grid [[0, C], [C^T, 0]] eigvalsh k={k}", lambda: pc.eigvalsh(H, k=k), 2 * CB, "grid")
            H = None
        if "grid.pj_k" in ops:
            h = nc // 2
            P1 = sp.sprinkle(h, seed=21).pauli_jordan()
            P2 = sp.sprinkle(nc - h, seed=22).pauli_jordan()
            Gp = pc.BlockMatrix([[P1, 0 * pc.identity([h, nc - h], dtype=P1.dtype)],
                                 [0 * pc.identity([nc - h, h], dtype=P1.dtype), P2]])
            run(f"grid diag(iD1, iD2) eigvalsh k={k}", lambda: pc.eigvalsh(Gp, k=k), 2 * (h * h // 16), "grid")
            Gp = P1 = P2 = None
        C = None
    gc.collect()
    rec.save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
