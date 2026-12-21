"""Windows out-of-core check: the worst catalogued cases at sizes past this PC's RAM.

    python benchmarks/windows_ooc.py CASE --dir D:/scratch [--n N] [--timeout S]

Cases: build (the symmetric dense file), matvec, eigk, save, load_npy, matmul, control.
One fresh process per case (the caller runs them). Per operation: wall time, peak private
memory growth, the system disk's bytes read / written (psutil.disk_io_counters: a mapped file's
page faults are paging I/O, which the process's own I/O counters leave out; the PC is idle
otherwise), the process's own I/O counters, hard page faults, the lowest available memory and the
largest modified-page list seen during the call. Recorded in benchmarks/db (suite windows_ooc).
"""

from __future__ import annotations

import _thread
import argparse
import ctypes
import gc
import shutil
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))


class PERF(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("CommitTotal", ctypes.c_size_t),
        ("CommitLimit", ctypes.c_size_t),
        ("CommitPeak", ctypes.c_size_t),
        ("PhysicalTotal", ctypes.c_size_t),
        ("PhysicalAvailable", ctypes.c_size_t),
        ("SystemCache", ctypes.c_size_t),
        ("KernelTotal", ctypes.c_size_t),
        ("KernelPaged", ctypes.c_size_t),
        ("KernelNonpaged", ctypes.c_size_t),
        ("PageSize", ctypes.c_size_t),
        ("HandleCount", ctypes.c_ulong),
        ("ProcessCount", ctypes.c_ulong),
        ("ThreadCount", ctypes.c_ulong),
    ]


def perf():
    p = PERF()
    p.cb = ctypes.sizeof(p)
    ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(p), p.cb)
    return p.PhysicalAvailable * p.PageSize, p.CommitTotal * p.PageSize, p.CommitLimit * p.PageSize


class Measure:
    def __init__(self, proc, native):
        self.proc, self.native = proc, native

    def __enter__(self):
        import psutil

        gc.collect()
        self.psutil = psutil
        self.stop = threading.Event()
        self.base = self.proc.memory_info().private
        self.peak = self.base
        self.min_avail = perf()[0]
        self.max_commit = perf()[1]
        self.files0 = self.native._files_created_bytes()
        self.disk0 = psutil.disk_io_counters()
        self.io0 = self.proc.io_counters()
        self.pf0 = self.proc.memory_info().num_page_faults
        self.t = threading.Thread(target=self._sample, daemon=True)
        self.t.start()
        self.t0 = time.perf_counter()
        return self

    def _sample(self):
        while not self.stop.wait(0.05):
            self.peak = max(self.peak, self.proc.memory_info().private)
            a, c, _ = perf()
            self.min_avail = min(self.min_avail, a)
            self.max_commit = max(self.max_commit, c)

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0
        self.stop.set()
        self.t.join()
        d = self.psutil.disk_io_counters()
        io = self.proc.io_counters()
        self.private = max(self.peak, self.proc.memory_info().private) - self.base
        self.files = self.native._files_created_bytes() - self.files0
        self.read = d.read_bytes - self.disk0.read_bytes
        self.written = d.write_bytes - self.disk0.write_bytes
        self.proc_read = io.read_bytes - self.io0.read_bytes
        self.proc_written = io.write_bytes - self.io0.write_bytes
        self.faults = self.proc.memory_info().num_page_faults - self.pf0
        return False


def gb(b):
    return f"{b / 1e9:8.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--n", type=int, default=72_000)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=1200)
    from benchdb import Run, add_arguments

    add_arguments(ap)
    a = ap.parse_args()

    import pycauset as pc

    import numpy as np
    import psutil

    pc._native._set_derived_cache(False)
    proc = psutil.Process()
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    pc.set_backing_dir(d / "tmp")
    n, k = a.n, a.k
    vm = psutil.virtual_memory()
    rec = Run(
        "windows_ooc",
        a,
        profile="windows-past-ram",
        settings={
            "case": a.case,
            "n": n,
            "k": k,
            "ram_bytes": vm.total,
            "memory_limit_bytes": None,
            "commit_limit_bytes": perf()[2],
            "backing_dir_free_bytes": shutil.disk_usage(d).free,
            "read_counter": "psutil.disk_io_counters (system-wide)",
        },
    )
    print(
        f"case {a.case}, n = {n:,} ({gb(8 * n * n)} GB a matrix); RAM {gb(vm.total)} GB, available "
        f"{gb(vm.available)}, commit limit {gb(perf()[2])}; {d} {gb(shutil.disk_usage(d).free)} GB free",
        flush=True,
    )
    print(
        f"{'operation':<34} {'s':>8} {'privGB':>7} {'filesGB':>7} {'diskRd':>7} {'diskWr':>7} {'procRd':>7} "
        f"{'passes':>6} {'hardflt':>9} {'minAvl':>6} {'maxCom':>6}  result",
        flush=True,
    )

    def run(name, fn, operand_bytes, timeout=a.timeout):
        free = shutil.disk_usage(d).free
        timer = threading.Timer(timeout, _thread.interrupt_main) if timeout else None
        with Measure(proc, pc._native) as m:
            if timer:
                timer.start()
            try:
                r = fn()
                if isinstance(r, pc.MatrixBase):
                    r = pc.materialize(r)
                result = type(r).__name__
            except KeyboardInterrupt:
                r, result = None, f"stopped after {timeout:g} s"
            except (MemoryError, OSError, RuntimeError, ValueError) as e:
                r, result = None, f"{type(e).__name__}: {str(e)[:90]}"
            finally:
                if timer:
                    timer.cancel()
        passes = m.read / operand_bytes if operand_bytes else 0.0
        print(
            f"{name:<34} {m.seconds:8.2f} {gb(m.private):>7} {gb(m.files):>7} {gb(m.read):>7} {gb(m.written):>7} "
            f"{gb(m.proc_read):>7} {passes:6.2f} {m.faults:9d} {gb(m.min_avail):>6} {gb(m.max_commit):>6}  {result}",
            flush=True,
        )
        rec.add(
            name,
            m.seconds,
            group=a.case,
            params={"n": n},
            peak_private_bytes=m.private,
            files_bytes=m.files,
            disk_read_bytes=m.read,
            disk_written_bytes=m.written,
            process_read_bytes=m.proc_read,
            process_written_bytes=m.proc_written,
            page_faults=m.faults,
            min_available_bytes=m.min_avail,
            max_commit_bytes=m.max_commit,
            passes=round(passes, 3),
            result=result,
            disk_free_bytes=free,
        )
        return r

    S_path = d / f"S{n}.pycauset"
    DB = 8 * n * n
    rng = np.random.default_rng(2026)
    v = pc.vector(rng.standard_normal(n))

    if a.case == "build":
        # Symmetric noise plus a rank-k spike, written panel by panel into a file-backed matrix,
        # then saved (the saved container is what the other cases map).
        u = np.linalg.qr(rng.standard_normal((n, k)))[0] * (np.sqrt(n) * np.arange(2, k + 2))
        cols = np.arange(n, dtype=np.uint64)
        panel = max(1, (64 << 20) // (8 * n))

        def build():
            S = pc.zeros((n, n), dtype=pc.float64)
            for r0 in range(0, n, panel):
                i = np.arange(r0, min(n, r0 + panel), dtype=np.uint64)[:, None]
                key = np.minimum(i, cols) * np.uint64(n) + np.maximum(i, cols)
                h = ((key * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)).astype(np.float64) / float(1 << 24) - 0.5
                S[r0 : r0 + len(i), :] = h + u[r0 : r0 + len(i)] @ u.T
            return S

        S = run("build S (zeros + panel writes)", build, 0, timeout=0)
        run("pc.save(S) (file-backed source)", lambda: pc.save(S, S_path), DB, timeout=0)
    elif a.case == "matvec":
        S = pc.load(S_path)
        run("S @ v (cold, mapped .pycauset)", lambda: S @ v, DB)
        run("S @ v (second)", lambda: S @ v, DB)
        run("sum(S, axis=1)", lambda: pc.sum(S, axis=1), DB)
        X = pc.matrix(rng.standard_normal((n, 4)))
        run("S @ X (4 columns)", lambda: S @ X, DB)
    elif a.case == "eigk":
        S = pc.load(S_path)
        pc._native._debug_kernel_log_start()
        try:
            run(f"eigvalsh(S, k={k})", lambda: pc.eigvalsh(S, k=k), DB)
        finally:
            log = pc._native._debug_kernel_log_stop()
        print(f"  products {sum(any(w in e for w in ('matvec', 'gemm', 'block')) for e in log)}", flush=True)
    elif a.case == "save":
        S = pc.load(S_path)
        out = d / "S_copy.pycauset"
        run("pc.save(mapped S, new file)", lambda: pc.save(S, out), DB)
        T = pc.load(out)
        run("load(copy) @ v", lambda: T @ v, DB)
        del T
        gc.collect()
        run("pc.save(2 * S) (lazy view)", lambda: pc.save(2 * S, out), DB)
        out.unlink(missing_ok=True)
    elif a.case == "load_npy":
        npy = d / f"S{n}.npy"
        mm = np.lib.format.open_memmap(npy, mode="w+", dtype=np.float64, shape=(n, n))
        panel = max(1, (256 << 20) // (8 * n))

        def export():
            for r0 in range(0, n, panel):
                mm[r0 : r0 + panel] = rng.standard_normal((min(panel, n - r0), n))
            mm.flush()

        run("write .npy (NumPy open_memmap)", export, DB, timeout=0)
        del mm
        gc.collect()
        Lc = run("load_npy(mmap_mode='c')", lambda: pc.load_npy(npy, mmap_mode="c"), DB)
        if Lc is not None:
            run("mapped npy @ v", lambda: Lc @ v, DB)
        del Lc
        gc.collect()
        L = run("load_npy (default: copy)", lambda: pc.load_npy(npy), DB)
        if L is not None:
            run("copied npy @ v", lambda: L @ v, DB)
        del L
        gc.collect()
        npy.unlink()
    elif a.case == "matmul":
        A_path, B_path = d / f"A{n}.pycauset", d / f"B{n}.pycauset"
        if not B_path.exists():
            for p, seed in ((A_path, 1), (B_path, 2)):
                g = np.random.default_rng(seed)
                M = pc.zeros((n, n), dtype=pc.float64)
                panel = max(1, (256 << 20) // (8 * n))
                t0 = time.perf_counter()
                for r0 in range(0, n, panel):
                    M[r0 : r0 + panel, :] = g.standard_normal((min(panel, n - r0), n))
                pc.save(M, p)
                del M
                gc.collect()
                print(f"  made {p.name} in {time.perf_counter() - t0:.1f} s", flush=True)
        A, B = pc.load(A_path), pc.load(B_path)
        run("A @ B (mapped .pycauset files)", lambda: A @ B, 2 * DB)
    elif a.case == "control":
        # In-RAM reference at the same n for the matmul (no files).
        A = pc.matrix(rng.standard_normal((n, n)))
        B = pc.matrix(rng.standard_normal((n, n)))
        run("A @ B (in RAM)", lambda: A @ B, 0)
        run("A @ v (in RAM)", lambda: A @ pc.vector(rng.standard_normal(n)), 0)
    else:
        ap.error("unknown case")
    rec.save()


if __name__ == "__main__":
    main()
