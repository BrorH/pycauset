"""Causal sets bigger than RAM: the R1 headline, measured (documentation/dev/R1.md section 4).

    python benchmarks/out_of_core.py --n 100000 --dir D:/scratch
    python benchmarks/out_of_core.py --n 1000000 --ops sprinkle relations future chain topk --dir D:/scratch

Sprinkles a causal set into the 4D Minkowski diamond (the set stores its points), builds its
causal matrix's bits (the file bigger than RAM) and runs the R1 workloads on it, one row per
operation: wall time, the peak private (anonymous) memory of the process, the largest size
of the backing directory (the memory-mapped files), and whether the result lives in RAM or in
a file. Before each operation it estimates the bytes the result needs and refuses to start when
the backing drive has less than 1.5 times that free. Files go to `--dir` and are deleted with
their objects; the directory is removed at the end.
"""

from __future__ import annotations

import argparse
import gc
import os
import shutil
import threading
import time
import warnings
from pathlib import Path

import pycauset as pc  # noqa: I001 (before NumPy: its BLAS thread defaults must be set first)

from benchdb import Run, add_arguments

warnings.simplefilter("ignore")
pc._native._set_derived_cache(False)

import numpy as np  # noqa: E402
import psutil  # noqa: E402

PROC = psutil.Process()


def dir_bytes(d: Path) -> int:
    total = 0
    for root, _, files in os.walk(d):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


class Sampler:
    """Peak private memory and backing-directory size while an operation runs."""

    def __init__(self, d: Path):
        self.d, self.stop = d, threading.Event()
        self.peak_private = self.peak_disk = 0

    def _private(self) -> int:
        m = PROC.memory_info()
        return getattr(m, "private", None) or getattr(m, "uss", None) or m.rss

    def run(self):
        while not self.stop.is_set():
            self.peak_private = max(self.peak_private, self._private())
            self.peak_disk = max(self.peak_disk, dir_bytes(self.d))
            self.stop.wait(0.5)

    def __enter__(self):
        self.peak_private = self._private()
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.t.join()
        self.peak_disk = max(self.peak_disk, dir_bytes(self.d))


def where(x) -> str:
    """'RAM', 'file' or '-' (no matrix) for a result."""
    if not isinstance(x, (pc._native.MatrixBase, pc._native.VectorBase)):
        return "-"
    try:
        fn = getattr(x, "backing_file", "")
    except Exception:  # noqa: BLE001 (diagnostic only)
        fn = ""
    return "file" if fn and not str(fn).startswith(":memory:") else "RAM"


def gb(b: float) -> str:
    return f"{b / 2**30:7.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--d", type=int, default=4)
    ap.add_argument("--dir", required=True, help="backing directory for the memory-mapped files")
    ap.add_argument("--ops", nargs="*", default=["sprinkle", "relations", "future", "chain", "layers", "links",
                                                 "paths2", "topk"])
    ap.add_argument("--k", type=int, default=10, help="eigenvalues for the top-k Pauli-Jordan row")
    add_arguments(ap)
    a = ap.parse_args()
    vm = psutil.virtual_memory()
    rec = Run("out_of_core", a, settings={"n": a.n, "d": a.d, "k": a.k, "ram_available_bytes": vm.available,
                                           "backing_dir_free_bytes": None})

    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    pc.set_backing_dir(d)
    n = a.n
    rec.profile["backing_dir_free_bytes"] = shutil.disk_usage(d).free
    print(f"n = {n:,} ({a.d}D diamond); RAM {gb(vm.total)} GB, available {gb(vm.available)} GB; "
          f"backing dir {d} ({gb(shutil.disk_usage(d).free)} GB free)")
    print(f"{'operation':<30} {'seconds':>9} {'private GB':>11} {'files GB':>9}  result")

    tri_bits = n * (n - 1) // 2 / 8
    estimate = {  # bytes the operation's result may need on disk (upper bounds)
        "sprinkle": 8 * a.d * n, "bits": tri_bits, "links": tri_bits, "topk": 0, "relations": 0,
        "future": 8 * n, "chain": 8 * n,
        "layers": 8 * n, "paths2": n * (n - 1) // 2 * (2 if n - 2 < 2**15 else 4),
    }

    def run(name, fn):
        need = estimate.get(name, 0)
        free = shutil.disk_usage(d).free
        if need * 1.5 > free:
            print(f"{name:<30} skipped: needs ~{gb(need)} GB, {gb(free)} GB free")
            return None
        gc.collect()
        with Sampler(d) as s:
            t0 = time.perf_counter()
            r = fn()
            t = time.perf_counter() - t0
        print(f"{name:<30} {t:9.2f} {gb(s.peak_private):>11} {gb(s.peak_disk):>9}  {where(r)}", flush=True)
        rec.add(name, t, group="out_of_core", params={"n": n, "d": a.d}, peak_private_bytes=s.peak_private,
                peak_files_bytes=s.peak_disk, result=where(r))
        return r

    sp = pc.spacetime.MinkowskiDiamond(a.d)
    cs = run("sprinkle", lambda: sp.sprinkle(n, seed=2026))
    if cs is None:
        return
    C = cs.C
    if run("causal matrix (bits)", lambda: (pc._native._build_bits(C), C)[1]) is None:
        return
    print(f"{'  causal matrix':<30} {'':>9} {'':>11} {gb(tri_bits):>9}  {where(C)}")
    if "relations" in a.ops:
        f = run("relation fraction", cs.relation_fraction)
        print(f"{'  Myrheim-Meyer dimension':<30} {cs.myrheim_meyer_dimension():9.3f}  (relation fraction {f:.5f})")
    if "future" in a.ops:
        run("future sizes (row sums)", lambda: pc.sum(C, axis=1))
    if "chain" in a.ops:
        lc = run("longest chain", cs.longest_chain)
        print(f"{'  height':<30} {len(lc):9d}")
    if "layers" in a.ops:
        run("layers", cs.layers)
    if "links" in a.ops:
        L = run("links", cs.links)
        if L is not None:
            print(f"{'  link count':<30} {int(pc.sum(L)):9d}")
            del L
    if "paths2" in a.ops:
        P = run("C @ C (interval sizes)", lambda: pc.materialize(C @ C))
        if P is not None:
            print(f"{'  dtype / largest interval':<30} {str(P.dtype):>9} {int(pc.max(P)):>11}")
            del P
    if "topk" in a.ops:
        D = 0.5 * (C - C.T)  # the real antisymmetric D, a view over C's bits; iD's spectrum is +-|.|
        pc._native._debug_kernel_log_start()  # one entry per product: the passes over the file
        try:
            ev = run(f"top {a.k} Pauli-Jordan (Krylov)", lambda: pc.eigvals_arnoldi(D, a.k))
        finally:
            passes = pc._native._debug_kernel_log_stop().count("cpu.matvec.bit_closure")
        if ev is not None:
            print(f"{'  products (passes over C)':<30} {passes:9d}")
            print(f"{'  largest |eigenvalue|':<30} {float(np.abs(np.asarray(ev)).max()):9.3f}")
    C = cs = None  # (the files go with the objects)
    gc.collect()
    shutil.rmtree(d, ignore_errors=True)
    rec.save()


if __name__ == "__main__":
    main()
