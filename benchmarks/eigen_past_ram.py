"""Eigenvalues and eigenvectors past the memory: what each eigen route does today with a matrix in a
file larger than the free RAM (the baseline of documentation/dev/design/EIGEN_PAST_RAM.md).

    python benchmarks/eigen_past_ram.py --n 30000 --balloon 10 --dir /tmp/eig          # cloud, 2.2x
    python benchmarks/eigen_past_ram.py --n 60000 --dir D:/scratch                      # the PC
    python benchmarks/eigen_past_ram.py --n 4000 --dir /tmp/eig --ops eigh_k4 eigh      # in RAM, quick
    python benchmarks/eigen_past_ram.py --ram-sizes 2000 4000 8000 --dir /tmp/eig       # dense LAPACK scale

The operands are made panel by panel (no n x n NumPy array) and saved, then opened from their
files, so every row reads them from the disk as a user's saved matrix would be:
- S, a dense float64 symmetric matrix: symmetric noise (splitmix64 of (min(i, j), max(i, j)),
  uniform in [-1/2, 1/2)) plus 8 planted eigenvalues, V V^T with V Gaussian / sqrt(n) times sqrt(c), on a 2^-20
  grid so both triangles are equal bit for bit, c about (4 + j) sqrt(n), j = 0..7. The noise's
  spectrum ends near 0.58 sqrt(n), so the 8 largest are
  well separated and a top-k solve converges in few passes (the hard case, pure noise with no gap,
  is the scorecard's row 5: residency.py `5:eigvalsh_k4(S)`, 675 s at n = 46,000);
- P, the same matrix packed (pc.symmetric(S), half the bytes);
- A, a dense float64 general matrix: noise of (i, j) plus the same V V^T.

One row per call, as benchmarks/linalg_past_ram.py's (benchmarks/massive.py's measuring helpers):
wall time, peak private memory growth, bytes of new files, bytes read and written, passes (bytes
read over the operand's stored bytes); a MemoryError is the row's answer (its time and message).
Each top-k row with vectors checks every pair with streamed products, max ||M x - w x|| / |w|;
a values-only row compares with the planted c (the k largest eigenvalues sit within a few
percent of them at these n: the noise moves each by about its edge squared over c). `--balloon G`
holds G GiB of written anonymous memory in
another process for the whole run (no swap), as residency.py's: real machine-wide pressure, not
a cgroup. The derived-value cache is off: every row computes. Every run is recorded in the
benchmark database (BENCHMARKS.md, "The database").
"""

from __future__ import annotations

import argparse
import gc
import shutil
import sys
import time
import warnings
from pathlib import Path

TOPK = ["eigvalsh_k4", "eigh_k4", "eigvalsh_k4_packed", "eigh_k4_packed", "eigvals_k4", "eig_k4", "eigh_k64"]
FULL = ["eigvalsh", "eigh", "eigvals", "eig", "svdvals", "svd", "eigvalsh_kbig"]
OPS = TOPK + FULL
SPIKES = 8


def main() -> int:
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    from benchdb import Run, add_arguments
    from massive import Measure, gb
    from residency import _balloon_alive, _kill_tree, start_balloon

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=30_000)
    ap.add_argument("--ops", nargs="*", default=OPS, help=f"of {' '.join(OPS)}")
    ap.add_argument("--ram-sizes", nargs="*", type=int, default=[],
                    help="instead of the past-RAM rows: full eigvalsh / eigh / eigvals / svdvals of an in-RAM "
                         "matrix of these orders (the dense solvers' time and peak, for the design's scale model)")
    ap.add_argument("--dtype", default="float64", choices=["float64", "float32"],
                    help="the operands' dtype (float32: its own files, multiplied in single precision)")
    ap.add_argument("--balloon", type=float, default=0.0, help="GiB another process holds for the whole run")
    ap.add_argument("--dir", required=True, help="directory for the operands' files and the backing files")
    add_arguments(ap)
    a = ap.parse_args()
    unknown = set(a.ops) - set(OPS)
    if unknown:
        ap.error(f"unknown operations: {sorted(unknown)}")

    balloon = start_balloon(a.balloon) if a.balloon else None
    try:
        return _run(a, Run, Measure, gb, balloon, _balloon_alive)
    finally:
        if balloon is not None:
            _kill_tree(balloon)


def _run(a, Run, Measure, gb, balloon, balloon_alive) -> int:
    import pycauset as pc  # noqa: I001 (before NumPy)
    import numpy as np
    import psutil

    warnings.simplefilter("ignore")
    pc._native._set_derived_cache(False)
    Measure._native = pc._native
    proc = psutil.Process()
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    pc.set_backing_dir(d)
    vm = psutil.virtual_memory()
    n = a.n
    rec = Run("eigen_past_ram", a, profile=a.profile if a.profile != "default" else "default",
              settings={"n": n, "dtype": a.dtype,
                        "ram_sizes": a.ram_sizes, "balloon_gib": a.balloon, "ram_bytes": vm.total,
                        "available_bytes": vm.available, "backing_dir_free_bytes": shutil.disk_usage(d).free})
    print(f"RAM {gb(vm.total)} GB, available {gb(vm.available)} GB (balloon {a.balloon} GiB); "
          f"{d} ({gb(shutil.disk_usage(d).free)} GB free)")
    print(f"{'operation':<26} {'seconds':>9} {'private GB':>11} {'files GB':>9} {'read GB':>9} "
          f"{'written GB':>11} {'passes':>7}  check")

    def run(name, fn, check, stored, group, params):
        balloon_alive(balloon)
        gc.collect()
        with Measure(proc) as m:
            try:
                r = fn()
                result = None
            except MemoryError as e:
                r, result = None, f"MemoryError: {str(e)[:200]}"
            except Exception as e:  # noqa: BLE001 (a refusal of another kind is the row's answer too)
                r, result = None, f"{type(e).__name__}: {str(e)[:200]}"
        if result is None:
            t0 = time.perf_counter()
            result = check(r)
            result += f" (checked in {time.perf_counter() - t0:.1f} s)"
        balloon_alive(balloon)
        passes = m.read / stored
        print(f"{name:<26} {m.seconds:9.2f} {gb(m.private):>11} {gb(m.files):>9} {gb(m.read):>9} "
              f"{gb(m.written):>11} {passes:7.2f}  {result}", flush=True)
        rec.add(name, m.seconds, group=group, params=params, peak_private_bytes=m.private, files_bytes=m.files,
                read_bytes=m.read, written_bytes=m.written, passes=round(passes, 3), result=result)
        return r

    if a.ram_sizes:
        for size in a.ram_sizes:
            rng = np.random.default_rng(size)
            x = rng.random((size, size))
            S = pc.symmetric(pc.matrix(x + x.T))
            G = pc.matrix(x)
            del x
            for name, fn in (("eigvalsh", lambda: pc.eigvalsh(S)), ("eigh", lambda: pc.eigh(S)),
                             ("eigvals", lambda: pc.eigvals(G)), ("svdvals", lambda: pc.svdvals(G))):
                run(f"{name}[ram {size}]", fn, lambda r: "ok", 8 * size * size, "dense_in_ram", {"n": size})
            del S, G
        rec.save()
        return 0

    # The operands, panel by panel, saved to files and opened again (no n x n NumPy array).
    t0 = time.perf_counter()
    panel = max(1, (64 << 20) // (8 * n))
    cols = np.arange(n, dtype=np.uint64)
    rng = np.random.default_rng(2026)
    # V V^T = U diag(c) U^T with V on a 2^-20 grid (|V| < 1): each product is exact in float64 and so
    # is their sum, so the planted part is the same in either triangle and S is exactly symmetric.
    c = (4.0 + np.arange(SPIKES)) * np.sqrt(n)
    V = np.round(rng.standard_normal((n, SPIKES)) / np.sqrt(n) * np.sqrt(c) * 2.0**20) / 2.0**20
    c = np.sort(np.linalg.eigvalsh(V.T @ V))  # the planted values of the grid's V exactly

    def noise(rows, sym):
        i = rows[:, None]
        key = (np.minimum(i, cols) * np.uint64(n) + np.maximum(i, cols)) if sym else i * np.uint64(n) + cols
        # splitmix64's finaliser: a multiplicative hash alone is far from white (at n = 6,000 its
        # matrix had an eigenvalue of -7.8 sqrt(n), above the planted ones), this one is not.
        h = key * np.uint64(0x9E3779B97F4A7C15)
        h ^= h >> np.uint64(30)
        h *= np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(27)
        h *= np.uint64(0x94D049BB133111EB)
        h ^= h >> np.uint64(31)
        return (h >> np.uint64(40)).astype(np.float64) / float(1 << 24) - 0.5

    tag = "" if a.dtype == "float64" else f"_{a.dtype}"
    fs, fp, fa = (d / f"eig_{x}{n}{tag}.pycauset" for x in "spa")
    need_s = any(o not in ("eigvals_k4", "eig_k4", "eigvals", "eig", "svdvals", "svd") for o in a.ops)
    need_p = any(o.endswith("_packed") for o in a.ops)
    need_a = any(o in ("eigvals_k4", "eig_k4", "eigvals", "eig", "svdvals", "svd") for o in a.ops)
    for f, sym, need in ((fs, True, need_s), (fa, False, need_a)):
        if not need or f.exists():
            continue
        M = pc.zeros((n, n), dtype=getattr(pc, a.dtype))
        for r0 in range(0, n, panel):
            rows = np.arange(r0, min(n, r0 + panel), dtype=np.uint64)
            M[r0:r0 + len(rows), :] = noise(rows, sym) + V[r0:r0 + len(rows)] @ V.T
        pc.save(M, f)
        del M
        gc.collect()
    if need_p and not fp.exists():
        pc.save(pc.symmetric(pc.load(fs)), fp)
        gc.collect()
    print(f"{'  (operands made)':<26} {time.perf_counter() - t0:9.2f}", flush=True)

    S = pc.load(fs) if need_s else None
    P = pc.load(fp) if need_p else None
    A = pc.load(fa) if need_a else None
    dense = np.dtype(a.dtype).itemsize * n * n
    norm = np.linalg.norm

    def values(w, k):
        got = np.sort(np.abs(np.asarray(w)))[::-1][:k]
        want = np.sort(c)[::-1][:k]
        return f"max |w - c| / c = {np.max(np.abs(got - want) / want):.2e}"

    def pairs(M, k, cplx=False):
        def check(r):
            w, v = r
            w = np.asarray(w)
            worst = 0.0
            for j in range(k):
                x = np.asarray(v[:, j])
                mx = np.asarray(M @ pc.vector(x.real)) + (1j * np.asarray(M @ pc.vector(x.imag)) if cplx else 0)
                worst = max(worst, norm(mx - w[j] * x) / (abs(w[j]) * norm(x)))
            return f"max ||M x - w x|| / |w| = {worst:.2e}; {values(w, min(k, 4))}"
        return check

    # The largest k whose basis (2m vectors, m = max(30, 2k + 2)) needs more than the free memory.
    kbig = min(n // 2, int(psutil.virtual_memory().available / (2 * 8 * n) / 2) + 64)
    rows = {
        "eigvalsh_k4": (lambda: pc.eigvalsh(S, k=4), lambda w: values(w, 4), dense, "S"),
        "eigh_k4": (lambda: pc.eigh(S, k=4), pairs(S, 4), dense, "S"),
        "eigh_k64": (lambda: pc.eigh(S, k=64), pairs(S, SPIKES), dense, "S"),
        "eigvalsh_k4_packed": (lambda: pc.eigvalsh(P, k=4), lambda w: values(w, 4), dense / 2, "P"),
        "eigh_k4_packed": (lambda: pc.eigh(P, k=4), pairs(P, 4), dense / 2, "P"),
        "eigvals_k4": (lambda: pc.eigvals(A, k=4), lambda w: values(np.real(w), 4), dense, "A"),
        "eig_k4": (lambda: pc.eig(A, k=4), pairs(A, 4, cplx=True), dense, "A"),
        "eigvalsh": (lambda: pc.eigvalsh(S), lambda w: values(w, 4), dense, "S"),
        "eigh": (lambda: pc.eigh(S), lambda r: values(r[0], 4), dense, "S"),
        "eigvals": (lambda: pc.eigvals(A), lambda w: values(np.real(w), 4), dense, "A"),
        "eig": (lambda: pc.eig(A), lambda r: values(np.real(r[0]), 4), dense, "A"),
        "svdvals": (lambda: pc.svdvals(A), lambda s: f"s[0] = {np.asarray(s)[0]:.6e}", dense, "A"),
        "svd": (lambda: pc.svd(A), lambda r: f"s[0] = {np.asarray(r[1])[0]:.6e}", dense, "A"),
        # Last: where the basis is not checked against the memory, this can end the process.
        "eigvalsh_kbig": (lambda: pc.eigvalsh(S, k=kbig), lambda w: f"k = {kbig}: {len(np.asarray(w))} values",
                          dense, "S"),
    }
    for name in [o for o in OPS if o in a.ops]:
        fn, check, stored, operand = rows[name]
        label = f"{name}(k={kbig})" if name == "eigvalsh_kbig" else name
        run(label, fn, check, stored, "past_ram", {"n": n, "operand": operand})
    rec.save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
