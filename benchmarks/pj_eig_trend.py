"""Time of eigvals_skew(c.pauli_jordan(), k) against k and n: a 2D diamond sprinkle, in RAM.

    python benchmarks/pj_eig_trend.py --n 1000000 --k 100 [--ref DIR]

One (n, k) per process (its own peak working set). Records the solve's time, the number of
block products the engine's kernel log shows (`cpu.matvec.bit_closure_block`), the time of one
4-wide product P @ X measured beside it (median of 3 after a warm-up; the `@` operator's route,
not the solver's block kernel: at n = 10^6 it took 1.38 s against the solver's ~0.6 s a product,
so it is an upper bound only), the plan's route and claim,
the device bytes read and written and the peak working set. With --ref, the values are saved
there and compared with those of every other k at the same n (the common top ones).
"""
from __future__ import annotations

import argparse
import collections
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchdb  # noqa: E402

os.environ.setdefault("PYCAUSET_IO_TRACE", "1")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ref", default="")
    benchdb.add_arguments(ap)
    a = ap.parse_args(argv)
    import pycauset as pc
    from pycauset._internal import context as ctx

    import numpy as np
    import psutil

    run = benchdb.Run("pj_eig_trend", a)
    me = psutil.Process()
    print(f">>> c = pc.spacetime.MinkowskiDiamond(2).sprinkle({a.n}, seed={a.seed})", flush=True)
    c = pc.spacetime.MinkowskiDiamond(2).sprinkle(a.n, seed=a.seed)
    print(">>> P = c.pauli_jordan()", flush=True)
    P = c.pauli_jordan()

    print(">>> Y = P @ X  (X: n x 4, timed 3x after a warm-up)", flush=True)
    X = pc.matrix(np.random.default_rng(0).standard_normal((a.n, 4)))
    np.asarray(P @ X)
    ts = []
    for _ in range(3):
        t = time.perf_counter()
        np.asarray(P @ X)
        ts.append(time.perf_counter() - t)
    t_prod = statistics.median(ts)
    del X
    print(f"product P @ X (4 wide): {t_prod:.3f} s", flush=True)

    print(f">>> e = pc.eigvals_skew(P, {a.k})", flush=True)
    d0 = psutil.disk_io_counters()
    t = time.perf_counter()
    e = pc.eigvals_skew(P, a.k)
    dt = time.perf_counter() - t
    d1 = psutil.disk_io_counters()
    peak = getattr(me.memory_info(), "peak_wset", 0)
    tr = ctx.io_observer.last("eigvals_skew") if ctx.io_observer else None
    kern = collections.Counter(tr["kernels"]) if tr else collections.Counter()
    nprod = kern.get("cpu.matvec.bit_closure_block", 0)
    plan = tr["plan"] if tr else None
    v = np.sort(np.abs(np.asarray(e)))[::-1]
    rd = (d1.read_bytes - d0.read_bytes) / 1e9
    wr = (d1.write_bytes - d0.write_bytes) / 1e9
    print(f"TREND n={a.n} k={a.k}: {dt:.1f} s  products {nprod}  product {t_prod:.3f} s  "
          f"products' share {nprod * t_prod / dt:.0%}  device read {rd:.1f} GB written {wr:.1f} GB  "
          f"peak working set {peak / 1e9:.2f} GB  plan {plan}", flush=True)
    print("TREND top pairs:", np.round(v[::2][:10], 4).tolist(), "... last", np.round(v[::2][-3:], 4).tolist(),
          flush=True)

    agree = None
    if a.ref:
        ref = Path(a.ref)
        ref.mkdir(parents=True, exist_ok=True)
        np.save(ref / f"pj_n{a.n}_k{a.k}.npy", v)
        for f in sorted(ref.glob(f"pj_n{a.n}_k*.npy")):
            if f.name == f"pj_n{a.n}_k{a.k}.npy":
                continue
            w = np.load(f)
            m = min(len(w), len(v)) - 2  # the last pair may be cut by k
            if m > 0:
                rel = float(np.max(np.abs(w[:m] - v[:m]) / np.abs(v[:m])))
                agree = rel if agree is None else max(agree, rel)
                print(f"TREND vs {f.stem}: top {m} agree to {rel:.1e} (relative)", flush=True)

    run.add(f"eigvals_skew(pauli_jordan, k={a.k})", dt, group="pj_eig_trend",
            params={"n": a.n, "k": a.k, "d": 2, "seed": a.seed},
            products=nprod, product_s=t_prod, device_read_gb=rd, device_written_gb=wr,
            peak_wset_gb=peak / 1e9, route=plan["route"] if plan else None,
            claim_bytes=plan["claim"] if plan else None, agree_rel=agree)
    run.save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
