"""The dense LAPACK routes' claims against what they use, recorded in the database.

    python benchmarks/lapack_claims.py [--n 3000] [--repeat 3]

Each case runs in a fresh process with no limit: the call's time, its peak anonymous memory above
the process before it (sampled every 2 ms), and its lapack plan's claim (catalog 810: a claim below
the peak let a bool pinv of 3,000 past a 400 MB container's room). `extra_info` carries both, in MB.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

OPS = ["svd", "svdvals", "qr", "eig", "eigvals", "eigh", "eigvalsh", "expm", "lstsq", "pinv"]


def child(op: str, dt: str, n: int, repeat: int) -> None:
    import threading

    import pycauset as pc

    import numpy as np

    nat = pc._native

    def anon():
        for line in open("/proc/self/status"):
            if line.startswith("RssAnon"):
                return int(line.split()[1]) / 1024

    rng = np.random.default_rng(1)
    x = rng.integers(0, 2, (n, n)).astype(bool) if dt == "bool" else rng.standard_normal((n, n))
    if op in ("eigh", "eigvalsh"):
        x = x + x.T
    A = pc.matrix(x)
    del x
    f = {"svd": lambda: pc.svd(A), "svdvals": lambda: pc.svd(A, compute_uv=False), "qr": lambda: pc.qr(A),
         "eig": lambda: pc.eig(A), "eigvals": lambda: pc.eigvals(A), "eigh": lambda: pc.eigh(A),
         "eigvalsh": lambda: pc.eigvalsh(A), "expm": lambda: pc.expm(A * (1.0 / n)),
         "lstsq": lambda: pc.lstsq(A, A[:, :3]), "pinv": lambda: pc.pinv(A)}[op]
    samples, peaks, claims = [], [], []
    for _ in range(repeat):
        pk, st = [0.0], [False]

        def sample():
            while not st[0]:
                pk[0] = max(pk[0], anon())
                time.sleep(0.002)

        before = anon()
        th = threading.Thread(target=sample, daemon=True)
        th.start()
        nat._debug_kernel_log_start()
        t0 = time.perf_counter()
        res = f()
        for y in res if isinstance(res, tuple) else (res,):
            if hasattr(y, "backing_file"):
                pc.materialize(y)
        samples.append(time.perf_counter() - t0)
        st[0] = True
        th.join()
        log = nat._debug_kernel_log_stop()
        plans = [e for e in log if e.startswith("plan:") and "lapack" in e]
        claims.append(max([int(e.split("claim ")[1].split(";")[0]) for e in plans] or [0]) / 2**20)
        peaks.append(pk[0] - before)
        del res
    print(json.dumps({"samples": samples, "peak_mb": max(peaks), "claim_mb": max(claims)}), flush=True)


def main() -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    from benchdb import Run, add_arguments

    ap = argparse.ArgumentParser()
    ap.add_argument("--ops", nargs="*", default=OPS, choices=OPS)
    ap.add_argument("--dtypes", nargs="*", default=["float64", "bool"])
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--child", nargs=2, help=argparse.SUPPRESS)
    args, _ = ap.parse_known_args()
    if args.child:
        child(args.child[0], args.child[1], args.n, args.repeat)
        return
    add_arguments(ap)
    args = ap.parse_args()
    rec = Run("lapack_claims", args, settings={"repeat": args.repeat, "n": args.n})
    for op in args.ops:
        for dt in args.dtypes:
            out = subprocess.run([sys.executable, "-W", "ignore", __file__, "--child", op, dt, "--n", str(args.n),
                                  "--repeat", str(args.repeat)], stdout=subprocess.PIPE, text=True, check=True).stdout
            got = json.loads(out.strip().splitlines()[-1])
            params = {"op": op, "dtype": dt, "n": args.n}
            rec.add(f"{op} {dt}", got["samples"], group="lapack_claims", params=params,
                    peak_mb=round(got["peak_mb"], 1), claim_mb=round(got["claim_mb"], 1))
            print(json.dumps({**params, "s": round(min(got["samples"]), 3), "peak_mb": round(got["peak_mb"]),
                              "claim_mb": round(got["claim_mb"])}), flush=True)
    rec.save()


if __name__ == "__main__":
    main()
