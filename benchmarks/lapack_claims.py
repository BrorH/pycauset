"""The dense LAPACK routes' claims against what they use, recorded in the database.

    python benchmarks/lapack_claims.py [--n 3000] [--repeat 3]
    python benchmarks/lapack_claims.py --containers 400 450 500 550 600 [--ops svd pinv]   # as root

Each case runs in a fresh process with no limit: the call's time, its peak anonymous memory above
the process before it (sampled every 2 ms), and its lapack plan's claim (catalog 810: a claim below
the peak let a bool pinv of 3,000 past a 400 MB container's room). `extra_info` carries both, in MB.
With --containers, each case runs once in a fresh memory cgroup of each size instead (container.py's
`cgroup`), and `extra_info` carries its outcome: ran, refused (a MemoryError) or killed (OOM).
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
        try:
            res = f()
        except MemoryError:
            st[0] = True
            print(json.dumps({"samples": [time.perf_counter() - t0], "outcome": "refused"}), flush=True)
            return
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
    print(json.dumps({"samples": samples, "peak_mb": max(peaks), "claim_mb": max(claims), "outcome": "ran"}),
          flush=True)


def main() -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    from benchdb import Run, add_arguments

    ap = argparse.ArgumentParser()
    ap.add_argument("--ops", nargs="*", default=OPS, choices=OPS)
    ap.add_argument("--dtypes", nargs="*", default=["float64", "bool"])
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--containers", nargs="*", type=int, default=[], help="cgroup sizes in MB (repeat 1)")
    ap.add_argument("--child", nargs=2, help=argparse.SUPPRESS)
    args, _ = ap.parse_known_args()
    if args.child:
        child(args.child[0], args.child[1], args.n, args.repeat)
        return
    add_arguments(ap)
    args = ap.parse_args()
    rec = Run("lapack_claims", args, settings={"repeat": args.repeat, "n": args.n, "containers": args.containers})
    if args.containers:
        containers(rec, args)
        rec.save()
        return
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


def containers(rec, args) -> None:
    import os

    from container import cgroup

    for mb in args.containers:
        for op in args.ops:
            for dt in args.dtypes:
                d, procs = cgroup(f"pycauset-lapack-{op}-{dt}-{mb}", mb << 20)
                p = subprocess.Popen([sys.executable, "-W", "ignore", __file__, "--child", op, dt, "--n", str(args.n),
                                      "--repeat", "1"], stdout=subprocess.PIPE, text=True,
                                     preexec_fn=lambda d=d, procs=procs: (d / procs).write_text(str(os.getpid())))
                lines = p.communicate()[0].strip().splitlines()
                got = json.loads(lines[-1]) if p.returncode == 0 and lines else {"samples": [0.0], "outcome": "killed"}
                params = {"op": op, "dtype": dt, "n": args.n, "container_mb": mb}
                rec.add(f"{op} {dt} in {mb} MB", got["samples"], group="lapack_containers", params=params,
                        outcome=got["outcome"])
                print(json.dumps({**params, "outcome": got["outcome"], "s": round(got["samples"][0], 2)}), flush=True)
                try:
                    d.rmdir()
                except OSError:
                    pass


if __name__ == "__main__":
    main()
