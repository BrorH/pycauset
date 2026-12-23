"""The explicit read / write routes (Windows: unbuffered write-through WriteFile, ReadFile) against
the mapped ones, at a scale past the memory limit: the same bytes, and each route's time.

    python io_routes.py TREE --dir D [--limit-gib 1] [--n64 16000] [--n8 40000]

One child process per (reads, writes) setting: mapped (0, 0), explicit always (2, 2), automatic
(1, 1, the default). Each makes a float64 and an int8 file under set_memory_limit, runs a few
operations past the limit and hashes each result's bytes (read back by row panels). The digests
must agree across the settings (exit 1 otherwise). Times are this runner's.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("tree")
ap.add_argument("--dir", required=True)
ap.add_argument("--limit-gib", type=float, default=1.0)
ap.add_argument("--n64", type=int, default=16000)
ap.add_argument("--n8", type=int, default=40000)
ap.add_argument("--child", help=argparse.SUPPRESS)
a = ap.parse_args()
d = os.path.abspath(a.dir)

if a.child:
    sys.path.insert(0, os.path.join(os.path.abspath(a.tree), "python"))
    import pycauset as pc

    import numpy as np

    reads, writes = (int(x) for x in a.child.split(","))
    nat = pc._native
    nat._set_explicit_reads(reads)
    nat._set_explicit_writes(writes)
    sub = os.path.join(d, f"r{reads}w{writes}")
    os.makedirs(sub, exist_ok=True)
    pc.set_backing_dir(sub)
    pc.set_memory_limit(int(a.limit_gib * 2**30))
    out = {}

    def digest(x):
        h = hashlib.sha256()
        if isinstance(x, pc.MatrixBase):
            rows, cols = x.shape
            step = max(1, (64 << 20) // max(1, cols * 8))
            for r0 in range(0, rows, step):
                h.update(np.ascontiguousarray(pc.to_numpy(x[r0 : r0 + step, :], allow_huge=True)).tobytes())
        else:
            h.update(
                np.ascontiguousarray(
                    pc.to_numpy(x, allow_huge=True) if hasattr(x, "shape") else np.asarray(x)
                ).tobytes()
            )
        return h.hexdigest()[:16]

    def run(name, fn):
        t = time.perf_counter()
        r = fn()
        if isinstance(r, pc.MatrixBase):
            r = pc.materialize(r)
        s = time.perf_counter() - t
        out[name] = {"s": round(s, 2), "digest": digest(r)}
        print(f"  {name:<28} {s:8.2f} s  {out[name]['digest']}", file=sys.stderr, flush=True)
        return r

    for dt, n in (("float64", a.n64), ("int8", a.n8)):
        t = time.perf_counter()
        A = pc.zeros((n, n), dtype=getattr(pc, dt))
        panel = max(1, (128 << 20) // (8 * n))
        cols = np.arange(n, dtype=np.uint64)
        for r0 in range(0, n, panel):
            rows = np.arange(r0, min(n, r0 + panel), dtype=np.uint64)[:, None]
            h = ((rows * np.uint64(n) + cols) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)
            blk = (h.astype(np.float64) / float(1 << 24) - 0.5) if dt == "float64" else (h % 200).astype(np.int16) - 100
            A[r0 : r0 + len(rows), :] = blk.astype(dt)
        out[f"{dt} make"] = {"s": round(time.perf_counter() - t, 2), "digest": digest(A)}
        v = pc.vector(np.arange(n, dtype=np.float64) % 7 - 3)
        run(f"{dt} A + 1", lambda: A + 1)
        run(f"{dt} A.T.copy()", lambda: A.T.copy())
        run(f"{dt} A + A.T", lambda: A + A.T)
        run(f"{dt} A @ v", lambda: A @ v)
        run(f"{dt} sum(A, axis=0)", lambda: pc.sum(A, axis=0))
        run(f"{dt} A[::3] * 2", lambda: A[::3] * 2)
        p = os.path.join(sub, f"{dt}.pycauset")
        run(f"{dt} save", lambda: pc.save(A, p) or 0)
        run(f"{dt} load + sum", lambda: pc.sum(pc.load(p)))
        del A
    print("CHILD " + json.dumps(out), flush=True)
    sys.exit(0)

res = {}
for setting in ("0,0", "2,2", "1,1"):
    print(f"reads,writes = {setting}", flush=True)
    t = time.perf_counter()
    p = subprocess.run(
        [
            sys.executable,
            __file__,
            a.tree,
            "--dir",
            d,
            "--limit-gib",
            str(a.limit_gib),
            "--n64",
            str(a.n64),
            "--n8",
            str(a.n8),
            "--child",
            setting,
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith("CHILD ")), None)
    if p.returncode or not line:
        print(f"  CHILD FAILED: exit {p.returncode}\n{p.stdout[-3000:]}", flush=True)
        res[setting] = None
    else:
        res[setting] = json.loads(line[6:])
    print(f"  ({time.perf_counter() - t:.0f} s)", flush=True)
    import shutil

    shutil.rmtree(os.path.join(d, "r{}w{}".format(*setting.split(","))), ignore_errors=True)

problems = [s for s, r in res.items() if r is None]
ok = [r for r in res.values() if r]
names = list(ok[0]) if ok else []
print(f"\n{'operation':<28} {'mapped s':>9} {'explicit s':>10} {'auto s':>8}  ratio mapped/explicit  bytes")
for name in names:
    ds = {s: r[name]["digest"] for s, r in res.items() if r and name in r}
    same = len(set(ds.values())) == 1
    if not same:
        problems.append(f"{name}: digests differ {ds}")
    t = {s: (r[name]["s"] if r and name in r else float("nan")) for s, r in res.items()}
    ratio = t["0,0"] / t["2,2"] if t.get("2,2") else float("nan")
    print(f"{name:<28} {t['0,0']:9.2f} {t['2,2']:10.2f} {t['1,1']:8.2f}  {ratio:6.2f}x  {'same' if same else 'DIFFER'}")
print(f"\n{len(problems)} problems: {problems}")
sys.exit(1 if problems else 0)
