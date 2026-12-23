"""A freeze scenario past the RAM, with a writer beside it (PR 529's owed Windows run).

    python freeze.py TREE --dir D [--fraction 1.2] [--writer-gb 4] [--ops add_t,t_copy]

TREE's python/ is imported. A float64 n x n file of about FRACTION x the RAM is written by panels,
then each op runs (A + A.T, A.T.copy()) while a second process writes a WRITER_GB file over and
over (a dd beside it) and a sampler records every 100 ms: how long a 16 MB allocation plus a touch
of each page takes elsewhere in this process (a stand-in for "the machine still answers"), the
engine's pressure reading (level, available, the modified page list as system_dirty, pending
bytes, the write-behind's pauses). Each result is checked at 2,000 random elements against A
(bit for bit: x + y in float64). One JSON line per op on stdout, prefixed "RESULT ".
"""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time

ap = argparse.ArgumentParser()
ap.add_argument("tree")
ap.add_argument("--dir", required=True)
ap.add_argument("--fraction", type=float, default=1.2)
ap.add_argument("--writer-gb", type=float, default=4.0)
ap.add_argument("--ops", default="add_t,t_copy")
ap.add_argument("--n", type=int, help="the side (default: from --fraction)")
ap.add_argument("--writer", help=argparse.SUPPRESS)  # (internal: be the writer, into this file)
a = ap.parse_args()

if a.writer:  # the dd beside it: 8 MB blocks, buffered, flushed every 256 MB, forever
    blk = os.urandom(8 << 20)
    while True:
        with open(a.writer, "wb") as h:  # noqa: SIM117
            for i in range(int(a.writer_gb * 128)):
                h.write(blk)
                if i % 32 == 31:
                    h.flush()
                    os.fsync(h.fileno())

sys.path.insert(0, os.path.join(os.path.abspath(a.tree), "python"))
import pycauset as pc  # noqa: E402

import numpy as np  # noqa: E402
import psutil  # noqa: E402

nat = pc._native
d = os.path.abspath(a.dir)
os.makedirs(d, exist_ok=True)
pc.set_backing_dir(d)
ram = psutil.virtual_memory().total
free = shutil.disk_usage(d).free
frac = a.fraction
need = lambda f: 2 * f * ram + a.writer_gb * 2**30 + 4 * 2**30  # noqa: E731 (A, a result, the writer, slack)
while need(frac) > free and frac > 0.5:
    frac -= 0.05
n = a.n or int((frac * ram / 8) ** 0.5)
print(
    f"RAM {ram / 2**30:.1f} GiB, {free / 2**30:.0f} GiB free in {d}: n = {n:,} "
    f"({8 * n * n / 2**30:.1f} GiB, {frac:.2f} x RAM{'' if frac == a.fraction else ', smaller for the disk'})",
    flush=True,
)

t = time.perf_counter()
A = pc.zeros((n, n), dtype=pc.float64)
panel = max(1, (256 << 20) // (8 * n))
cols = np.arange(n, dtype=np.uint64)
for r0 in range(0, n, panel):
    rows = np.arange(r0, min(n, r0 + panel), dtype=np.uint64)[:, None]
    h = ((rows * np.uint64(n) + cols) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)
    A[r0 : r0 + len(rows), :] = h.astype(np.float64) / float(1 << 24) - 0.5
print(f"A written in {time.perf_counter() - t:.1f} s", flush=True)


def val(i, j):
    h = ((i * n + j) * 0x9E3779B97F4A7C15 % 2**64) >> 40
    return h / float(1 << 24) - 0.5


OPS = {
    "add_t": ("A + A.T", lambda: A + A.T, lambda i, j: val(i, j) + val(j, i)),
    "t_copy": ("A.T.copy()", lambda: A.T.copy(), lambda i, j: val(j, i)),
    "add_1": ("A + 1", lambda: A + 1, lambda i, j: val(i, j) + 1.0),
}

for key in a.ops.split(","):
    name, fn, want = OPS[key]
    samples, stop = [], threading.Event()

    def sampler():
        while not stop.is_set():
            t0 = time.perf_counter()
            b = bytearray(16 << 20)
            for k in range(0, len(b), 4096):
                b[k] = 1
            lat = time.perf_counter() - t0
            r = nat._memory_pressure()
            samples.append(
                (
                    time.perf_counter(),
                    lat,
                    r["level"],
                    r["available"],
                    r["system_dirty"],
                    r["pending"],
                    r["pauses"],
                    r["process_private"],
                )
            )
            del b
            stop.wait(0.1)

    wfile = os.path.join(d, "writer.bin")
    w = subprocess.Popen(
        [sys.executable, __file__, a.tree, "--dir", d, "--writer", wfile, "--writer-gb", str(a.writer_gb)]
    )
    time.sleep(3)
    nat._reset_write_behind_stats()
    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    t0 = time.perf_counter()
    C = pc.materialize(fn())
    secs = time.perf_counter() - t0
    stop.set()
    th.join()
    w.kill()
    w.wait()
    rng = random.Random(7)
    wrong = []
    for _ in range(2000):
        i, j = rng.randrange(n), rng.randrange(n)
        got, exp = C[i, j], want(i, j)
        if got != exp:
            wrong.append((i, j, got, exp))
    lats = sorted(s[1] for s in samples)
    high = sum(1 for s in samples if s[2] >= 2) * 0.1
    res = {
        "op": name,
        "n": n,
        "seconds": round(secs, 2),
        "samples": len(samples),
        "alloc16MB_ms_max": round(1e3 * lats[-1], 1) if lats else None,
        "alloc16MB_ms_p99": round(1e3 * lats[int(0.99 * (len(lats) - 1))], 1) if lats else None,
        "level_high_s_total": round(high, 1),
        "available_GiB_min": round(min(s[3] for s in samples) / 2**30, 2) if samples else None,
        "system_dirty_GiB_max": round(max(s[4] for s in samples) / 2**30, 2) if samples else None,
        "pending_GiB_max": round(max(s[5] for s in samples) / 2**30, 2) if samples else None,
        "pauses": samples[-1][6] if samples else None,
        "private_GiB_max": round(max(s[7] for s in samples) / 2**30, 2) if samples else None,
        "checked": 2000,
        "wrong": len(wrong),
        "wrong_first": wrong[:5],
    }
    print("RESULT " + json.dumps(res), flush=True)
    del C
    try:
        os.remove(wfile)
    except OSError:
        pass
