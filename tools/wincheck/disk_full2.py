"""PR 626 (second form): results on a small NTFS volume while another program takes its room.

    python disk_full2.py TREE VOL SCENARIO [--n 13700]

SCENARIO:
  explicit  B = A + 1.5 (A int8 n x n in a file on VOL, B float64 about 1.4 GiB at 13,700) with the
            explicit write route forced and a memory limit that puts B in a file; once B's file is open,
            a second program fills VOL to ENOSPC. Wanted: B is right, or an OSError/MemoryError is
            raised; never a crash; and no file of B left on VOL after. (The filler starts once B has taken
            32 MiB of VOL: a temporary's name is deleted at open on Windows, so it is never listed.)
  spill     the same with B = A.T * 1.5 (a transposed producer: stripes out of file order).
Each prints the outcome, the child's exit code (0xC0000006 = in-page error) and what is left on VOL.
"""

import os
import shutil
import subprocess
import sys
import threading
import time

TREE, VOL = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
SCEN = sys.argv[3]
n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 13700


def code(c):
    c &= 0xFFFFFFFF
    name = {0xC0000006: " EXCEPTION_IN_PAGE_ERROR", 0xC0000005: " ACCESS_VIOLATION"}.get(c, "")
    return f"{c} (0x{c:08X}{name})"


def free():
    return f"{shutil.disk_usage(VOL).free / 2**20:.0f} MiB free"


if "--child" in sys.argv:
    sys.path.insert(0, os.path.join(TREE, "python"))
    import pycauset as pc

    import numpy as np

    nat = pc._native
    pc.set_backing_dir(VOL)
    A = pc.zeros((n, n), dtype=pc.int8, storage="disk")
    panel = max(1, (64 << 20) // n)
    cols = np.arange(n, dtype=np.uint64)
    total = 0
    for r0 in range(0, n, panel):
        rows = np.arange(r0, min(n, r0 + panel), dtype=np.uint64)[:, None]
        v = ((((rows * np.uint64(n) + cols) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)) % np.uint64(100)).astype(
            np.int8
        )
        A[r0 : r0 + len(rows), :] = v
        total += int(v.sum(dtype=np.int64))
    nat._write_behind_flush_now()
    nat._set_explicit_writes(2)
    pc.set_memory_limit(512 << 20)
    print(f"READY A {n * n / 2**20:.0f} MiB on the volume; {free()}", flush=True)
    sys.stdin.readline()
    t = time.perf_counter()
    try:
        B = pc.materialize(A + 1.5 if SCEN == "explicit" else A.T * 1.5)
        print(f"B made in {time.perf_counter() - t:.1f} s; {free()}", flush=True)
        want = total + 1.5 * n * n if SCEN == "explicit" else 1.5 * total
        got = float(pc.sum(B))
        print(f"B {'RIGHT' if got == want else 'WRONG'}: sum {got:.1f} want {want:.1f}", flush=True)
        del B
    except Exception as e:  # noqa: BLE001
        print(f"RAISED {type(e).__name__} after {time.perf_counter() - t:.1f} s: {str(e)[:500]}", flush=True)
    import gc

    gc.collect()
    time.sleep(2)
    print(f"files on the volume now (A's apart): {sorted(os.listdir(VOL))}", flush=True)
    del A
    sys.exit(0)

p = subprocess.Popen(
    [sys.executable, __file__, TREE, VOL, SCEN, "--n", str(n), "--child"],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)
print(f"== {SCEN}: {p.stdout.readline().strip()}", flush=True)
stop, filled = threading.Event(), [0, None]


before = set(os.listdir(VOL))


def filler():  # starts once B takes room on the volume (a temporary's name is not listed), then takes the rest
    t0, free0 = time.time(), shutil.disk_usage(VOL).free
    while not stop.is_set() and free0 - shutil.disk_usage(VOL).free < (32 << 20) and time.time() - t0 < 120:
        time.sleep(0.005)
    filled.append(f"{time.time() - t0:.2f} s after the start, {(free0 - shutil.disk_usage(VOL).free) >> 20} MiB taken")
    blk = os.urandom(4 << 20)
    try:
        with open(os.path.join(VOL, "fill.bin"), "wb") as h:
            while not stop.is_set():
                h.write(blk)
                h.flush()
                filled[0] += len(blk)
    except OSError as e:
        filled[1] = e
    try:
        with open(os.path.join(VOL, "fill2.bin"), "wb") as h:
            while not stop.is_set():
                h.write(blk[:65536])
                h.flush()
                filled[0] += 65536
    except OSError as e:
        filled[1] = e


th = threading.Thread(target=filler)
th.start()
p.stdin.write("go\n")
p.stdin.flush()
try:
    out, _ = p.communicate(timeout=900)
except subprocess.TimeoutExpired:
    p.kill()
    out, _ = p.communicate()
    out += "\n(TIMED OUT after 900 s: killed)"
stop.set()
th.join()
print(
    f"  a second program filled {filled[0] / 2**20:.0f} MiB"
    f" from {filled[2] if len(filled) > 2 else '?'} ({filled[1]!r})",
    flush=True,
)
print("  child: " + out.strip().replace("\n", "\n  child: "), flush=True)
print(f"  child exit code {code(p.returncode)}", flush=True)
for f in ("fill.bin", "fill2.bin"):
    try:
        os.remove(os.path.join(VOL, f))
    except OSError:
        pass
print(f"  left on the volume after the child exited: {sorted(os.listdir(VOL))}; {free()}", flush=True)
