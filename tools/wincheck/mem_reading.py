"""The engine's memory reading against the OS's, in known states (A50 / A51: one meaning of
available and resident per system).

    python mem_reading.py TREE --dir D

States: idle; 4 GiB of private memory touched; a 4 GiB mapped file written (dirty) and, on
Windows, the working set emptied (its pages go to the modified list, which the engine reads as
system_dirty); the same file flushed; a 4 GiB engine file read (A @ v: file pages resident).
For each, the engine's _memory_pressure() beside psutil's figures. A reading off by more than
the stated margin is a DIFFERS line (to explain); exit 1 only on a wrong value.
"""

import argparse
import ctypes
import mmap
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("tree")
ap.add_argument("--dir", required=True)
a = ap.parse_args()
sys.path.insert(0, os.path.join(os.path.abspath(a.tree), "python"))
import pycauset as pc  # noqa: E402

import numpy as np  # noqa: E402
import psutil  # noqa: E402

nat = pc._native
GiB = 2**30
proc = psutil.Process()
os.makedirs(a.dir, exist_ok=True)
pc.set_backing_dir(a.dir)
problems = []


def trim():
    if sys.platform == "win32":
        k = ctypes.windll.kernel32
        k.SetProcessWorkingSetSize(k.GetCurrentProcess(), ctypes.c_size_t(-1), ctypes.c_size_t(-1))


def show(state):
    time.sleep(1.5)
    r = nat._memory_pressure()
    vm = psutil.virtual_memory()
    mi = proc.memory_info()
    private = getattr(mi, "private", None) or getattr(mi, "uss", None) or mi.rss
    row = {
        k: r[k]
        for k in (
            "level",
            "available",
            "commit_room",
            "floor",
            "system_dirty",
            "process_private",
            "process_file_resident",
            "resident",
            "held_resident",
            "held_dirty",
        )
    }
    print(f"\n[{state}]")
    print("  engine: " + ", ".join(f"{k}={v / GiB:.2f}G" if k != "level" else f"level={v}" for k, v in row.items()))
    print(
        f"  psutil: available={vm.available / GiB:.2f}G total={vm.total / GiB:.2f}G private={private / GiB:.2f}G "
        f"rss={mi.rss / GiB:.2f}G"
    )
    return r, vm, private


def check(cond, what):
    print(f"  {'ok' if cond else 'DIFFERS'}: {what}")
    if not cond:
        problems.append(what)


r0, vm0, p0 = show("idle")
check(abs(r0["available"] - vm0.available) < 0.1 * vm0.total, "available within 10% of RAM of the OS's")
check(abs(r0["process_private"] - p0) < 0.5 * GiB, "process_private within 0.5 GiB of psutil's private")

buf = np.ones(4 * GiB // 8)
r1, vm1, p1 = show("4 GiB private touched")
check(3.5 * GiB < r1["process_private"] - r0["process_private"] < 4.5 * GiB, "process_private grew by ~4 GiB")
check(3.0 * GiB < r0["available"] - r1["available"] < 5.0 * GiB, "available fell by ~4 GiB")
del buf

path = os.path.join(a.dir, "dirty.bin")
with open(path, "wb") as h:
    h.truncate(4 * GiB)
f = open(path, "r+b")
mm = mmap.mmap(f.fileno(), 4 * GiB)
step = 1 << 20
blk = b"\x01" * step
for off in range(0, 4 * GiB, step):
    mm[off : off + step] = blk
r2, _, _ = show("4 GiB mapped file written, not flushed")
trim()
r3, _, _ = show("... working set emptied (Windows: the pages on the modified list)")
check(
    r3["system_dirty"] - r0["system_dirty"] > 2.0 * GiB,
    "system_dirty grew by more than 2 GiB while 4 GiB are unwritten",
)
mm.flush()
mm.close()
f.close()
r4, _, _ = show("... flushed and closed")
check(r4["system_dirty"] - r0["system_dirty"] < 1.0 * GiB, "system_dirty back within 1 GiB after the flush")
os.remove(path)

n = int((4 * GiB / 8) ** 0.5)
A = pc.zeros((n, n), dtype=pc.float64)
pc.save(A + 1, os.path.join(a.dir, "f4.pycauset"))
del A
B = pc.load(os.path.join(a.dir, "f4.pycauset"))
v = pc.vector(np.ones(n))
y = B @ v
r5, vm5, p5 = show("a 4 GiB saved file loaded and read (B @ v)")
if float(y[0]) != n:
    print("  WRONG: B @ v")
    sys.exit(1)
print("  ok: B @ v right")
print(f"  (process_file_resident {r5['process_file_resident'] / GiB:.2f} G for a 4 GiB file read once)")
print(f"\n{len(problems)} readings differ from the expectation (a reading to explain, not a failure): {problems}")
