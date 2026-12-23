"""Windows: what a FlushViewOfFile of a clean, fully written view costs (audit finding 3c: can the
flush-before-explicit-reads' version shortcut go?).

    python flush_probe.py [size_GiB=8] [directory=.]

Writes SIZE through a mapping, flushes it (timed: the real write), then times three more flushes
of the now clean view, and one after dirtying a single page.
"""

import mmap
import os
import sys
import time

GiB = 1 << 30
size = int(float(sys.argv[1]) * GiB) if len(sys.argv) > 1 else 8 * GiB
where = sys.argv[2] if len(sys.argv) > 2 else "."
path = os.path.join(where, "flush_probe.bin")
with open(path, "wb") as h:
    h.truncate(size)
f = open(path, "r+b")
m = mmap.mmap(f.fileno(), size)
blk = b"\x5a" * (1 << 24)
t = time.perf_counter()
for off in range(0, size, len(blk)):
    m[off : off + len(blk)] = blk
print(f"{size / GiB:.0f} GiB written into the view in {time.perf_counter() - t:.2f} s", flush=True)
t = time.perf_counter()
m.flush()
print(f"first flush (the data): {time.perf_counter() - t:.2f} s", flush=True)
for k in range(3):
    t = time.perf_counter()
    m.flush()
    print(f"flush of the clean view #{k + 1}: {1e3 * (time.perf_counter() - t):.1f} ms", flush=True)
m[size // 2] = 1
t = time.perf_counter()
m.flush()
print(f"flush with one dirty page: {1e3 * (time.perf_counter() - t):.1f} ms", flush=True)
m.close()
f.close()
os.remove(path)
