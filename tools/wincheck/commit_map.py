# (From the memory-creep thread, project file handoff/creep-win/commit_map.py.)
r"""Windows: where a stress seed's "anon" (psutil private bytes = commit charge) sits at the end.

Runs one seed's child exactly as tests/stress/sequences.py does, then, with nothing alive, walks
the address space (VirtualQuery) and prints the committed private memory by region size, plus the
same seed's private bytes when the sequence is run a second time in the same process (a plateau
of kept buffers stays flat; a leak grows again).

    set PYTHONPATH=python
    python commit_map.py 22 --steps 250 --n 2000 --limit 32M --refusals-ok --step-timeout 300 --out D:\wc_work\out\map
"""

import collections
import ctypes
import ctypes.wintypes as wt
import gc
import json
import os
import sys

sys.path.insert(0, os.getcwd())
import pycauset as pc

from tests.stress import sequences as S


class MBI(ctypes.Structure):
    _fields_ = [
        ("BaseAddress", ctypes.c_void_p),
        ("AllocationBase", ctypes.c_void_p),
        ("AllocationProtect", wt.DWORD),
        ("PartitionId", wt.WORD),
        ("RegionSize", ctypes.c_size_t),
        ("State", wt.DWORD),
        ("Protect", wt.DWORD),
        ("Type", wt.DWORD),
    ]


def commit_map():
    k32 = ctypes.windll.kernel32
    k32.VirtualQuery.argtypes = [ctypes.c_void_p, ctypes.POINTER(MBI), ctypes.c_size_t]
    k32.VirtualQuery.restype = ctypes.c_size_t
    by_alloc = collections.Counter()
    kinds = collections.Counter()
    addr, m = 0, MBI()
    while k32.VirtualQuery(ctypes.c_void_p(addr), ctypes.byref(m), ctypes.sizeof(m)):
        if m.State == 0x1000:  # MEM_COMMIT
            t = {0x20000: "private", 0x40000: "mapped", 0x1000000: "image"}.get(m.Type, hex(m.Type))
            kinds[t] += m.RegionSize
            if t == "private" or (t == "mapped" and m.Protect in (0x08, 0x80)):  # copy-on-write counts as commit
                by_alloc[(t, m.AllocationBase or 0)] += m.RegionSize
        addr = (m.BaseAddress or 0) + m.RegionSize
        if addr >= 1 << 47:
            break
    buckets = collections.Counter()
    counts = collections.Counter()
    for (t, _), b in by_alloc.items():
        key = (
            t,
            "<1M"
            if b < 1 << 20
            else "1-8M"
            if b < 8 << 20
            else "8-31M"
            if b < 31 << 20
            else "31-33M (OpenBLAS buffer?)"
            if b <= 33 << 20
            else ">33M",
        )
        buckets[key] += b
        counts[key] += 1
    MiB = 1 << 20
    print("committed by type, MiB:", {k: round(v / MiB, 1) for k, v in kinds.items()})
    for key in sorted(buckets):
        print(f"  {key[0]:8s} {key[1]:28s} {counts[key]:5d} allocations {buckets[key] / MiB:8.1f} MiB")


def private():
    import psutil

    return round(psutil.Process().memory_info().private / (1 << 20), 1)


if __name__ == "__main__":
    argv = ["child"] + sys.argv[1:]
    # the driver's own parser and child; its child is wrapped to run twice and map the memory
    orig = S.child
    runs = []

    def twice(args):
        for i in range(2):
            orig(args)
            final = [json.loads(line) for line in open(os.path.join(args.out, f"{args.seed}.jsonl"))][-1]
            gc.collect()
            runs.append((final.get("base_anon_mib"), final.get("anon_mib"), private()))
            print(
                f"run {i + 1}: base (step 10) {runs[-1][0]} MiB, end {runs[-1][1]} MiB, now {runs[-1][2]} MiB",
                flush=True,
            )
            commit_map()
            pc.set_memory_pool(0)
        return 0

    S.child = twice
    sys.exit(S.main(argv))
