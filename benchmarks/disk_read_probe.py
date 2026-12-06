"""How fast the disk delivers a large file to explicit reads, by stream count and block size.

    python benchmarks/disk_read_probe.py FILE [--gb 6] [--streams 1 4 8 20 64] [--mb 1 4 16]

Reads FILE (read-only; it is never written) with unbuffered reads (Windows FILE_FLAG_NO_BUFFERING,
Linux O_DIRECT): each of S threads reads its own contiguous range of the file front to back with
synchronous reads of B MB, the shape of the out-of-core kernels' row ranges (each range one
stream). Unbuffered reads bypass the system's file cache, so every configuration reads from the
disk itself; each one reads a different region of the file (regions vary by ~30% on one drive:
compare configurations on the same region with --same-region). Prints GB/s per configuration.

The measurement behind the explicit-read path (documentation/internals/Out of Core.md): reads
through the memory mapping stop at ~2.0 GB/s on the maintainer's NVMe, which delivers 3.45 GB/s
to unbuffered reads of 4-16 MB with several in flight.
"""
from __future__ import annotations

import argparse
import ctypes
import os
import sys
import threading
import time


def _open_unbuffered(path: str):
    if os.name == "nt":
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateFileW.restype = wintypes.HANDLE
        k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                    wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        GENERIC_READ, SHARE_ALL, OPEN_EXISTING = 0x80000000, 0x7, 3
        NO_BUFFERING, SEQUENTIAL = 0x20000000, 0x08000000
        h = k32.CreateFileW(path, GENERIC_READ, SHARE_ALL, None, OPEN_EXISTING, NO_BUFFERING | SEQUENTIAL, None)
        if h is None or h == wintypes.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        return ("nt", k32, h)
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECT", 0))
    return ("posix", None, fd)


def _alloc_aligned(nbytes: int):
    if os.name == "nt":
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.VirtualAlloc.restype = ctypes.c_void_p
        k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
        p = k32.VirtualAlloc(None, nbytes, 0x3000, 0x04)  # MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE
        if not p:
            raise MemoryError("VirtualAlloc")
        return p
    import mmap

    m = mmap.mmap(-1, nbytes)  # page-aligned anonymous memory
    return ctypes.addressof(ctypes.c_char.from_buffer(m)), m


def _reader(path: str, start: int, end: int, block: int, done: list, idx: int) -> None:
    kind, k32, h = _open_unbuffered(path)
    buf = _alloc_aligned(block)
    total = 0
    if kind == "nt":
        from ctypes import wintypes

        class OVERLAPPED(ctypes.Structure):
            _fields_ = [("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p),
                        ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD), ("hEvent", wintypes.HANDLE)]

        k32.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
                                 ctypes.POINTER(OVERLAPPED)]
        got = wintypes.DWORD(0)
        off = start
        while off < end:
            ov = OVERLAPPED(0, 0, off & 0xFFFFFFFF, off >> 32, None)  # positioned read on a synchronous handle
            if not k32.ReadFile(h, buf, block, ctypes.byref(got), ctypes.byref(ov)) or got.value == 0:
                break
            total += got.value
            off += block
        k32.CloseHandle(h)
    else:
        p, keep = buf
        view = (ctypes.c_char * block).from_address(p)
        off = start
        while off < end:
            n = os.preadv(h, [memoryview(view)], off)
            if n <= 0:
                break
            total += n
            off += block
        os.close(h)
    done[idx] = total


def run(path: str, streams: int, block_mb: int, region_start: int, region_bytes: int) -> float:
    block = block_mb << 20
    per = (region_bytes // streams) // block * block
    done = [0] * streams
    threads = [threading.Thread(target=_reader, args=(path, region_start + s * per, region_start + (s + 1) * per,
                                                      block, done, s)) for s in range(streams)]
    t = time.perf_counter()
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    dt = time.perf_counter() - t
    return sum(done) / dt / 1e9


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--gb", type=float, default=6.0, help="bytes read per configuration")
    ap.add_argument("--streams", type=int, nargs="*", default=[1, 4, 8, 20, 64])
    ap.add_argument("--mb", type=int, nargs="*", default=[1, 4, 16])
    ap.add_argument("--same-region", action="store_true", help="every configuration reads the same region")
    args = ap.parse_args()
    size = os.path.getsize(args.file)
    region = int(args.gb * 1e9) // (64 << 20) * (64 << 20)
    configs = [(s, b) for b in args.mb for s in args.streams]
    if not args.same_region and region * len(configs) > size:
        sys.exit(f"{args.file} holds {size / 1e9:.1f} GB: too small for {len(configs)} regions of {args.gb} GB")
    print(f"{args.file}: {size / 1e9:.1f} GB; {args.gb} GB per configuration, unbuffered")
    print(f"{'streams':>8} {'block MB':>9} {'GB/s':>7}")
    for k, (s, b) in enumerate(configs):
        start = 0 if args.same_region else k * region
        print(f"{s:>8} {b:>9} {run(args.file, s, b, start, region):7.2f}", flush=True)


if __name__ == "__main__":
    main()
