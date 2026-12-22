"""How fast the disk delivers a large file to explicit reads, by stream count and block size.

    python benchmarks/disk_read_probe.py FILE [--gb 6] [--streams 1 4 8 20 64] [--mb 1 4 16]
        [--mode own|shared] [--cached] [--work-ms 0]

Reads FILE (read-only; it is never written) with unbuffered reads (Windows FILE_FLAG_NO_BUFFERING,
Linux O_DIRECT): each of S threads reads its own contiguous range of the file front to back with
synchronous reads of B MB, the shape of the out-of-core kernels' row ranges (each range one
stream). Unbuffered reads bypass the system's file cache, so every configuration reads from the
disk itself; each one reads a different region of the file (regions vary by ~30% on one drive:
compare configurations on the same region with --same-region). Prints GB/s per configuration.
--mode own: each thread opens its own handle (synchronous reads); --mode shared (Windows): one
handle opened for overlapped I/O, every thread's read in flight at once (a synchronous handle
serializes its reads). --cached: through the system's file cache (no FILE_FLAG_NO_BUFFERING; a
region read before may come from memory). --work-ms: each thread sleeps that long after each
read, standing in for a kernel's compute on the block.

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

from benchdb import Run, add_arguments


def _open_unbuffered(path: str, overlapped: bool = False, cached: bool = False):
    if os.name == "nt":
        from ctypes import wintypes

        k32 = _kernel32()
        GENERIC_READ, SHARE_ALL, OPEN_EXISTING = 0x80000000, 0x7, 3
        NO_BUFFERING, SEQUENTIAL = 0x20000000, 0x08000000
        flags = (0 if cached else NO_BUFFERING) | (0x40000000 if overlapped else SEQUENTIAL)  # FILE_FLAG_OVERLAPPED
        h = k32.CreateFileW(path, GENERIC_READ, SHARE_ALL, None, OPEN_EXISTING, flags, None)
        if h is None or h == wintypes.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        return ("nt", k32, h)
    fd = os.open(path, os.O_RDONLY | (0 if cached else getattr(os, "O_DIRECT", 0)))
    return ("posix", None, fd)


_K32 = None
_OVERLAPPED = None


def _kernel32():
    """kernel32 with ReadFile / GetOverlappedResult / CreateEventW typed once (one OVERLAPPED type for
    every thread: ctypes checks argument types by class)."""
    global _K32, _OVERLAPPED
    if _K32 is None:
        from ctypes import wintypes

        class OVERLAPPED(ctypes.Structure):
            _fields_ = [("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p),
                        ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD), ("hEvent", wintypes.HANDLE)]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
                                 ctypes.POINTER(OVERLAPPED)]
        k32.GetOverlappedResult.argtypes = [wintypes.HANDLE, ctypes.POINTER(OVERLAPPED), ctypes.POINTER(wintypes.DWORD),
                                            wintypes.BOOL]
        k32.CreateEventW.restype = wintypes.HANDLE
        k32.CreateFileW.restype = wintypes.HANDLE
        k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                    wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        _OVERLAPPED, _K32 = OVERLAPPED, k32
    return _K32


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


def _reader(path: str, start: int, end: int, block: int, done: list, idx: int, shared=None, cached: bool = False,
            work_ms: float = 0.0) -> None:
    kind, k32, h = shared if shared is not None else _open_unbuffered(path, cached=cached)
    buf = _alloc_aligned(block)
    total = 0
    if kind == "nt":
        from ctypes import wintypes

        k32 = _kernel32()
        OVERLAPPED = _OVERLAPPED
        event = k32.CreateEventW(None, True, False, None) if shared is not None else None
        got = wintypes.DWORD(0)
        off = start
        while off < end:
            ov = OVERLAPPED(0, 0, off & 0xFFFFFFFF, off >> 32, event)  # positioned read
            ok = k32.ReadFile(h, buf, block, ctypes.byref(got), ctypes.byref(ov))
            if not ok:  # 997: ERROR_IO_PENDING (an overlapped handle); wait for it
                if ctypes.get_last_error() != 997:
                    break
                if not k32.GetOverlappedResult(h, ctypes.byref(ov), ctypes.byref(got), True):
                    break
            elif shared is not None:
                k32.GetOverlappedResult(h, ctypes.byref(ov), ctypes.byref(got), True)
            if got.value == 0:
                break
            total += got.value
            off += block
            if work_ms:
                time.sleep(work_ms / 1000)
        if event:
            k32.CloseHandle(event)
        if shared is None:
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
            if work_ms:
                time.sleep(work_ms / 1000)
        if shared is None:
            os.close(h)
    done[idx] = total


def _cpu_seconds() -> float:
    """This process's CPU time (user + kernel: a cached read's copy and page handling count)."""
    t = os.times()
    return t.user + t.system


def _machine_busy() -> tuple[float, float]:
    """(busy, total) CPU time of the whole machine so far (Windows GetSystemTimes; the file cache's
    work runs in system threads, outside this process). (0, 0) elsewhere."""
    if os.name != "nt":
        return 0.0, 0.0
    from ctypes import wintypes

    idle, kernel, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
    ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
    v = [(t.dwHighDateTime << 32 | t.dwLowDateTime) / 1e7 for t in (idle, kernel, user)]
    return v[1] + v[2] - v[0], v[1] + v[2]  # kernel time includes idle


def run(path: str, streams: int, block_mb: int, region_start: int, region_bytes: int, mode: str = "own",
        cached: bool = False, work_ms: float = 0.0) -> float:
    block = block_mb << 20
    per = (region_bytes // streams) // block * block
    done = [0] * streams
    shared = _open_unbuffered(path, overlapped=True, cached=cached) if mode == "shared" and os.name == "nt" else None
    threads = [threading.Thread(target=_reader, args=(path, region_start + s * per, region_start + (s + 1) * per,
                                                      block, done, s, shared, cached, work_ms)) for s in range(streams)]
    cpu0, m0 = _cpu_seconds(), _machine_busy()
    t = time.perf_counter()
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    dt = time.perf_counter() - t
    cpu = _cpu_seconds() - cpu0
    m1 = _machine_busy()
    run.machine = (m1[0] - m0[0]) / (m1[1] - m0[1]) if m1[1] > m0[1] else float("nan")
    if shared is not None:
        shared[1].CloseHandle(shared[2])
    run.cpu_per_gb = cpu / (sum(done) / 1e9) if sum(done) else float("nan")
    return sum(done) / dt / 1e9


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--gb", type=float, default=6.0, help="bytes read per configuration")
    ap.add_argument("--streams", type=int, nargs="*", default=[1, 4, 8, 20, 64])
    ap.add_argument("--mb", type=int, nargs="*", default=[1, 4, 16])
    ap.add_argument("--same-region", action="store_true", help="every configuration reads the same region")
    ap.add_argument("--mode", choices=["own", "shared"], default="own")
    ap.add_argument("--cached", action="store_true")
    ap.add_argument("--work-ms", type=float, default=0.0)
    ap.add_argument("--offset-gb", type=float, default=0.0, help="start of the first region")
    add_arguments(ap)
    args = ap.parse_args()
    rec = Run("disk_read_probe", args, settings={"gb": args.gb, "mode": args.mode, "cached": args.cached,
                                                 "work_ms": args.work_ms, "same_region": args.same_region})
    size = os.path.getsize(args.file)
    region = int(args.gb * 1e9) // (64 << 20) * (64 << 20)
    configs = [(s, b) for b in args.mb for s in args.streams]
    if not args.same_region and int(args.offset_gb * 1e9) + region * len(configs) > size:
        sys.exit(f"{args.file} holds {size / 1e9:.1f} GB: too small for {len(configs)} regions of {args.gb} GB")
    base = int(args.offset_gb * 1e9) // (64 << 20) * (64 << 20)
    route = "cached" if args.cached else "unbuffered"
    print(f"{args.file}: {size / 1e9:.1f} GB; {args.gb} GB per configuration, {route}, {args.mode} handle, "
          f"work {args.work_ms} ms per read")
    print(f"{'streams':>8} {'block MB':>9} {'GB/s':>7} {'CPU s/GB':>9} {'machine %':>9}")
    for k, (s, b) in enumerate(configs):
        start = base + (0 if args.same_region else k * region)
        gbs = run(args.file, s, b, start, region, args.mode, args.cached, args.work_ms)
        print(f"{s:>8} {b:>9} {gbs:7.2f} {run.cpu_per_gb:9.3f} {100 * run.machine:9.1f}", flush=True)
        rec.add("read", gbs, group="disk", params={"streams": s, "block_mb": b}, unit="GB/s", better="higher",
                cpu_s_per_gb=run.cpu_per_gb, machine_busy=run.machine, file_gb=round(size / 1e9, 1))
    rec.save()


if __name__ == "__main__":
    main()
