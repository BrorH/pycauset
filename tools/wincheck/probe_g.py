"""Probe G (PR 626's question, no build): a sparse 4 GiB file on a 1 GiB NTFS volume, mapped, one
byte written per 4 KiB page from the start. Does a write fault (EXCEPTION_IN_PAGE_ERROR,
0xC0000006: the process dies), or does a later flush fail (error 112), and at which offset?

    python probe_g.py DIR            (DIR on the small volume)
The writer runs as a child (a fault kills it); it prints its offset every 16 MiB, flushed.
"""

import ctypes
import mmap
import os
import subprocess
import sys
import time
from ctypes import wintypes

GiB = 1 << 30
if len(sys.argv) > 2 and sys.argv[2] == "--child":
    path = os.path.join(sys.argv[1], "g.bin")
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    k32.DeviceIoControl.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.c_void_p,
    ]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.SetFilePointerEx.argtypes = [wintypes.HANDLE, ctypes.c_longlong, ctypes.c_void_p, wintypes.DWORD]
    k32.SetEndOfFile.argtypes = [wintypes.HANDLE]
    h = k32.CreateFileW(path, 0xC0000000, 7, None, 2, 0, None)
    ret = wintypes.DWORD()
    assert k32.DeviceIoControl(h, 0x900C4, None, 0, None, 0, ctypes.byref(ret), None), ctypes.get_last_error()
    # SetEndOfFile on the sparse file (Python's truncate would write the zeros: the CRT's _chsize)
    assert k32.SetFilePointerEx(h, 4 * GiB, None, 0) and k32.SetEndOfFile(h), ctypes.get_last_error()
    k32.CloseHandle(h)
    with open(path, "r+b") as f:
        print(
            f"sparse 4 GiB file made; volume free {__import__('shutil').disk_usage(sys.argv[1]).free / 2**20:.0f} MiB",
            flush=True,
        )
        m = mmap.mmap(f.fileno(), 4 * GiB)
        t = time.perf_counter()
        for off in range(0, 4 * GiB, 4096):
            m[off] = 1
            if off % (16 << 20) == 0:
                print(f"at {off / 2**20:.0f} MiB ({time.perf_counter() - t:.1f} s)", flush=True)
        print("all pages written", flush=True)
        try:
            t = time.perf_counter()
            m.flush()
            print(f"flush ok ({time.perf_counter() - t:.1f} s)", flush=True)
        except OSError as e:
            print(f"flush FAILED: {e!r} winerror={getattr(e, 'winerror', None)}", flush=True)
        try:
            m.close()
            print("unmapped", flush=True)
        except OSError as e:
            print(f"unmap FAILED: {e!r}", flush=True)
    print(
        f"closed; file size {os.path.getsize(path)}; volume free "
        f"{__import__('shutil').disk_usage(sys.argv[1]).free / 2**20:.0f} MiB",
        flush=True,
    )
    sys.exit(0)

p = subprocess.run([sys.executable, __file__, sys.argv[1], "--child"], capture_output=True, text=True, timeout=1800)
lines = p.stdout.splitlines()
print("\n".join(lines[:3] + (["..."] if len(lines) > 12 else []) + lines[-9:]))
print(p.stderr[-2000:])
code = p.returncode & 0xFFFFFFFF
print(
    f"child exit code {p.returncode} (0x{code:08X}{', EXCEPTION_IN_PAGE_ERROR' if code == 0xC0000006 else ''}"
    f"{', ACCESS_VIOLATION' if code == 0xC0000005 else ''})"
)
