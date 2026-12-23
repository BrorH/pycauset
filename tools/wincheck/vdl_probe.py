"""Windows only: does a write past a file's valid data length make NTFS write zeros below it?

PyCauset sizes every new backing file with SetEndOfFile (MemoryMapper.cpp, Windows open_file) and
never calls SetFileValidData. If NTFS zero-fills [valid data length, write offset) on the first
write past it, a mapped result whose high pages reach the disk first (the modified page writer,
a write-behind slice, a spilled stripe) costs up to twice its size in disk writes, synchronously.
Linux's fallocate leaves unwritten extents and has no such cost.

Each case makes a file of SIZE bytes, writes 4 KiB at its end, flushes, and times it:
  A  plain (non-sparse), write through a mapping + FlushViewOfFile   (the mapped route)
  B  plain, unbuffered write-through WriteFile at the end            (an out-of-order explicit stripe)
  C  FSCTL_SET_SPARSE *after* SetEndOfFile, then B                  (RangeWriter's make_room order)
  D  FSCTL_SET_SPARSE *before* SetEndOfFile, then B                 (a file made sparse at creation)
Zero fill shows as A/B/C taking about SIZE / disk-write-speed seconds and D ~0.

Run:  python vdl_probe.py [size_GiB=4] [directory=.]
"""

import ctypes
import mmap
import os
import sys
import time
from ctypes import wintypes

GiB = 1 << 30
size = int(float(sys.argv[1]) * GiB) if len(sys.argv) > 1 else 4 * GiB
where = sys.argv[2] if len(sys.argv) > 2 else "."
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
k32.SetFilePointerEx.argtypes = [wintypes.HANDLE, ctypes.c_longlong, ctypes.c_void_p, wintypes.DWORD]
k32.SetEndOfFile.argtypes = [wintypes.HANDLE]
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
k32.WriteFile.argtypes = [
    wintypes.HANDLE,
    ctypes.c_void_p,
    wintypes.DWORD,
    ctypes.POINTER(wintypes.DWORD),
    ctypes.c_void_p,
]
k32.CloseHandle.argtypes = [wintypes.HANDLE]
k32.VirtualAlloc.restype = ctypes.c_void_p
k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]

GENERIC_RW, SHARE_ALL, CREATE_ALWAYS = 0xC0000000, 7, 2
NO_BUFFERING, WRITE_THROUGH = 0x20000000, 0x80000000
FSCTL_SET_SPARSE = 0x900C4


class OVERLAPPED(ctypes.Structure):
    _fields_ = [
        ("Internal", ctypes.c_size_t),
        ("InternalHigh", ctypes.c_size_t),
        ("Offset", wintypes.DWORD),
        ("OffsetHigh", wintypes.DWORD),
        ("hEvent", wintypes.HANDLE),
    ]


def check(ok, what):
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error(), what)


def make(path, flags=0, sparse_before=False, sparse_after=False):
    h = k32.CreateFileW(path, GENERIC_RW, SHARE_ALL, None, CREATE_ALWAYS, flags, None)
    check(h not in (None, wintypes.HANDLE(-1).value), "CreateFileW")
    ret = wintypes.DWORD()
    if sparse_before:
        check(k32.DeviceIoControl(h, FSCTL_SET_SPARSE, None, 0, None, 0, ctypes.byref(ret), None), "SET_SPARSE")
    check(k32.SetFilePointerEx(h, size, None, 0), "SetFilePointerEx")
    check(k32.SetEndOfFile(h), "SetEndOfFile")
    if sparse_after:
        check(k32.DeviceIoControl(h, FSCTL_SET_SPARSE, None, 0, None, 0, ctypes.byref(ret), None), "SET_SPARSE")
    return h


def direct_write_at_end(h):
    buf = k32.VirtualAlloc(None, 4096, 0x3000, 4)  # page-aligned
    ctypes.memset(buf, 1, 4096)
    ov = OVERLAPPED()
    off = size - 4096
    ov.Offset, ov.OffsetHigh = off & 0xFFFFFFFF, off >> 32
    done = wintypes.DWORD()
    check(k32.WriteFile(h, buf, 4096, ctypes.byref(done), ctypes.byref(ov)), "WriteFile")


def case(name, fn):
    path = os.path.join(where, f"vdl_probe_{name}.bin")
    t = time.perf_counter()
    fn(path)
    dt = time.perf_counter() - t
    os.remove(path)
    print(f"{name}: {dt:7.2f} s  ({size / GiB:.1f} GiB file; zero fill would be ~{size / GiB:.1f} GiB written)")


def a(path):
    h = make(path)
    k32.CloseHandle(h)
    with open(path, "r+b") as f, mmap.mmap(f.fileno(), size) as m:
        m[size - 1] = 1
        m.flush()  # FlushViewOfFile
        os.fsync(f.fileno())


def b(path, **kw):
    h = make(path, NO_BUFFERING | WRITE_THROUGH, **kw)
    try:
        direct_write_at_end(h)
    finally:
        k32.CloseHandle(h)


case("A_mapped", a)
case("B_direct", b)
case("C_sparse_after_size", lambda p: b(p, sparse_after=True))
case("D_sparse_at_creation", lambda p: b(p, sparse_before=True))
