"""Does a written, mapped temporary give its disk space back on Windows, and when? (ctypes, no build)

    python disk_leak.py DIR GIB [case ...]

Each case runs in a child process that makes one file of GIB GiB in DIR the engine's way
(CreateFileW with every share mode, SetEndOfFile, a read/write section and view, every page
written) and then ends one of three ways: `close` (unmap and close every handle, then exit),
`exit` (os._exit with everything still open: the OS closes it) or `kill` (TerminateProcess from
the parent while the child sleeps). The parent reads the volume's free space before, once the
child has written, right after the child is gone, and every 2 s for up to WAIT s, and says when
(if ever) the space came back. If it did not, it fills the memory (a balloon, to push the file's
cached pages out of the standby list) and reads again.

Case names: <delete>-<write>-<end>, e.g. posix-map-kill.
  delete: posix (the engine's temporaries: POSIX delete right after the open), named (no delete:
          the name stays and the parent removes it after the child is gone), doc (DELETE_ON_CLOSE),
          disp (the classic delete disposition, FileDispositionInfo, right after the open),
          latedisp (the same, once the file is mapped and written)
  write:  smap / smapflush / swritefile: the same on a sparse file
          map (pages dirtied through the view), mapflush (the same, then FlushViewOfFile),
          writefile (WriteFile in 8 MiB blocks, no mapping),
          mapwb (map, with the engine's write-behind: each 256 MiB slice flushed then trimmed),
          mapwbr (the same, with an unbuffered read handle reading each slice back)
  end:    close, exit, kill, full (GIB past the volume's room: the child dies of an in-page error), trunc (unmap, close the section, SetEndOfFile(0), close),
          trunc2 (unmap, SetEndOfFile(0) with the section handle open, close)
"""
import ctypes
import json
import os
import subprocess
import sys
import time
from ctypes import wintypes

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.CreateFileW.restype = wintypes.HANDLE
k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                            wintypes.DWORD, wintypes.HANDLE]
k32.ReOpenFile.restype = wintypes.HANDLE
k32.ReOpenFile.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD]
k32.SetFileInformationByHandle.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
k32.SetFilePointerEx.argtypes = [wintypes.HANDLE, ctypes.c_longlong, ctypes.c_void_p, wintypes.DWORD]
k32.SetEndOfFile.argtypes = [wintypes.HANDLE]
k32.CreateFileMappingW.restype = wintypes.HANDLE
k32.CreateFileMappingW.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                                   wintypes.LPCWSTR]
k32.MapViewOfFile.restype = ctypes.c_void_p
k32.MapViewOfFile.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_size_t]
k32.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
k32.VirtualUnlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
k32.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
k32.FlushViewOfFile.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
k32.WriteFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
k32.CloseHandle.argtypes = [wintypes.HANDLE]
k32.DeviceIoControl.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p,
                                wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
k32.GetDiskFreeSpaceExW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_ulonglong),
                                    ctypes.POINTER(ctypes.c_ulonglong), ctypes.POINTER(ctypes.c_ulonglong)]

GENERIC_RW = 0x80000000 | 0x40000000
SHARE_ALL = 7
CREATE_ALWAYS = 2
DELETE = 0x00010000
FILE_FLAG_DELETE_ON_CLOSE = 0x04000000
FileDispositionInfoEx = 21
POSIX_DELETE = 0x1 | 0x2
WAIT = int(os.environ.get("LEAK_WAIT", "180"))


def free(d):
    a = ctypes.c_ulonglong()
    k32.GetDiskFreeSpaceExW(d, ctypes.byref(a), None, None)
    return a.value


def check(ok, what):
    if not ok:
        raise OSError(f"{what}: Windows error {ctypes.get_last_error()}")


def disposition(h):
    d = k32.ReOpenFile(h, DELETE, SHARE_ALL, 0)
    check(d not in (None, wintypes.HANDLE(-1).value), "ReOpenFile(DELETE)")
    info = wintypes.BOOLEAN(1)
    check(k32.SetFileInformationByHandle(d, 4, ctypes.byref(info), 1), "delete disposition")
    k32.CloseHandle(d)
    # the engine's later reopens (explicit reads / writes) on a delete-pending file
    for name, access, fl in (("read", 0x80000000, 0x40000000 | 0x20000000),
                             ("write", 0x40000000, 0x40000000 | 0x20000000 | 0x80000000)):
        r = k32.ReOpenFile(h, access, SHARE_ALL, fl)
        ok = r not in (None, wintypes.HANDLE(-1).value)
        print(f"reopen {name} after disposition: {'ok' if ok else 'error ' + str(ctypes.get_last_error())}",
              file=sys.stderr, flush=True)
        if ok:
            k32.CloseHandle(r)


def child(path, gib, case):
    dele, write, end = case.split("-")
    size = int(gib * 2**30)
    flags = 0x80 | (FILE_FLAG_DELETE_ON_CLOSE if dele == "doc" else 0)
    h = k32.CreateFileW(path, GENERIC_RW | (DELETE if dele == "doc" else 0), SHARE_ALL, None, CREATE_ALWAYS, flags, None)
    check(h not in (None, wintypes.HANDLE(-1).value), "CreateFileW")
    if dele == "posix":
        d = k32.ReOpenFile(h, DELETE, SHARE_ALL, 0)
        info = wintypes.DWORD(POSIX_DELETE)
        check(k32.SetFileInformationByHandle(d, FileDispositionInfoEx, ctypes.byref(info), 4), "POSIX delete")
        k32.CloseHandle(d)
    if dele == "disp":
        disposition(h)
    if write.startswith("s"):  # sparse first (PR 626's old head, RangeWriter's out-of-order stripes)
        ret = wintypes.DWORD()
        check(k32.DeviceIoControl(h, 0x000900C4, None, 0, None, 0, ctypes.byref(ret), None), "FSCTL_SET_SPARSE")
        write = write[1:]
    check(k32.SetFilePointerEx(h, size, None, 0), "SetFilePointerEx")
    check(k32.SetEndOfFile(h), "SetEndOfFile")
    m = v = None
    if write == "writefile":
        check(k32.SetFilePointerEx(h, 0, None, 0), "SetFilePointerEx")
        blk = ctypes.create_string_buffer(b"\x01" * (8 << 20))
        n = wintypes.DWORD()
        for _ in range(size // (8 << 20)):
            check(k32.WriteFile(h, blk, 8 << 20, ctypes.byref(n), None), "WriteFile")
    else:
        m = k32.CreateFileMappingW(h, None, 4, size >> 32, size & 0xFFFFFFFF, None)
        check(m, "CreateFileMappingW")
        v = k32.MapViewOfFile(m, 0xF001F, 0, 0, size)
        check(v, "MapViewOfFile")
        page = b"\x01" * 4096
        wb = write.startswith("mapwb")  # the engine's write-behind: flush each 256 MiB slice, then trim it
        rd = None
        if write.endswith("r"):  # and its explicit-read handle (overlapped, unbuffered), read from meanwhile
            rd = k32.ReOpenFile(h, 0x80000000, SHARE_ALL, 0x20000000)  # (no overlap: plain reads suffice here)
            check(rd not in (None, wintypes.HANDLE(-1).value), "ReOpenFile(read, unbuffered)")
            buf = ctypes.c_void_p(ctypes.windll.kernel32.VirtualAlloc(None, 1 << 20, 0x3000, 4))
        sl = 256 << 20
        for off in range(0, size, 4096):
            ctypes.memmove(v + off, page, 1)
            if wb and (off + 4096) % sl == 0:
                s0 = off + 4096 - sl
                k32.FlushViewOfFile(v + s0, sl)
                k32.VirtualUnlock(v + s0, sl)
                if rd:
                    n = wintypes.DWORD()
                    k32.SetFilePointerEx(rd, s0, None, 0)
                    k32.ReadFile(rd, buf, 1 << 20, ctypes.byref(n), None)
        if rd:
            k32.CloseHandle(rd)
            if end == "full" and off % (256 << 20) == 0:
                print(f"at {off >> 20} MiB", file=sys.stderr, flush=True)
        if write == "mapflush":
            check(k32.FlushViewOfFile(v, 0), "FlushViewOfFile")
    if dele == "latedisp":  # set once the file is mapped and written
        disposition(h)
    print("WRITTEN", flush=True)
    if end in ("close", "trunc", "trunc2"):
        t = time.perf_counter()
        if v:
            k32.UnmapViewOfFile(v)
        if end == "trunc2":  # truncated with the section handle still open (no views)
            ok2 = k32.SetFilePointerEx(h, 0, None, 0) and k32.SetEndOfFile(h)
            print("TRUNC2", ok2, ctypes.get_last_error(), flush=True)
        if m:
            k32.CloseHandle(m)
        if end == "trunc":  # truncated once the views and the section handle are gone
            ok = k32.SetFilePointerEx(h, 0, None, 0) and k32.SetEndOfFile(h)
            print("TRUNC", ok, ctypes.get_last_error(), flush=True)
        k32.CloseHandle(h)
        print(f"CLOSED in {time.perf_counter() - t:.2f} s", flush=True)
        return
    if end == "exit":
        os._exit(0)
    time.sleep(3600)  # kill: the parent terminates us


def balloon(frac=0.85):
    """Commits and touches most of the memory, pushing cached file pages off the standby list."""
    import psutil

    n = int(psutil.virtual_memory().total * frac)
    p = subprocess.run([sys.executable, "-c", f"b = bytearray({n}); b[::4096] = b'\\x01' * len(b[::4096])"],
                       capture_output=True, text=True)
    return p.returncode


def ntfs_reserved(d):
    """fsutil's reserved clusters and free bytes of the volume of d (admin; None where it cannot)."""
    vol = os.path.splitdrive(os.path.abspath(d))[0]
    out = {}
    for args in (["fsinfo", "ntfsinfo", vol], ["volume", "diskfree", vol]):
        try:
            t = subprocess.run(["fsutil", *args], capture_output=True, text=True, timeout=30).stdout
        except Exception:  # noqa: BLE001
            continue
        for ln in t.splitlines():
            k, _, v = ln.partition(":")
            if "eserv" in k or "free" in k.lower():
                out[k.strip()] = v.strip()
    return out or None


def run_case(d, gib, case):
    path = os.path.join(d, f"leak_{case}.bin")
    f0 = free(d)
    t0 = time.perf_counter()
    p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--child", path, str(gib), case],
                         stdout=subprocess.PIPE, text=True)
    line = p.stdout.readline().strip()
    if case.endswith("full"):
        line = line or f"(died writing: rc {p.wait() & 0xFFFFFFFF:#x})"
    t_written = time.perf_counter() - t0
    f_written = free(d)
    visible_during = os.path.exists(path)
    if case.endswith("kill"):
        p.kill()
    rest = p.stdout.read().strip()
    p.wait()
    t_gone = time.perf_counter()
    f_gone = free(d)
    leftover = os.path.getsize(path) if os.path.exists(path) else None
    if case.startswith("named") and os.path.exists(path):
        os.remove(path)  # (DeleteFileW: POSIX semantics by default on current Windows)
    gib_b = int(gib * 2**30)
    series = []
    back = None
    while time.perf_counter() - t_gone < WAIT:
        f = free(d)
        series.append((round(time.perf_counter() - t_gone, 1), round((f0 - f) / 2**30, 3)))
        if f0 - f < gib_b // 50:
            back = time.perf_counter() - t_gone
            break
        time.sleep(2)
    after_balloon = None
    if back is None:
        rc = balloon()
        time.sleep(5)
        after_balloon = round((f0 - free(d)) / 2**30, 3)
    rec = {"case": case, "gib": gib, "child_said": line, "child_then": rest, "rc": p.returncode, "write_s": round(t_written, 1),
           "visible_while_open": visible_during, "held_gib_written": round((f0 - f_written) / 2**30, 3),
           "held_gib_at_exit": round((f0 - f_gone) / 2**30, 3), "leftover_named_bytes": leftover,
           "reserved_at_exit": ntfs_reserved(d),
           "back_after_s": None if back is None else round(back, 1),
           "held_gib_end": series[-1][1] if series else None, "held_gib_after_balloon": after_balloon,
           "reserved_end": ntfs_reserved(d), "series": series[:: max(1, len(series) // 15)]}
    print(json.dumps(rec), flush=True)
    # anything still held: wait it out before the next case
    for _ in range(150):
        if f0 - free(d) < gib_b // 50:
            break
        time.sleep(2)
    return rec


def main():
    if sys.argv[1] == "--child":
        child(sys.argv[2], float(sys.argv[3]), sys.argv[4])
        return
    d, gib, cases = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
    os.makedirs(d, exist_ok=True)
    out = []
    for c in cases:
        out.append(run_case(d, gib, c))
    if os.environ.get("OUT"):
        with open(os.path.join(os.environ["OUT"], "disk_leak.json"), "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
