"""The machine guard: stops a benchmark or scale run before it can freeze the machine.

The engine keeps its own reserve (the memory reserve, the write-behind, the disk reserve:
documentation/internals/Memory and Data.md). This guard is the backstop outside it, for a route
that misbehaves and for the test code around the engine. It stops the run when

* the available memory stays under the memory floor (half the engine's reserve, at least
  512 MiB) for 3 s, or the commit room (Windows: what the page file can still take) does;
* the free space of a watched disk (the system disk, the working directory, the backing
  directory) falls under half the engine's disk reserve.

It is a separate process (a Python thread cannot run while the engine holds the GIL), polling
four times a second. On Windows the run is also put in a job object whose committed memory is
capped at the RAM less twice the memory reserve: past it allocations fail (MemoryError) instead
of paging the machine to a stop.

Every script that records into benchmarks/db is guarded: `benchdb.add_arguments` and
`benchdb.Run` call `install()`. Any other heavy run goes through the command line:

    python benchmarks/guard.py [--floor-mb M] [--disk PATH ...] -- python my_run.py ...
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time

import psutil

GIB = 1 << 30
_ENV = "PYCAUSET_GUARD_PID"  # set in a guarded process: its own pid (install() is idempotent)


def memory_reserve(total: int) -> int:
    """The engine's default memory reserve (MemoryGovernor): 10% of the RAM, at most 2 GiB."""
    return min(total // 10, 2 * GIB)


def disk_reserve(disk_total: int) -> int:
    """The engine's disk reserve (MemoryMapper): 5% of the disk, at most 10 GiB."""
    return min(disk_total // 20, 10 * GIB)


def _commit_room() -> int | None:
    """Windows: the commit limit less the commit charge (None elsewhere)."""
    if os.name != "nt":
        return None
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (k, ctypes.c_ulonglong) for k in ("phys", "aphys", "page", "apage", "virt", "avirt", "aext")]
    m = MS()
    m.len = ctypes.sizeof(MS)
    return int(m.apage) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)) else None


def _disks(extra: list[str]) -> list[str]:
    # The working directory holds the default backing directory (.pycauset); PYCAUSET_BACKING_DIR
    # moves it; set_backing_dir elsewhere is passed with --disk.
    paths = [os.getcwd(), os.environ.get("PYCAUSET_BACKING_DIR", ""), *extra,
             os.environ.get("SystemDrive", "C:") + "\\" if os.name == "nt" else "/"]
    seen, out = set(), []
    for p in filter(None, paths):
        try:
            dev = os.stat(p).st_dev
        except OSError:
            continue
        if dev not in seen:
            seen.add(dev)
            out.append(p)
    return out


def breach(disks: list[str], floor: int) -> str | None:
    """What is short right now (None: nothing)."""
    vm = psutil.virtual_memory()
    if vm.available < floor:
        return f"available memory {vm.available / GIB:.2f} GiB, under the {floor / GIB:.2f} GiB floor"
    room = _commit_room()
    if room is not None and room < floor:
        return f"commit room {room / GIB:.2f} GiB, under the {floor / GIB:.2f} GiB floor"
    for d in disks:
        u = shutil.disk_usage(d)
        if u.free < disk_reserve(u.total) // 2:
            return f"free disk on {d} {u.free / GIB:.1f} GiB, under half the disk reserve"
    return None


def watch(pid: int, disks: list[str], floor: int, sustain: float = 3.0) -> str | None:
    """Polls until `pid` ends; kills it and its children on a lasting breach. The reason, or None."""
    try:
        proc = psutil.Process(pid)
        proc.nice(psutil.HIGH_PRIORITY_CLASS if os.name == "nt" else -5)
    except psutil.Error:
        pass
    try:
        psutil.Process().nice(psutil.HIGH_PRIORITY_CLASS if os.name == "nt" else 0)
    except psutil.Error:
        pass
    since = None
    while psutil.pid_exists(pid):
        why = breach(disks, floor)
        disk = why is not None and why.startswith("free disk")
        since = (since or time.monotonic()) if why else None
        if why and (disk or time.monotonic() - since >= sustain):
            try:
                p = psutil.Process(pid)
                for c in p.children(recursive=True):
                    c.kill()
                p.kill()
            except psutil.Error:
                pass
            print(f"[guard] stopped process {pid}: {why}", file=sys.stderr, flush=True)
            return why
        time.sleep(0.25)
    return None


def _job_cap(pid: int, cap: int) -> None:
    """Windows: put `pid` in a job whose committed memory is at most `cap` bytes (best effort)."""
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes

    k = ctypes.windll.kernel32

    class BASIC(ctypes.Structure):
        _fields_ = [("a", ctypes.c_longlong), ("b", ctypes.c_longlong), ("LimitFlags", wintypes.DWORD),
                    ("c", ctypes.c_size_t), ("d", ctypes.c_size_t), ("e", wintypes.DWORD),
                    ("f", ctypes.c_size_t), ("g", wintypes.DWORD), ("h", wintypes.DWORD)]

    class IO(ctypes.Structure):
        _fields_ = [(f, ctypes.c_ulonglong) for f in "abcdef"]

    class EXT(ctypes.Structure):
        _fields_ = [("basic", BASIC), ("io", IO), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcess", ctypes.c_size_t),
                    ("PeakJob", ctypes.c_size_t)]

    k.CreateJobObjectW.restype = wintypes.HANDLE
    k.OpenProcess.restype = wintypes.HANDLE
    job = k.CreateJobObjectW(None, None)
    info = EXT()
    info.basic.LimitFlags = 0x200  # JOB_OBJECT_LIMIT_JOB_MEMORY
    info.JobMemoryLimit = cap
    k.SetInformationJobObject(wintypes.HANDLE(job), 9, ctypes.byref(info), ctypes.sizeof(info))
    h = k.OpenProcess(0x0101, False, pid)  # PROCESS_SET_QUOTA | PROCESS_TERMINATE
    if h:
        k.AssignProcessToJobObject(wintypes.HANDLE(job), wintypes.HANDLE(h))
        k.CloseHandle(wintypes.HANDLE(h))
    # The job handle stays open for the process's life (closing it would not lift the cap).


def _defaults() -> tuple[int, int]:
    total = psutil.virtual_memory().total
    floor = max(512 << 20, memory_reserve(total) // 2)
    return floor, total - 2 * memory_reserve(total)


def install(disks: list[str] | None = None) -> None:
    """Guard this process (idempotent): a watcher process, and on Windows the commit cap."""
    if os.environ.get(_ENV) == str(os.getpid()) or os.environ.get("PYCAUSET_GUARD") == "off":
        return
    os.environ[_ENV] = str(os.getpid())
    floor, cap = _defaults()
    _job_cap(os.getpid(), cap)
    args = [sys.executable, os.path.abspath(__file__), "--watch", str(os.getpid()), "--floor-mb", str(floor >> 20)]
    for d in disks or []:
        args += ["--disk", d]
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    subprocess.Popen(args, stdin=subprocess.DEVNULL, creationflags=flags)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    floor, cap = _defaults()
    ap.add_argument("--floor-mb", type=int, default=floor >> 20, help="memory floor (MiB)")
    ap.add_argument("--disk", action="append", default=[], help="another path whose disk is watched")
    ap.add_argument("--commit-cap-mb", type=int, default=cap >> 20, help="Windows: the run's committed memory cap (MiB)")
    ap.add_argument("--watch", type=int, help=argparse.SUPPRESS)  # install()'s watcher
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    disks = _disks(a.disk)
    if a.watch:
        return 0 if watch(a.watch, disks, a.floor_mb << 20) is None else 1
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        ap.error("no command")
    if (why := breach(disks, 2 * (a.floor_mb << 20))) is not None:
        print(f"[guard] not started: {why}", file=sys.stderr)
        return 1
    p = subprocess.Popen(cmd, env=dict(os.environ, PYCAUSET_GUARD="off"))
    _job_cap(p.pid, a.commit_cap_mb << 20)
    why = watch(p.pid, disks, a.floor_mb << 20)
    rc = p.wait()
    return 3 if why else rc


if __name__ == "__main__":
    sys.exit(main())
