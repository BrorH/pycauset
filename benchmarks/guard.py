"""The machine guard: stops a benchmark or scale run before it can freeze the machine.

The engine keeps its own reserve (the memory reserve, the write-behind, the disk reserve:
documentation/internals/Memory and Data.md). This guard is the backstop outside it, for a route
that misbehaves and for the test code around the engine. The machine may slow down and stutter;
it must not freeze (the memory, the commit room or a disk filled completely). The guard pauses
the run (suspends it) when, for 1 s,

* the available memory is under the memory floor (half the engine's reserve, at least
  512 MiB), or the commit room (Windows: what the page file can still take) is;
* the free space of a watched disk (every local disk) is under half the engine's disk reserve;

and resumes it once there is twice the floor again. Only a pause of 2 minutes (the room never
came back) ends the run. The run runs below normal priority, so a run that keeps every core busy
leaves the desktop, the mouse and the audio their time.

It is a separate process (a Python thread cannot run while the engine holds the GIL), polling
four times a second. On Windows the run is also put in a job object whose committed memory is
capped at the RAM less twice the memory reserve: the last line, past it allocations fail
(MemoryError) instead of paging the machine to a stop.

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
    # Every local disk (set_backing_dir, a save, a temporary file can be on any of them), the
    # working directory, the backing directory and --disk paths.
    local = [p.mountpoint for p in psutil.disk_partitions(all=False)
             if "cdrom" not in p.opts and p.fstype not in ("", "squashfs", "overlay", "tmpfs")]
    paths = [os.getcwd(), os.environ.get("PYCAUSET_BACKING_DIR", ""), *extra, *local,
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
        try:
            u = shutil.disk_usage(d)
        except OSError:  # removed meanwhile
            continue
        if u.free < disk_reserve(u.total) // 2:
            return f"free disk on {d} {u.free / GIB:.1f} GiB, under half the disk reserve"
    return None


def _say(text: str) -> None:
    print(f"[guard] {text}", file=sys.stderr, flush=True)


def _tree(pid: int) -> list[psutil.Process]:
    p = psutil.Process(pid)
    return [p, *p.children(recursive=True)]


def _each(procs: list[psutil.Process], what: str) -> None:
    for p in procs:
        try:
            getattr(p, what)()
        except psutil.Error:
            pass


def _running(pid: int) -> bool:
    """Whether `pid` still runs. An ended child of this process stays a zombie until it is reaped
    (main() reaps it after watch() returns), and psutil.pid_exists() counts a zombie as existing."""
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


def watch(pid: int, disks: list[str], floor: int, sustain: float = 1.0, give_up: float = 120.0) -> str | None:
    """Polls until `pid` ends. A lasting breach pauses the run (it and its children are
    suspended: they stop growing, the machine keeps its reserve and slows down instead of
    freezing); it resumes once the memory is back above twice the floor and the disks above the
    disk reserve's half. Only a pause that lasts `give_up` seconds ends the run (killed): the
    room never came back. The reason of a kill, or None."""
    try:  # the run below normal, the watcher above it: the desktop and the watcher stay responsive
        psutil.Process(pid).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 5)
    except psutil.Error:
        pass
    if os.name == "nt":
        try:
            psutil.Process().nice(psutil.HIGH_PRIORITY_CLASS)
        except psutil.Error:
            pass
    # A disk already short when the run starts (a full USB stick) is not watched: it would pause
    # every run. (The command line refuses to start a run then: breach() in main.)
    full = [d for d in disks if breach([d], 0) is not None]
    if full:
        _say(f"not watched, already under half the disk reserve: {', '.join(full)}")
        disks = [d for d in disks if d not in full]
    since = paused_at = None
    paused: list[psutil.Process] = []
    while _running(pid):
        if paused:
            # Resumed only with room to spare (twice the floor), so it does not stop at once again.
            if breach(disks, 2 * floor) is None:
                _each(paused, "resume")
                _say(f"resumed process {pid} after {time.monotonic() - paused_at:.0f} s")
                paused, paused_at = [], None
            elif time.monotonic() - paused_at >= give_up:
                why = breach(disks, floor) or "the room did not come back"
                try:
                    procs = _tree(pid)
                except psutil.Error:
                    procs = paused
                _each(procs, "kill")
                _say(f"stopped process {pid} after a {give_up:.0f} s pause: {why}")
                return why
            time.sleep(0.25)
            continue
        why = breach(disks, floor)
        since = (since or time.monotonic()) if why else None
        if why and time.monotonic() - since >= sustain:
            try:
                paused = _tree(pid)
            except psutil.Error:
                break
            _each(paused, "suspend")
            paused_at, since = time.monotonic(), None
            _say(f"paused process {pid} (it resumes when the room is back): {why}")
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
    ap.add_argument("--commit-cap-mb", type=int, default=cap >> 20, help="Windows: committed memory cap (MiB)")
    ap.add_argument("--give-up", type=float, default=120.0, help="seconds a pause may last before the run is stopped")
    ap.add_argument("--watch", type=int, help=argparse.SUPPRESS)  # install()'s watcher
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    disks = _disks(a.disk)
    if a.watch:
        return 0 if watch(a.watch, disks, a.floor_mb << 20, give_up=a.give_up) is None else 1
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        ap.error("no command")
    if (why := breach(disks, 2 * (a.floor_mb << 20))) is not None:
        print(f"[guard] not started: {why}", file=sys.stderr)
        return 1
    p = subprocess.Popen(cmd, env=dict(os.environ, PYCAUSET_GUARD="off"))
    _job_cap(p.pid, a.commit_cap_mb << 20)
    why = watch(p.pid, disks, a.floor_mb << 20, give_up=a.give_up)
    rc = p.wait()
    return 3 if why else rc


if __name__ == "__main__":
    sys.exit(main())
