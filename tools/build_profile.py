"""Where a build's time and memory go, translation unit by translation unit.

    cmake -S . -B build/profile -G Ninja -DCMAKE_BUILD_TYPE=Release \\
          -DCMAKE_CXX_COMPILER_LAUNCHER="python;$PWD/tools/build_profile.py;record;$PWD/build/profile/units.tsv"
    cmake --build build/profile --target _pycauset          # any job count
    python tools/build_profile.py report build/profile/units.tsv [old.tsv]

`record` is the compiler launcher: it runs the compile and appends one line to the file (the
source, wall seconds, CPU seconds, peak memory in MB). `report` ranks the units by CPU time,
with the total, and against an earlier record when one is given. Windows (MSVC, Ninja): the
same commands, the launcher as "python;<repo>\\tools\\build_profile.py;record;<file>".

What to look for (documentation/internals/Build System.md, "Compile time and memory"): a unit
past ~2.5 GB, a unit far above the others (the build waits for the longest one, whatever the
core count), and total CPU time that grows faster than the code. Inside a unit, clang's
`-ftime-trace` names the templates: a kernel compiled for pairs of dtypes that never meet
showed up there (the map family's integer results stored as every integer dtype).
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

SOURCES = (".cpp", ".cc", ".cxx", ".c", ".cu")


def _peak_mb_windows(proc: subprocess.Popen) -> float:
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t)
            for name in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                         "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")
        ]

    c = Counters()
    c.cb = ctypes.sizeof(c)
    ctypes.WinDLL("psapi").GetProcessMemoryInfo(wintypes.HANDLE(int(proc._handle)), ctypes.byref(c), c.cb)  # type: ignore[attr-defined]
    return c.PeakWorkingSetSize / 2**20


def record(out: str, cmd: list[str]) -> int:
    source = next((a for a in reversed(cmd) if a.lower().endswith(SOURCES)), "?")
    t0 = time.perf_counter()
    if os.name == "nt":
        cpu0 = 0.0
        proc = subprocess.Popen(cmd)
        rc = proc.wait()
        peak = _peak_mb_windows(proc)
        import ctypes
        from ctypes import wintypes

        k, u, x = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
        ctypes.windll.kernel32.GetProcessTimes(wintypes.HANDLE(int(proc._handle)), ctypes.byref(x), ctypes.byref(x),  # type: ignore[attr-defined]
                                               ctypes.byref(k), ctypes.byref(u))
        cpu = sum((t.dwHighDateTime << 32 | t.dwLowDateTime) / 1e7 for t in (k, u)) - cpu0
    else:
        import resource

        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        rc = subprocess.call(cmd)
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
        # ru_maxrss: the largest child so far (each launcher runs one compile), KB (bytes on macOS).
        peak = after.ru_maxrss / (2**20 if sys.platform == "darwin" else 2**10)
    wall = time.perf_counter() - t0
    with open(out, "a", encoding="utf-8") as f:
        f.write(f"{source}\t{wall:.2f}\t{cpu:.2f}\t{peak:.0f}\n")
    return rc


def load(path: str) -> dict[str, tuple[float, float, float]]:
    units: dict[str, tuple[float, float, float]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            src, wall, cpu, peak = line.rstrip("\n").split("\t")
            units[src.replace("\\", "/").split("/src/")[-1]] = (float(wall), float(cpu), float(peak))
    return units


def report(path: str, old_path: str | None, top: int = 25) -> None:
    new = load(path)
    old = load(old_path) if old_path else {}
    total = sum(v[1] for v in new.values())
    line = f"{len(new)} units, {total:,.0f} CPU-s, the longest {max(v[0] for v in new.values()):,.0f} s wall"
    if old:
        line += f" (before: {sum(v[1] for v in old.values()):,.0f} CPU-s)"
    print(line)
    print(f"{'unit':<44} {'CPU s':>7} {'share':>6} {'peak GB':>8}" + ("   before" if old else ""))
    for src, (wall, cpu, peak) in sorted(new.items(), key=lambda kv: -kv[1][1])[:top]:
        row = f"{src:<44} {cpu:>7.0f} {100 * cpu / total:>5.1f}% {peak / 1024:>8.2f}"
        if src in old:
            row += f"   {old[src][1]:>5.0f} s, {old[src][2] / 1024:.2f} GB"
        print(row + ("   past 2.5 GB" if peak > 2.5 * 1024 else ""))


def main(argv: list[str]) -> int:
    if len(argv) >= 3 and argv[0] == "record":
        return record(argv[1], argv[2:])
    if len(argv) in (2, 3) and argv[0] == "report":
        report(argv[1], argv[2] if len(argv) == 3 else None)
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
