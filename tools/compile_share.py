"""Compiles one share of the engine's units, for a build spread over several machines (Linux or Windows).

    python tools/compile_share.py K/N          # K from 0; with the environment of CI's build
    python tools/compile_share.py K/N --list   # the share's units, nothing compiled

ci.yml's jobs `linux-share` and `windows-share` run one share per machine with ccache or sccache, and
`linux-build` and `windows-build` then make the wheel from the results. Nothing is judged here: a unit that
is missing or fails is compiled again there, where its error shows. The compile commands are Ninja's own,
from the configuration the wheel build makes (CMAKE_ARGS, SKBUILD_BUILD_DIR), so that every one is found in
the cache.
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

JOBS = int(os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL", "4"))
# Seconds of the slow units (src/math, 30 December 2026), to spread them and start them first. Only the
# balance depends on it: a unit that is not here counts as OTHER, and every run prints the real times.
OTHER = 15
SECONDS = {
    "ElementwiseMath": 253, "ZipCompare": 211, "ScalarOps": 199,
    "ValuesInt": 198, "ZipExtremum": 191, "ElementwisePredicates": 188, "Select": 153,
    "ZipArithmetic": 149, "ElementwiseTranscendental": 147, "ElementwiseParams": 135, "ZipBitwise": 135,
    "CpuMatvecPacked": 135, "ValuesUInt": 131, "Scans": 128, "ZipShiftPower": 103, "ValuesComplex": 101,
    "ZipDivision": 100, "Reductions": 70,
    **{f"Reduce{t}{bits}": 75 for t, sizes in (("Int", (8, 16, 32, 64)), ("UInt", (8, 16, 32, 64)), ("Float", (32, 64)),
                                               ("Complex", (64, 128))) for bits in sizes},
}


def arguments(command: str) -> list[str]:
    return [a.strip('"') for a in shlex.split(command, posix=os.name != "nt")]  # (backslashes are paths on Windows)


def unit(command: str) -> str:
    return os.path.splitext(os.path.basename(arguments(command)[-1]))[0]


def output(command: str) -> str:
    args = arguments(command)
    if "-o" in args:
        return args[args.index("-o") + 1]
    return next(a[3:] for a in args if a.startswith("/Fo"))  # (cl.exe)


def configure(build: str) -> list[str]:
    """The compile command of every unit, as the wheel build runs it."""
    import pybind11

    subprocess.run(
        ["cmake", "-S", ".", "-B", build, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
         f"-DPython_EXECUTABLE={sys.executable}", f"-Dpybind11_DIR={pybind11.get_cmake_dir()}",
         *shlex.split(os.environ.get("CMAKE_ARGS", ""))], check=True)
    listed = subprocess.run(["ninja", "-C", build, "-t", "commands", "_pycauset"], check=True, text=True,
                            capture_output=True)
    return [c for c in listed.stdout.splitlines() if c.endswith(".cpp") and " -c " in c]


def share(commands: list[str], k: int, n: int) -> list[str]:
    """Longest first, each to the core that is free first, over the cores of all the machines."""
    cores = [0] * (n * JOBS)
    mine = []
    for c in sorted(commands, key=lambda c: (-SECONDS.get(unit(c), OTHER), c)):
        core = cores.index(min(cores))
        cores[core] += SECONDS.get(unit(c), OTHER)
        if core % n == k:
            mine.append(c)
    return mine


def main() -> int:
    k, n = map(int, sys.argv[1].split("/"))
    build = os.path.abspath(os.environ.get("SKBUILD_BUILD_DIR", "build/ci"))
    commands = configure(build)
    if not commands:
        sys.exit("no compile commands found")
    mine = share(commands, k, n)
    print(f"share {k} of {n}: {len(mine)} of {len(commands)} units", flush=True)
    if "--list" in sys.argv:
        print("\n".join(map(unit, mine)))
        return 0

    def compile_one(command: str) -> int:
        os.makedirs(os.path.join(build, os.path.dirname(output(command))), exist_ok=True)
        start = time.monotonic()
        done = subprocess.run(command, shell=os.name != "nt", cwd=build, text=True, errors="replace",
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        failed = "  FAILED" if done.returncode else ""
        print(f"{time.monotonic() - start:6.0f} s  {unit(command)}{failed}\n{done.stdout}", end="", flush=True)
        return done.returncode

    with ThreadPoolExecutor(JOBS) as pool:
        return int(any(list(pool.map(compile_one, mine))))


if __name__ == "__main__":
    sys.exit(main())
