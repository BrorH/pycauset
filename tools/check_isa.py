"""Instruction-set lint of the built engine module (Linux, objdump).

The baseline build is x86-64 v1: a kernel that is not one of the run-time-dispatched copies gets
no POPCNT, no AVX. Two mistakes are easy to make and invisible in tests (the values are right,
only slow), so this reads the module's machine code:

1. A call to libgcc's software popcount (``__popcountdi2``) anywhere: std::popcount in a
   baseline function, about 4x slower than POPCNT and 12x slower than AVX-512 (perf.md P1).
   Count bits with ``cpu_detail::popcount_word`` / ``popcount_words`` / ``popcount_and``
   (src/compute/cpu/Popcount.hpp).
2. A dispatched kernel copy missing, or compiled without its instructions (a ``target`` that
   did not take, or a copy the optimiser folded into the baseline one): each row of REQUIRED
   names functions (demangled-name substrings) that must exist and must use the instruction.

Usage: python tools/check_isa.py [--calls-only] [path/to/_pycauset*.so]
--calls-only: the forbidden calls alone (they show in a stripped module too; the engine tests run
this on the installed module).
Default: the newest build/*/_pycauset*.so (the installed copy is stripped of the local symbols
the kernel checks need; tools/build.sh and pip's build directory keep them).
Exit status 1 on a finding. CI runs it after the Linux build (ci.yml).
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

# (function-name substring, instruction substring that every such function must contain)
REQUIRED: list[tuple[str, str]] = [
    ("count_vpopcnt<", "vpopcntq"),  # Popcount.cpp: AVX-512 VPOPCNTDQ copy
    ("count_popcnt<", "popcnt"),  # Popcount.cpp: POPCNT copy
    ("tile_avx2<", "ymm"),  # order/families/Products.cpp: the bit block product's AVX2 tile
]

FORBIDDEN_CALLS = ("__popcountdi2",)


def module_path(argv: list[str]) -> Path:
    if len(argv) > 1:
        return Path(argv[1])
    root = Path(__file__).resolve().parent.parent
    built = sorted(root.glob("build/*/_pycauset*.so"), key=lambda p: p.stat().st_mtime)
    if built:
        return built[-1]
    spec = importlib.util.find_spec("pycauset._pycauset")
    if spec is None or spec.origin is None:
        sys.exit("check_isa: pycauset._pycauset not importable; pass the module's path")
    return Path(spec.origin)


def functions(path: Path) -> dict[str, set[str]]:
    """Demangled function name -> which of the instructions and calls looked for it has. Read line
    by line: kept whole, the sanitized module's code took over 12 GB, beside the test processes."""
    needles = (*FORBIDDEN_CALLS, *(insn for _, insn in REQUIRED))
    funcs: dict[str, set[str]] = {}
    cur: set[str] | None = None
    head = re.compile(r"^[0-9a-f]+ <(.*)>:$")
    cmd = ["objdump", "-d", "-C", "--no-show-raw-insn", str(path)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as p:
        for line in p.stdout:
            if line.startswith(" "):
                if cur is not None:
                    cur.update(x for x in needles if x in line)
            elif m := head.match(line):
                cur = funcs.setdefault(m.group(1), set())
    if p.returncode:
        raise subprocess.CalledProcessError(p.returncode, cmd)
    return funcs


def main(argv: list[str]) -> int:
    calls_only = "--calls-only" in argv
    argv = [a for a in argv if a != "--calls-only"]
    path = module_path(argv)
    funcs = functions(path)
    if not calls_only and not any("pycauset::" in n for n in funcs):
        sys.exit(f"check_isa: {path} has no local symbols (stripped); pass the build directory's copy")
    problems: list[str] = []
    for name, has in funcs.items():
        if name.endswith("@plt"):
            continue
        for bad in FORBIDDEN_CALLS:
            if bad in has:
                problems.append(f"calls {bad}: {name}")
    for pattern, insn in [] if calls_only else REQUIRED:
        hits = {n: b for n, b in funcs.items() if pattern in n and not n.endswith("@plt")}
        if not hits:
            problems.append(f"missing kernel copy: no function matching {pattern!r}")
        for n, has in hits.items():
            if insn not in has:
                problems.append(f"{n}: no {insn!r} instruction (the target copy did not take)")
    if problems:
        print(f"check_isa: {len(problems)} finding(s) in {path.name}")
        for p in problems:
            print("  " + p)
        return 1
    checked = "forbidden calls only" if calls_only else f"{len(REQUIRED)} kernel copies checked"
    print(f"check_isa: {path.name} clean ({len(funcs)} functions; {checked})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
