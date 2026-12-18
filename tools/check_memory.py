"""Fails when code outside core/ reads the machine's memory figures itself (the memory plan:
documentation/dev/design/MEMORY_PLAN.md §3.1). The memory budget (core/MemoryBudget.hpp) owns the
one figure: code elsewhere asks it whether something fits (`budget::fits`, `budget::derived_share`)
or claims the working memory it will allocate (`budget::Claim`), so no kernel takes its own share
of the free memory and every claim is seen by the others.

Counted: calls of the governor's figures (`get_available_system_ram`, `get_total_system_ram`,
`get_safety_margin`, `can_fit_in_ram`, `read_pressure`) in src/, include/ and python/pycauset
(`MemoryGovernor.instance()` from Python), outside core/ and the bindings that expose the governor
for diagnostics. There is no baseline: the count is 0."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ("src", "include", "python/pycauset")
FIGURES = re.compile(
    r"\b(get_available_system_ram|get_total_system_ram|get_safety_margin|can_fit_in_ram|read_pressure)\s*\(|"
    r"\bMemoryGovernor\.instance\s*\("
)
ALLOWED_DIRS = ("src/core/", "include/pycauset/core/")
# The governor's diagnostics, bound for Python and the tests.
ALLOWED_FILES = {"src/bindings/bind_core.cpp", "src/bindings/bind_diagnostics.cpp"}


def main() -> int:
    hits = []
    for top in SOURCES:
        for path in sorted((ROOT / top).rglob("*")):
            if path.suffix not in (".cpp", ".hpp", ".h", ".py") or not path.is_file():
                continue
            rel = path.relative_to(ROOT).as_posix()
            if rel.startswith(ALLOWED_DIRS) or rel in ALLOWED_FILES:
                continue
            for no, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if FIGURES.search(line):
                    hits.append(f"{rel}:{no}: {line.strip()}")
    if hits:
        print("Memory figures read outside the budget (ask core/MemoryBudget.hpp instead):")
        print("\n".join(hits))
        return 1
    print("check_memory: no memory figures read outside the budget")
    return 0


if __name__ == "__main__":
    sys.exit(main())
