"""Fails when code outside the shared memory and I/O layer reads the machine's memory figures or talks to
files itself, and when Python asks whether something fits (the memory plan:
documentation/dev/design/MEMORY_PLAN.md §3.1; explicit I/O: documentation/dev/design/EXPLICIT_IO.md).

Reading, writing and "does it fit" are one shared solution each, used by every operation (Bror,
2026-12-22): an operation declares what it reads, writes and needs (core/MemoryPlan.hpp's Cost),
reads stored rows through the one source (core/StoredRows.hpp; until E1 lands, ooc::for_each_panel
and core/RangeReader.hpp), writes a result past the memory through the one sink (core/RangeWriter.hpp)
and asks the plan, never the budget, where its operands and result live. The shared layer is
src/core/ and include/pycauset/core/.

Two kinds of count:

1. **figures** (no baseline: the count is 0). Calls of the governor's figures
   (`get_available_system_ram`, `get_total_system_ram`, `get_safety_margin`, `read_pressure`,
   `MemoryGovernor.instance()` from Python) outside core and the bindings that expose the governor
   for diagnostics.

2. **A per-file ratchet** (tools/memory_ratchet.json), as check_dispatch.py's: a file above its count
   (a new file: above 0) fails, a file below it fails until the ratchet is lowered in the same PR
   (`--update`), so the counts only go down. Comments are not counted.
   - `raw_io`: calls that move file data, map a file or steer the page cache (`pread`, `pwrite`,
     `::read`, `::write`, `::open`, `fread`, `fwrite`, `fopen`, `std::fstream`, `mmap`, `ReadFile`,
     `WriteFile`, `CreateFile`, `MapViewOfFile`, `madvise`, `posix_fadvise`, `sync_file_range`,
     `msync`, `fsync`, `PrefetchVirtualMemory`, `VirtualUnlock`, `FlushViewOfFile`, ...) outside
     core: only the source's and the sink's routes talk to the file.
   String literals are left out before comments are, so neither a string holding "//" nor a call's name
   in a string changes a count. Python's `_memory_fits` / `_memory_budget` count by any route (an
   attribute, an import, getattr).
   - `shared_layer`: the files of src/core/ and include/pycauset/core/ that ask the budget or do I/O, by
     name. The shared layer is that list, not the directory: a new core file doing either fails until the
     PR names the shared piece it is and adds it.
   - `python_fit`: the Python side asking the budget itself (`_memory_fits`, `_memory_budget`)
     instead of the engine's plan.

What an engine source asks of the budget, of a storage's place, of the read hints or the write-behind, and
every pointer it takes into a storage, the compiler lists: tools/check_doors.py.

What a text check cannot see: a kernel's raw pointer arithmetic on a file-backed storage. The read
gate (tests/atlas/reads.py, READS.md) counts those reads; E5 of EXPLICIT_IO.md removes them."""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ("src", "include", "python/pycauset")
RATCHET = ROOT / "tools" / "memory_ratchet.json"
FIGURES = re.compile(
    r"\b(get_available_system_ram|get_total_system_ram|get_safety_margin|read_pressure)\s*\(|"
    r"\bMemoryGovernor\.instance\s*\("
)
SHARED = ("src/core/", "include/pycauset/core/")
# The governor's diagnostics, bound for Python and the tests.
FIGURE_FILES = {"src/bindings/bind_core.cpp", "src/bindings/bind_diagnostics.cpp"}
# Files whose matches are not stored data, each with its reason.
NOT_STORED_DATA = {
    # reads /proc and a library's own file to recognise OpenBLAS, no matrix storage
    "src/compute/cpu/BlasSpin.cpp": {"raw_io"},
}

# String and character literals first, so a "//" inside one ("http://...") does not hide the rest of
# its line; a literal is kept as "" (a call's name is never inside one).
# (A character literal is one character or one escape, so a digit separator, 1'000'000, is not one.)
_COMMENT = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\[^\'\n]{1,9}|[^\'\\\n])\'|//[^\n]*|/\*.*?\*/', re.S)


def _strip_cpp(text: str) -> str:
    return _COMMENT.sub(lambda m: '""' if m.group(0)[0] in "\"'" else "", text)


_PY_COMMENT = re.compile(r"#[^\n]*")
RATCHETED_CPP = {
    "raw_io": re.compile(
        r"(?<![\w.>])(?:::)?(?:pread|pwrite|pread64|pwrite64|ReadFile|WriteFile|madvise|posix_madvise|posix_fadvise|"
        r"sync_file_range|msync|fsync|fdatasync|PrefetchVirtualMemory|VirtualUnlock|FlushViewOfFile|"
        r"readv|writev|preadv|pwritev|fread|fwrite|fopen|_wfopen|mmap|mmap64|munmap|"
        r"CreateFileW?|CreateFileMappingW?|MapViewOfFile|MapViewOfFileEx|UnmapViewOfFile|SetFileValidData)\s*\(|"
        # POSIX read / write / open, written as the global function (the plain names are everyone's methods)
        r"(?<![\w:])::(?:read|write|open)\s*\(|"
        r"\bstd::(?:i|o)?fstream\b|\bstd::filebuf\b"
    ),
}
# What makes a core file one of the shared layer's (`shared_layer`), beside raw_io: a question of the budget, a
# read hint, a report to the write-behind.
ASKS = re.compile(
    r"\bbudget::(?!(?:set_limit|limit|set_thread_request|hold|held|Held|Margin|kInRam|kSmallBytes)\b)\w+|"
    r"\bnamespace\s+\w+\s*=\s*[\w:]*\bbudget\b|\busing\s+namespace\s+[\w:]*\bbudget\b|"
    r"\bPlan::(?:keep|writes)\s*\(|\bis_file_backed\s*\(|"
    r"\b(?:read_soon|read_soon_runs|read_done|read_ahead|resident_bytes)\s*\(|\bRangeReader\b|"
    r"\b(?:read_by_pieces|read_by_panels|in_memory|ask_band)\s*\(|\bAskedScope\b|"
    r"\b(?:write_behind_account|write_behind_tracks)\s*\("
)
RATCHETED_PY = {
    # The binding by any route: an attribute, an import, getattr's string.
    "python_fit": re.compile(r"\b_memory_(?:fits|budget)\b"),
}
KEYS = (*RATCHETED_CPP, *RATCHETED_PY, "shared_layer")


def figures() -> list[str]:
    hits = []
    for rel, text in sources():
        if rel.startswith(SHARED) or rel in FIGURE_FILES:
            continue
        for no, line in enumerate(text.splitlines(), 1):
            if FIGURES.search(line):
                hits.append(f"{rel}:{no}: {line.strip()}")
    return hits


def sources():
    for top in SOURCES:
        for path in sorted((ROOT / top).rglob("*")):
            if path.suffix not in (".cpp", ".hpp", ".h", ".py") or not path.is_file():
                continue
            yield path.relative_to(ROOT).as_posix(), path.read_text(encoding="utf-8-sig", errors="replace")


def counts() -> dict[str, dict[str, int]]:
    per_file: dict[str, dict[str, int]] = {key: {} for key in KEYS}
    for rel, text in sources():
        if rel.startswith(SHARED):
            # The shared layer is a list of files, not a directory: a core file that asks the budget or does
            # I/O is named in the ratchet (1 each), so an operation's private loop put in a new core file fails.
            code = _strip_cpp(text)
            if ASKS.search(code) or RATCHETED_CPP["raw_io"].search(code):
                per_file["shared_layer"][rel] = 1
            continue
        python = rel.endswith(".py")
        code = _PY_COMMENT.sub("", text) if python else _strip_cpp(text)
        for key, pattern in (RATCHETED_PY if python else RATCHETED_CPP).items():
            if key in NOT_STORED_DATA.get(rel, ()):
                continue
            if n := len(pattern.findall(code)):
                per_file[key][rel] = n
    return per_file


WHERE = {
    "raw_io": "only the source's and the sink's routes (src/core/) move file data or steer the page cache",
    "python_fit": "the Python side asks the engine's plan (or a binding that does), not the budget",
    "shared_layer": "a new file of the shared layer that asks the budget or does I/O: say in the PR which shared piece "
    "it is (the budget, the plan, the source, the sink, the mapper), then add it with --update",
}


def ratchet_ok(now: dict[str, dict[str, int]]) -> bool:
    base = json.loads(RATCHET.read_text())
    ok = True
    for key, files in now.items():
        was = base.get(key, {})
        up = {f: (n, was.get(f, 0)) for f, n in files.items() if n > was.get(f, 0)}
        down = {f: (files.get(f, 0), n) for f, n in was.items() if files.get(f, 0) < n}
        for f, (n, b) in sorted(up.items()):
            print(f"{key}: {f}: {n}, ratchet {b}: {WHERE[key]}")
        for f, (n, b) in sorted(down.items()):
            print(f"{key}: {f}: {n}, ratchet {b}: lower the ratchet in this PR (tools/check_memory.py --update)")
        ok = ok and not up and not down
        print(f"{key}: {sum(files.values())} in {len(files)} files" + ("" if up or down else " (ratchet)"))
    return ok


def main() -> int:
    now = counts()
    if "--update" in sys.argv:
        RATCHET.write_text(json.dumps(now, indent=2, sort_keys=True) + "\n")
        print("ratchet:", {k: sum(v.values()) for k, v in now.items()})
        return 0
    bad = False
    if hits := figures():
        print("Memory figures read outside the budget (ask core/MemoryBudget.hpp instead):")
        print("\n".join(hits))
        bad = True
    else:
        print("figures: none read outside the budget")
    bad = not ratchet_ok(now) or bad
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
