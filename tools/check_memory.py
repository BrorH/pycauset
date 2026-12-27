"""Fails when code outside the shared memory and I/O layer reads the machine's memory figures, asks
whether something fits, or reads or writes stored data with a loop of its own (the memory plan:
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
   - `fit_questions`: a `budget::` call (fits, room, place_in_ram, keep_resident, derived_share,
     Claim, ...) outside core: a decision about memory that belongs to the plan. `core::Plan::keep(` and
     `Plan::writes(` outside core count too: they hand a kernel the budget's answer under the plan's
     name (the plan decides at the entry; nothing below asks). The budget's
     setters bound for Python (`set_limit`, `limit`, `set_thread_request`, and the ledger's `hold` /
     `held` the tests set) are settings, not questions, and are not counted.
   - `placement_questions`: `is_file_backed()` outside core and the access planner: a kernel choosing its own
     route by where an operand lives (the plan's `of()` answers that, E4).
   - `read_loops`: the I/O hints of a private read loop (`read_soon`, `read_soon_runs`, `read_done`,
     `read_ahead`, `resident_bytes`), a walk's knobs set by its caller (`read_by_pieces`,
     `read_by_panels`, `in_memory`, `ask_band`, `AskedScope`) and `RangeReader` outside core and the access
     planner: the next stored rows belong to the one source. (The planner, math/Access.hpp, is a file Keys.hpp's
     kLayerFiles names: these two counts leave the files it names out; the others hold them.)
   - `write_loops`: a private writer of mapped storage reporting to the write-behind
     (`write_behind_account`, `write_behind_tracks`) outside core: a result past the memory is
     written through the sink.
   - `raw_io`: calls that move file data, map a file or steer the page cache (`pread`, `pwrite`,
     `::read`, `::write`, `::open`, `fread`, `fwrite`, `fopen`, `std::fstream`, `mmap`, `ReadFile`,
     `WriteFile`, `CreateFile`, `MapViewOfFile`, `madvise`, `posix_fadvise`, `sync_file_range`,
     `msync`, `fsync`, `PrefetchVirtualMemory`, `VirtualUnlock`, `FlushViewOfFile`, ...) outside
     core: only the source's and the sink's routes talk to the file.
   - `raw_keys`: uses of the key to a storage's writable bytes (`PYCAUSET_RAW`, core/Keys.hpp) outside the
     key's own files (Keys.hpp's kLayerFiles): a kernel writing a result's storage itself. Only a file on
     the legacy list (core/LegacyRawGrants.inc) compiles with one; here its uses are counted, so a legacy
     file cannot grow a new raw writer, and a file on the list with no use left fails until its grant is
     removed (the list only shrinks: LAYER_ENFORCEMENT.md §2.5).
   - `read_keys`: the same for the key to a storage's bytes for reading (`PYCAUSET_READ`) outside the
     read layer's files (Keys.hpp's kReadFiles) and its legacy list (core/LegacyReadGrants.inc): a
     kernel reading a storage past the value reader and the stored-rows source (§2.2).
   A `budget::` question asked through a namespace alias or a using-directive counts (the alias or
   the directive itself), and string literals are left out before comments are, so neither a
   string holding "//" nor a call's name in a string changes a count. Python's `_memory_fits` /
   `_memory_budget` count by any route (an attribute, an import, getattr).
   - `shared_layer`: the files of src/core/ and include/pycauset/core/ that ask the budget or do I/O, by
     name. The shared layer is that list, not the directory: a new core file doing either fails until the
     PR names the shared piece it is and adds it.
   - `python_fit`: the Python side asking the budget itself (`_memory_fits`, `_memory_budget`)
     instead of the engine's plan.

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
KEYS_HPP = ROOT / "include" / "pycauset" / "core" / "Keys.hpp"
RAW_GRANTS = ROOT / "include" / "pycauset" / "core" / "LegacyRawGrants.inc"
READ_GRANTS = ROOT / "include" / "pycauset" / "core" / "LegacyReadGrants.inc"
# The governor's diagnostics, bound for Python and the tests.
FIGURE_FILES = {"src/bindings/bind_core.cpp", "src/bindings/bind_diagnostics.cpp"}
# Files whose matches are not stored data, each with its reason.
NOT_STORED_DATA = {
    # reads /proc and a library's own file to recognise OpenBLAS, no matrix storage
    "src/compute/cpu/BlasSpin.cpp": {"raw_io"},
    # the switches of the I/O hints, bound for the tests (set_io_hints), the sink's diagnostics and the
    # budget's room and one storage's resident pages, read by the tests (no decision is made from them)
    "src/bindings/bind_diagnostics.cpp": {"read_loops", "write_loops", "fit_questions"},
}

# String and character literals first, so a "//" inside one ("http://...") does not hide the rest of
# its line; a literal is kept as "" (a call's name is never inside one).
# (A character literal is one character or one escape, so a digit separator, 1'000'000, is not one.)
_COMMENT = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\[^\'\n]{1,9}|[^\'\\\n])\'|//[^\n]*|/\*.*?\*/', re.S)


def _strip_cpp(text: str) -> str:
    return _COMMENT.sub(lambda m: '""' if m.group(0)[0] in "\"'" else "", text)


# A namespace alias (namespace b = core::budget; b::fits) or a using-directive of the budget outside
# core counts as a fit question of its own: it exists to ask one without saying budget::.
_PY_COMMENT = re.compile(r"#[^\n]*")
RATCHETED_CPP = {
    "fit_questions": re.compile(
        r"\bbudget::(?!(?:set_limit|limit|set_thread_request|hold|held|Held|Margin|kInRam|kSmallBytes)\b)\w+|"
        r"\bnamespace\s+\w+\s*=\s*[\w:]*\bbudget\b|\busing\s+namespace\s+[\w:]*\bbudget\b|"
        # The plan's cached budget answers, asked from a kernel: the same question under the plan's name.
        r"\bPlan::(?:keep|writes)\s*\("
    ),
    "placement_questions": re.compile(r"\bis_file_backed\s*\("),
    "read_loops": re.compile(
        r"\b(?:read_soon|read_soon_runs|read_done|read_ahead|resident_bytes)\s*\(|\bRangeReader\b|"
        # A walk's knobs set by its caller: whether to walk by pieces, what is in memory, what to ask.
        r"\b(?:read_by_pieces|read_by_panels|in_memory|ask_band)\s*\(|\bAskedScope\b"
    ),
    "write_loops": re.compile(r"\b(?:write_behind_account|write_behind_tracks)\s*\("),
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
# (After the others: counted outside the key's layer files, which are more than SHARED.)
RAW_KEY = re.compile(r"\bPYCAUSET_RAW\b")
READ_KEY = re.compile(r"\bPYCAUSET_READ\b")
RATCHETED_PY = {
    # The binding by any route: an attribute, an import, getattr's string.
    "python_fit": re.compile(r"\b_memory_(?:fits|budget)\b"),
}
# What the access planner does by right: it asks for the runs it plans, and records where a storage lives.
PLANNER_OWN = ("read_loops", "placement_questions")
KEYS = (*RATCHETED_CPP, *RATCHETED_PY, "shared_layer", "raw_keys", "read_keys")


def _quoted(text: str) -> list[str]:
    return re.findall(r'"([^"\n]+)"', re.sub(r"//[^\n]*", "", text))


def key_layer_files(name: str = "kLayerFiles") -> tuple[str, ...]:
    """Keys.hpp's kLayerFiles (kReadFiles): the files that hold the key to writable storage (to reading it) by right."""
    body = re.search(name + r"\[\]\s*=\s*\{(.*?)\};", KEYS_HPP.read_text(), re.S)
    if not body:
        sys.exit(f"check_memory.py: {name} not found in include/pycauset/core/Keys.hpp")
    return tuple(_quoted(body.group(1)))


def raw_grants() -> list[str]:
    return _quoted(RAW_GRANTS.read_text())


def read_grants() -> list[str]:
    return _quoted(READ_GRANTS.read_text())


def _in_key_layer(rel: str, layer: tuple[str, ...]) -> bool:
    return any(rel.startswith(e) if e.endswith("/") else rel == e for e in layer)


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
    layer, read_layer = key_layer_files(), key_layer_files("kReadFiles")
    for rel, text in sources():
        if not rel.endswith(".py") and not _in_key_layer(rel, layer):
            if n := len(RAW_KEY.findall(_strip_cpp(text))):
                per_file["raw_keys"][rel] = n
        if not rel.endswith(".py") and not _in_key_layer(rel, read_layer):
            if n := len(READ_KEY.findall(_strip_cpp(text))):
                per_file["read_keys"][rel] = n
        if rel.startswith(SHARED):
            # The shared layer is a list of files, not a directory: a core file that asks the budget or does
            # I/O is named in the ratchet (1 each), so an operation's private loop put in a new core file fails.
            code = _strip_cpp(text)
            if any(pattern.search(code) for pattern in RATCHETED_CPP.values()):
                per_file["shared_layer"][rel] = 1
            continue
        python = rel.endswith(".py")
        planner = rel in layer  # (a file kLayerFiles names itself, not one under a directory entry)
        code = _PY_COMMENT.sub("", text) if python else _strip_cpp(text)
        for key, pattern in (RATCHETED_PY if python else RATCHETED_CPP).items():
            if key in NOT_STORED_DATA.get(rel, ()) or (planner and key in PLANNER_OWN):
                continue
            if n := len(pattern.findall(code)):
                per_file[key][rel] = n
    return per_file


WHERE = {
    "fit_questions": "a memory decision belongs to the plan (core/MemoryPlan.hpp: declare it in the Cost and ask the "
    "plan), not a budget:: question of this file's own",
    "placement_questions": "where an operand lives is the plan's answer (EXPLICIT_IO.md principle 1), not a route "
    "chosen by is_file_backed() here",
    "read_loops": "stored rows are read through the one source (core/StoredRows.hpp; ooc::for_each_panel until E1b), "
    "not a read loop with hints of its own",
    "write_loops": "a result past the memory is written through the sink (core/RangeWriter.hpp), not by a private "
    "writer reporting to the write-behind",
    "raw_io": "only the source's and the sink's routes (src/core/) move file data or steer the page cache",
    "python_fit": "the Python side asks the engine's plan (or a binding that does), not the budget",
    "raw_keys": "a result's storage is written through the sink (io::Stored / io::write_rows, the family's sink), "
    "not through a pointer this file takes with PYCAUSET_RAW (LAYER_ENFORCEMENT.md)",
    "read_keys": "a storage is read through the value reader (values::Reader) or the stored-rows source "
    "(io::StoredRows), not through a pointer this file takes with PYCAUSET_READ (ONE_READ_PATH.md)",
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


def grants_ok(now: dict[str, dict[str, int]]) -> bool:
    """The legacy list and the files that use the key agree: no grant without a use left."""
    ok = True
    for key, grants, inc, macro, instead in (
            ("raw_keys", raw_grants(), "LegacyRawGrants.inc", "PYCAUSET_RAW", "write through the sink"),
            ("read_keys", read_grants(), "LegacyReadGrants.inc", "PYCAUSET_READ", "read through the value reader")):
        granted, using = set(grants), set(now[key])
        for f in sorted(granted - using):
            print(f"{key}: {f} is on the legacy list (core/{inc}) and no longer uses {macro}: "
                  f"remove its line (the list only shrinks)")
        for f in sorted(using - granted):
            print(f"{key}: {f} uses {macro} and is not on the legacy list: it does not compile; {instead}")
        ok = ok and granted == using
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
    bad = not grants_ok(now) or bad
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
