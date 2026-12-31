"""The compiler's list of the ways around the shared layers, held to a committed one
(documentation/dev/design/LAYER_ENFORCEMENT.md §2.6).

    cmake -S . -B build/doors -DCMAKE_EXPORT_COMPILE_COMMANDS=ON   # configured only, nothing is built
    python tools/check_doors.py --build build/doors                # check (CI: ci.yml, the job `doors`)
    python tools/check_doors.py --build build/doors --update       # after a change: rewrite the counts
    python tools/check_doors.py --build build/doors --list [kind]  # every use, with its line

A **door** is a function or class that hands out stored values, or does a shared layer's work, marked
where it is declared: `PYCAUSET_DOOR(kind)` (core/Doors.hpp), nothing in a normal build. This check
compiles every engine source for its messages only (g++ -fsyntax-only) with the marks on, and the compiler
reports each use of a marked name however it is written: through a template, a macro, an alias, a
dependent type. A text search sees only the spellings it was given.

tools/doors.json is the committed list: one row for each file, function and marked name outside the layer's
own files (KINDS), with the number of places and what is to become of them:

    waits: <step>    it goes, by that step of the cleanup (the progress page counts these); `waits 2: ` when only
                     two of the row's places do
    stays: <reason>  judged: this use is right where it is
    held: <why>      not judged place by place; it was in a text count, and no new one is added

There are no line numbers, so an edit elsewhere changes nothing. A use that is not on the list fails, and so
does a row whose uses are gone, until the list follows (`--update` keeps the statuses and leaves a new
row's empty, which fails until it is written). A count that rises is a declared exception
(tools/check_pr_rules.py: Bror's sign-off), except where a function moved to another file with its uses.

tools/doors_by_hand.tsv holds what waits for the same work and has no name to mark (arithmetic written out, a
loop in Python, a dtype or structure rule): kept by hand, from the proof of 28 December 2026. The compiler does
not hold it, so its number is always shown apart. This check only asks that the function each row names is there.

Every run also compiles tools/doors_planted.cpp: one planted bypass for each kind, which must be reported,
and a control, which must not.

On Windows (cl.exe) the same command asks one thing only: that no file uses a door in more places than the
list has for it. That finds what is compiled there alone; the batch benchmark's run of CI does it.
cl.exe reports fewer uses than g++ (690 of 808 places on 29 December 2026; mostly get() on a type that a
template or a generic lambda deduces), so g++'s run is the check and this one a second look.

What it cannot see: whether a use is slow; arithmetic copied by hand; a template no source instantiates (it
is no code); before the batch, code compiled on Windows only."""
from __future__ import annotations

import collections
import csv
import json
import os
import re
import shlex
import subprocess
import sys
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIST = ROOT / "tools" / "doors.json"
LIST_GCC = "13"  # the g++ whose reports the list holds (CI's job runs on the system that ships it)
BY_HAND = ROOT / "tools" / "doors_by_hand.tsv"
PLANTED = ROOT / "tools" / "doors_planted.cpp"
STATUS = re.compile(r"(waits|stays|held)(?: (\d+))?: \S")
# Doors of the kind `element` that take no key: a bit of words the caller holds, a relation's pair test, and the
# bindings' own element functions (granted through the accessors they call).
KEYLESS = {"bit_at", "set_bit", "put_bit", "pair", "any_precedes", "element", "element_get", "element_set",
           "element_set_checked", "viewed_element", "vector_element_get", "vector_element_set", "set_complex",
           "set_value", "logical", "set_many"}
Key = tuple[str, str, str, str]  # (file, function, kind, door)

FAMILIES = ("math/MapFamily.hpp", "math/ZipFamily.hpp", "math/ZipEntry.hpp", "math/ReduceFamily.hpp",
            "math/ReduceAccumulators.hpp", "math/StreamFamily.hpp", "math/StreamWalks.hpp")
READER = ("math/Values", "math/ViewRead", "math/RawRows.hpp", "math/Access.hpp")
STORAGE = ("matrix/", "vector/")
# kind -> (the layer's own files, below src/ or include/pycauset/; what to do instead)
KINDS: dict[str, tuple[tuple[str, ...], str]] = {
    "raw_write": (("core/", *STORAGE, "math/Access.hpp"),
                  "write a result through the sink (io::Stored, io::write_rows, the family's sink)"),
    "raw_read": (("core/", *STORAGE, "math/Access.hpp", "math/Values.hpp"),
                 "read a storage through the value reader (values::Reader) or the stored-rows source (io::StoredRows)"),
    "element": (STORAGE, "read and write rows (values::Reader, io::write_rows), not one value at a time"),
    "layout": ((*READER, "core/StoredRows", "core/Stored.", "core/ReadRoute"),
               "read values through values::Reader or io::StoredRows, not from an access::Layout's bytes"),
    "reader": ((*FAMILIES, *READER), "an operation reads its operand through its family, not with a reader of its own"),
    "loop": ((*FAMILIES, "core/ParallelUtils"),
             "an operation's loop is its family's (map::run, zip::run, reduce::run, stream::run): write the functor"),
    "grid": (("math/BlockOps", "matrix/BlockMatrix"),
             "a block matrix is lowered onto its leaves by block::tilewise / block::matmul (math/BlockOps.hpp)"),
    "destination": (("core/Destination", *FAMILIES),
                    "out= and in-place results are taken by the family and opened by inplace.into"),
    "pending": (("core/", "math/LinearAlgebraShared.hpp"),
                "whether an operand is pending is the recipe's and the shared layer's to answer"),
    "check": (("math/StructureChecks", "math/ScalarOps.hpp", "math/DerivedCache.hpp"),
              "a check of an operand's values goes through the derived-value cache or the class"),
    "order": (("order/Edges", "order/EmbeddedPoints", "order/StoredBits", "order/Relation.hpp"),
              "a family of the order layer reads the relation's rows; a shortcut is a capability with a route in "
              "the planner (Order Layer.md)"),
    "hint": (("core/", "math/Access.hpp"), "the next stored rows belong to the one source (core/StoredRows.hpp)"),
    "write_behind": (("core/",), "a result past the memory is written through the sink (core/RangeWriter.hpp)"),
    "placement": (("core/", "math/Access.hpp"), "where an operand lives is the plan's answer (Plan::of)"),
    "budget": (("core/",), "a memory decision belongs to the plan: declare it in the Cost (core/MemoryPlan.hpp)"),
    "plan": (("core/MemoryPlan", "math/EntryPlan"), "make the call's plan with entry_plan (math/EntryPlan.hpp)"),
    "step": (("core/", "math/Access.hpp", *FAMILIES),
             "a band's or a loop's working memory is claimed by the shared walk (access::bands, the families' loops)"),
}
# Hooks for the tests and the diagnostics: no operation runs through them. (Its raw uses need the key: listed.)
NO_OPERATION = "src/bindings/bind_diagnostics.cpp"


def owned(kind: str, rel: str) -> bool:
    """Whether `rel` is one of the layer's own files for this kind of door."""
    if rel == NO_OPERATION and not kind.startswith("raw_"):
        return True
    return re.sub(r"^(?:src|include/pycauset)/", "", rel).startswith(KINDS[kind][0])


# --- the committed list ------------------------------------------------------------------------------


def parse(text: str) -> dict[Key, tuple[int, str]]:
    out = {}
    for kind, places in json.loads(text).items():
        for row, n in places.items():
            file, fn, door, status = row.split(" | ", 3)
            out[file, fn, kind, door] = (int(n), status)
    return out


def write(rows: dict[Key, tuple[int, str]]) -> str:
    kinds: dict[str, dict[str, int]] = {kind: {} for kind in KINDS}
    for (file, fn, kind, door), (n, status) in sorted(rows.items()):
        kinds[kind][f"{file} | {fn} | {door} | {status}"] = n
    return json.dumps(kinds, indent=1, ensure_ascii=False) + "\n"


def waiting(rows: dict[Key, tuple[int, str]]) -> int:
    """The places that go with a later step."""
    found = ((n, STATUS.match(status)) for n, status in rows.values())
    return sum(int(m[2] or n) for n, m in found if m and m[1] == "waits")


def settled(rows: dict[Key, tuple[int, str]]) -> dict[str, int]:
    """"file: door (kind)" -> the places that wait for nothing (stays, held). Saying so of a place that waited would
    empty the list without the work: what rises here is Bror's to accept (check_pr_rules.py)."""
    out: collections.Counter[str] = collections.Counter()
    for key, (n, status) in rows.items():
        out[f"{key[0]}: {key[3]} ({key[2]})"] += n - waiting({key: (n, status)})
    return dict(out)


def settled_by_hand(text: str) -> dict[str, int]:
    """The same of the hand-kept rows: all that neither waits nor is still to be sorted."""
    out: collections.Counter[str] = collections.Counter()
    for r in by_hand(text):
        if not re.match(r"(?:waits|unsorted)\b", r["status"]):
            out[f"{r['file']}: {r['what']} ({r['layer']})"] += int(r["count"])
    return dict(out)


def by_hand(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(text.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE))


def per_file(rows: dict[Key, tuple[int, str]], kind: str) -> dict[str, int]:
    """"file: door" -> places, for one kind: what may not rise. A use may move within its file."""
    out: collections.Counter[str] = collections.Counter()
    for (file, _, k, door), (n, _) in rows.items():
        if k == kind:
            out[f"{file}: {door}"] += n
    return dict(out)


def follow_moves(old: dict[Key, tuple[int, str]], new: dict[Key, tuple[int, str]]) -> dict[Key, tuple[int, str]]:
    """`old` with each function that moved to another file at its new place: the function left one file with
    all its rows and stands in another, where it was not, with the same doors and counts."""
    def functions(rows: dict[Key, tuple[int, str]]) -> dict[tuple[str, str], dict[tuple[str, str], int]]:
        out: dict[tuple[str, str], dict[tuple[str, str], int]] = collections.defaultdict(dict)
        for (file, fn, kind, door), (n, _) in rows.items():
            if fn:
                out[file, fn][kind, door] = n
        return out

    was, now = functions(old), functions(new)
    out = dict(old)
    came = [at for at in now if at not in was]
    for (file, fn), doors in was.items():
        if (file, fn) in now:
            continue
        to = next((at for at in came if at[1] == fn and now[at] == doors), None)
        if to:
            came.remove(to)
            for kind, door in doors:
                out[to[0], fn, kind, door] = out.pop((file, fn, kind, door))
    return out


# --- the compiler's list -----------------------------------------------------------------------------

# (one line of g++ for each use; its quotes are plain under LC_ALL=C)
_USE = re.compile(r"^(.+?):(\d+):(\d+): warning: '(.*)' is deprecated: DOOR (\w+)")
_USE_MSVC = re.compile(r"^\s*(.+?)\((\d+),(\d+)\): warning C4996: '(.*)': DOOR (\w+)")
Use = tuple[str, int, int, str, str]  # (file, line, column, kind, door)


def door_name(declared: str) -> str:
    """The bare name in the compiler's text of a declaration: `T M<T>::get(uint64_t) const [with T = X]` -> get."""
    declared = declared.split(" [with ")[0]
    while (short := re.sub(r"<[^<>]*>", "", declared)) != declared:
        declared = short
    return re.findall(r"\w+", declared.split("(")[0])[-1]


def marked_classes() -> frozenset[str]:
    """The classes that are doors: cl.exe extends their mark to every member and names them twice a use."""
    mark = re.compile(r"\b(?:class|struct) PYCAUSET_DOOR\(\w+\) (\w+)")
    return frozenset(m[1] for top in ("include", "src") for f in (ROOT / top).rglob("*.hpp")
                     for m in mark.finditer(f.read_text(encoding="utf-8")))


def as_gcc(use: Use, declared: str, classes: frozenset[str]) -> Use | None:
    """What g++ makes of a use that cl.exe reports: a class once a line, and neither its members nor a marked
    variable's own declaration."""
    file, no, column, kind, door = use
    while (short := re.sub(r"<[^<>]*>", "", declared)) != declared:
        declared = short
    owners = re.findall(r"\w+", declared.split("(")[0])[:-1]
    if owners and owners[-1] in classes:
        return None
    line = (ROOT / file).read_text(encoding="utf-8", errors="replace").splitlines()[no - 1]
    if re.search(rf"PYCAUSET_DOOR\(\w+\).*\b{door}\b", line):
        return None
    return (file, no, 0, kind, door) if door in classes else use


def is_msvc(entry: dict) -> bool:
    return bool(re.search(r"\bcl(?:\.exe)?\"?\s", entry["command"], re.I)) and os.name == "nt"


def other_compiler(build: Path) -> str | None:
    """The list is what one compiler reports: another g++ counts differently (15 is silent on a plain local of a
    marked class), so its count is no verdict."""
    entry = json.loads((build / "compile_commands.json").read_text(encoding="utf-8"))[0]
    if is_msvc(entry):
        return None
    version = subprocess.run([flags(entry)[0], "-dumpfullversion", "-dumpversion"], capture_output=True,
                             text=True).stdout.strip()
    if version.split(".")[0] == LIST_GCC:
        return None
    return (f"tools/doors.json is the list of g++ {LIST_GCC}, and {build} compiles with version "
            f"{version or '?'}: configure it with -DCMAKE_CXX_COMPILER=g++-{LIST_GCC}")


def flags(entry: dict) -> list[str]:
    """The unit's own compile command, for its messages only."""
    if is_msvc(entry):
        args = [a.replace('\\"', "\0").replace('"', "").replace("\0", '"')
                for a in re.findall(r'(?:"[^"]*"|\\"|[^\s"])+', entry["command"])]
        args = args[next(i for i, a in enumerate(args) if re.search(r"\bcl(\.exe)?$", a, re.I)):]
        drop = re.compile(r"[/-](?:F[odpR]|O\w|c$|w|W|MP|Zi|showIncludes|FS)")
        keep = [a for a in args if not drop.match(a) and Path(a) != Path(entry["file"])]
        return [*keep, "/DPYCAUSET_LIST_DOORS", "/Zs", "/W3", "/diagnostics:column"]
    args = shlex.split(entry["command"])
    at = args.index("-o")
    del args[at:at + 2]
    keep = [a for a in args if a != "-c" and not a.startswith("-O") and a != entry["file"]]
    if "ccache" in Path(keep[0]).name:
        keep = keep[1:]
    return [*keep, "-DPYCAUSET_LIST_DOORS", "-fsyntax-only", "-Wdeprecated-declarations", "-Wno-error",
            "-fno-diagnostics-show-caret"]


def uses_of(entry: dict, source: str | None = None) -> tuple[set[Use], list[str]]:
    """(the uses of doors in one unit and the headers it reads, the errors if it does not compile)"""
    msvc = is_msvc(entry)  # (it writes its messages to stdout)
    p = subprocess.Popen([*flags(entry), source or entry["file"]], cwd=entry["directory"], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, errors="replace", env={**os.environ, "LC_ALL": "C"})
    uses, errors, classes = set(), [], marked_classes() if msvc else frozenset()
    seen: set[str] = set()  # (cl.exe repeats a line for each instantiation)
    assert p.stdout is not None
    for line in p.stdout:  # (tens of megabytes a unit: read as it comes, kept once a place)
        if msvc and line in seen:
            continue
        if m := (_USE_MSVC if msvc else _USE).match(line):
            seen.add(line)
            path = Path(os.path.normpath(os.path.join(entry["directory"], m[1])))
            if msvc:
                path = path.resolve()  # (cl.exe may write a path in lower case)
            if path.is_relative_to(ROOT):
                use = (path.relative_to(ROOT).as_posix(), int(m[2]), int(m[3]), m[5], door_name(m[4]))
                if kept := as_gcc(use, m[4], classes) if msvc else use:
                    uses.add(kept)
        elif re.search(r" (?:fatal )?error(?::| C\d+:) ", line):
            errors.append(line.strip())
    if p.wait() and not errors:
        errors.append(f"{entry['file']}: the compiler failed ({p.returncode})")
    return uses, errors


def written_at(lines: list[str], no: int, door: str) -> int:
    """The line near `no` that names `door`: g++ 13 is a line off through all of bind_matrix.cpp."""
    near = (no + d for d in (0, 1, -1, 2, -2) if 0 < no + d <= len(lines))
    return next((at for at in near if re.search(rf"\b{door}\b", lines[at - 1])), no)


def function_at(lines: list[str], no: int) -> str:
    """The name of the outermost definition line `no` stands in: a row's label (nothing is decided by it)."""
    for indent in ("", "    "):
        for line in reversed(lines[:no]):
            if not re.match(indent + r"(?!namespace\b|template\b|requires\b|using\b)[A-Za-z_\[]", line):
                continue
            if m := re.match(r"\s*(?:class|struct|union)\s+(?:PYCAUSET_DOOR\(\w+\)\s+)?([\w:]+)", line):
                return m[1]
            line = re.sub(r"PYCAUSET_DOOR\(\w+\)\s*|\[\[.*?\]\]\s*", "", line)
            while (short := re.sub(r"<[^<>]*>", "", line)) != line:
                line = short
            if m := re.search(r"([\w:~]+)\s*\(", line):
                return m[1]
    return ""


def compiled(build: Path) -> tuple[list[Use], list[str]]:
    """Every use of a door in the engine, and what went wrong."""
    table = build / "compile_commands.json"
    if not table.is_file():
        sys.exit(f"{table} is not there: cmake -S . -B {build} -DCMAKE_EXPORT_COMPILE_COMMANDS=ON")
    src = ROOT / "src"
    units = [e for e in json.loads(table.read_text()) if Path(e["file"]).is_relative_to(src)]
    if len(units) < 100:
        sys.exit(f"{table} holds {len(units)} engine sources: configure the whole engine")
    units.sort(key=lambda e: -Path(e["file"]).stat().st_size)  # (the long ones first)
    if errors := planted_errors(*uses_of(units[0], str(PLANTED))):  # (first: a list from a silent compiler is empty)
        return [], errors
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        done = list(pool.map(uses_of, units))
    return sorted(set().union(*(u for u, _ in done))), [e for _, errs in done for e in errs]


def planted_errors(uses: set[Use], errors: list[str]) -> list[str]:
    """Each kind's planted bypass is reported, and nothing in the control is."""
    rel = PLANTED.relative_to(ROOT).as_posix()
    lines = PLANTED.read_text().splitlines()
    seen = {(function_at(lines, no), kind) for file, no, _, kind, _ in uses if file == rel}
    out = [f"{rel}: {e}" for e in errors]
    out += [f"{rel}: the planted bypass of `{kind}` was not reported: its marks are gone or the compiler is silent"
            for kind in KINDS if (f"planted_{kind}", kind) not in seen]
    return out + [f"{rel}: the control was reported ({kind}): it goes through the layer" for fn, kind in sorted(seen)
                  if fn == "control"]


def rows_of(uses: Iterable[Use]) -> dict[Key, int]:
    text: dict[str, list[str]] = {}
    out: collections.Counter[Key] = collections.Counter()
    for file, no, _, kind, door in uses:
        if kind in KINDS and not owned(kind, file):
            lines = text.setdefault(file, (ROOT / file).read_text(encoding="utf-8").splitlines())
            out[file, function_at(lines, written_at(lines, no, door)), kind, door] += 1
    return dict(out)


# --- the check ---------------------------------------------------------------------------------------


def differences(now: dict[Key, int], rows: dict[Key, tuple[int, str]]) -> list[str]:
    out = []
    for key in sorted(set(now) | set(rows)):
        file, fn, kind, door = key
        n, (was, status) = now.get(key, 0), rows.get(key, (0, "held: new"))
        if n > was:
            out.append(f"{file}: {fn or '(no function)'} uses {door} ({kind}) in {n} place(s), the list has {was}: "
                       f"{KINDS[kind][1]}")
        elif n < was:
            out.append(f"{file}: {fn or '(no function)'} uses {door} ({kind}) in {n} place(s), the list has {was}: "
                       f"lower the list in this PR (--update)")
        elif not STATUS.match(status):
            out.append(f"{file}: {fn}: {door} ({kind}): write what becomes of it (waits: / stays: / held:), "
                       f"not {status!r}")
    return out


def more_than_listed(now: dict[Key, int], rows: dict[Key, tuple[int, str]]) -> list[str]:
    """Windows: the files that use a door in more places than the list has (code that is compiled there only)."""
    out = []
    listed = {k: (n, "") for k, n in now.items()}
    for kind in KINDS:
        was = per_file(rows, kind)
        out += [f"{at} ({kind}): {n} place(s) on Windows, the list has {was.get(at, 0)}: {KINDS[kind][1]}"
                for at, n in sorted(per_file(listed, kind).items()) if n > was.get(at, 0)]
    return out


def grant_errors(now: dict[Key, int]) -> list[str]:
    """A key's legacy list names the files that use it, and no other: a file with no use left leaves it."""
    out = []
    for kind, inc in (("raw_write", "LegacyRawGrants.inc"), ("raw_read", "LegacyReadGrants.inc"),
                      ("element", "LegacyElementGrants.inc")):
        path = ROOT / "include" / "pycauset" / "core" / inc
        granted = set(re.findall(r'"([^"\n]+)"', re.sub(r"//[^\n]*", "", path.read_text())))
        out += [f"core/{inc} names {f}, which has no {kind} use left: remove its line (the list only shrinks)"
                for f in sorted(granted - {file for file, _, k, door in now if k == kind and door not in KEYLESS})]
    return out


def by_hand_errors() -> list[str]:
    """The hand-kept rows whose function left its file: the row goes with it."""
    out = []
    for r in by_hand(BY_HAND.read_text(encoding="utf-8")):
        path = ROOT / r["file"]
        if not path.is_file() or not re.search(rf"\b{re.escape(r['function'])}\b", path.read_text(encoding="utf-8")):
            out.append(f"{BY_HAND.name}: {r['file']} has no {r['function']} any more: remove its row, or move it")
    return out


def main() -> int:
    args = sys.argv[1:]
    if "--build" not in args:
        sys.exit(__doc__)
    build = Path(args[args.index("--build") + 1]).resolve()
    if other := other_compiler(build):
        print(other)
        return 1
    uses, errors = compiled(build)
    if errors:
        print("\n".join(errors[:40]))
        return 1
    if "--list" in args:
        only = args[args.index("--list") + 1:][:1]
        for file, no, col, kind, door in uses:
            if kind in KINDS and not owned(kind, file) and (not only or kind == only[0]):
                at = written_at((ROOT / file).read_text(encoding="utf-8").splitlines(), no, door)
                print(f"{file}:{at}:{col}: {door} ({kind})")
        return 0
    now = rows_of(uses)
    rows = parse(LIST.read_text(encoding="utf-8")) if LIST.is_file() else {}
    if os.name == "nt":
        found = more_than_listed(now, rows)
        print("\n".join(found) if found else f"doors on Windows: {sum(now.values())} places, none beyond the list")
        return 1 if found else 0
    if "--update" in args:
        moved = follow_moves(rows, {k: (n, "") for k, n in now.items()})
        LIST.write_text(write({k: (n, moved.get(k, (0, ""))[1]) for k, n in now.items()}), encoding="utf-8")
        print(f"{LIST.name}: {len(now)} rows, {sum(now.values())} places")
        return 0
    found = differences(now, rows) + grant_errors(now) + by_hand_errors()
    print("\n".join(found) if found else f"doors: {sum(now.values())} places in {len(now)} rows, all on the list; "
          f"{waiting(rows)} of them wait for a later step")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
