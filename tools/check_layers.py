"""Fails when a shared layer is not locked the way it says it is (documentation/dev/design/LAYER_ENFORCEMENT.md).

    python tools/check_layers.py   # check, and print the scorecard: layers, locks, counts (CI: pr-rules.yml)

tools/layers.json says, for every shared layer of the engine map (tools/check_engine_map.py's
LAYERS), what going around the layer looks like and what stops it: a key (the bypass does not
compile), a ratchet (it is counted and the count only goes down), none (there is no way around it:
the reason, approved by the maintainer), or, for a way past it that is not locked yet, the reason and
the phase that locks it. This check holds the table to the code:

1. **Every layer is in the table, and nothing else is.** A layer added to the engine map without
   an entry here fails: a shared layer is not one until it says how it cannot be bypassed
   (documentation/project/protocols/Adding Shared Layers.md).
2. **Every lock is real.** A key: its class and macro are in core/Keys.hpp, its legacy list exists,
   each planted violation exists under cmake/enforcement/ and is registered in Enforcement.cmake as
   `fails`. A ratchet: each count exists in the file it names. A tracker names a layer of the table.
   An open lock gives its reason, and no layer has open locks only: something blocks a new way around
   every layer. Every count of tools/check_bypasses.py belongs to a layer, and none is above its
   ratchet (that check runs here).
3. **Nothing forges a key.** A key reads the file it is made in from the compiler
   (std::source_location), so the compiler refuses a key made for another file's name. What is left
   is checked here, outside core/Keys.hpp: no call of a key's maker but through its macro, no
   `std::source_location` (one taken in a layer file and passed on would be that file's key), no
   `#line`, no definition of the macros that anchor the grants or of a key's macro, no key type
   except as a parameter; no `const_cast` outside the files that hold the key by right, and no
   C-style pointer cast or pointer `bit_cast` anywhere (the read pointer made writable);
   no BLAS / LAPACK routine called by the library's own name (`cblas_*`, `LAPACKE_*`, `blas::raw`)
   outside the door (BLAS_DOOR), so every call goes through a typed routine that counts its work;
   CMakeLists.txt includes Enforcement.cmake, and every case under cmake/enforcement/ is compiled
   by it.

What only a diff shows (a new layer added open, a legacy list or a count that grew, a guard file
changed) is tools/check_pr_rules.py's part."""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

import check_bypasses
import check_doors
import check_engine_map

ROOT = Path(__file__).resolve().parent.parent
TABLE = ROOT / "tools" / "layers.json"
KEYS_HPP = ROOT / "include" / "pycauset" / "core" / "Keys.hpp"
CASES = ROOT / "cmake" / "enforcement"
ENFORCEMENT = CASES / "Enforcement.cmake"
OPERATORS_INC = ROOT / "include" / "pycauset" / "core" / "Operators.inc"
OPERATORS_TEST = ROOT / "tests" / "engine" / "test_operator_table.py"
HOWS = ("key", "ratchet", "tracker", "none", "open")
# The files a PR changes only with the `layer-guards` label (check_pr_rules.py): the keys, the
# planted cases, the table and the checks that hold them.
GUARDS = ("include/pycauset/core/Keys.hpp", "cmake/enforcement/", "tools/layers.json", "tools/check_layers.py",
          "tools/check_pr_rules.py", "tools/check_bypasses.py", "tests/engine/test_bypasses.py",
          "tools/check_memory.py", "tools/check_dispatch.py", "tools/check_engine_map.py",
          # The compiler's list (§2.6): the mark, the check and its planted bypasses. (The list itself changes with
          # the code: a count that rises there is an exception.)
          "include/pycauset/core/Doors.hpp", "tools/check_doors.py", "tools/doors_planted.cpp",
          "tests/engine/test_doors.py",
          ".github/workflows/pr-rules.yml", ".github/workflows/layer-guards.yml", ".github/workflows/bror-signoff.yml",
          "tests/engine/test_signoff.py",
          "include/pycauset/core/Operators.hpp", "tests/engine/test_operator_table.py",
          # Every public operation runs through the shared routes its row names (§4.9).
          "tests/engine/test_operation_routes.py",
          # The plan's preview held to the class bound (§4.4), and scratch held to the plan's claims (§2.3).
          "tests/engine/test_plan_grid.py", "tests/engine/test_scratch_meter.py",
          # The class bound and the work counter (§4.2, §4.9), and the tests that hold the engine to them.
          "include/pycauset/core/ReadBound.hpp", "src/core/ReadBound.cpp", "include/pycauset/core/WorkCount.hpp",
          "tests/engine/test_read_bound.py", "tests/engine/test_work_count.py",
          # The I/O meter's snapshot and its planted violations (ONE_READ_PATH.md; §4.1).
          "documentation/dev/atlas/io.json.gz", "tests/engine/test_io_gate.py")
# The BLAS / LAPACK door (§4.9): the library's own names (cblas_*, LAPACKE_*, blas::raw) are written only here.
# Anywhere else a call goes through the typed routines (blas::gemm, ...), which count their work. (blas::
# reaches raw:: by a using-directive, so `blas::cblas_dgemm` would compile in a kernel: only this check stops it.)
BLAS_DOOR = ("include/pycauset/compute/cpu/Blas.hpp", "include/pycauset/compute/cpu/BlasFunctions.def",
             "src/compute/cpu/WorkEstimate.cpp",  # (the progress line's rate calibration: no operation's work)
             "src/compute/cpu/CpuLinalg.cpp")  # (LAPACKE_set_nancheck: a switch, no work)
ENGINE = ("src", "include")
DOORS = "tools/doors.json"  # the compiler's list (check_doors.py)
DOORS_BY_HAND = "tools/doors_by_hand.tsv"


def table() -> dict[str, list[dict]]:
    return {k: v for k, v in json.loads(TABLE.read_text()).items() if not k.startswith("_")}


def legacy_lists(t: dict[str, list[dict]] | None = None) -> list[str]:
    return sorted({lock["legacy"] for locks in (t or table()).values() for lock in locks if lock.get("legacy")})


def count_files(t: dict[str, list[dict]] | None = None) -> list[str]:
    return sorted({f for locks in (t or table()).values() for lock in locks
                   for f, _ in (*lock.get("counts", ()), *lock.get("floors", ()))})


def quoted(text: str) -> list[str]:
    return re.findall(r'"([^"\n]+)"', re.sub(r"//[^\n]*", "", text))


def total(text: str, file: str, name: str) -> int | None:
    """The count `name` in `text`, the contents of `file` (None: not there). A ratchet file (.json):
    the number, or the sum of the per-file table. A Python file: the entries of the module-level
    dict, list, set or tuple `name` (a hand-kept list of allowed breaches: the meter's KNOWN)."""
    if file.endswith(".json"):
        data = json.loads(text)
        if name not in data:
            return None
        v = data[name]
        return sum(v.values()) if isinstance(v, dict) else int(v)
    if file.endswith(".inc"):  # the operator table: its rows that say more than the default
        listed = entries(text, file, name)
        return None if listed is None else len(listed)
    for node in ast.parse(text).body:
        targets = (node.targets if isinstance(node, ast.Assign)
                   else [node.target] if isinstance(node, ast.AnnAssign) else [])
        if any(isinstance(t, ast.Name) and t.id == name for t in targets):
            v = node.value
            if isinstance(v, ast.Dict):
                return len(v.keys)
            if isinstance(v, ast.List | ast.Set | ast.Tuple):
                return len(v.elts)
            return None  # (built by code: not a list a reader can count)
    return None


# The words of a row's steps (core/Operators.hpp, Steps): who works them, and the styles that read more than once.
ROUTES = {"Library", "Map", "Zip", "Reduce", "Scan", "Gather", "Products", "Order"}
MOVED = {"NoRead", "Fill", "Copy", "Import", "Export"}
# The words counted as `moves`: a loop of the operation's own could fill or copy, and no measure would tell it from a
# shared one. (NoRead is measured: no page of an operand is read.)
COUNTED_MOVES = {"Moves", *MOVED} - {"NoRead"}
STYLES = {"Tiles": "Product", "Slabs": "Factor", "Sweeps": "Iterative"}


def _steps(steps: str) -> tuple[str, str]:
    """A row's steps as (the read classes beyond once, who works them): `Slabs(Library) | Map` is
    ("Factor", "Library | Map"). A word it does not know stays as it is (operator_errors names it)."""
    reads, by = set(), []
    for step in steps.split("|"):
        style, word = re.fullmatch(r"(?:(\w+)\()?\s*(.*?)\s*\)?", step.strip()).groups()
        if style:
            reads.add(STYLES.get(style, style))
        by.append(word)
    return " | ".join(sorted(reads)) or "Once", " | ".join(dict.fromkeys(by))


def operator_rows(text: str) -> list[tuple[str, str, str, str, str]]:
    """core/Operators.inc's rows: (label, tier, reads, who works them, exempt). Two forms read the same, so that a
    count compares across the change from one to the other: ROW(label, tier, reads, routes, exempt), and
    ROW(label, tier, steps, exempt)."""
    rows = re.findall(r'^ROW\("([^"]*)",\s*(\w+),\s*([^,]+?),\s*(?:([^,"]+?),\s*)?"([^"]*)"\)\s*$', text, re.M)
    return [(label, tier, *((" | ".join(sorted(a.split(" | "))), b) if b else _steps(a)), exempt)
            for label, tier, a, b, exempt in rows]


def entries(text: str, file: str, name: str) -> dict[str, int] | None:
    """The count `name` in `text` entry by entry (None: a bare number, or not there): a per-file
    table's files and their counts, the entries of a Python list (each as its source), the operator
    table's rows that say more than the default. A swap (one entry out, another in) leaves `total`
    unchanged; this shows the new entry."""
    if file.endswith(".json"):
        v = json.loads(text).get(name)
        if isinstance(v, dict) and file == DOORS:  # (a place may move within its file, and its status change)
            return check_doors.per_file(check_doors.parse(text), name)
        return {str(k): int(n) for k, n in v.items()} if isinstance(v, dict) else None
    if file.endswith(".inc"):
        rows = operator_rows(text)
        if name == "reads":
            return {f"{label} ({reads})": 1 for label, _, reads, *_ in rows if reads != "Once"}
        if name in ("unrouted", "moves"):
            counted = {"Unrouted"} if name == "unrouted" else COUNTED_MOVES
            return {label: 1 for label, *_, routes, exempt in rows if counted & set(routes.split(" | ")) and not exempt}
        return {label: 1 for label, *_, exempt in rows if exempt} if name == "exempt" else None
    for node in ast.parse(text).body:
        targets = (node.targets if isinstance(node, ast.Assign)
                   else [node.target] if isinstance(node, ast.AnnAssign) else [])
        if any(isinstance(t, ast.Name) and t.id == name for t in targets):
            v = node.value
            elts = (v.keys if isinstance(v, ast.Dict)
                    else v.elts if isinstance(v, ast.List | ast.Set | ast.Tuple) else None)
            return None if elts is None else {ast.unparse(e): 1 for e in elts if e is not None}
    return None


def members(text: str, file: str, name: str) -> set[str] | None:
    """The set `name` in `text`, the contents of `file` (None: not there): a set that only grows
    (a lock's "floors"). The operator table's "core": the labels of its core tier."""
    if file.endswith(".inc") and name == "core":
        return {label for label, tier, *_ in operator_rows(text) if tier == "Core"}
    return None


def engine_labels() -> set[str]:
    """The operation names the engine itself gives (core::OperationName with a literal)."""
    name = re.compile(r'\bOperationName\b(?:\s+\w+)?\s*\(\s*"([^"]+)"\s*\)')
    out: set[str] = set()
    for top in ENGINE:
        for p in sorted((ROOT / top).rglob("*")):
            if p.suffix in (".cpp", ".hpp", ".h"):
                out |= set(name.findall(_code(p.read_text(errors="replace"), strings=True)))
    return out


def operator_errors() -> list[str]:
    """The operator table against the sources: sorted, one row a label, a row for every name the
    engine gives, and the completeness test's own list of those names true."""
    text, where = OPERATORS_INC.read_text(), "core/Operators.inc"
    rows = operator_rows(text)
    labels = [row[0] for row in rows]
    out = []
    if labels != sorted(set(labels)):
        out.append(f"{where}: rows sorted by label, each label once")
    if len(rows) != sum(1 for line in text.splitlines() if line.startswith("ROW(")):
        out.append(f'{where}: a row this check cannot read (one ROW("label", tier, steps, "exempt") a line)')
    for label, tier, reads, routes, exempt in rows:
        if tier not in ("Core", "Rest"):
            out.append(f"{where}: {label}: unknown tier {tier!r}")
        if tier == "Core" and exempt:
            out.append(f"{where}: {label}: of the core tier and exempt from the meter: one or the other")
        if not set(reads.replace(" ", "").split("|")) <= {"Once", "Product", "Factor", "Iterative"}:
            out.append(f"{where}: {label}: unknown read class in {reads!r}")
        named = set(routes.replace(" ", "").split("|"))
        if named - ROUTES - MOVED and routes not in ("Unrouted", "Moves"):
            out.append(f"{where}: {label}: unknown step in {routes!r} (one or more of "
                       f"{', '.join(sorted(ROUTES | MOVED))}, one in a style ({', '.join(STYLES)}), or "
                       f"Unrouted or Moves alone)")
        if exempt and reads != "Once":
            out.append(f"{where}: {label}: exempt from the meter and given a read class: one or the other")
    engine = engine_labels()
    for label in sorted(engine - set(labels)):
        out.append(f"{where}: no row for {label!r}, an operation name the engine gives (core::OperationName)")
    test = OPERATORS_TEST.read_text()
    listed = re.search(r"^BINDING = \{(.*?)\}", test, re.S | re.M)
    if not listed or set(re.findall(r'"([^"]+)"', listed.group(1))) != engine:
        out.append(f"{OPERATORS_TEST.relative_to(ROOT)}: BINDING is not the engine's own operation names "
                   f"(the sources give {sorted(engine)})")
    return out


def count_of(file: str, name: str) -> int | None:
    return total((ROOT / file).read_text(), file, name)


def registered_cases() -> dict[str, str]:
    """Enforcement.cmake's cases: name -> "compiles" | "fails"."""
    return dict(re.findall(r"^pycauset_planted\(\s*(\S+)\s+(compiles|fails)\b", ENFORCEMENT.read_text(), re.M))


def key_layer_files() -> tuple[str, ...]:
    body = re.search(r"kLayerFiles\[\]\s*=\s*\{(.*?)\};", KEYS_HPP.read_text(), re.S)
    return tuple(quoted(body.group(1))) if body else ()


def table_errors(t: dict[str, list[dict]]) -> list[str]:
    out = []
    layers = [key for key, *_ in check_engine_map.LAYERS]
    for key in layers:
        if key not in t:
            out.append(f"{key}: a shared layer of the engine map with no entry in tools/layers.json: say how it is "
                       f"locked (Adding Shared Layers.md)")
    for key in t:
        if key not in layers:
            out.append(f"{key}: in tools/layers.json and not a layer of tools/check_engine_map.py (LAYERS)")
    keys_text = KEYS_HPP.read_text()
    cases = registered_cases()
    if "compiles" not in cases.values():
        out.append("Enforcement.cmake registers no control (a case that must compile): the planted violations prove "
                   "nothing")
    for key, locks in t.items():
        if all(lock.get("how") == "open" for lock in locks):
            out.append(f"{key}: nothing blocks a new way around this layer: give it a count that cannot rise "
                       f"(a rule of tools/check_bypasses.py) or a key")
        for lock in locks:
            how = lock.get("how")
            if how not in HOWS:
                out.append(f"{key}: unknown kind of lock {how!r} (one of {', '.join(HOWS)})")
                continue
            if not lock.get("bypass"):
                out.append(f"{key}: a {how} lock that does not say what it stops (bypass)")
            for file, name in lock.get("counts", ()):
                if not (ROOT / file).is_file() or count_of(file, name) is None:
                    out.append(f"{key}: the count {name} is not in {file}")
            for file, name in lock.get("floors", ()):
                if not (ROOT / file).is_file() or members((ROOT / file).read_text(), file, name) is None:
                    out.append(f"{key}: the set {name} is not in {file}")
            if how == "key":
                if not re.search(rf"\bclass {re.escape(lock.get('key', ''))}\b", keys_text):
                    out.append(f"{key}: no class key::{lock.get('key')} in core/Keys.hpp")
                if lock.get("maker"):  # (no list of files: its one friend makes the key)
                    if not re.search(rf"\bclass {re.escape(lock['key'])} {{\s*friend class [\w:]+;", keys_text):
                        out.append(f"{key}: key::{lock['key']} names no maker (friend class) in core/Keys.hpp")
                elif not re.search(rf"^#define {re.escape(lock.get('macro', ' '))}\b", keys_text, re.M):
                    out.append(f"{key}: the macro {lock.get('macro')} is not defined in core/Keys.hpp")
                if lock.get("maker"):
                    pass
                elif not lock.get("legacy") or not (ROOT / lock["legacy"]).is_file():
                    out.append(f"{key}: the legacy list {lock.get('legacy')} does not exist")
                else:
                    for f in quoted((ROOT / lock["legacy"]).read_text()):
                        if not (ROOT / f).is_file():
                            out.append(f"{key}: {lock['legacy']} names {f}, which does not exist: remove its line")
                if not lock.get("planted"):
                    out.append(f"{key}: a key with no planted violation: nothing shows that it bites")
                for case in lock.get("planted", ()):
                    if not (CASES / f"{case}.cpp").is_file():
                        out.append(f"{key}: the planted violation cmake/enforcement/{case}.cpp does not exist")
                    elif cases.get(case) != "fails":
                        out.append(f"{key}: the planted violation {case} is not registered in Enforcement.cmake as "
                                   f"`fails`")
            elif how == "ratchet" and not lock.get("counts"):
                out.append(f"{key}: a ratchet with no count")
            elif how == "tracker" and lock.get("of") not in t:
                out.append(f"{key}: a tracker of {lock.get('of')!r}, which is not a layer of the table")
            elif how in ("open", "none") and len(lock.get("reason", "")) < 20:
                out.append(f"{key}: a lock that is {how} gives its reason (open: and the phase that locks it)")
    named = {name for locks in t.values() for lock in locks for _, name in lock.get("counts", ())}
    for kind in check_doors.KINDS:
        if kind not in named:
            out.append(f"{kind}: a kind of door (tools/check_doors.py) that no layer of tools/layers.json names")
    for rule in check_bypasses.RULES:
        if rule.name not in named:
            out.append(f"{rule.name}: a count of tools/check_bypasses.py that no layer of tools/layers.json names")
    return out


_COMMENT = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\[^\'\n]{1,9}|[^\'\\\n])\'|//[^\n]*|/\*.*?\*/', re.S)


def _code(text: str, strings: bool = False) -> str:
    """`text` without its comments, and with its string literals emptied unless `strings`."""
    return _COMMENT.sub(lambda m: (m.group(0) if strings else '""') if m.group(0)[0] in "\"'" else "", text)


# Each forgery: (pattern, where it is allowed (a predicate on the path), what it is).
def forgery_errors(t: dict[str, list[dict]]) -> list[str]:
    layer = key_layer_files()
    in_layer = lambda rel: any(rel.startswith(e) if e.endswith("/") else rel == e for e in layer)  # noqa: E731
    keys = sorted({lock["key"] for locks in t.values() for lock in locks if lock.get("macro")})
    macros = sorted({lock["macro"] for locks in t.values() for lock in locks if lock.get("macro")})
    anchors = ["PYCAUSET_SOURCE_DIR", "PYCAUSET_BINARY_DIR", *macros]
    never = lambda rel: False  # noqa: E731
    rules = [
        (re.compile(r"\b(?:" + "|".join(keys or ["-"]) + r")::here\b"), never,
         "a key's maker called by hand: only the key's macro makes one"),
        (re.compile(r"\bsource_location\b"), never,
         "std::source_location in the engine: a location taken in a layer file would be that file's key"),
        (re.compile(r"^\s*#\s*line\b", re.M), never, "#line changes the file a key's macro sees"),
        (re.compile(r"^\s*#\s*(?:define|undef)\s+(?:" + "|".join(map(re.escape, anchors)) + r")\b", re.M), never,
         "a definition of what anchors the grants"),
        (re.compile(r"\bconst_cast\b"), in_layer,
         "const_cast: the read pointer of a storage is not made writable outside the layer (take the key)"),
        # The other two ways to drop const from a pointer (static_cast and reinterpret_cast cannot).
        (re.compile(r"(?<![\w>\]])\(\s*(?:const\s+)?[A-Za-z_][\w:<>, ]*?(?<!:)\s*\*+\s*(?:const\s*)?\)\s*[\w(&]"),
         never,
         "a C-style pointer cast (it can drop const from a storage's read pointer): static_cast or reinterpret_cast"),
        (re.compile(r"\bbit_cast\s*<[^<>]*\*\s*>"), never, "a pointer made by bit_cast (it can drop const)"),
        (re.compile(r"\b(?:cblas_\w+|LAPACKE_\w+|blas::raw\b)|\busing\s+namespace\s+(?:[\w:]*::)?raw\b"
                    r"|\bnamespace\s+\w+\s*=\s*[\w:]*\braw\b"), lambda rel: rel in BLAS_DOOR,
         "the BLAS / LAPACK library called by its own name: call the typed routine (blas::gemm, ...), which counts "
         "its work (core/WorkCount.hpp)"),
    ]
    if keys:
        # A key type outside Keys.hpp: a parameter's type (`key::Raw)` / `key::Raw,` / `key::Raw k`) and nothing else.
        # (or that parameter's default, the place of the call: `key::Element = PYCAUSET_CALLER_ELEMENT)`)
        rules.append((re.compile(r"\bkey::(?:" + "|".join(keys) + r")\b(?!\s*(?:=\s*PYCAUSET_CALLER_\w+\s*\)|[),]"
                                 r"|[A-Za-z_]\w*\s*[),]))"), never,
                      "a key type used otherwise than as a parameter (a key is made by its macro and passed on)"))
        rules.append((re.compile(r"\bbit_cast\s*<[^>]*\bkey::"), never, "a key made from bytes"))
    out = []
    for top in ENGINE:
        for path in sorted((ROOT / top).rglob("*")):
            if path.suffix not in (".cpp", ".hpp", ".h", ".inc", ".def") or not path.is_file() or path == KEYS_HPP:
                continue
            rel = path.relative_to(ROOT).as_posix()
            code = _code(path.read_text(encoding="utf-8-sig", errors="replace"))
            for pattern, allowed, what in rules:
                if allowed(rel):
                    continue
                for m in pattern.finditer(code):
                    out.append(f"{rel}:{code.count(chr(10), 0, m.start()) + 1}: {what}")
    if not re.search(r"^include\(cmake/enforcement/Enforcement\.cmake\)", (ROOT / "CMakeLists.txt").read_text(), re.M):
        out.append("CMakeLists.txt no longer includes cmake/enforcement/Enforcement.cmake: the keys' grants and the "
                   "planted violations are off")
    cases = registered_cases()
    for path in sorted(CASES.rglob("*.cpp")):
        case = path.relative_to(CASES).with_suffix("").as_posix()
        if case not in cases:
            out.append(f"cmake/enforcement/{case}.cpp is not compiled by Enforcement.cmake (pycauset_planted)")
    for case in cases:
        if not (CASES / f"{case}.cpp").is_file():
            out.append(f"Enforcement.cmake registers {case}, which does not exist")
    return out


def scorecard(t: dict[str, list[dict]]) -> str:
    what = {key: text for key, text, *_ in check_engine_map.LAYERS}
    rows = ["| layer | what it is | going around it | stopped by | left |", "|---|---|---|---|---|"]
    tally = {how: 0 for how in HOWS}
    for key, *_ in check_engine_map.LAYERS:
        for lock in t.get(key, ()):
            how = lock["how"]
            tally[how] += 1
            left = [f"{name} {count_of(file, name)}" for file, name in lock.get("counts", ())]
            left += [f"{name} {len(members((ROOT / file).read_text(), file, name))} (only grows)"
                     for file, name in lock.get("floors", ())]
            if how == "key":
                name = lock.get("macro") or "key::" + lock["key"]
                by = f"**key** `{name}`: does not compile ({len(lock['planted'])} planted violations)"
                files = 0 if lock.get("maker") else len(quoted((ROOT / lock["legacy"]).read_text()))
                left.insert(0, f"{files} legacy files")
            elif how == "ratchet":
                by = "ratchet: counted, only goes down" + (f". Next: {lock['next']}" if lock.get("next") else "")
            elif how == "tracker":
                by = f"tracks a bypass of `{lock['of']}`"
            elif how == "none":
                by = f"needs no block: {lock['reason']}"
            else:
                by = f"**open**: {lock['reason']}"
            rows.append(f"| `{key}` | {what.get(key, '')} | {lock['bypass']} | {by} | {', '.join(left)} |")
    head = (f"{len(t)} shared layers: {tally['key']} locked by a key, {tally['ratchet']} by a ratchet, "
            f"{tally['tracker']} trackers, {tally['none']} with nothing to block, "
            f"**{tally['open']} locks still open**.\n")
    return head + "\n" + "\n".join(rows)


def main() -> int:
    t = table()
    errors = table_errors(t)
    if errors:  # (the scorecard reads the table: not written from a broken one)
        print("\n".join(errors))
        return 1
    errors = forgery_errors(t) + operator_errors() + check_bypasses.errors()
    if errors:
        print("\n".join(errors))
        return 1
    print(scorecard(t))
    return 0


if __name__ == "__main__":
    sys.exit(main())
