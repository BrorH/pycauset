"""Fails when src/ gains a hand-written dtype switch, a class question or a compile-time type branch
(the operator rework: documentation/dev/design/OPERATOR_LAYER.md). Dispatch on a dtype belongs to
visit_dtype / visit_matrix (core/DTypeDispatch.hpp) and the value reader (src/math/Values.hpp); a
kernel reads values, it does not ask what class it was given. A class question is a dynamic_cast or
`cls::as<C>` (core/ClassQuestions.hpp: the tag-checked form); `cls::expect<C>`, which asserts a class
the caller made or dispatched on and throws otherwise, is not a branch and is not counted. Those
shared files (SHARED_LAYER) are not counted: everywhere else is. What differs by dtype is asked of
the rulebook (include/pycauset/math/DtypeRules.hpp): an `if constexpr` on a type trait
(is_same_v, is_integral_v, is_floating_point_v, is_complex_v, ...) is counted everywhere else.
The branches that stay are listed, each with its reason, in documentation/dev/Dtype Exceptions.md.

The counts are compared with tools/dispatch_baseline.json. Above it: fail. Below it: fail too,
until the baseline is lowered in the same PR (`--update`), so it only ever goes down.

It counts a third thing the same way: code outside the access planner that asks a packed class for
its stored row offsets (`get_row_offset`, `row_offsets_data`) or computes them by hand (triangle-number
arithmetic: `n * (n + 1) / 2`, `(i - 1) * i / 2`, `2 * n - i + 1`). Where a packed storage's values lie is
the planner's to say (include/pycauset/math/Access.hpp: `access::Layout`, its `stored_row`,
`offset` and `at`; documentation/dev/design/ACCESS_PLANNER.md §4 step 5): a kernel that computes
offsets of its own re-derives the stored order, the class of bug catalog 470-602. The classes that
own the table (PACKED_OWNERS) are not counted, nor a line marked `// packed-ok` (a pair count that
touches no storage). A fourth count, `dense_origin`, is the same bypass for a dense view: its origin
built by hand from `row_offset() * <stride>` instead of asked of the planner (access::Layout's
`at` / `stored_row`; Access.hpp's layout_of is the one owner). Offsets within a row (`j - i`,
`+ col`) and bit-word counts are not counted.

A ratchet per file counts the questions the rule "no per-op structure rules outside the shared
layer" is about, which the counts above do not see (the engine-structure review, finding 3):
`get_structure()` compared or switched on, a dtype compared with a named DataType (`== DataType::
FLOAT64`, under any qualifier), and a named question of core/ClassQuestions.hpp (`cls::bit_view`,
`cls::closure`, `cls::kind_v`, ...; not `cls::expect`, which asserts, nor `cls::as`, counted above).
Comments are not counted. The counts are kept per file in tools/dispatch_ratchet.json: a file
above its count (a new file: above 0) fails, a file below it fails until the ratchet is lowered in
the same PR (`--update`). Most of them are fast-path picks where the general path would also be
right; the ratchet does not ask for zero, only that none is added: a new rule goes to the shared
layer (the rulebook, StructureResolver, the class questions) and its callers ask it.

A second per-file ratchet counts the memory-and-disk decisions taken outside their one owner, the
"second way" that explicit I/O everywhere deletes (documentation/dev/design/MEMORY_PLAN.md;
explicit-io-everywhere, steps 4 and 5): `budget_questions` (a kernel asking the budget whether
something fits or stays resident, or choosing a read / write route itself, instead of asking the
plan), `let_go` (read-ahead and drop hints, `read_soon` / `read_done`, outside the stored-rows source)
and `raw_writes` (`pwrite` / `WriteFile` outside the sink). core/ owns them and is not counted. Same
rule: a file above its count fails, below it fails until lowered, so a new site goes through the
plan, the source or the sink, and the counts only fall, towards zero.

It also fails when the kernel families change: a new src/math/*Family.hpp needs a design note the
maintainer approved, then its name added to FAMILIES here (Adding Operations.md, "No family
fits"). One operation never justifies a family."""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "tools" / "dispatch_baseline.json"
RATCHET = ROOT / "tools" / "dispatch_ratchet.json"
SOURCES = ("src", "include")
# A switch whose first case label is a DataType: the hand-written dtype ladder. Matched by the
# enumerator's name under any qualifier (`DataType::`, `pycauset::DataType::`, an alias `D::`): two
# switches under `using D = DataType` went uncounted until 2026-12-21.
_DTYPE_NAMES = ("BIT|INT8|INT16|INT32|INT64|UINT8|UINT16|UINT32|UINT64|FLOAT16|FLOAT32|FLOAT64|"
                "COMPLEX_FLOAT16|COMPLEX_FLOAT32|COMPLEX_FLOAT64")
SWITCH = re.compile(
    r"switch\s*\((?:[^()]|\([^()]*\))*\)\s*\{\s*(?://[^\n]*\n\s*)*case\s+(?:\w+::)*(?:" + _DTYPE_NAMES + r")\s*:"
)
CAST = re.compile(r"\bdynamic_cast\s*<|\bcls::as\s*<")
# An `if constexpr` whose condition names a type trait or a storage type.
BRANCH = re.compile(r"\bif\s+constexpr\s*\(")
# (`Rules<T>::is_complex` is the rulebook's own member: asking it is not a branch outside the rulebook.)
_TRAITS = (r"is_same_v|is_integral_v|is_floating_point_v|is_signed_v|is_unsigned_v|is_arithmetic_v|(?<!::)is_complex|"
           r"is_std_complex_v")
# The element types of PyCauset's own (not C++'s built-in or std:: ones: float16_t, complex_half, ...), read
# from visit_dtype's cases (core/DTypeDispatch.hpp), so a dtype added there is counted here without an edit.
_BUILTIN = {"bool", "float", "double", "int8_t", "int16_t", "int32_t", "int64_t", "uint8_t", "uint16_t",
            "uint32_t", "uint64_t"}


def element_types() -> list[str]:
    text = (ROOT / "include/pycauset/core/DTypeDispatch.hpp").read_text(encoding="utf-8")
    body = text[text.index("decltype(auto) visit_dtype("):]
    body = body[: body.index("default:")]
    found = re.findall(r"case DataType::\w+: return f\(type_tag<([^>]+(?:<[^>]*>)?)>\{\}\)", body)
    if len(found) < 15:
        raise SystemExit(f"check_dispatch: read {len(found)} element types from visit_dtype; its form changed")
    return sorted({t for t in found if t not in _BUILTIN and not t.startswith("std::")})


TRAIT = re.compile(_TRAITS + "|" + "|".join(rf"\b{re.escape(t)}\b" for t in element_types()))
# The shared operator layer: the rulebook, the value reader, promotion and dtype dispatch. Dispatch
# lives here, so nothing in these files is counted.
SHARED_LAYER = {
    "include/pycauset/math/DtypeRules.hpp",
    "include/pycauset/core/ScalarUtils.hpp",
    "src/math/Values.hpp",
    "include/pycauset/math/ViewValue.hpp",
    "include/pycauset/core/DTypeDispatch.hpp",
    "include/pycauset/core/ClassQuestions.hpp",
}


# A packed class's row-offset table asked for directly (not through access::Layout).
PACKED_OFFSETS = re.compile(
    r"\bget_row_offset\s*\(|\brow_offsets_data\s*\("
    r"|\w+\s*\*\s*\(\s*\w+\s*[+-]\s*1\s*\)\s*/\s*2|\(\s*\w+\s*[+-]\s*1\s*\)\s*\*\s*\w+\s*/\s*2|\b2\s*\*\s*\w+\s*-\s*\w+\s*[+-]\s*1"
)
# A dense view's origin computed by hand (row_offset() times a stride, under a cast or not).
DENSE_ORIGIN = re.compile(r"row_offset\(\)\)?\s*\*")
DENSE_OWNERS = {"include/pycauset/math/Access.hpp"}


def code_lines(text: str, mark: str) -> str:
    """The code of `text` without its comments and without the lines marked `// <mark>`."""
    kept = [line for line in text.split("\n") if f"// {mark}" not in line]
    return _COMMENT.sub("", "\n".join(kept))
# The access planner and the classes whose table it is (TriangularMatrix.hpp's TriangularLayout).
PACKED_OWNERS = {
    "include/pycauset/math/Access.hpp",
    "include/pycauset/matrix/TriangularMatrix.hpp",
    "include/pycauset/matrix/SymmetricMatrix.hpp",
    "src/matrix/TriangularMatrix.cpp",
    "src/matrix/TriangularBitMatrix.cpp",
}


# The per-file ratchet's questions (module docstring), read with comments removed.
STRUCTURE_TESTS = re.compile(
    r"get_structure\(\)\s*[!=]=|[!=]=\s*[\w:.>\-()]*get_structure\(\)|\bswitch\s*\([^)]*get_structure\(\)"
)
DTYPE_TESTS = re.compile(r"[!=]=\s*(?:\w+::)+(?:" + _DTYPE_NAMES + r")\b|\b(?:\w+::)+(?:" + _DTYPE_NAMES + r")\s*[!=]=")
CLASS_NAMED = re.compile(r"\bcls::(?!expect\b|as\b|detail\b|Kind\b)\w+")
_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
RATCHETED = {"structure_tests": STRUCTURE_TESTS, "dtype_tests": DTYPE_TESTS, "class_named": CLASS_NAMED}
# The memory-and-disk second ways (module docstring): counted everywhere but in their owner, core/.
IO_OWNERS = ("src/core/", "include/pycauset/core/")
IO_RATCHETED = {
    "budget_questions": re.compile(
        r"\bbudget::(?:fits|place_in_ram|keep_resident|room|in_memory|admit_private_write|derived_share)\b|"
        r"\bchoose_(?:read|write)_route\b"),
    "let_go": re.compile(r"\bread_(?:soon|done)\s*\("),
    "raw_writes": re.compile(r"\bpwrite\s*\(|\bWriteFile\s*\("),
}
IO_WHY = {
    "budget_questions": "ask the call's plan (resident or streamed), not the budget, and let it pick the route",
    "let_go": "read through the stored-rows source, which owns read-ahead and letting go",
    "raw_writes": "write a result past the memory through the sink (RangeWriter)",
}


def type_branches(text: str) -> int:
    n = 0
    for m in BRANCH.finditer(text):
        depth, j = 1, m.end()
        while depth and j < len(text):
            depth += {"(": 1, ")": -1}.get(text[j], 0)
            j += 1
        n += bool(TRAIT.search(text, m.end(), j))
    return n


# The kernel families (Adding Operations.md §2). Change only with an approved design note.
FAMILIES = {"MapFamily.hpp", "ZipFamily.hpp", "ReduceFamily.hpp", "ScanFamily.hpp"}  # (scan: SCAN_FAMILY.md)


def families_ok() -> bool:
    now = {p.name for p in (ROOT / "src" / "math").glob("*Family.hpp")}
    if now == FAMILIES:
        print(f"families: {', '.join(sorted(now))}")
        return True
    print(
        f"families: {sorted(now)} differ from {sorted(FAMILIES)}: a new kernel family needs a design note "
        "the maintainer approved (documentation/project/protocols/Adding Operations.md, 'No family fits'); "
        "an operation that fits an existing family is a functor or an accumulator in it"
    )
    return False


def counts() -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    switches = casts = branches = offsets = origins = 0
    per_file: dict[str, dict[str, int]] = {key: {} for key in (*RATCHETED, *IO_RATCHETED)}
    for top in SOURCES:
        for path in sorted((ROOT / top).rglob("*")):
            if path.suffix not in (".cpp", ".hpp", ".h"):
                continue
            rel = path.relative_to(ROOT).as_posix()
            text = path.read_text(encoding="utf-8-sig", errors="replace")
            if rel not in PACKED_OWNERS:
                offsets += len(PACKED_OFFSETS.findall(code_lines(text, "packed-ok")))
            if rel not in DENSE_OWNERS:
                origins += len(DENSE_ORIGIN.findall(code_lines(text, "packed-ok")))
            if not rel.startswith(IO_OWNERS):
                io_code = _COMMENT.sub("", text)
                for key, pattern in IO_RATCHETED.items():
                    if n := len(pattern.findall(io_code)):
                        per_file[key][rel] = n
            if rel in SHARED_LAYER:
                continue
            switches += len(SWITCH.findall(text))
            casts += len(CAST.findall(text))
            branches += type_branches(text)
            code = _COMMENT.sub("", text)
            for key, pattern in RATCHETED.items():
                if n := len(pattern.findall(code)):
                    per_file[key][rel] = n
    totals = {"dtype_switches": switches, "class_questions": casts, "type_branches": branches}
    totals["packed_offsets"] = offsets
    totals["dense_origin"] = origins
    return totals, per_file


def ratchet_ok(now: dict[str, dict[str, int]]) -> bool:
    base = json.loads(RATCHET.read_text())
    ok = True
    for key, files in now.items():
        was = base.get(key, {})
        up = {f: (n, was.get(f, 0)) for f, n in files.items() if n > was.get(f, 0)}
        down = {f: (files.get(f, 0), n) for f, n in was.items() if files.get(f, 0) < n}
        for f, (n, b) in sorted(up.items()):
            why = IO_WHY.get(key, "a structure or dtype rule belongs to the shared layer (the rulebook, "
                                  "StructureResolver, the class questions), asked from here, not a new comparison")
            print(f"{key}: {f}: {n}, ratchet {b}: {why}")
        for f, (n, b) in sorted(down.items()):
            print(f"{key}: {f}: {n}, ratchet {b}: lower the ratchet in this PR (tools/check_dispatch.py --update)")
        ok = ok and not up and not down
        print(f"{key}: {sum(files.values())} in {len(files)} files" + ("" if up or down else " (ratchet)"))
    return ok


def main() -> int:
    now, per_file = counts()
    if "--update" in sys.argv:
        BASELINE.write_text(json.dumps(now, indent=2) + "\n")
        RATCHET.write_text(json.dumps(per_file, indent=2, sort_keys=True) + "\n")
        print("baseline:", now, "; ratchet:", {k: sum(v.values()) for k, v in per_file.items()})
        return 0
    base = json.loads(BASELINE.read_text())
    bad = not families_ok()
    bad = not ratchet_ok(per_file) or bad
    for key, n in now.items():
        if n > base.get(key, n):
            if key in ("packed_offsets", "dense_origin"):
                print(
                    f"{key}: {n}, baseline {base[key]}: a packed storage's rows are read through the access "
                    "planner (include/pycauset/math/Access.hpp: access::Layout's stored_row / offset / at), "
                    "not its row-offset table or offsets computed by hand"
                )
            else:
                print(
                    f"{key}: {n}, baseline {base[key]}: dispatch on a dtype or class goes through visit_dtype / "
                    "visit_matrix and the value reader (src/math/Values.hpp), and a dtype question to the "
                    "rulebook (include/pycauset/math/DtypeRules.hpp), not a new switch, cast or type branch"
                )
            bad = True
        elif n < base[key]:
            print(
                f"{key}: {n}, baseline {base[key]}: lower the baseline in this PR "
                "(python tools/check_dispatch.py --update)"
            )
            bad = True
        else:
            print(f"{key}: {n} (baseline)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
