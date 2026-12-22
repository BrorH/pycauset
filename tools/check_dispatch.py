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
its stored row offsets (`get_row_offset`, `row_offsets_data`). Where a packed storage's values lie is
the planner's to say (include/pycauset/math/Access.hpp: `access::Layout`, its `stored_row`,
`offset` and `at`; documentation/dev/design/ACCESS_PLANNER.md §4 step 5): a kernel that computes
offsets of its own re-derives the stored order, the class of bug catalog 470-602. The classes that
own the table (PACKED_OWNERS) are not counted.

It also fails when the kernel families change: a new src/math/*Family.hpp needs a design note the
maintainer approved, then its name added to FAMILIES here (Adding Operations.md, "No family
fits"). One operation never justifies a family."""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "tools" / "dispatch_baseline.json"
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
PACKED_OFFSETS = re.compile(r"\bget_row_offset\s*\(|\brow_offsets_data\s*\(")
# The access planner and the classes whose table it is (TriangularMatrix.hpp's TriangularLayout).
PACKED_OWNERS = {
    "include/pycauset/math/Access.hpp",
    "include/pycauset/matrix/TriangularMatrix.hpp",
    "include/pycauset/matrix/SymmetricMatrix.hpp",
    "src/matrix/TriangularMatrix.cpp",
    "src/matrix/TriangularBitMatrix.cpp",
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
FAMILIES = {"MapFamily.hpp", "ZipFamily.hpp", "ReduceFamily.hpp", "LinesFamily.hpp"}  # lines: LINES_FAMILY.md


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


def counts() -> dict[str, int]:
    switches = casts = branches = offsets = 0
    for top in SOURCES:
        for path in sorted((ROOT / top).rglob("*")):
            if path.suffix not in (".cpp", ".hpp", ".h"):
                continue
            rel = path.relative_to(ROOT).as_posix()
            text = path.read_text(encoding="utf-8-sig", errors="replace")
            if rel not in PACKED_OWNERS:
                offsets += len(PACKED_OFFSETS.findall(text))
            if rel in SHARED_LAYER:
                continue
            switches += len(SWITCH.findall(text))
            casts += len(CAST.findall(text))
            branches += type_branches(text)
    return {"dtype_switches": switches, "class_questions": casts, "type_branches": branches, "packed_offsets": offsets}


def main() -> int:
    now = counts()
    if "--update" in sys.argv:
        BASELINE.write_text(json.dumps(now, indent=2) + "\n")
        print("baseline:", now)
        return 0
    base = json.loads(BASELINE.read_text())
    bad = not families_ok()
    for key, n in now.items():
        if n > base.get(key, n):
            if key == "packed_offsets":
                print(
                    f"{key}: {n}, baseline {base[key]}: a packed storage's rows are read through the access "
                    "planner (include/pycauset/math/Access.hpp: access::Layout's stored_row / offset / at), "
                    "not its row-offset table"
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
