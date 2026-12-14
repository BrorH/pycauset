"""Fails when src/ gains a hand-written dtype switch or a dynamic_cast (the operator rework:
review/features/OPERATOR_LAYER.md). Dispatch on a dtype belongs to visit_dtype / visit_matrix
(core/DTypeDispatch.hpp) and the value reader (src/math/Values.hpp); a kernel reads values, it
does not ask what class it was given.

The counts are compared with tools/dispatch_baseline.json. Above it: fail. Below it: fail too,
until the baseline is lowered in the same PR (`--update`), so it only ever goes down."""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "tools" / "dispatch_baseline.json"
SOURCES = ("src", "include")
# A switch whose first case label is a DataType: the hand-written dtype ladder.
SWITCH = re.compile(r"switch\s*\([^)]*\)\s*\{\s*(?://[^\n]*\n\s*)*case\s+(?:pycauset::)?DataType::")
CAST = re.compile(r"\bdynamic_cast\s*<")


def counts() -> dict[str, int]:
    switches = casts = 0
    for top in SOURCES:
        for path in sorted((ROOT / top).rglob("*")):
            if path.suffix not in (".cpp", ".hpp", ".h"):
                continue
            text = path.read_text(encoding="utf-8-sig", errors="replace")
            switches += len(SWITCH.findall(text))
            casts += len(CAST.findall(text))
    return {"dtype_switches": switches, "dynamic_casts": casts}


def main() -> int:
    now = counts()
    if "--update" in sys.argv:
        BASELINE.write_text(json.dumps(now, indent=2) + "\n")
        print("baseline:", now)
        return 0
    base = json.loads(BASELINE.read_text())
    bad = False
    for key, n in now.items():
        if n > base[key]:
            print(
                f"{key}: {n}, baseline {base[key]}: dispatch on a dtype or class goes through visit_dtype / "
                "visit_matrix and the value reader (src/math/Values.hpp), not a new switch or cast"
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
