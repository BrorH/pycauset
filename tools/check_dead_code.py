"""Fail when Skylos finds dead Python code in the package (PLAN 1b; DEADCODE.md section 2).

    python tools/check_dead_code.py   # exit 1 and the findings, or "no dead code"

Skylos is static: a finding is a name nothing references (unused functions, imports, classes,
variables, parameters, files). CI runs it with the pinned Skylos version.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys


def main() -> int:
    exe = shutil.which("skylos")
    if exe is None:
        print("skylos is not installed (pip install skylos==5.8.0)")
        return 2
    out = subprocess.run([exe, "python/pycauset", "--json"], capture_output=True, text=True, check=True).stdout
    report = json.loads(out)
    findings = [(kind, item) for kind, items in report.items()
                if kind.startswith("unused_") and isinstance(items, list) for item in items]
    for kind, item in findings:
        print(f"{kind}: {item.get('name')} ({item.get('file')}:{item.get('line')})")
    if findings:
        return 1
    print("no dead code")
    return 0


if __name__ == "__main__":
    sys.exit(main())
