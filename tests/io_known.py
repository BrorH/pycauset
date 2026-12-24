"""The kinds of I/O-check breach the test suites still cause (tests/conftest.py, `_io_check`;
core/IoLedger.hpp). A breach's kind is its line with the numbers taken out. This list may only
shrink: a fix removes its line, and a new kind fails the test that causes it. Rebuild it with
PYCAUSET_IO_COLLECT=/tmp/kinds over the suites, then `python -m tests.io_known /tmp/kinds`.
"""
from __future__ import annotations

import re
import sys


def kind(breach: str) -> str:
    return re.sub(r"\d+(?:\.\d+)?", "#", breach)


KNOWN: set[str] = {
}


if __name__ == "__main__":
    seen = sorted({line.strip() for line in open(sys.argv[1]) if line.strip()})
    print("KNOWN: set[str] = {")
    for k in seen:
        print(f"    {k!r},")
    print("}")
