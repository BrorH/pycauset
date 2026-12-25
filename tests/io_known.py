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


# Rebuilt 2026-12-24 over tests/engine, tests/blockmatrix and tests/atlas (Linux). Groups, by root:
# - "made a file ... past the shared writer": results written through the mapping (imports,
#   factories, LAPACK's output copies, kron, the product's raw paths); D2 moves them onto io::Stored.
#   A fresh zero file (zeros) writes nothing and needs no write: the rule will learn it.
# - "unplanned: ... placed": storage of 1 MiB or more made with no governing plan (factories,
#   imports, kron, copy); LAYER_ENFORCEMENT.md phase 2 makes the plan required.
# - "read a storage ... times": a re-read at the boundary (sum, abs, element-wise arithmetic).
KNOWN: set[str] = {
    # (CI, 2026-12-25: tests/scale and Windows, not in the first collection.)
    # finding 6: the walk's buffers join the plan's floor (ONE_READ_PATH.md, phase C)
    'io check: a walk\'s read buffers found no room: read through the mapping',
    'io check: largest eigenvalues made a file of # MiB and wrote it past the shared writer',
    'io check: Cholesky decomposition made a file of # MiB and wrote it past the shared writer',
    'io check: LU decomposition made a file of # MiB and wrote it past the shared writer',
    'io check: abs read a storage of # MiB # times (declared #)',
    'io check: antisymmetric made a file of # MiB and wrote it past the shared writer',
    'io check: causal matrix made a file of # MiB and wrote it past the shared writer',
    'io check: computing a lazy result made a file of # MiB and wrote it past the shared writer',
    'io check: determinant made a file of # MiB and wrote it past the shared writer',
    'io check: eigenpairs (skew) made a file of # MiB and wrote it past the shared writer',
    'io check: eigenvalues (skew) made a file of # MiB and wrote it past the shared writer',
    'io check: eigenvalues and vectors made a file of # MiB and wrote it past the shared writer',
    'io check: eigenvalues made a file of # MiB and wrote it past the shared writer',
    'io check: element-wise arithmetic read a storage of # MiB # times (declared #)',
    'io check: export to NumPy made a file of # MiB and wrote it past the shared writer',
    'io check: hermitian made a file of # MiB and wrote it past the shared writer',
    'io check: inverse made a file of # MiB and wrote it past the shared writer',
    'io check: kron made a file of # MiB and wrote it past the shared writer',
    'io check: linear solve made a file of # MiB and wrote it past the shared writer',
    'io check: matrix (import) made a file of # MiB and wrote it past the shared writer',
    'io check: matrix product made a file of # MiB and wrote it past the shared writer',
    'io check: sum read a storage of # MiB # times (undeclared: allowed #)',
    'io check: symmetric made a file of # MiB and wrote it past the shared writer',
    'io check: triu made a file of # MiB and wrote it past the shared writer',
    'io check: vector (import) made a file of # MiB and wrote it past the shared writer',
    'io check: vector-matrix product made a file of # MiB and wrote it past the shared writer',
    'io check: zeros made a file of # MiB and wrote it past the shared writer',
    'unplanned: antisymmetric placed # bytes with no plan',
    'unplanned: array (import) placed # bytes with no plan',
    'unplanned: causal matrix placed # bytes with no plan',
    'unplanned: compute k placed # bytes with no plan',
    'unplanned: computing a lazy result placed # bytes with no plan',
    'unplanned: copy placed # bytes with no plan',
    'unplanned: diag placed # bytes with no plan',
    'unplanned: eigenvalues and vectors placed # bytes with no plan',
    'unplanned: element-wise arithmetic placed # bytes with no plan',
    'unplanned: export to NumPy placed # bytes with no plan',
    'unplanned: full placed # bytes with no plan',
    'unplanned: hermitian placed # bytes with no plan',
    'unplanned: kron placed # bytes with no plan',
    'unplanned: load placed # bytes with no plan',
    'unplanned: matrix (import) placed # bytes with no plan',
    'unplanned: matrix product placed # bytes with no plan',
    'unplanned: nonzero placed # bytes with no plan',
    'unplanned: ones placed # bytes with no plan',
    'unplanned: outer product placed # bytes with no plan',
    'unplanned: save placed # bytes with no plan',
    'unplanned: symmetric placed # bytes with no plan',
    'unplanned: triu placed # bytes with no plan',
    'unplanned: vector (import) placed # bytes with no plan',
    'unplanned: zeros placed # bytes with no plan',
}


if __name__ == "__main__":
    seen = sorted({line.strip() for line in open(sys.argv[1]) if line.strip()})
    print("KNOWN: set[str] = {")
    for k in seen:
        print(f"    {k!r},")
    print("}")
