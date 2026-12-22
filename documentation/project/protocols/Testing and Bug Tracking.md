# Testing and Bug Tracking Protocol

**Objective:** every bug is written down once, gets a test that fails while it is open, and
the test stays as a regression guard after the fix.

## Bug documentation

Bugs go into `documentation/dev/BUG_CATALOG.md`, one numbered row each (the number is the finding's name), with:

- the source (a large-size pass, an independent trial, the random comparison with NumPy, the
  author's own use, a deliberately broken kernel);
- what goes wrong, with the smallest reproduction;
- the state: **fixed** (with the fix and its regression test), **open**, or **accepted** (with the date).

The older findings (`F-001` ...), from before the verification rounds, are in git:
`git show review-archive:review/FINDINGS.md`; their numbers stay as they are.

Wrong results of an operation in some dtype, structure or view usually show up first in the
operation atlas (`python -m tests.atlas.report`, `documentation/dev/atlas/ATLAS.md`); give the cell
that failed in the finding.

## Tests

- A fixed bug gets a regression test in `tests/engine/test_regress_<subject>.py` (one file per
  subject; a test that bounds a cost in `test_regress_perf_guards.py`, marked `timed`), with an F-id in its name where the bug has one (`test_F123_<what>`).
- Value and dtype checks compare against NumPy, the oracle (`tests/engine/test_conformance.py`
  and the atlas); not against values written into the test by hand where NumPy can say.
- The engine suite runs twice in CI, the second time with `PYCAUSET_LAZY=0`.

The suite's layout and commands: `tests/README.md` and `documentation/internals/Testing & Benchmarks.md`.
