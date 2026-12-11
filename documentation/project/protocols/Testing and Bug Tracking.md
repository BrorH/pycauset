# Testing and Bug Tracking Protocol

**Objective:** every bug is written down once, gets a test that fails while it is open, and
the test stays as a regression guard after the fix.

## Bug documentation

Bugs go into `review/VERIFY.md`, one numbered row each (the number is the finding's name, as
"VERIFY 123"), with:

- the source (a large-size pass, an independent trial, the random comparison with NumPy, the
  maintainer's own use, a deliberately broken kernel);
- what goes wrong, with the smallest reproduction;
- the state: **fixed** (with the fix and its regression test), **open**, or **accepted** by the
  maintainer (with the date).

`review/FINDINGS.md` holds the older findings (`F-001` ...), from before the verification
rounds; its numbers stay as they are.

Wrong results of an operation in some dtype, structure or view usually show up first in the
operation atlas (`python -m tests.atlas.report`, `review/atlas/ATLAS.md`); give the cell
that failed in the finding.

## Tests

- A regression test per finding in `tests/engine/test_regressions.py`, named for what it
  checks; the finding's row names the test (older findings: `test_F123_<what>`). An open
  finding's test is marked `@open_bug("F-123")` (a strict
  xfail): the fix makes it pass, strict-xfail then fails, and whoever fixed it removes the
  marker and updates the finding.
- Value and dtype checks compare against NumPy, the oracle (`tests/engine/test_conformance.py`
  and the atlas); not against values written into the test by hand where NumPy can say.
- The engine suite runs twice in CI, the second time with `PYCAUSET_LAZY=0`.

The suite's layout and commands: `tests/README.md` and `review/TESTS.md`.
