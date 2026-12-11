# tests/

NumPy is the oracle: every test compares with what NumPy gives on the same data. Strategy:
`review/TESTS.md`; how to run: `documentation/internals/Testing & Benchmarks.md`.

| Path | What |
|---|---|
| `engine/` | the engine suite by subject; `test_regressions.py` holds the regression tests of fixed bugs, grouped by subject (an F-id is in the test name where the bug has one; ids in `review/FINDINGS.md`); `test_doc_snippets.py` runs the code of every documentation page |
| `atlas/` | every operation x dtype x structure x view x storage against NumPy (`pytest tests/atlas` is a gate before every commit; CI does not run it); `report.py` and `timing.py` write `review/atlas/` |
| `blockmatrix/` | the Python-level block matrices |
| `*.cpp` | C++ unit tests (gtest; `-DBUILD_TESTS=ON`, then `ctest`) |
