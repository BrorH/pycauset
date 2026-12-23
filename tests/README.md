# tests/

NumPy is the oracle: every test compares with what NumPy gives on the same data. How to run: `documentation/internals/Testing & Benchmarks.md`.

| Path | What |
|---|---|
| `engine/` | the engine suite by subject; `test_regress_<subject>.py` hold the regression tests of fixed bugs, one file per subject (integer arithmetic, views, linear algebra, indexing, storage and the process, ...; the timed ones in `test_regress_perf_guards.py`; helpers they share in `_regress.py`; an F-id is in the test name where the bug has one; ids in `review/FINDINGS.md` at the tag `review-archive`); `test_doc_snippets.py` runs the code of every documentation page |
| `atlas/` | every operation x dtype x structure x view x storage against NumPy (`pytest tests/atlas` is a gate before every commit; CI does not run it); `report.py` and `timing.py` write `documentation/dev/atlas/` |
| `fuzz/` | the atlas's cells drawn at random (sides, seeds, value profiles, dtype and structure pairs) for every declared operation, nightly in CI (`fuzz.yml`); findings become issues labelled `fuzz`; `python -m tests.fuzz.fuzz --repro SEED/INDEX` replays one |
| `fuzz/expr.py` | whole expressions against NumPy: programs of several steps over shared operands (operators, functions, products, slices, stacks, in-place operators, `cumsum` and the rest of NumPy's surface as it lands), every value checked in exact arithmetic; `python -m tests.fuzz.expr --minutes 5`, `--repro SEED/INDEX` |
| `linalg_proof/` | backward errors of every solver on hard matrices (ill-conditioned, badly scaled, non-normal, rank-deficient), against bounds in n * eps and SciPy's own error, at 1, 2 and 4 threads; `python -m tests.linalg_proof.proof [--quick]` |
| `stress/` | long seeded sequences of operations past the memory (mixed dtypes, structures, views, files; products, element-wise, reductions, gathers, writes, save / load, linear algebra), every result and every live object checked against NumPy, each step timed and its RSS and temp files logged, optionally inside a real memory cgroup; `python -m tests.stress.sequences run 0:8 --n 2500 --limit 96M --cgroup 400M`, `repro SEED STEP` writes the minimal script |
| `blockmatrix/` | the Python-level block matrices |
| `*.cpp` | C++ unit tests (gtest; `-DBUILD_TESTS=ON`, then `ctest`) |
