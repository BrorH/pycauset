# NEXT: start here (written 2026-12-08 early morning, session 22, Linux cloud VM)

This file is the current state only. **Rewrite it at the end of each session (keep it under
~160 lines); never append history to it.** History goes in LOG.md, decisions in R1.md §8.
Older handoffs are in git (`git show <commit>:review/NEXT.md`): session 21's is 78c4583.

## 0. Takeover in one paragraph
Session 22 (Linux VM, 16 GB, 4 cores) did R1 item 11, **memory safety**, on both platforms (the
Windows side compiled and tested by CI only). PyCauset now reads the OS's own pressure signal
(Linux PSI and MemAvailable, cgroup-aware; Windows' low-memory notification and the modified
page list). It keeps a dirty-data budget sized from the measured write speed, and really releases
written pages on Linux: glibc's `posix_madvise` was a no-op, so a sprinkle kept 12.6 GB mapped.
Resident parts give way under pressure, the pause has no cap, and new objects are placed by
pressure. `tests/scale/test_memory_safety.py` proves it: all four cases fail on the old engine and
pass on the new (`PYCAUSET_LONG=1`). The session then fixed most of the open VERIFY rows
(267, 268, 273, 279, 287, 289, 292, 294-297, 299) and ran testing round 23. Tester A (random
programs) found 9, two of them wrong values in core cells, now fixed. Tester B (a physicist)
found no wrong value. Tester C (large sizes): see §2.

## 1. Read, in this order
1. `CLAUDE.md`. 2. **`review/R1.md`** (§8 decisions win). 3. This file.
4. `review/features/MEMORY_SAFETY.md` §5a (state) and §6 (done when). 5. `review/VERIFY.md`,
rows 294-312. 6. LOG.md, "Session 22".

## 2. Where R1 stands
- **Deadline 2026-12-24.** From 12-18 only wrong results and crashes in core cells are fixed; the
  last code changes are on 12-21. **R1 ships when two testing rounds in a row find no wrong
  result in a core cell.** So far 0 of 2: round 23's random-program tester found two wrong values
  (301: a scaled identity times a float16 operand; 303: a float16 vector holding inf), both
  fixed. Round 24 is the next chance for 1 of 2.
- **Memory safety (item 11)**: done on Linux, with the evidence in LOG.md (session 22). **Left:
  the Windows run** of `tests/scale/test_memory_safety.py` (balloon case) on the maintainer's
  machine, then the 2,000,000-element run (VERIFY 298 stays open until both pass).
- **Definition-of-done boxes open** (R1.md §5):
  - honest docs (f);
  - verified beyond its own tests (the clean rounds);
  - the five additions (the named Pauli-Jordan function waits on the maintainer);
  - "no operation takes seconds" (to re-measure);
  - the machine stays usable (the Windows run above).

## 3. Next, in order
1. **Windows** (on the maintainer's PC; needs the maintainer):
   - Build with VS 2022, then VS 18 compile-only (MemoryGovernor and WriteBehind use pdh/psapi).
   - `PYCAUSET_LONG=1 python -m pytest tests/scale/test_memory_safety.py -v -s`: the machine and
     balloon cases. There are no cgroups on Windows, so those cases skip.
   - Then `benchmarks/out_of_core.py --n 2000000` with nothing external watching. If the modified
     page list grows anyway, report the writers that report nothing (matrix products into files;
     MEMORY_SAFETY.md §5a).
2. **Round 24**: the three tester briefs are in `review/TESTERS.md`. Use new seeds, and list
   rows 301-312 as known.
   - Tester A's fuzzer was the productive one.
   - Point it at identities, half precision and non-finite values: that is where round 23 found
     things.
3. **Open rows**:
   - 305: float16 x complex scalar gives complex32 (NumPy complex64): a dtype-rule question for
     the maintainer.
   - 311: `matrix_power` dtypes by route.
   - 288: complex max/min nan order on transposes.
   - 284: the zero-sign family; the maintainer's question.
   - 277, 280: speed.
   - Then the older rows: 267-271 (the rest), 275-276.
4. Re-measure "no operation takes seconds" (R1.md §5) with `tests.atlas.timing`.

## 4. Notes for either machine
- **Linux VM**:
  - `pip install scipy-openblas64==0.3.34.481.3 pybind11`
  - `cmake -S . -B build/cpp -DCMAKE_BUILD_TYPE=Release -Dpybind11_DIR=$(python -m pybind11 --cmakedir)`
    (FetchContent's downloads are refused here)
  - `tools/build.sh`
  - For ctest: apt `libeigen3-dev libspectra-dev libgtest-dev` and
    `-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=/usr/src/googletest`.
  - PSI is present (`/proc/pressure/memory`), the cgroup is v2 (root writable), there is no
    swap, and the cgroup sees about 14.3 GB.
- **Windows** (the maintainer's PC, in use while agents work): `vcvars64.bat` (VS 2022), `cmake
  -S . -B build/win_msvc -G Ninja -DCMAKE_BUILD_TYPE=Release`, `cmake --build build/win_msvc`,
  copy `_pycauset.pyd` into python/pycauset; VS 18 into build/win_msvc18 (compile only) after a
  header change. Temperatures: LibreHardwareMonitor (the maintainer starts it).
- **Testers hold a private copy of the package** (`cp -r python/pycauset <scratch>/pkg/`, run
  with `PYTHONPATH=<scratch>/pkg`), so builds and gates can go on while they work. Their load
  (load average 9-13 on 4 cores) slows the gates about 3x.
- An old-engine worktree for checking that a new test fails before the fix: `git worktree add
  ../pc_old <commit>`, then build it the same way. Run with `PYTHONPATH=../pc_old/python
  -o pythonpath=`.
- `tools/pytest_shards.py` exits 1 when no `timed` test is selected (the atlas): read the counts.
- CI runs `-m "not timed"`; the sanitizer job skips every timed test; wheel tests too now.

## 5. Questions for the maintainer (open)
- **The named Pauli-Jordan function** (one of the five additions): its name and what it returns.
- **305**: float16 (and complex32) times a complex Python scalar: complex32 (PyCauset's own
  dtype) or NumPy's complex64?
- **297 changed a documented behaviour**: `(A * 1e10) * 1e-20` of 1e300 is now inf, as NumPy's
  (the view reads inf). Folding still applies while every step stays in range. Say so if you
  wanted the old fold.
- **Block width 4 as the default** and the block solver in RAM: fine for R1?
- **94**, **77**, the zero signs (94 / 132 / 118 / 179 / 219 / 284), **201**'s sum digits,
  **58**'s uint64 side effect: their VERIFY rows.

## 6. Branch, pushing, the maintainer
Work on `main`, commit and **push to `main` without asking** (maintainer, 2026-12-07); before a
push: `git fetch`, check `origin/main` is an ancestor (fast-forward), and that no sanitizer run is
in progress (a push cancels it). Push in batches; look at CI after every push (~6 min; ~20-35
when a header every unit includes changed). No PyPI uploads. **Keep working without being told
to continue**; stop only for a decision that is the maintainer's. At the end of a turn: done,
next, plan health, in plain words. **Never open a plot or browser window.**

## 7. Gates (before every commit)
```
PYTHONPATH=python python tools/pytest_shards.py 4 tests/engine tests/blockmatrix -q -p no:cacheprovider
PYCAUSET_LAZY=0 PYTHONPATH=python python tools/pytest_shards.py 4 tests/engine -q -p no:cacheprovider
PYTHONPATH=python python tools/pytest_shards.py 4 tests/atlas -q -p no:cacheprovider
ruff check $(git ls-files python tests benchmarks tools | grep '\.py$')
PYTHONPATH=python python tools/gen_stub.py --check
NO_MKDOCS_2_WARNING=1 mkdocs build --strict      # never -q
```
Run them in the background; **never build while they run** (a Python change mid-run also
reaches the later processes). After a binding change: `tools/gen_stub.py`; after a docstring
change: `tools/gen_api_docs.py`. A forced pressure level (`_set_pressure_override`) applies at
once now; tests that force one restore -1.

## 8. Working rules
- **Safety is the product's job** (maintainer, 2026-12-07): no external tool makes a run safe;
  PyCauset's own guards do, and `tests/scale/test_memory_safety.py` proves it.
- Every fix: a regression test that fails before the fix (check it against the old build), its
  docs in the same commit; comments say what and why, never which session. A test that changes a
  process-wide setting restores it; one asserting a wall-clock bound carries `@pytest.mark.timed`.
- No finding is explained away: fixed, deferred (listed) or accepted by the maintainer.
- Testers: docs-only Agent subagents (they may not read the sources or tests); every finding
  re-run by the session before acting on it.

## 9. Not R1 (R1.md §7, R2.md)
Coordinates instead of stored causal matrices and a new operator layer (R2.md); block products
for other classes; explicit reads on Linux; fast save; Ctrl-C with resume; AVX-512; `diagonal` as
a view; the poset builder; BlockMatrix; a finer ParallelFor grain for Ctrl-C in long loops.
