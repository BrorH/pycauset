# NEXT: start here (written 2026-12-08, end of session 22's night, Linux cloud VM)

This file is the current state only. **Rewrite it at the end of each session (keep it under
~160 lines); never append history to it.** History goes in LOG.md, decisions in R1.md §8.
Older handoffs are in git (`git show <commit>:review/NEXT.md`): session 21's is 78c4583,
session 22's morning one 8c601e2.

## 0. Takeover in one paragraph
Session 22 (Linux VM, 16 GB, 4 cores) did R1 item 11, **memory safety**, on both platforms (the
Windows side compiled and tested by CI only). PyCauset reads the OS's own pressure signal (Linux
PSI and MemAvailable, cgroup-aware; Windows' low-memory notification and the modified page list),
keeps a dirty-data budget sized from the measured write speed, really releases written pages on
Linux, lets resident parts give way, pauses writers without a cap, and places new objects by
pressure. `tests/scale/test_memory_safety.py` (`PYCAUSET_LONG=1`) proves it: all four cases fail
on the pre-session engine and pass now. Round 24's speed tester then found that the write-behind
itself slowed a 1.15 GB file-backed dgemm from 17 s to 236 s (VERIFY 324: a "rising" level from
the machine's own dirty data released the operands' pages mid-product); pages are now released
only when memory is short *now*, and the four cases pass again on that build. Testing rounds
23-26 each found wrong values in core cells (all fixed: rows 301-303, 318-322, 325-329,
332-334; 332 a segfault), so the clean-round count is still 0 of 2. Round 26's linear-algebra
tester (B) found no wrong value at all; its fuzzer (A) found three, two of them regressions
from this session's own new speed routes. Round 27 (83338d7): the fuzzer found two
regressions (340, 341), the mutation / I/O tester no wrong value (slow slice writes, 342-345,
made fast). Round 28 (179de9d): the fuzzer found five integer / identity findings (346-350; 346,
347 caused by the 340 fix), the causal-set tester no wrong value (351-353: lazy C @ C element
reads, huge-sprinkle errors). All fixed with tests. Round 29 (f5e3b3a): the threads / file-backed
/ lifetime tester found no wrong value (one docs sentence, 355); the fuzzer found five more
(356-360: identity factor products past 2**53, a rectangular identity at 1e20, unrounded half
identity factors, uint64 axis sums, float -> uint8 / uint16 casts on vectors), none of them
regressions; fixed in 12d6160. Round 30 (12d6160): the fuzzer found one wrong-value bucket
(361: NumPy float64 scalars rounded in comparisons) and slow real astype (362); the
linear-algebra tester no wrong value on normal input, but diagonal / identity factorizations
ran dense (363, up to 17.7 s and an 80 GB file at n = 100,000), qr signs of zero pivots (364).
All fixed (e968aad, df34a53). Round 31 (df34a53): the fuzzer found one wrong result (367: a
scaled identity with uint64 from 2**63 and a signed operand raised); the speed tester no wrong
value, slow paths fixed (369-372: integer / storage-tier arithmetic on windows, window extremes
and casts, complex vector sums and norms, bool slices, vector index arrays; 31ef61d, ce5c7ed).
Round 32 (ce5c7ed): the fuzzer found NumPy scalars and 0-d arrays written into blocks of
structured matrices wrapped or refused (377, 380), uint64 2**63 @ signed zeros raising (378) and
structured matrices times integers past int64 written out dense (379); the indexing tester
complex_float16 double rounding (373), slow bool block writes (374), an empty vector's write
(375), datetime values written as counts (376). All fixed. Round 33 (3f22a5f): the fuzzer found no
wrong value in ~40,000 cases (one divergence documented, 382); the lazy / cache / mixed-class
tester one wrong value (383: a negated integer symmetric divisor's zeros read as -0.0) and slow
lazy reads through views (384), transposed broadcasts (385), classes (387, 388). All fixed;
also 381 (every vector slice write copied the whole vector). Round 34 (f32312f) was **clean in
values**: both testers found no wrong value or dtype (classes 389, errors 391-393, speed
394-396 fixed; 397 open). Round 35 (c15afbd): the fuzzer found a wrong (narrower) dtype, 398
(a uint64 identity @ int8 X kept int8), plus 399-400; its indexing / interop / persistence
tester a crash (401: a crafted file's wrapped size) and a wrong result (402: ndarray @ v.T).
Round 36 (ab7c46d, fuzzer only): a wrong (narrower) dtype (405) and 406-408. Round 37
(6afb6ea): wrong values (414: a deepcopied / pickled CausalSet lost its seed; 418: int64 skew
check through float64), norms of scaled diagonals O(n^2) in memory (417), 413 (diagonal casts
n x n), 415, 416, 419-421. All fixed (422 open); the count is 0 of 2. Round 38 next (seeds
5000-5199).

## 1. Read, in this order
1. `CLAUDE.md`. 2. **`review/R1.md`** (§8 decisions win). 3. This file.
4. `review/features/MEMORY_SAFETY.md` §5a (state) and §6 (done when). 5. `review/VERIFY.md`,
rows 313-422. 6. LOG.md, the session 22 entries from "Round 23, tester C" on.

## 2. Where R1 stands
- **Deadline 2026-12-24.** From 12-18 only wrong results and crashes in core cells are fixed; the
  last code changes are on 12-21. **R1 ships when two testing rounds in a row find no wrong
  result in a core cell.** So far 0 of 2. The wrong values of rounds 23-25 cluster in a few
  places: float32 / float16 views with factors near the range ends (folding, factors carried
  through products), scaled and rectangular identities, half-precision Python scalars, uint64
  with signed integers. Each round found fewer, in narrower corners.
- **Memory safety (item 11)**: done on Linux. **Left: the Windows run** of
  `tests/scale/test_memory_safety.py` (machine and balloon cases) on the maintainer's machine,
  then the 2,000,000-element run (VERIFY 298 stays open until both pass).
- **Definition-of-done boxes open** (R1.md §5): honest docs (f); verified beyond its own tests
  (the clean rounds); the five additions (the named Pauli-Jordan function waits on the
  maintainer); "no operation takes seconds" (to re-measure); the machine stays usable (Windows).

## 3. Next, in order
1. **Testing rounds** until two in a row are clean. Briefs: `review/TESTERS.md`; tonight's
   fuzzer brief added a "concentrate on" list (windows of scaled views; mixed int / float /
   complex products with a factor on either side; uint64 with signed; half / single ranges).
   New seeds each round (38 uses 5000-5199). List every open row as known. The wrong values
   now come almost only from integer dtype corners (uint64 with signed / bool, identities,
   value bounds past 64 bits): a change there gets a sweep over every int dtype pair first.
2. **Windows** (the maintainer's PC): build with VS 2022, VS 18 compile-only; then
   `PYCAUSET_LONG=1 python -m pytest tests/scale/test_memory_safety.py -v -s`; then
   `benchmarks/out_of_core.py --n 2000000`; and a file-backed dgemm timed at level 0 vs the
   natural level (VERIFY 324's check on Windows, where the release is `VirtualUnlock` /
   `DiscardVirtualMemory`).
3. **Open rows**: 305 (float16 x complex scalar: the maintainer's), 311 (`matrix_power` dtypes
   by route), 284 (zero signs), 323 (complex infinity: not R1, R1.md §8), 314 (deferred: cast
   views), speed leads 277, 280 (`x @ A` integer), 330, 331 (all under the 10x bar), 345 (structured block writes ~18x).
4. Re-measure "no operation takes seconds" (R1.md §5) with `tests.atlas.timing`.

## 4. Notes for either machine
- `tools/int_sweep.py [seed]`: every integer dtype pair x integer structures x `+ - * @` with
  extreme values against exact integers (~15,000 cases, a few minutes). Run it after any change
  to value bounds, identities or integer products: a VALUE line is a bug; RAISE lines are
  documented when the product range rule or the uint64-with-signed rule explains them.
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
- `tools/extreme_sweep.py` (`PYTHONPATH=python:.`): every atlas structure x dtype x view times
  extreme int / float operands against NumPy, ~10 min. Run it after touching a product route:
  a new route must take every class the dispatcher can hand it (rows 332, 333).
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
