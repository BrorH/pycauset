# NEXT: start here (handoff to the Windows machine; written at the end of session 16, 2026-12-05, on the Linux cloud VM)

This file is the current state only. **Rewrite it at the end of each session (keep it under
~120 lines); never append history to it.** History goes in LOG.md, decisions in R1.md §8.
Older handoffs are in git (`git show <commit>:review/NEXT.md`): sessions 10-12 4f3b2140;
session 13 9cedd39 (how to open the n = 10^6 file); session 14 ec51193; session 15's Windows
handoff b9d661d (its open leads on Windows); session 16's VM handoff efcb2d9.

## 1. Read, in this order
1. `CLAUDE.md`: build, test, the rules that are easy to break, **the Windows rules**.
2. **`review/R1.md`: what R1 is, the definition of done, the work queue.** It wins over
   everything else in `review/`. §7 is the after-R1 list: do not start anything on it.
3. This file. 4. Only for an item you pick up: the protocols (`Adding Operations.md`,
   `Adding Types.md`), `documentation/internals/Architecture.md`, the item's LOG.md entries
   (session 16 starts at "Session 16 (2026-12-04, evening, Linux cloud VM)").

## 2. Where R1 stands
Five of the eight boxes of R1.md §5 are checked: Correct, Workloads, Out of core, Readable
code, Installs. **Nothing is left that the VM can do. The three open boxes need this
machine or the maintainer:**
- **Fast tier:** passed here in session 15 and passes on the VM; the engine changed since
  (section 5), so one full timing run here on the final engine closes it.
- **Build:** the MSVC numbers after the comparison units (18 -> 3) are not measured yet.
- **Honest docs:** only part (f), the release lines, at the release.

## 3. This session's work, in order
1. **Pull, check CI** (`gh run list`): efcb2d9 was green (Linux, Windows; sanitizers and wheels
   on 9d54798, the last commit that changed code). Red comes first.
2. **A clean build with VS 2022, timed** (the Build box): delete `build\win_msvc`, configure
   and build as CLAUDE.md says (with `-DCMAKE_DISABLE_FIND_PACKAGE_Eigen3=TRUE`), on an idle
   machine. Record wall time, CPU-seconds (the sum of the units' durations in
   `build\win_msvc\.ninja_log`, as sessions 13 and 15 did), the size of `pycauset_core.dll` and
   `_pycauset.pyd`, and the largest units. Compare with R1.md's Build box (baseline ~4,600
   CPU-seconds, 105 MB; session 13: 4,005, 72.9 MB; aim: half). Write the numbers into the
   box and LOG.md; whether "cut" is met is the maintainer's reading. Then the VS 18 build
   into `build\win_msvc18` (CI compiles with it and is green; this is the local check).
3. **The gates** (section 6) on that build. The VM and CI's Windows job pass all of them.
4. **One full timing run** (the Fast-tier box): `python -m tests.atlas.timing --tag win`
   (writes `review/atlas/TIMING_WIN.md`; idle machine, nothing else running; session 15's run
   is the comparison: no operation below the median, no fast-tier cell below 0.5x, lowest
   cell 0.55). Read first the operations whose kernels changed since (section 5):
   `solve` / `inv` / `det` / `slogdet` / `lu` and the comparisons (`eq` ... `ge`). Then
   `python benchmarks/parity.py` for the rows `solve general` and `det general` (matrices that
   exchange rows; the atlas's are diagonally dominant and never do). If the row exchanges cost
   here (ten threads woken for a small `?laswp`), raise `kSmallSwap` in
   `src/compute/cpu/LuFactor.hpp`. A cell below the floor: re-time it alone
   (`python -m tests.atlas.cell op structures dtypes views`) before acting; then a fix, or a
   line in `GATE_EXCEPTIONS` (tests/atlas/timing.py) that names its machine and reason.
   **If the gate says PASS: check the Fast-tier box in R1.md. No speed work beyond that.**
5. **`python benchmarks/causal.py --n 2000 8000 20000 --eig-n 1000 3000`** once on the final
   engine: BENCHMARKS.md's Windows table and the README's range are from f7efa2a (session
   15). The Workloads box is checked; this confirms no row moved. Update the table if it did.
6. **Tell the maintainer the three results** (build numbers, timing gate, workloads), then
   item 8 of R1.md §6: the release decision is theirs. With a yes: part (f) of item 7
   (CHANGELOG's Unreleased section becomes v0.6.1; `pip install pycauset` in Quickstart and
   Installation is true from then) and `documentation/project/protocols/Release Process.md`.

## 4. Branch, pushing, the maintainer
Work on `main`, commit and push to `main`; no pull requests unless the maintainer asks.
**Push rarely, in batches** (maintainer: no stream of small commits). Before a push, look for
a sanitizer run in progress: a push cancels it. A push that changes only prose (`review/`,
`documentation/`, `*.md`) or another workflow starts no sanitizer run. **Look at CI after
every push:** about 6 minutes when few sources changed (compiler caches: Linux 3 min, Windows
6, sanitizers 3.5); about 35 when a header every unit includes changed. macOS is not supported
in R1 (no CI job, no wheels). No PyPI uploads until the release. Target: before Christmas
2026. At the end of every turn: what was done, what is next, how the plan looks. Product
questions in plain, high-level words. **R1 first:** once a gate passes, no speed work for its
own sake; feature freeze (R1.md §7).

## 5. What changed in the engine since this machine last built it (session 15, f7efa2a)
All of it compiles with CI's VS 18 and passes CI's Windows suite; **none of it has been built
with VS 2022 or timed on Windows.**
- **Comparison kernels** (5280d02): the operator is a template argument of the row functions
  only; three compiled units instead of 18 (`CompareKernels.hpp`, CLAUDE.md's rule on headers
  compiled into several units).
- **LU row exchanges through `LAPACKE_?laswp_work`** for 4,096 elements or more (746358e,
  `swap_rows` in LuFactor.hpp): found on the VM's 4 cores, where the plain loop was 45% of a
  pivoting complex LU. Unmeasured on 10 cores: step 4.
- **`ParallelFor` on one thread** (38a8b71) runs in 16 parts and checks for Ctrl-C and progress
  between them; before, `set_num_threads(1)` / `OMP_NUM_THREADS=1` made long calls
  uninterruptible. `long_run_tick` takes the time from its caller.
- **Fixes from the docs pass** (746358e): a rectangular identity keeps its shape under scalar
  operations; `HermitianMatrix` / `SkewHermitianMatrix` default to complex128; a 1-D ndarray
  `@` a matrix warns like the other spellings; `compute_k`, `slogdet`, `eigvals_skew`,
  `eig_skew` are traced.
- **Tests:** `--shard i/N` and `@pytest.mark.timed` (tests/conftest.py),
  `tools/pytest_shards.py` (not yet run on Windows: the one-process gate is the safe one
  here); the long-run tests choose their matrix order by the build's speed.
- **CMake:** `/MP` only for Visual Studio project builds (the Ninja builds here never used it).

## 6. Gates (before every commit; PowerShell: `$env:PYTHONPATH = "python"` first)
```
python -m pytest tests/engine tests/blockmatrix -q -p no:cacheprovider
$env:PYCAUSET_LAZY = "0"; python -m pytest tests/engine -q -p no:cacheprovider; Remove-Item Env:PYCAUSET_LAZY
python -m pytest tests/atlas -q -p no:cacheprovider
ruff check python tests benchmarks tools
python tools/gen_stub.py --check
$env:NO_MKDOCS_2_WARNING = "1"; mkdocs build --strict      # never -q
```
VM, last run: 7,446 passed / 7 skipped; lazy off 7,318 / 62; atlas 48.

## 7. This machine, and working rules
- i9-10850K (10 cores / 20 threads, AVX2), 32 GB; MSVC 19.44 + Ninja, Python 3.12. **The copy
  of `_pycauset.pyd` / `pycauset_core.dll` fails while any Python process has the package
  loaded: compare the DLL times before measuring.** VS 18 Build Tools are installed too
  (CLAUDE.md). Unattended: leave a few idle minutes between heavy runs and report the load.
  Its tables (`TIMING_WIN.md`, the dated Windows tables in BENCHMARKS.md) are this machine's;
  `TIMING.md` and BENCHMARKS.md's "Current numbers" are the VM's: leave those.
- One build at a time; time nothing while a build or a test run is going. Import pycauset
  before NumPy when timing. Profile or bisect before guessing (`tools/win_sampler.py`).
- Every fix: a regression test in `tests/engine/test_regressions.py` and its docs in the same
  commit; comments say what and why, never which session. A test that changes a process-wide
  setting restores it; one that asserts a wall-clock bound carries `@pytest.mark.timed`.
- Log what was done and found in LOG.md; a handover names every page left behind the code.

## 8. Decisions in force, and leads that are not R1
- **Maintainer, 2026-12-05:** the Linux workload table meets the Workloads box (the rows not
  ahead of NumPy improve after R1); macOS support ends for R1.
- **Maintainer, 2026-12-04** (R1.md §8): R1 before further speed work; fused multiply-add
  allowed; the gate times with the value-range memory on; `diagonal` as a view after R1; the
  AVX-512 cells on Linux accepted (an exception in the gate, one line in the Performance
  Guide); push rarely, no sanitizer run for prose.
- **Leads, not R1** (LOG.md; b9d661d's section 8 for the Windows ones): Windows cells nearest
  the floor (int8 antisymmetric `eq` / `lt` 0.55-0.61, int64 `max` / `min` of packed classes
  0.60-0.62); the Windows per-call cost (~2 us); the Hermitian classes become dense in
  `.astype(complex)` and in `.copy()` of a view; float32 `dot` runs `sgemv`; the atlas times
  LU on matrices that never exchange rows; complex128 LU at n = 384 on 4 cores is 1.5x
  OpenBLAS's `zgetrf`; the element-wise units as three (compile cost); NumPy 2.5 raises for
  SVD / matrix_rank / pinv / norm(2) of a matrix with an inf: follow it.
