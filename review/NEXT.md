# NEXT: start here (handoff; rewritten at the end of session 15, 2026-12-04, Windows)

This file is the current state only. **Rewrite it at the end of each session (keep it under
~120 lines); never append history to it.** History goes in LOG.md, decisions in R1.md §8.
Older handoffs are in git (`git show <commit>:review/NEXT.md`): sessions 10-12 4f3b2140;
session 13 9cedd39 (machine notes, how to open the n = 10^6 file); session 14 ec51193.

## 1. Read, in this order
1. `CLAUDE.md`: build, test, the rules that are easy to break, the Windows rules.
2. **`review/R1.md`: what R1 is, the definition of done, the work queue.** It wins over
   everything else in `review/`. §7 is the after-R1 list: do not start anything on it.
3. This file. 4. For the item you pick up only: the protocols (`Adding Operations.md`,
   `Adding Types.md`), `documentation/internals/Architecture.md`, the item's LOG.md entries.

## 2. Branch, pushing, the maintainer
Work on `main`, commit and push to `main`; no pull requests unless the maintainer asks. CI runs
Linux / macOS / Windows and the sanitizers on every push (ASan ~75 min; macOS is information
only, out of R1); `wheels.yml` on build changes. **Look at CI after every push** (`gh run list`),
and before one: a push cancels the sanitizer run in progress. No PyPI uploads until R1 is
finished. Target: R1 before Christmas 2026. At the end of every turn: what was done, what is
next, how the plan looks. Product questions in plain, high-level words.

## 3. Machines: which work needs which
- **Maintainer's Windows machine** (daytime): i9-10850K (10 cores / 20 threads, AVX2), 32 GB,
  C: 970 EVO NVMe, F: USB SSD; MSVC 19.44 + Ninja, Python 3.12, NumPy 2.4. Build: CLAUDE.md
  (3.7 min; configure `build\win_msvc` with `-DCMAKE_DISABLE_FIND_PACKAGE_Eigen3=TRUE`, or
  every unit recompiles once; `build\win_prof` has PDBs for the profiler).
  **The copy of `_pycauset.pyd` / `pycauset_core.dll` fails while any Python process has the
  package loaded: compare the DLL times before measuring.** Saved n = 10^6 causal matrix:
  `C:\Users\ireal\AppData\Local\pycauset_exp\c1e6.bits` (how to open it: session-13 NEXT §3).
  **CI's Windows compiler is newer (VS 18, MSVC 14.52) and crashed on code 19.44 compiles:**
  the VS 18 Build Tools are installed here too; build into `build\win_msvc18` with them after
  a change to a kernel header (CLAUDE.md; 4 min).
  **Unattended here: leave a few idle minutes between heavy runs and report the load**
  (maintainer; the only temperature readable without admin rights is the board's thermal zone).
- **Linux cloud VM** (nights): 4 cores (likely 2 x 2 hyperthreads), noisy timings (a full
  timing run 51 min), build 8-16 min. Setup: LOG.md, session 14's first entry. Item 6's Windows
  cells (TIMING_WIN.md) and the docs' Windows numbers need the Windows machine.

## 4. Gates (before every commit)
```
PYTHONPATH=python python -m pytest tests/engine tests/blockmatrix -q -p no:cacheprovider
PYCAUSET_LAZY=0 PYTHONPATH=python python -m pytest tests/engine -q -p no:cacheprovider
PYTHONPATH=python python -m pytest tests/atlas -q -p no:cacheprovider
ruff check python tests benchmarks tools      # tracked files: ~47 old untracked benchmark_*.py fail it
PYTHONPATH=python python tools/gen_stub.py --check
NO_MKDOCS_2_WARNING=1 mkdocs build --strict      # never -q
```
The two Ctrl-C tests (`test_sprinkle_releases_the_gil...`, `test_ctrl_c_stops_a_long_product...`)
are timing-based and fail on a loaded or slow VM: rerun them alone.

## 5. Working rules (learned the hard way)
- One build at a time; time nothing while a build or a test run is going (the build's copy
  overwrites the loaded engine too). Import pycauset before NumPy when timing;
  `pc._native._set_derived_cache(False)` to time work, not cache.
- Never name a scratch script after a stdlib module. Out-of-core runs: delete the backing
  directory afterwards (62.5 GB per n = 10^6 matrix); never two disk-heavy runs at once.
- Every fix: a regression test in `tests/engine/test_regressions.py`; docs in the same commit;
  comments say what and why, never which session or review item. CLAUDE.md's rules (MSVC
  and generic lambdas, no silent fallbacks, one kernel per family); feature freeze (R1.md §7).
- Windows: profile or bisect before guessing (`tools/win_sampler.py`; five wrong guesses in
  session 15). Speed fixes found on one machine are checked on the other's table.
- One cell timed as the harness does, with its kernel trace: `python -m tests.atlas.cell op
  structures dtypes views` (one op a call); a subset run (`python -m tests.atlas.timing op
  ...`) replaces those ops' rows in TIMING.md (`--tag win`: TIMING_WIN.md).

## 6. State (end of session 15, Windows)
- **CI:** 8d2f77b (the fix of a compiler crash on CI's Windows runner, LOG.md) is green on
  Linux and Windows. **Check the last commit's runs**, the sanitizers above all: the only
  sanitizer run that finished on session 15's kernels is 11e4728's (green); the last commit
  changes the packed matrix-vector kernel and the diagonal reader. macOS is out of R1 (its
  job fails as on every run since a937d8a, information only).
- **Session 15's commits:** `git log edd2eed^..` (LOG.md has each with its numbers).
- **Windows gates on the last commit:** engine + blockmatrix 7,400 passed / 13 skipped; lazy off (tests/engine)
  7,272 / 68; atlas 48; ruff, stub, mkdocs clean; builds with VS 18 too. **Linux gates: CI only**.
- **Item 6, per machine:** **Windows passes** (TIMING_WIN.md: no operation below the median,
  lowest `diagonal` 0.97; no fast-tier cell below 0.5x of 9,063; 293 in the first run). The
  table is a full run on 11e4728 with `diagonal`, `matvec`, `vecmat` re-timed on the last
  commit; a full rerun would confirm it in one piece (62 min). The lowest cell is at 0.52 (§8).
  Linux TIMING.md: medians pass, 117 cells below 0.5x (an upper bound: 29 of 43 ops not
  re-timed since session 14's fixes, none of session 15's work is in it).
- **Workloads:** `benchmarks/causal.py` rerun here on f7efa2a (BENCHMARKS.md's table, the
  README's range): 42 rows, none below NumPy, geometric mean 19x.
- R1 boxes checked: Out of core (item 4 is done), Readable code, Installs. Open: Correct (a
  green sanitizer run on the last commit), Fast tier (Linux), Workloads (Linux), Build, Honest
  docs.

## 7. Next, in order (R1.md §6)
1. **Check CI** on the last push (Windows compiles with VS 18; the sanitizers).
2. **Item 6 on Linux:** a full `python -m tests.atlas.timing` on the current engine (51 min on
   the VM): the first Linux numbers for the recursive LU (solve / inv / det / slogdet / lu:
   it must not lose to OpenBLAS's ?getrf on 4 cores; `kPanel` and `kSmallTriangle` in
   LuFactor.hpp are the knobs), the complex scalar compares, the diagonal reader. Then the
   cells left there: the maintainer's answers (§8), `GATE_EXCEPTIONS` (an exception names its
   machine) or kernel work.
3. **Item 2 / workloads box:** `benchmarks/causal.py` on the Linux VM (BENCHMARKS.md's table
   is the Windows machine, 2026-12-04; there is no Linux one yet).
4. **Item 7:** the docs truth pass (README / BENCHMARKS claims re-measured; "Current numbers"
   in BENCHMARKS.md is a 2026-11-27 Linux table). **Item 3:** compile cost (the comparison
   units). **Item 8:** the release decision is the maintainer's.

## 8. Open leads and maintainer questions
- **Maintainer questions** (unanswered; plain words in the end-of-turn summary):
  - *Fused multiply-add in hand-written kernels.* Forbidden today so results do not depend on
    the CPU. On the Linux VM ~40 packed matrix-vector cells sit at 0.2-0.5x without it; the
    Windows machine passes without it: a per-machine exception may be enough.
  - *Timing small integers with the value-range memory on* (~40 Linux int8 / int16 cells pay
    the range scan per call with the cache off; none below 0.5x on Windows).
  - *`diagonal` as a copy* (NumPy returns a view). Windows: median 0.97 (2.5-6 us a call;
    NumPy's view 0.65, view + copy 1.8-3.0): what is left is the per-call cost below.
- **Windows cells nearest the floor** (LOG.md; a rerun could move them): `diagonal(A.T, 1)` of
  integer antisymmetric matrices 0.52-0.62 (the mirror and the integer view rule per element
  under the factor -1), int8 antisymmetric `eq` / `lt` 0.56-0.61, int64 `max` of triangles
  and symmetric matrices 0.60-0.62. 7 cells below 0.6.
- **MSVC leaves float reductions and interleaved complex loops scalar:** written over lanes
  where it mattered (`minmax_lanes`, `fused_lanes`: intrinsics, no FMA). A complex or
  reduction kernel at half NumPy's speed on Windows and not on Linux is this.
- **Windows per-call cost:** `v + v` on 4 elements 2.2 us (NumPy 0.4; the Linux VM 1.1): the
  Windows heap ~25% (~10 small allocations a call), pybind11 type lookups ~9%, Python ~17%
  (win_sampler). Fewer allocations per result is the lever for the microsecond cells.
- **Heap blocks of 128 KiB and more on Windows** fault their pages in on every allocation:
  tile buffers come from the pool (`core::PoolScratch`; not Bitwise.cpp,
  CpuElementwiseKernels.hpp, Conversions.cpp's row blocks). A cell that swings between runs
  on Windows is this until shown otherwise.
- **Smaller leads** (LOG.md): the pool's waiting thread yields in a loop (33% of the caller's
  samples in SwitchToThread during a parallel write-out); products of the symmetric family
  (`K @ L` 0.41-0.48x on the VM; Windows median 1.03); measured, not changed: norm of scaled
  vectors, complex `2.5 * A` views, integer antisymmetric `& | ^` under `.T`, mixed-dtype
  element-wise. Compile cost: the comparison units are the largest (item 3). NumPy 2.5 raises
  for SVD / matrix_rank / pinv / norm(2) of a matrix with an inf: follow it.
