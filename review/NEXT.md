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
finished. Target: R1 before Christmas 2026. At the end of every turn: what was done, what is next, how the plan
looks. Product questions in plain, high-level words.

## 3. Machines: which work needs which
- **Maintainer's Windows machine** (daytime): i9-10850K (10 cores / 20 threads, AVX2), 32 GB,
  C: 970 EVO NVMe, F: USB SSD; MSVC 19.44 + Ninja, Python 3.12, NumPy 2.4. Build: CLAUDE.md.
  **The copy of `_pycauset.pyd` / `pycauset_core.dll` fails while any Python process has the
  package loaded: compare the DLL times before measuring.** Saved n = 10^6 causal matrix:
  `C:\Users\ireal\AppData\Local\pycauset_exp\c1e6.bits` (how to open it: session-13 NEXT §3).
  `build\win_msvc` uses the fetched Eigen: configure with
  `-DCMAKE_DISABLE_FIND_PACKAGE_Eigen3=TRUE` (an installed Eigen 3.4 changes the include path
  and every unit recompiles once).
  A full build takes 3.7 min, one .cpp ~1.5 min; `build\win_prof` has PDBs for the profiler.
  **CI's Windows compiler is newer (VS 18, MSVC 14.52) and crashed on code 19.44 compiles:** the
  VS 18 Build Tools are installed here too; build into `build\win_msvc18` with them after a
  change to a kernel header (CLAUDE.md; 4 min).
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
- Windows: profile before guessing (`tools/win_sampler.py`; three wrong guesses in session 15).
  Speed fixes found on one machine are checked on the other's table before the cell is closed.
- One cell timed as the harness does, with its kernel trace: `python -m tests.atlas.cell op
  structures dtypes views` (one op a call); a subset run (`python -m tests.atlas.timing op
  ...`) replaces those ops' rows in TIMING.md (`--tag win`: TIMING_WIN.md).

## 6. State (end of session 15, Windows)
- **CI:** 4b3225e green on Linux and Windows. 11e4728 **failed on Windows**: an internal
  compiler error of CI's MSVC in the comparison kernels (LOG.md); fixed in the last commit
  (`compare_same_tiles`), compiled here with VS 18. **Check the last commit's runs.** Sanitizers:
  every run since 06e65c7 was cancelled by the next push; 06e65c7's failed on the one 4(d) test
  fixed in 4b3225e (5,854 passed, no sanitizer finding). macOS is out of R1 (its job fails as
  on every run since a937d8a, information only).
- **Session 15's commits:** `git log edd2eed^..` (LOG.md has each with its numbers): the MSVC
  build, item 4(d), the recursive LU (`LuFactor.hpp`), the Windows speed work of item 6, the
  profiler, two CI fixes.
- **Windows gates on the last commit:** engine + blockmatrix 7,391 passed / 13 skipped; lazy
  off (tests/engine) 7,263 / 68; atlas 48; ruff, stub, mkdocs clean. **Linux gates: CI only**.
- **Item 6, per machine:** Linux TIMING.md: medians pass, 117 cells below 0.5x (an upper bound,
  29 of 43 ops not re-timed since the night's fixes; none of session 15's are in it).
  Windows TIMING_WIN.md (third full run, on 11e4728): **no operation below the median
  (`diagonal` 0.92), 6 cells below 0.5x** of 9,063 (33 in the second run, 293 in the first),
  all at 0.46-0.50, with 19 more at 0.50-0.55 that will change sides between runs (§8 has the
  two groups). The 45 timing errors are singular / not positive definite inputs, as on Linux.
- R1 boxes checked: Out of core (item 4 is done), Readable code, Installs. Open: Correct (a
  green sanitizer run), Fast tier, Workloads, Build, Honest docs.

## 7. Next, in order (R1.md §6)
1. **Check CI** on the last push (Windows compiles; ASan: the LU and the comparisons changed
   and no sanitizer run has finished on them).
2. **Item 6 on Linux:** a full `python -m tests.atlas.timing` on the current engine (51 min on
   the VM): the first Linux numbers for the recursive LU (solve / inv / det / slogdet / lu:
   it must not lose to OpenBLAS's ?getrf on 4 cores; `kPanel` and `kSmallTriangle` in
   LuFactor.hpp are the knobs) and for the complex scalar compares.
3. **Item 6, the cells left** (§8): on Windows the two groups below; on Linux the maintainer's
   three answers, then `GATE_EXCEPTIONS` or the kernel work. The lists differ per machine: an
   exception names its machine.
4. **Item 2 / workloads box:** `benchmarks/causal.py` rerun on both machines (the table in
   BENCHMARKS.md is session 13's engine).
5. **Item 7:** the docs truth pass (README / BENCHMARKS claims re-measured; "Current numbers"
   in BENCHMARKS.md is a 2026-11-27 Linux table). **Item 3:** compile cost (the comparison
   units). **Item 8:** the release decision is the maintainer's.

## 8. Open leads and maintainer questions
- **Maintainer questions** (unanswered; plain words in the end-of-turn summary):
  - *Fused multiply-add in hand-written kernels.* Forbidden today so results do not depend on
    the CPU. On the Linux VM ~40 packed matrix-vector cells sit at 0.2-0.5x without it; on
    the Windows machine none of them is below 0.5x: a per-machine exception may be enough.
  - *Timing small integers with the value-range memory on* (~40 Linux int8 / int16 cells pay
    the range scan per call with the cache off; none below 0.5x on Windows).
  - *`diagonal` as a copy* (NumPy returns a view). Windows: median 0.92 (2-8 us a call; NumPy's
    view 0.65, view + copy 1.8-3.0): it is the per-call cost below, not the copy.
- **Windows cells at the floor, two groups** (TIMING_WIN.md, LOG.md):
  - *The complex symmetric family's matrix-vector product:* 0.20-0.21 ms for complex64 and
    complex128 (NumPy 0.10-0.15; the real one 0.07): the complex form of the fused gather +
    scatter loop (`fused4_complex`, CpuSolverMatvec.cpp) stays scalar under MSVC. Written over
    lanes as Reductions.cpp's `minmax_lanes` (no FMA) it should reach the real one's rate.
  - *`diagonal` of packed complex64 classes under a view* (6.6-7.2 us, NumPy 3.5) *and of bool
    triangles under a float factor* (7.6-7.8 us; the plain ones 4.5, their transposes 3.1).
- **Windows per-call cost:** `v + v` on 4 elements 2.2 us (NumPy 0.4; the Linux VM 1.1): the
  Windows heap ~25% (~10 small allocations a call), pybind11 type lookups ~9%, Python ~17%
  (win_sampler). Fewer allocations per result is the lever for the microsecond cells.
- **Heap blocks of 128 KiB and more on Windows** fault their pages in on every allocation
  (LOG.md): tile buffers come from the pool (`core::PoolScratch`). Not converted: Bitwise.cpp,
  CpuElementwiseKernels.hpp, Conversions.cpp's row blocks. A cell that swings between runs on
  Windows is this until shown otherwise.
- **Smaller leads** (LOG.md): the pool's waiting thread yields in a loop (33% of the caller's
  samples in SwitchToThread during a parallel write-out); products of the symmetric family
  (`K @ L` 0.41-0.48x on the VM; Windows median 1.03); measured, not changed: norm of scaled
  vectors, complex `2.5 * A` views, integer antisymmetric `& | ^` under `.T`, mixed-dtype
  element-wise. Compile cost: the comparison units are the largest (item 3). NumPy 2.5 raises
  for SVD / matrix_rank / pinv / norm(2) of a matrix with an inf: follow it.
