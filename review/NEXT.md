# NEXT: start here (handoff; rewritten at the end of session 15, 2026-12-04, Windows)

This file is the current state only. **Rewrite it at the end of each session (keep it under
~120 lines); never append history to it.** History goes in LOG.md, decisions in R1.md §8.
Older handoffs are in git: sessions 10-12 `git show 4f3b2140:review/NEXT.md`; session 13
`git show 9cedd39:review/NEXT.md` (machine notes, how to open the n = 10^6 file); session 14
`git show ec51193:review/NEXT.md`.

## 1. Read, in this order
1. `CLAUDE.md`: build, test, the rules that are easy to break, the Windows rules.
2. **`review/R1.md`: what R1 is, the definition of done, the work queue.** It wins over
   everything else in `review/`. §7 is the after-R1 list: do not start anything on it.
3. This file. 4. For the item you pick up only: the protocols (`Adding Operations.md`,
   `Adding Types.md`), `documentation/internals/Architecture.md`, the item's LOG.md entries.

## 2. Branch, pushing, the maintainer
Work on `main`, commit and push to `main`; no pull requests unless the maintainer asks. CI runs
Linux / macOS / Windows and the sanitizers on every push (ASan ~75 min; macOS is information
only, out of R1); `wheels.yml` on build changes. No PyPI uploads until R1 is finished. Target:
R1 before Christmas 2026. At the end of every turn: what was done, what is next, how the plan
looks. Product questions in plain, high-level words.

## 3. Machines: which work needs which
- **Maintainer's Windows machine** (daytime): i9-10850K (10 cores / 20 threads, AVX2), 32 GB,
  C: 970 EVO NVMe, F: USB SSD; MSVC 19.44 + Ninja, Python 3.12, NumPy 2.4. Build: CLAUDE.md.
  **The copy of `_pycauset.pyd` / `pycauset_core.dll` fails while any Python process has the
  package loaded: compare the DLL times before measuring.** Saved n = 10^6 causal matrix:
  `C:\Users\ireal\AppData\Local\pycauset_exp\c1e6.bits` (how to open it: session-13 NEXT §3).
  **`build\win_msvc` fetched Eigen before:** CMake now prefers an installed Eigen 3.4; if one is
  found the include path changes and every unit recompiles once. To keep the fetched copy,
  configure with `-DCMAKE_DISABLE_FIND_PACKAGE_Eigen3=TRUE`.
  A full build takes 3.7 min, one .cpp ~1.5 min; `build\win_prof` has PDBs for the profiler.
  **Unattended here: leave a few idle minutes between heavy runs and report the load**
  (maintainer; the only temperature readable without admin rights is the board's thermal zone).
- **Linux cloud VM** (nights): 4 cores (likely 2 x 2 hyperthreads), noisy timings (a full
  timing run 51 min), build 8-16 min. Setup: LOG.md, session 14's first entry.
- **Needs Windows:** the Windows cells of item 6 (TIMING_WIN.md), the docs' Windows numbers.

## 4. Gates (before every commit)
```
PYTHONPATH=python python -m pytest tests/engine tests/blockmatrix -q -p no:cacheprovider
PYCAUSET_LAZY=0 PYTHONPATH=python python -m pytest tests/engine tests/blockmatrix -q -p no:cacheprovider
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
  structures dtypes views`; a subset run (`python -m tests.atlas.timing op ...`) replaces
  those ops' rows in TIMING.md.

## 6. State (end of session 15, Windows)
- **CI:** green on Linux and Windows on 4b3225e (Linux was red from 06e65c7 to 59b1b20: the
  4(d) test asserted a resident part, which only Windows has). **Check ASan on 4b3225e and
  everything on the last commit.** macOS is out of R1 (its job fails as on every run since
  a937d8a, information only).
- **Session 15's commits** (LOG.md has each with numbers): edd2eed the MSVC build (a variable
  named `small`); 06e65c7 item 4(d) and the out-of-core reruns; dc6203f the first Windows
  timing run, the recursive LU (`LuFactor.hpp`), float min / max over lanes under MSVC; 59b1b20
  the view rule inlined under MSVC, complex scalar compares, GetSystemInfo once, the profiler;
  4b3225e the Linux CI fix and the second timing run; the last one: tile buffers from the
  memory pool (`core::PoolScratch`), complex packed classes against a scalar, float operands
  under factors in the comparison tiles, identity diagonals.
- **Windows gates on the last commit:** engine + blockmatrix 7,391 passed / 13 skipped; lazy
  off (tests/engine) 7,263 / 68; atlas 48; ruff, stub, mkdocs clean. **Linux gates: CI only**
  (not run on the VM).
- **Item 4 (out of core) is done:** (d) on Windows releases read pages of every file mapping,
  opened files included, and keeps a first part resident (Out of Core.md). n = 10^6: a pass
  24-29 s, top-10 Pauli-Jordan 747 s (BENCHMARKS.md, README). R1's box is checked.
- **Item 6, per machine:** Linux TIMING.md: medians pass, 117 cells below 0.5x (an upper bound,
  29 of 43 ops not re-timed since the night's fixes; none of session 15's are in it).
  Windows TIMING_WIN.md (full run on 59b1b20): **FAIL, 1 operation below the
  median (`diagonal` 0.87), 33 cells below 0.5x** of 9,063 (293 in the first run): 15
  `ge_scalar` (complex packed under a view), 14 `diagonal`, 4 float32 scaled triangles
  (`eq`, `lt`). The last commit fixes the 15 + 4 and the identity diagonals (cell runs:
  `ge_scalar` 0.84-3.3x, `eq` / `lt` 1.35-2.1x, identity diagonals 0.7-1.5x). The 45 timing errors are singular / not positive definite inputs, as on Linux.
- R1 boxes checked: Out of core, Readable code, Installs. Open: Correct (ASan on the last
  pushes), Fast tier, Workloads, Build, Honest docs.

## 7. Next, in order (R1.md §6)
1. **Check CI** on the last pushes (Linux gates, ASan: the LU and the comparisons changed).
2. **Item 6 on Linux:** a full `python -m tests.atlas.timing` on the current engine (51 min on
   the VM): the first Linux numbers for the recursive LU (solve / inv / det / slogdet / lu:
   it must not lose to OpenBLAS's ?getrf on 4 cores; `kPanel` and `kSmallTriangle` in
   LuFactor.hpp are the knobs) and for the complex scalar compares.
3. **Item 6, the cells left** (§8): the maintainer's three answers, then `GATE_EXCEPTIONS` or
   the kernel work. On Windows the list is other cells than on Linux: an exception names its
   machine.
4. **Item 2 / workloads box:** `benchmarks/causal.py` rerun on both machines (the table in
   BENCHMARKS.md is session 13's engine).
5. **Item 7:** the docs truth pass (README / BENCHMARKS claims re-measured; "Current numbers"
   in BENCHMARKS.md is a 2026-11-27 Linux table). **Item 3:** compile cost (the comparison
   units). **Item 8:** the release decision is the maintainer's.

## 8. Open leads and maintainer questions
- **Maintainer questions** (unanswered; plain words in the end-of-turn summary):
  - *Fused multiply-add in hand-written kernels.* Forbidden today so results do not depend on
    the CPU. On the Linux VM ~40 packed matrix-vector cells sit at 0.2-0.5x without it. **On
    the Windows machine none of them is below 0.5x**: the case for FMA is weaker than it
    looked; a per-machine exception may be enough.
  - *Timing small integers with the value-range memory on* (~40 Linux int8 / int16 cells pay
    the range scan per call with the cache off; **none below 0.5x on Windows**).
  - *`diagonal` as a copy* (NumPy returns a view). Windows: the one operation below the median
    (0.87; 1.9-6 us a call after the last commit; NumPy's view 0.65, view + copy 1.8-3.0, the
    atlas's reference 3.7): it is the per-call cost below, not the copy.
- **Windows per-call cost:** `v + v` on 4 elements 2.2 us (NumPy 0.4; the Linux VM 1.1). By
  leaf (win_sampler): the Windows heap ~25% (~10 small allocations a call), pybind11 type
  lookups ~9% (MSVC hashes type names), Python ~17%. Fewer allocations per result object is
  the lever; it decides the microsecond cells (diagonal, trace).
- **Heap blocks of 128 KiB and more on Windows** fault their pages in on every allocation
  (33-200 us a cycle; LOG.md has the table): kernels' tile buffers of that size come from the
  memory pool now (`core::PoolScratch`: the comparisons, `fill_rows`, the scalar tile path).
  Not looked at: the other `new[]` / `std::vector` buffers in kernels (Bitwise.cpp,
  CpuElementwiseKernels.hpp, Conversions.cpp's row blocks), and blocks of 16-128 KiB.
  A cell that swings between runs on Windows is this until shown otherwise.
- **The pool's waiting thread yields in a loop** (33% of the caller's samples in SwitchToThread
  during a parallel write-out on Windows; ParallelUtils.cpp's idle spin, measured on Linux too).
- **Products of the symmetric family** (`K @ L`, 0.41-0.48x on the VM): on Windows the median is
  1.03 (min 0.78, complex64), `matrix_power` 1.14: no cell near the floor, a Linux-VM lead.
- **Measured, not changed** (LOG.md): norm of scaled vectors; complex `2.5 * A` views; integer
  antisymmetric `& | ^` under `.T`; mixed-dtype element-wise (not in the atlas); OpenBLAS
  threads tiny ?trsm / ?getrf calls (CLAUDE.md).
- **Compile cost:** the comparison units are the largest (R1.md item 3's lead). **macOS CI**
  (information only) times out near test_linalg_views. NumPy 2.5 raises for SVD /
  matrix_rank / pinv / norm(2) of a matrix with an inf: follow it.
