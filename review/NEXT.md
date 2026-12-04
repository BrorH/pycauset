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
   **Architecture.md is behind until R1's docs step** (LOG.md, "Documentation audit"):
   products can be deferred (`lazy_product`, `reordered_product`, LinearAlgebra.cpp),
   `PYCAUSET_LAZY` is read by the tests only (the engine's switch is `_native._set_lazy`).

## 2. Branch, pushing, the maintainer
Work on `main`, commit and push to `main`; no pull requests unless the maintainer asks. CI runs
Linux / macOS / Windows and the sanitizers on every push (sanitizers 92 min; macOS is
information only, out of R1); `wheels.yml` on build changes. **Look at CI after every push**
(`gh run list`), and before one: a push cancels the sanitizer run in progress. No PyPI uploads
until R1 is finished. Target: R1 before Christmas 2026. At the end of every turn: what was
done, what is next, how the plan looks. Product questions in plain, high-level words.
**R1 first** (maintainer, 2026-12-04): once a gate passes, no more speed work for its own sake.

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
  a change to a kernel header (CLAUDE.md; 1-4 min).
  **Unattended here: leave a few idle minutes between heavy runs and report the load**
  (maintainer; the only temperature readable without admin rights is the board's thermal zone).
- **Linux cloud VM** (nights): 4 cores (likely 2 x 2 hyperthreads), noisy timings (a full
  timing run 51 min), build 8-16 min. Setup: LOG.md, session 14's first entry.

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
are timing-based: rerun them alone if they fail on a loaded machine.

## 5. Working rules (learned the hard way)
- One build at a time; time nothing while a build or a test run is going (the build's copy
  overwrites the loaded engine too). Import pycauset before NumPy when timing. To time work
  and not the cache: `pc._native._set_derived_cache(False)`, with
  `pc._native._keep_value_ranges(True)` as the harness does (integer operands keep their range).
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
- A handover names every documentation page its session left behind the code (R1.md item 7).

## 6. State (end of session 15, Windows)
- **CI:** f7efa2a is green on Linux and Windows, sanitizers included (the lanes and the
  diagonal reader are in it). **Check the last commit's runs** (`gh run list`): its
  sanitizer run had not finished when the session ended. macOS is out of R1 (its job fails
  as on every run since a937d8a, information only).
- **Session 15's commits:** `git log edd2eed^..` (LOG.md has each with its numbers). **Windows
  gates on the last one:** engine + blockmatrix 7,405 passed / 13 skipped; lazy off (tests/engine) 7,277 / 68; atlas
  48; ruff, stub, mkdocs clean; builds with VS 18 too. **Linux gates: CI only**.
- **Item 6, per machine:** **Windows passes** (TIMING_WIN.md, one full run on ae76251: no
  operation below the median, lowest `diagonal` 0.97; no fast-tier cell below 0.5x of 9,063,
  293 in the first run; the lowest cell is at 0.55). Linux TIMING.md: medians pass, 117 cells
  below 0.5x (an upper bound: 29 of 43 ops not re-timed since session 14's fixes, none of
  session 15's work is in it).
- **Workloads:** `benchmarks/causal.py` rerun here on f7efa2a (BENCHMARKS.md, the README's
  range): 42 rows, none below NumPy.
- **Docs:** a sampled audit of the prose (LOG.md, "Documentation audit": 57 wrong or stale
  claims of 396 in 25 pages) is the work list of R1.md item 7; nothing of it is fixed. Pages
  session 15 left behind its own changes: Compute Architecture (the lane kernels for MSVC),
  Memory and Data (kernel scratch buffers from the pool).
- R1 boxes checked: Out of core, Readable code, Installs. Open: Correct (a green sanitizer
  run on the last commit), Fast tier (Linux), Workloads (Linux), Build, Honest docs.

## 7. Next, in order (R1.md §6)
1. **Check CI** on the last push (Windows compiles with VS 18; the sanitizers).
2. **Item 6 on Linux:** a full `python -m tests.atlas.timing` on the current engine (51 min on
   the VM): the first Linux run with the value ranges remembered (it should clear the int8 /
   int16 cells) and with session 15's kernels (the recursive LU must not lose to OpenBLAS's
   ?getrf on 4 cores: `kPanel` and `kSmallTriangle` in LuFactor.hpp are the knobs). Then the
   cells left: fused multiply-add for the packed matrix-vector kernels if they are still below
   0.5x (§8), otherwise `GATE_EXCEPTIONS` (an exception names its machine) or kernel work.
3. **Item 2 / workloads box:** `benchmarks/causal.py` on the Linux VM (BENCHMARKS.md's table
   is the Windows machine, 2026-12-04; there is no Linux one yet).
4. **Item 7:** the docs truth pass, widened on 2026-12-04 (R1.md item 7 has the six parts and
   their order; LOG.md's "Documentation audit" is the work list). **No docs work before it
   unless a page blocks other work** (maintainer). **Item 3** (either machine): the
   comparison units' compile cost, measured and designed in LOG.md ("Item 3, the comparison
   units measured"), not started: a refactor of CompareKernels.hpp, to check with VS 18.
   **Item 8:** the release decision is the maintainer's.

## 8. Decisions to act on, and open leads
- **Maintainer decisions of 2026-12-04** (R1.md §8) and what each leaves to do:
  *fused multiply-add is allowed* in hand-written kernels, postponed if it would delay R1:
  nothing to do on Windows; on Linux only for kernels still below 0.5x (`fused4_real` /
  `fused4_complex`, CpuSolverMatvec.cpp), and the docs then say that floating-point results
  can differ in their last digits between CPUs. *The gate times with the value-range memory
  on* (tests/atlas/timing.py; TIMING_WIN.md's fourth run was measured the old, stricter way
  and passes). *`diagonal` as a view:* after R1 (R1.md §7); the copy is documented.
- **Windows cells nearest the floor** (left alone, R1 first): int8 antisymmetric `eq` / `lt`
  0.55-0.61, int64 `max` / `min` of triangles and symmetric matrices 0.60-0.62.
- **Windows, when a cell is slow there and not on Linux** (LOG.md): MSVC leaves float
  reductions and interleaved complex loops scalar (written over lanes where it mattered:
  `minmax_lanes`, `fused_lanes`); a heap block of 128 KiB or more faults its pages in on
  every allocation (tile buffers use `core::PoolScratch`; not yet Bitwise.cpp,
  CpuElementwiseKernels.hpp, Conversions.cpp's row blocks); a call costs ~2 us (`v + v` on 4
  elements 2.2 us, NumPy 0.4: the heap ~25%, pybind11 type lookups ~9%).
- **Smaller leads** (LOG.md): the pool's waiting thread yields in a loop; products of the
  symmetric family (`K @ L` 0.41-0.48x on the VM; Windows median 1.03); the comparison units
  are the largest to compile (item 3); NumPy 2.5 raises for SVD / matrix_rank / pinv /
  norm(2) of a matrix with an inf: follow it.
