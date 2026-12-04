# NEXT: start here (handoff; written at the end of session 15, 2026-12-04, Windows, for a session on the Linux cloud VM)

This file is the current state only. **Rewrite it at the end of each session (keep it under
~120 lines); never append history to it.** History goes in LOG.md, decisions in R1.md §8.
Older handoffs are in git (`git show <commit>:review/NEXT.md`): sessions 10-12 4f3b2140;
session 13 9cedd39 (how to open the n = 10^6 file); session 14 ec51193; session 15's Windows
machine notes b9d661d.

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
**R1 first** (maintainer, 2026-12-04): once a gate passes, no more speed work for its own
sake; no docs work before R1's docs step unless a page blocks other work.

## 3. Machines
- **Linux cloud VM** (this session): 4 cores (likely 2 x 2 hyperthreads), 15 GB, timings noisy
  (re-time a cell with `tests.atlas.cell` before acting on it). Setup (LOG.md, sessions 10 and
  14): apt `libopenblas-dev liblapacke-dev libspectra-dev libgtest-dev libeigen3-dev gfortran`,
  pip `pybind11==2.12.0` and the pinned `scipy-openblas64` (CLAUDE.md); CMake's downloads may
  be refused there. `tools/build.sh all` 13 min from scratch; a full timing run 51 min.
- **Maintainer's Windows machine** (not this session): its numbers are `review/atlas/TIMING_WIN.md`
  and the dated Windows tables in BENCHMARKS.md: leave them. **Windows-only code cannot be
  compiled here:** the `#if defined(_MSC_VER)` kernels (`minmax_lanes`, `fused_lanes`) and
  MSVC's limits (CLAUDE.md). After a push that changes a kernel header, read the Windows CI
  job: it compiles with VS 18, which crashed (C1001) on a loop inside nested generic lambdas
  in CompareKernels.hpp that other compilers accept (the rule and the fix: CLAUDE.md, LOG.md).

## 4. Gates (before every commit)
```
PYTHONPATH=python python -m pytest tests/engine tests/blockmatrix -q -p no:cacheprovider
PYCAUSET_LAZY=0 PYTHONPATH=python python -m pytest tests/engine -q -p no:cacheprovider
PYTHONPATH=python python -m pytest tests/atlas -q -p no:cacheprovider
ruff check python tests benchmarks tools
PYTHONPATH=python python tools/gen_stub.py --check
NO_MKDOCS_2_WARNING=1 mkdocs build --strict      # never -q
```
The two Ctrl-C tests (`test_sprinkle_releases_the_gil...`, `test_ctrl_c_stops_a_long_product...`)
are timing-based: rerun them alone if they fail on a loaded machine.

## 5. Working rules (learned the hard way)
- One build at a time; time nothing while a build or a test run is going. Import pycauset
  before NumPy when timing. To time work and not the cache: `pc._native._set_derived_cache(False)`
  with `pc._native._keep_value_ranges(True)`, as the harness does.
- Never name a scratch script after a stdlib module. Out-of-core runs: delete the backing
  directory afterwards; never two disk-heavy runs at once.
- Every fix: a regression test in `tests/engine/test_regressions.py`; docs in the same commit;
  comments say what and why, never which session or review item. CLAUDE.md's rules (generic
  lambdas, no silent fallbacks, one kernel per family); feature freeze (R1.md §7).
- Profile or bisect before guessing (five wrong guesses in session 15). A speed fix found on
  one machine is checked on the other's table before the cell is called closed.
- One cell timed as the harness does, with its kernel trace: `python -m tests.atlas.cell op
  structures dtypes views` (one op a call); `python -m tests.atlas.timing op ...` replaces
  those ops' rows in TIMING.md.
- A handover names every documentation page its session left behind the code (R1.md item 7).

## 6. State (end of session 15)
- **CI:** f255ed2 (the last engine change) is green on Linux and Windows. **Sanitizers: the
  last finished run is f7efa2a's (green);** the run for the last commit started with this
  handover's push (2026-12-04, about 20:00 UTC): look at it first, and do not push before it
  has finished unless something forces it. macOS: out of R1, fails on every run.
- **Session 15** (`git log edd2eed^..`, LOG.md has each commit with its numbers): the Windows
  build and speed work, item 4(d), the recursive LU (`LuFactor.hpp`), two CI fixes, the
  maintainer's four decisions, a docs audit. Windows gates on the last engine commit: engine +
  blockmatrix 7,405 passed / 13 skipped; lazy off 7,277 / 68; atlas 48. **Linux: CI only; the
  atlas has not run on Linux since session 14.**
- **Item 6 (speed gate):** **Windows passes** (TIMING_WIN.md, one full run on ae76251: lowest
  median `diagonal` 0.97, no fast-tier cell below 0.5x, lowest 0.55). **Linux is not known:**
  TIMING.md is session 14's (medians pass, 117 cells below 0.5x, an upper bound even then),
  and none of session 15's kernels or the harness change is in it.
- **Workloads:** Windows done (BENCHMARKS.md, 2026-12-04: 42 rows, none below NumPy). No Linux
  table yet.
- **Docs:** a sampled audit (LOG.md, "Documentation audit": 57 wrong or stale claims of 396 in
  25 pages) is the work list of R1.md item 7; nothing of it is fixed. Session 15 left behind
  its own changes: Compute Architecture (the lane kernels), Memory and Data (kernel scratch
  buffers from the pool).
- R1 boxes checked: Out of core, Readable code, Installs. Open: Correct (a green sanitizer
  run on the last commit; the atlas on Linux), Fast tier (Linux), Workloads (Linux), Build,
  Honest docs.

## 7. Next, in order (R1.md §6)
1. **CI and the sanitizer run** of the last commit (`gh run list`). Red comes first.
2. **Build and all gates on the VM**, the atlas included.
3. **Item 6 on Linux: one full `PYTHONPATH=python python -m tests.atlas.timing`** (writes
   `review/atlas/TIMING.md`). Read its gate line and its "Cells below 0.5x" list. It is the
   first Linux run with the value ranges remembered (the ~40 int8 / int16 cells of the old
   table should be gone) and with session 15's kernels. Watch `solve`, `inv`, `det`,
   `slogdet`, `lu`: the recursive LU was tuned on 10 cores and must not lose to OpenBLAS's
   ?getrf on 4 (`kPanel`, `kSmallTriangle` in LuFactor.hpp are the knobs).
4. **The cells left**, causal ones first. The packed matrix-vector products (~40 in the old
   table) need fused multiply-add, allowed since 2026-12-04: add `target("avx2,fma")` copies
   of `fused4_real` / `fused4_complex` (CpuSolverMatvec.cpp, beside the AVX2 ones, chosen at
   run time), only if those cells are still below 0.5x; then the docs say that floating-point
   results can differ in their last digits between CPUs. If it grows past a small job it
   waits until after R1 (maintainer). A `GATE_EXCEPTIONS` entry is only for a cell where
   NumPy computes something else (R1.md §5); anything else is fixed or put to the maintainer.
5. **Workloads on Linux:** `python benchmarks/causal.py --n 2000 8000 20000 --eig-n 1000 3000`
   (sizes as the VM's 15 GB allow), a dated Linux table in BENCHMARKS.md beside the Windows one.
6. **Item 3, compile cost of the comparison units:** measured and designed in LOG.md ("Item 3,
   the comparison units measured"), not started. A refactor of CompareKernels.hpp: the
   Windows CI job is its MSVC check. **Item 7:** the docs truth pass (R1.md item 7 has its six
   parts and their order). **Item 8:** the release decision is the maintainer's.

## 8. Decisions to act on, and open leads
- **Maintainer, 2026-12-04** (R1.md §8): R1 before further speed work; fused multiply-add
  allowed (above); the gate times with the value-range memory on (tests/atlas/timing.py does;
  `max` / `min` are timed as the scan they are); `diagonal` as a view after R1; the docs step
  widened.
- **Windows leads, not for this session** (LOG.md): cells nearest the floor (int8
  antisymmetric `eq` / `lt` 0.55-0.61, int64 `max` / `min` of packed classes 0.60-0.62); heap
  blocks of 128 KiB and more (`core::PoolScratch`); the per-call cost (~2 us).
- **Smaller leads** (LOG.md): the pool's waiting thread yields in a loop; products of the
  symmetric family (`K @ L` 0.41-0.48x on the VM in session 14); NumPy 2.5 raises for SVD /
  matrix_rank / pinv / norm(2) of a matrix with an inf: follow it.
