# NEXT: start here (handoff; written at the end of session 16, 2026-12-04, Linux cloud VM)

This file is the current state only. **Rewrite it at the end of each session (keep it under
~120 lines); never append history to it.** History goes in LOG.md, decisions in R1.md §8.
Older handoffs are in git (`git show <commit>:review/NEXT.md`): sessions 10-12 4f3b2140;
session 13 9cedd39 (how to open the n = 10^6 file); session 14 ec51193; session 15's Windows
machine notes b9d661d; session 15's handover for the VM 8071db0.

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
- **Linux cloud VM:** 4 cores (Intel Sapphire Rapids: AVX-512, 2 MB of L2 a core), 15 GB,
  timings noisy (re-time a cell with `tests.atlas.cell` before acting on it; no `perf`, gdb
  and valgrind only). Setup: `apt-get update`, then apt `libopenblas-dev liblapacke-dev
  libspectra-dev libgtest-dev libeigen3-dev gfortran`; pip `pybind11==2.12.0`, the pinned
  `scipy-openblas64` (CLAUDE.md), `pytest psutil plotly mypy pybind11-stubgen==3.0.0 ruff`,
  `-r requirements-docs.txt`. CMake's download of pybind11 is refused: configure with
  `-Dpybind11_DIR=$(python -m pybind11 --cmakedir)`. `tools/build.sh all` 12 min from scratch
  (2,700 CPU-seconds before the comparison change, ~1,700 after); a full timing run 44 min.
- **Maintainer's Windows machine:** its numbers are `review/atlas/TIMING_WIN.md` and the dated
  Windows tables in BENCHMARKS.md: leave them when working on the VM. **Windows-only code
  cannot be compiled on the VM:** the `#if defined(_MSC_VER)` kernels (`minmax_lanes`,
  `fused_lanes`) and MSVC's limits (CLAUDE.md). After a push that changes a kernel header,
  read the Windows CI job: it compiles with VS 18, which crashed (C1001) on a loop inside
  nested generic lambdas that other compilers accept (the rule and the fix: CLAUDE.md).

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

## 6. State (end of session 16)
- **Session 16** (`git log 8071db0..`, LOG.md): the VM's gates and timing, the comparison
  units (item 3), the Linux workload table. Linux gates on the last engine commit (5280d02):
  engine + blockmatrix 7,414 passed / 7 skipped; lazy off 7,286 / 62; atlas 48; ruff, stub,
  mkdocs clean. Sanitizers: 8071db0 green.
- **CI on 5280d02 (the comparison refactor): CHECK FIRST.** It was still running at the end
  of the session: the Windows job is the only MSVC compile of the new `CompareKernels.hpp`
  (function templates and row-function pointers; no code in nested generic lambdas was
  added), `wheels.yml` ran too, and the sanitizer run on it is the one R1's Correct box needs.
- **Item 3 (build):** the comparison units are done on GCC (18 -> 3 units, ~1,160 -> 153
  CPU-seconds, stripped core 113 -> 69 MB). Open: the MSVC numbers (clean build CPU-seconds,
  DLL size) on the Windows machine, then the maintainer reads R1's Build box.
- **Item 6 (speed gate):** Windows passes. **Linux: medians pass, 74 cells below 0.5x**
  (`review/atlas/TIMING.md`; ~70 real). Cause for most: AVX-512 on NumPy's side at n = 1024
  (LOG.md, session 16). **Waiting for the maintainer:** an exception for this CPU class, or
  AVX-512 copies of the kernels concerned. Do not start either before the answer.
- **Workloads:** Windows 42 rows, none below NumPy. Linux 42 rows, 38 ahead; the complex128
  full spectrum at parity (0.85-1.02x, same LAPACK), `iD @ v` at n = 1000 0.4-0.7x
  (BENCHMARKS.md). Whether that meets R1's box is the maintainer's reading.
- **Docs:** the sampled audit (LOG.md, "Documentation audit": 57 wrong or stale claims of 396
  in 25 pages) is the work list of R1.md item 7. Fixed in session 16, each claim checked
  against the engine first: the Matrix Guide (11), Vector Guide (7) and Linear Algebra
  Operations (5); the other 34 listed claims and parts (a), (c)-(f) are open. Left behind by
  session 15: Compute Architecture (the lane kernels), Memory and Data (kernel scratch buffers
  from the pool). Session 16 left nothing behind (Build System.md and CLAUDE.md describe the
  comparison units as they are).
- R1 boxes checked: Out of core, Readable code, Installs. Open: Correct (a green sanitizer
  run on 5280d02 or later), Fast tier (the Linux decision), Workloads (the Linux reading),
  Build (the MSVC numbers), Honest docs.

## 7. Next, in order (R1.md §6)
1. **CI, wheels and the sanitizer run of 5280d02 and later** (`gh run list`). Red comes first;
   a Windows compile error in `CompareKernels.hpp` is fixed before anything else.
2. **The maintainer's two answers** (section 8), and what follows from them.
3. **Item 7, the docs truth pass:** the largest piece left, about one session, on either
   machine; R1.md item 7 has its six parts in order ((a) the pages agents read first, (b) the
   57 listed claims (23 done), (c) the unsampled pages, (d) what the internals pages do not describe,
   (e) README / BENCHMARKS re-measured: "Current numbers" is a 2026-11-27 Linux table, (f)
   the release lines).
4. **On the Windows machine, when a session is there:** a clean MSVC build timed (CPU-seconds,
   DLL size) for the Build box; the gates.
5. **Item 8:** the release decision is the maintainer's.

## 8. Decisions to act on, and open leads
- **Asked of the maintainer, session 16, unanswered:** (1) the Linux speed cells: accept an
  exception for AVX-512 CPUs (the Windows table stays the gate), or write AVX-512 copies of
  the kernels (packed matrix-vector products, the int8 / bool row loops, `norm`; one to two
  sessions, and the packed real kernels' limit is not understood yet); (2) whether the
  Linux workload table (parity on the complex128 spectrum, one row below at n = 1000) meets
  the Workloads box.
- **Maintainer, 2026-12-04** (R1.md §8): R1 before further speed work; fused multiply-add
  allowed; the gate times with the value-range memory on; `diagonal` as a view after R1; the
  docs step widened.
- **Leads, not R1** (LOG.md): the packed matrix-vector kernel does not gain from FMA or
  512-bit vectors for real dtypes (complex64 20-35%; patch not kept, described in LOG.md) and
  scales 1.5x on 4 threads at n = 1024; Windows cells nearest the floor (int8 antisymmetric
  `eq` / `lt` 0.55-0.61, int64 `max` / `min` of packed classes 0.60-0.62); the per-call cost
  (~2 us); products of the symmetric family; NumPy 2.5 raises for SVD / matrix_rank / pinv /
  norm(2) of a matrix with an inf: follow it.
