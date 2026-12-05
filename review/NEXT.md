# NEXT: start here (handoff; written at the end of session 16's night, 2026-12-05, Linux cloud VM)

This file is the current state only. **Rewrite it at the end of each session (keep it under
~120 lines); never append history to it.** History goes in LOG.md, decisions in R1.md §8.
Older handoffs are in git (`git show <commit>:review/NEXT.md`): sessions 10-12 4f3b2140;
session 13 9cedd39 (how to open the n = 10^6 file); session 14 ec51193; session 15's Windows
machine notes b9d661d; session 15's handover for the VM 8071db0; session 16's evening eae6a49.

## 1. Read, in this order
1. `CLAUDE.md`: build, test, the rules that are easy to break, the Windows rules.
2. **`review/R1.md`: what R1 is, the definition of done, the work queue.** It wins over
   everything else in `review/`. §7 is the after-R1 list: do not start anything on it.
3. This file. 4. For the item you pick up only: the protocols (`Adding Operations.md`,
   `Adding Types.md`), `documentation/internals/Architecture.md` (true again since session
   16), the item's LOG.md entries.

## 2. Branch, pushing, the maintainer
Work on `main`, commit and push to `main`; no pull requests unless the maintainer asks.
**Push rarely, in batches** (maintainer, 2026-12-04 night: no stream of small commits; every
engine push costs a sanitizer run). Before a push, look for a sanitizer run in progress
(`gh api repos/brorh/pycauset/actions/runs?per_page=6`): a push cancels it, and a cancelled
run does not store its compiler cache. A push that changes only prose (`review/`,
`documentation/`, `*.md`) starts no sanitizer run. **Look at CI after every push.** macOS is
information only (out of R1). No PyPI uploads until R1 is finished. Target: R1 before
Christmas 2026. At the end of every turn: what was done, what is next, how the plan looks.
Product questions in plain, high-level words. **R1 first:** once a gate passes, no more speed
work for its own sake.

## 3. Machines
- **Linux cloud VM:** 4 cores (Intel Sapphire Rapids: AVX-512, 2 MB of L2 a core), 15 GB,
  timings noisy (re-time a cell with `tests.atlas.cell` before acting on it; no `perf`, gdb
  and valgrind only). Setup: `apt-get update`, then apt `libopenblas-dev liblapacke-dev
  libspectra-dev libgtest-dev libeigen3-dev gfortran`; pip `pybind11==2.12.0`, the pinned
  `scipy-openblas64` (CLAUDE.md), `pytest psutil plotly mypy pybind11-stubgen==3.0.0 ruff`,
  `-r requirements-docs.txt`. CMake's download of pybind11 is refused: configure with
  `-Dpybind11_DIR=$(python -m pybind11 --cmakedir)`. `tools/build.sh all` 12 min from
  scratch; a full timing run 44 min; a timing run of a few operations 5-7 min.
- **Maintainer's Windows machine:** its numbers are `review/atlas/TIMING_WIN.md` and the dated
  Windows tables in BENCHMARKS.md: leave them when working on the VM. **Windows-only code
  cannot be compiled on the VM** (the `#if defined(_MSC_VER)` kernels, MSVC's limits). After a
  push that changes a kernel header, read the Windows CI job (VS 18).

## 4. Gates (before every commit)
```
PYTHONPATH=python python tools/pytest_shards.py 4 -q -p no:cacheprovider   # engine + blockmatrix, 31 s
PYCAUSET_LAZY=0 PYTHONPATH=python python -m pytest tests/engine -q -p no:cacheprovider
PYTHONPATH=python python -m pytest tests/atlas -q -p no:cacheprovider
ruff check python tests benchmarks tools
PYTHONPATH=python python tools/gen_stub.py --check
NO_MKDOCS_2_WARNING=1 mkdocs build --strict      # never -q
```
(`pytest tests/engine tests/blockmatrix` in one process, 61 s, is the same gate.) A test that
asserts a wall-clock bound carries `@pytest.mark.timed` (run alone by the shard script).

## 5. Working rules (learned the hard way)
- One build at a time; time nothing while a build or a test run is going. Import pycauset
  before NumPy when timing. To time work and not the cache: `pc._native._set_derived_cache(False)`
  with `pc._native._keep_value_ranges(True)`, as the harness does.
- Never name a scratch script after a stdlib module. Out-of-core runs: delete the backing
  directory afterwards; never two disk-heavy runs at once.
- Every fix: a regression test in `tests/engine/test_regressions.py`; docs in the same commit;
  comments say what and why, never which session or review item. CLAUDE.md's rules (generic
  lambdas, no silent fallbacks, one kernel per family); feature freeze (R1.md §7).
- Profile or bisect before guessing. A timed copy of a kernel header in a scratch directory
  (session 16: `LuFactor.hpp` with a timer around each phase, linked against the pinned
  OpenBLAS) found in ten minutes what three guesses did not.
- A speed fix found on one machine is checked on the other's table before the cell is called
  closed.
- A handover names every documentation page its session left behind the code (R1.md item 7).

## 6. State
- **Session 16** (`git log 8071db0..`, LOG.md): the VM's gates and timing; the comparison
  units (item 3); the Linux workload table; the docs truth pass, parts (a)-(e); five engine
  fixes the docs reviewers' reading turned up; the LU's row exchanges; the CI time work.
- **CI:** 746358e green on Linux and Windows (the engine changes: the LU's `?laswp`, the
  rectangular identity, the bindings). Its sanitizer run built in 23 minutes (cold, `-g1`,
  three compiles at a time) but its tests ran past 45 minutes: three tests of
  `test_long_runs.py` were about 20 of the 21 test minutes of every sanitizer run (LOG.md);
  they size themselves by the build's speed now. **Read the sanitizer run of the push after
  746358e first:** it is the first complete one on the new job (expected: a few minutes of
  tests) and the one the Correct box (R1.md) needs. If the four test processes fail there
  where one passed, put `python -m pytest -o pythonpath= -q -s -x` back in `asan.yml`.
- **Item 6 (speed gate): passes on the VM** (`review/atlas/TIMING.md`: PASS, 67 cells under
  the AVX-512 exception the maintainer accepted). Passed on Windows in session 15, before the
  comparison units and the LU change: **one full timing run on the Windows machine closes
  the box** (`python -m tests.atlas.timing`, writing TIMING_WIN.md as session 15 did), and
  with it the check of the LU change there: `solve` / `det` / `inv` of general (not
  diagonally dominant) matrices at n = 64-1024 against session 15's numbers
  (`benchmarks/parity.py` has the rows `solve general` and `det general` at N = 1024 now). If `?laswp`
  costs there (ten threads woken for a small exchange), raise `kSmallSwap` in LuFactor.hpp.
- **Item 3 (build):** open only: the MSVC numbers after the comparison units (clean build
  CPU-seconds, DLL size), on the Windows machine; then the maintainer reads the Build box.
- **Workloads:** Windows 42 rows, none below NumPy. Linux 42 rows, 38 ahead; the complex128
  full spectrum at parity, `iD @ v` at n = 1000 0.4-0.7x (BENCHMARKS.md). The maintainer has
  not said yet whether that meets the Workloads box.
- **Docs (item 7):** (a)-(e) done: about 140 statements corrected in 65 pages, each checked
  against the engine; BENCHMARKS.md's "Current numbers" and the Performance Guide's table are
  `benchmarks/parity.py` on the VM, 2026-12-04; a sampled re-check (380 statements) found 8
  wrong, 2%, corrected. Open: (f) the release lines (CHANGELOG "R1 corresponds to v0.6.1", `pip install pycauset`
  in Quickstart and Installation) at the release. No page is known to be behind the code.
- R1 boxes checked: Correct (to be re-read on the next push), Out of core, Readable code,
  Installs. Open: Fast tier (the Windows run), Workloads (the maintainer's reading), Build
  (the MSVC numbers), Honest docs (the release lines).

## 7. Next, in order (R1.md §6)
1. **CI and the sanitizer run of the last push** (section 6). Red comes first.
2. **On the Windows machine, when a session is there:** the gates; a clean MSVC build timed
   (Build box); one full timing run (Fast-tier box, the LU check).
3. **The maintainer's readings:** the Workloads box on the Linux table; then item 8, the
   release decision ((f) of item 7 with it).

## 8. Decisions in force, and open leads
- **Maintainer, 2026-12-04** (R1.md §8): R1 before further speed work; fused multiply-add
  allowed; the gate times with the value-range memory on; `diagonal` as a view after R1; the
  docs step covers all prose; the AVX-512 cells accepted, AVX-512 kernels after R1; push
  rarely, shorten the sanitizer run, none for prose.
- **Asked, unanswered:** whether the Linux workload table meets the Workloads box.
- **Leads, not R1** (LOG.md): the Hermitian classes become dense in `.astype(complex)` and in
  `.copy()` of a view; float32 `dot` runs `sgemv` (last digits differ from NumPy's `sdot`);
  the atlas times LU operations on diagonally dominant matrices, which never exchange rows
  (time a general matrix too); the element-wise units as three (about 900 CPU-seconds of a
  sanitized build; the hottest kernels, needs the Windows table); complex128 LU at n = 384 on
  4 cores takes 1.5x the time of OpenBLAS's threaded `zgetrf` (the engine's LU wins on 10);
  the packed matrix-vector kernel and AVX-512; Windows cells nearest the floor (int8
  antisymmetric `eq` / `lt` 0.55-0.61, int64 `max` / `min` of packed classes 0.60-0.62); the
  per-call cost (~2 us); NumPy 2.5 raises for SVD / matrix_rank / pinv / norm(2) of a matrix
  with an inf: follow it; an empty comment line in CMakeLists.txt (~445, "CPU compute-worker
  contract") to remove with the next CMake change (editing it alone starts the wheels workflow).
