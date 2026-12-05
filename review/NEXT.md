# NEXT: start here (written at the end of session 17, 2026-12-05, on the Windows machine)

This file is the current state only. **Rewrite it at the end of each session (keep it under
~120 lines); never append history to it.** History goes in LOG.md, decisions in R1.md §8.
Older handoffs are in git (`git show <commit>:review/NEXT.md`): sessions 10-12 4f3b2140;
session 13 9cedd39 (how to open the n = 10^6 file); session 14 ec51193; session 15's Windows
handoff b9d661d (its open leads on Windows); session 16's handoffs efcb2d9 (VM) and ac3a84e
(to the Windows machine: what changed in the engine in session 16).

## 1. Read, in this order
1. `CLAUDE.md`: build, test, the rules that are easy to break, **the Windows rules**.
2. **`review/R1.md`: what R1 is, the definition of done, the work queue.** It wins over
   everything else in `review/`. §7 is the after-R1 list: do not start anything on it.
3. This file. 4. Only for an item you pick up: the protocols (`Adding Operations.md`,
   `Adding Types.md`), `documentation/internals/Architecture.md`, the item's LOG.md entries
   (session 17 starts at "Session 17 (2026-12-05, Windows)").

## 2. Where R1 stands
**Seven of the eight boxes of R1.md §5 are checked.** Session 17 closed two on the Windows
machine:
- **Build:** a clean VS 2022 build is 1,351 CPU-seconds (81 s wall), the core DLL 19.0 MB,
  the extension 5.3 MB: 29% and 18% of the baseline (4,604 CPU-seconds, 105 MB; aim: half).
  Most of it from one change: `ParallelFor`'s scheduler is compiled once
  (`detail::parallel_for_chunks`, ParallelUtils.cpp) instead of per call site (Build System.md,
  "A parallel loop compiled once").
- **Fast tier:** one full timing run on that engine passes the gate (`TIMING_WIN.md`: no
  operation below the median, no fast-tier cell below the floor; lowest median `diagonal`
  0.97). `benchmarks/parity.py`: `solve general` 2.27x, `det general` 2.56x.
- Workloads on the final engine: 42 rows, none below NumPy, geometric mean 19.7x.

**Open: Honest docs, part (f) only (the release lines), and the release itself (R1.md §6
item 8). Both wait for the maintainer's decision.**

## 3. Next work, in order
1. **CI** (`gh run list`): f5ebce8, the engine change, is green everywhere (Linux, Windows,
   C++ unit tests, sanitizers). Red comes first.
2. **The maintainer's release decision.** With a yes: part (f) of item 7 (CHANGELOG's
   Unreleased section becomes v0.6.1; `pip install pycauset` in Quickstart and Installation
   is true from then) and `documentation/project/protocols/Release Process.md`; the wheels
   workflow builds Linux and Windows wheels (no macOS).
3. **Not measured yet, small:** the GCC build after the `ParallelFor` change (CPU-seconds and
   the stripped core's size on the VM; Build System.md's GCC numbers are from before it), and
   one Linux timing run on it if the maintainer wants the VM's table (`TIMING.md`) to be of
   the released engine: the scheduler makes one indirect call per chunk where it inlined, and
   queues a lighter task; on Windows nothing moved.

## 4. Branch, pushing, the maintainer
Work on `main`, commit and push to `main`; no pull requests unless the maintainer asks.
**Push rarely, in batches.** Before a push, look for a sanitizer run in progress: a push
cancels it. A push that changes only prose (`review/`, `documentation/`, `*.md`) or another
workflow starts no sanitizer run. **Look at CI after every push:** about 6 minutes when few
sources changed; about 35 when a header every unit includes changed. macOS is not supported
in R1. No PyPI uploads until the release. Target: before Christmas 2026. **Keep working
without being told to continue** (maintainer, 2026-12-05): while a run is going, do what does
not disturb it; stop only for a decision that is theirs. At the end of every turn: what was
done, what is next, how the plan looks. Product questions in plain, high-level words.
**R1 first:** once a gate passes, no speed work for its own sake; feature freeze (R1.md §7).

## 5. Gates (before every commit; PowerShell: `$env:PYTHONPATH = "python"` first)
```
python -m pytest tests/engine tests/blockmatrix -q -p no:cacheprovider
$env:PYCAUSET_LAZY = "0"; python -m pytest tests/engine -q -p no:cacheprovider; Remove-Item Env:PYCAUSET_LAZY
python -m pytest tests/atlas -q -p no:cacheprovider
ruff check python tests benchmarks tools
python tools/gen_stub.py --check
$env:NO_MKDOCS_2_WARNING = "1"; mkdocs build --strict      # never -q
```
Windows, last run: 7,438 passed / 13 skipped; lazy off 7,310 / 68; atlas 48.
**Ruff on the Windows machine** reports 206 errors from 48 untracked
`benchmarks/benchmark_*.py` scripts of December 2025 that exist only in that checkout
(removed from git in a326d097); every tracked file passes
(`ruff check python tests tools (git ls-files benchmarks | ? { $_ -like "*.py" })`). The
maintainer decides whether they go.

## 6. The Windows machine, and working rules
- i9-10850K (10 cores / 20 threads, AVX2), 32 GB; MSVC 19.44 + Ninja, Python 3.12; VS 18
  Build Tools too (`build\win_msvc18`). Each compiler's `vcvars64.bat` is under
  `C:\Program Files (x86)\Microsoft Visual Studio\{2022,18}\BuildTools\VC\Auxiliary\Build`.
  Configure with `-DCMAKE_DISABLE_FIND_PACKAGE_Eigen3=TRUE`. `build\win_tests` is configured
  with `-DBUILD_TESTS=ON` (the C++ tests; the OpenBLAS DLL's directory on PATH to run them).
- **The copy of `_pycauset.pyd` / `pycauset_core.dll` fails while any Python process has the
  package loaded: compare the DLL times before measuring.** Unattended: leave a few idle
  minutes between heavy runs and report the load and temperature.
- One build at a time; time nothing while a build or a test run is going. Import pycauset
  before NumPy when timing. Profile or bisect before guessing (`tools/win_sampler.py`).
- `python -m tests.atlas.timing` has no `--help`: any other argument is an operation name,
  and a run with no known operation rewrites `review/atlas/TIMING.md` empty (restore it with
  git). A full run takes 62 minutes; `--tag win` writes `TIMING_WIN.md`.
- Its tables (`TIMING_WIN.md`, the dated Windows tables in BENCHMARKS.md) are this machine's;
  `TIMING.md` and BENCHMARKS.md's "Current numbers" are the VM's.
- Every fix: a regression test in `tests/engine/test_regressions.py` and its docs in the same
  commit; comments say what and why, never which session. A test that changes a process-wide
  setting restores it; one that asserts a wall-clock bound carries `@pytest.mark.timed`.
- Log what was done and found in LOG.md; a handover names every page left behind the code.
  Session 17 left none: Build System.md, R1.md, BENCHMARKS.md and CHANGELOG.md carry its change.

## 7. Decisions in force, and leads that are not R1
- **Maintainer, 2026-12-05:** the Linux workload table meets the Workloads box; macOS support
  ends for R1; keep iterating without being asked.
- **Maintainer, 2026-12-04** (R1.md §8): R1 before further speed work; fused multiply-add
  allowed; the gate times with the value-range memory on; `diagonal` as a view after R1; the
  AVX-512 cells on Linux accepted; push rarely, no sanitizer run for prose.
- **Leads, not R1** (LOG.md; b9d661d's section 8 for the older Windows ones):
  - Build: the core exports every symbol (`WINDOWS_EXPORT_ALL_SYMBOLS`: 27,700 exports, 5.6
    of the 19 MB are their names), and the extension and the C++ tests import 170 of them.
    Measured: the same objects linked with only those 170 exported give a 12.1 MB library
    (the linker drops what nothing reaches). Needs an explicit export list (a macro on the
    public functions and classes, or a generated .def); the bindings are 212 of the 1,351
    CPU-seconds; CpuIterative.cpp 56 s for 13 kB of source (Eigen / Spectra); the
    element-wise units as three. Look for other type-erased wrappers built from template
    arguments the way this one was found (Build System.md).
  - Speed: Windows cells nearest the floor; the Windows per-call cost (~2 us); the Hermitian
    classes become dense in `.astype(complex)` and in `.copy()` of a view; float32 `dot` runs
    `sgemv`; the atlas times LU on matrices that never exchange rows; complex128 LU at
    n = 384 on 4 cores is 1.5x OpenBLAS's `zgetrf`; `save` 0.85x NumPy's in parity.py (the
    atomic write); NumPy 2.5 raises for SVD / matrix_rank / pinv / norm(2) of a matrix with
    an inf: follow it.
  - The timing tool takes `--help` as an operation and overwrites TIMING.md (section 6).
