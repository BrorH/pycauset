# NEXT: start here (handoff; rewritten in session 13)

This file is the current state only. **Rewrite it at the end of each session (keep it under
~120 lines); never append history to it.** History goes in LOG.md, decisions in R1.md §8.
The long handoff of sessions 10-12 (every lead with its numbers) is in git:
`git show 4f3b2140:review/NEXT.md`. Read it only for an item you pick up.

## 1. Read, in this order
1. `CLAUDE.md`: build, test, the rules that are easy to break, the Windows rules.
2. **`review/R1.md`: what R1 is, the definition of done, the work queue.** It wins over
   everything else in `review/`.
3. This file.
4. For the item you pick up only: `documentation/project/protocols/Adding Operations.md` /
   `Adding Types.md`, `documentation/internals/Architecture.md`, the item's PLAN / FINDINGS /
   areas entry.
Reference, not reading: PLAN.md (phase detail, closed phases), FINDINGS.md (bug log), LOG.md
(history), `areas/` (closed area reviews), `atlas/` (generated reports).

## 2. Branch and pushing
Work on `main`, commit and push to `main`; no pull requests unless the maintainer asks. CI runs
Linux / macOS / Windows and the sanitizers on every push (the ASan job takes ~75 min). No PyPI
uploads (R1.md).

## 3. Machines
- **Maintainer's Windows machine** (sessions 11, 13): i9-10850K (10 cores / 20 threads, AVX2,
  no AVX-512), 32 GB, C: SSD 930 GB, F: 3.7 TB. MSVC 19.44 (VS 2022 Build Tools), Ninja, Python
  3.12, NumPy 2.4. Build: CLAUDE.md (vcvars64, `build\win_msvc`, copy `_pycauset.pyd` and
  `pycauset_core.dll` into `python\pycauset\`). Clean build 4.1 min wall. Old binaries that
  were in `python\pycauset\` (CUDA, MinGW, an old OpenBLAS) are parked in
  `build\stale_package_binaries\`: never copy them back. The copy fails while any Python
  process has the package loaded (a running benchmark): check the DLL times in
  `python\pycauset\` against `build\win_msvc\` before measuring (session 13 benchmarked a
  4-hour-old engine and chased a slowdown that was not in the code).
- **Linux cloud VM** (sessions 1-12): 4 cores, noisy timings; `tools/build.sh`. Setup without
  GitHub downloads: `git show 4f3b2140:review/NEXT.md`, section 3.

## 4. Gates (before every commit)
```
PYTHONPATH=python python -m pytest tests/engine tests/blockmatrix -q -p no:cacheprovider
PYCAUSET_LAZY=0 PYTHONPATH=python python -m pytest tests/engine tests/blockmatrix -q -p no:cacheprovider
PYTHONPATH=python python -m pytest tests/atlas -q -p no:cacheprovider
ruff check python tests benchmarks tools
PYTHONPATH=python python tools/gen_stub.py --check
NO_MKDOCS_2_WARNING=1 mkdocs build --strict      # never -q
```
Counts: see §6. A drop is a failure to
explain.

## 5. Working rules (learned the hard way)
- One build at a time; don't time anything while a build or test run is going. Import
  pycauset before NumPy when timing; `pc._native._set_derived_cache(False)` to time work, not
  cached answers.
- GCC accepts code MSVC and Clang reject: a type fixed by the enclosing template inside a
  generic lambda is checked even in a discarded `if constexpr`. Use a function template.
- Windows: `pycauset::int128`, never `__int128`; no process-wide state in inline header
  functions; DLL data needs `PYCAUSET_CORE_DATA`; no identifiers `small` / `near` / `far`.
- Keep each translation unit under ~2.5 GB of compiler memory (Build System.md).
- Every fix: a regression test in `tests/engine/test_regressions.py`. Docs change in the same
  commit as the code they describe.
- **New code comments say what the code does and why, never which session or review item
  produced it** (that is git's job). Commit messages name the item.
- No silent fallbacks, no NumPy behind a PyCauset call, one code path per operation, one
  templated kernel per family (CLAUDE.md). `pc._debug_last_kernel_trace()` shows the kernel.
- Feature freeze (R1.md): if a task grows into a feature, stop and write it under R1.md §7.

## 6. State (session 13, 2026-12-03)
- `main` = 4f3b2140 plus session 13's plan commit. CI on 4f3b2140: CI, sanitizers and docs all
  green (Linux / macOS / Windows).
- Windows MSVC build of that commit: 4,604 CPU-seconds, core DLL 105 MB + extension 12 MB.
  Heaviest units (85-115 s each): ScalarKernels* (per result dtype), Compare*Scalar*,
  CpuElementwise*, ViewRead*: the per-dtype x structure x view instantiations the two tiers
  are meant to cut.
- Gates on Windows (all green): engine + blockmatrix 7,204 passed / 7 skipped (2.7 min);
  lazy off 7,150 / 61 skipped; atlas 48; ruff, stub check, strict mkdocs clean. Run ruff on
  tracked files: this checkout has ~47 old untracked `benchmarks/benchmark_*.py` scripts (the
  maintainer's) that fail it.
- Last full timing (Linux, TIMING.md): 3,169 of 14,321 cells below 0.9x NumPy, median 1.79x;
  causal-set cells 57 of 198 below, median 1.18x. Not yet split by tier.

## 7. Next: R1.md queue item 4 (out of core)
The tiers are paused after four families (R1.md item 3 has the numbers and the comparison-unit
lead). Item 4: measure R1.md §4's table on this machine (32 GB RAM; C: SSD with ~330 GB free;
F: 3.7 TB, probably a hard disk: check before using it), fix what breaks, write the script that
demonstrates it, rewrite the README claim to what was measured.

## 8. Open leads that matter for R1 (numbers in the old NEXT §6)
- Mixed-dtype dense element-wise (int8 + int16; int8 + int8 widened to int16 by value bounds):
  5-10x NumPy's time. The atlas does not time mixed dtypes: add them to `benchmarks/causal.py`
  where they occur (counts of different widths).
- `diagonal` is a copy (median 0.43-0.50x) against NumPy's O(1) view.
- Packed int8 / int16 results carry ~0.1 ms fixed cost at n = 1024 (zeroing a pooled block).
- NumPy 2.5 raises for SVD / matrix_rank / pinv / norm(2) of a matrix with an inf (2.4 gave
  nan). NumPy is the oracle: follow the newest NumPy (raise) and pin the test to it.
- Small build items from an outside review (session 13): a plain CMake configure accepts
  pybind11 3.x, which does not compile (pin it in CMakeLists as pyproject does); Eigen is always
  downloaded even when a system copy exists (Spectra checks first); doc-snippet tests fail
  instead of skipping when plotly is missing.
- Watch: one lazy-off suite run hung once in session 11 (never again in six runs); if it
  recurs, rerun with `-o faulthandler_timeout=120` for the stacks.
