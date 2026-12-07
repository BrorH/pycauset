# NEXT: start here (written 2026-12-07 evening, Windows session 21)

This file is the current state only. **Rewrite it at the end of each session (keep it under
~160 lines); never append history to it.** History goes in LOG.md, decisions in R1.md §8.
Older handoffs are in git (`git show <commit>:review/NEXT.md`): session 20's is fe55bba.

## 0. Takeover in one paragraph
Session 20 (Linux VM, overnight) built the block eigensolver on branch
`claude/cool-franklin-vghdt0`; session 21 (Windows, today) fast-forwarded it into local main,
built it with VS 2022 and VS 18 (no change needed), passed every gate on Windows, fixed 247 on
Windows, and made the block solver fast there: AVX lanes for the w-wide rows, one wave of
scatter buffers where memory allows, **default block width 4** (was 8). n = 10^6 top 10:
see §2. Then 9(c) batch 12 and **round 19** (two focused docs-only testers): one wrong result in
a core cell (the block solver below 1e-158), fixed with ten more of the solver's findings and
two of the storage tester's (VERIFY 248-262). **Not pushed yet**: the maintainer decides fast-forward or pull request (§5); CI has
never run on any of it (Windows, sanitizers, Linux GCC's AVX2 copy: compiled locally with
MinGW g++ only).

## 1. Read, in this order
1. `CLAUDE.md`. 2. **`review/R1.md`** (§8 decisions win over everything in `review/`). 3. This
file. 4. **`review/VERIFY.md`**. 5. LOG.md, "Session 21". 6. `review/features/BLOCK_EIGENSOLVER.md`
(§6 has the Windows numbers, §7 the go / no-go).

## 2. Where R1 stands
- **Deadline 2026-12-24.** From 12-18 only wrong results and crashes in core cells are fixed;
  last code changes 12-21. **R1 ships when two testing rounds in a row find no wrong result in
  a core cell.** Round 19 (focused, 2026-12-07) found one (VERIFY 248, fixed): the count of
  clean rounds is 0 of 2, starting with the next full round.
- **Block eigensolver (R1.md §8, due Thursday 12-10 evening)**: built, bit-identical block
  products (checked at n = 10^6 out of core), every value checked by a fresh product. Windows,
  n = 10^6 (62.5 GB, explicit reads): single pass 18-19 s, 4-wide 19 s, 8-wide 28 s (one wave).
  Top 10: width 4 **344 s** (15 passes + a 16-wide check, round 19's fixes; 380 s before), width 8 ~430 s projected (13 passes + check; 496 s
  measured with three waves a pass), Spectra's Arnoldi 623 s (31 products). In RAM width 4 is
  level with or faster than Arnoldi (n = 200,000: 12.5 s vs 15.3 s).
- **247 fixed on Windows** (POSIX-semantics delete, now right after creation, VERIFY 259): a
  killed n = 10^6 run freed its 62.5 GB at once, the directory empty while it ran.
- **Compile cost**: CpuIterative.cpp (79 s, the MSVC build's critical path) split; the block
  solver is CpuBlockKrylov.cpp.
- Session 20's fixes (59-62 speed, 22/201, 58, 63, 83, 89-91, 96, 103, 107, 128, 168, 185,
  189-191, 218, 220 (Linux), 225, 233, 234, 243, 244; R1 9(c) 58 defects, 13 holes closed) pass
  on Windows too.

## 3. Next, in order
1. **CI**: everything is pushed (the maintainer: push to main without asking). Linux, Windows and
   the sanitizers were red on the first push of sessions 20-21 and are fixed (LOG.md "CI, round
   2-4"); confirm the run on the newest commit is green. CI runs `-m "not timed"`: the speed
   bounds are the local gates' job.
2. **The slow passes of one 10^6 run** (58-59 s instead of 19, session 21) are not explained:
   two later runs with LibreHardwareMonitor logging had every pass at 19 s with the NVMe at
   78-79 C. Watch the temperature on disk-heavy runs (scratchpad `temps.ps1`).
3. **R1 9(c)**: left for a Linux session (ctest): MemoryGovernor.cpp `read_cgroup_memory`
   choosing the loosest level, v1's `"total_inactive_file"` read as `"inactive_file"`.
4. **Round 20's open rows** (VERIFY 263-281; round 20 found wrong values in core cells, so the
   count of clean rounds is still 0 of 2): wrong values 264 (scaled Hermitian with -inf, by
   route), 266 (scaled float32 identity in a double product: the matrix-vector entries' identity
   rule uses the unrounded factor), 272 (`v.T` to `norm` and the decompositions); then 267, 268,
   269-271 (docs), 273, 275 (the closure times a complex n x 2 matrix), 276 (`matrix_power` of
   bool: uint64 and its message), 277, 279, 280. Then round 21 (the same three testers, new
   seeds, plus an out-of-core one).
5. Every open VERIFY row waits on a maintainer answer (§5).

## 4. Windows notes
Build: `vcvars64.bat` (VS 2022 BuildTools) then `cmake -S . -B build/win_msvc -G Ninja
-DCMAKE_BUILD_TYPE=Release`, `cmake --build build/win_msvc`, copy `_pycauset.pyd` into
python/pycauset. VS 18: the same into build/win_msvc18 (compile only). A GCC check of a kernel
file: MinGW g++ (WinGet WinLibs) on PATH, `g++ -std=c++20 -O3 -c -Iinclude -isystem
build/win_msvc/_deps/eigen3-src -isystem build/win_msvc/_deps/spectra-src/include <file>`.
- ruff: the maintainer's tree has ~48 untracked old `benchmarks/*.py` that fail it; check the
  tracked files (`ruff check $(git ls-files python tests benchmarks tools | ... *.py)`).
- `tools/pytest_shards.py` exits 1 when no `timed` test is selected (the atlas): read the counts.
- Scale runs: files under a directory you name (`C:\pc_scratch\...`; the app's sandbox refuses
  to delete `C:\pc_scratch` itself: leave the empty folder). Leave the drive ~15 min between
  disk-heavy runs.
- **Temperatures**: LibreHardwareMonitor (elevated: the maintainer starts it); the
  scratchpad's `temps.ps1` reads its CSV. `Get-StorageReliabilityCounter` needs admin.
- Explicit reads: `_set_explicit_reads(mode, min_bytes)`, `_explicit_reads_issued()`.

## 5. Questions for the maintainer
- **Block width 4 as the default** (was 8): measured here, 10 cores + NVMe; on the 4-core VM
  width 8 won (689 vs 801 s, before the AVX lanes and the one-wave budget). One fixed width for
  every machine (results must not depend on the machine). Fine?
- **The block solver in RAM**: level with Arnoldi or faster at width 4. Fine for R1?
- **94**, **77**, the zero signs of 94 / 132 / 118 / 179 / 219, **201**'s sum digits, **58**'s
  uint64 side effect: see their VERIFY rows and session 20's NEXT (fe55bba §5).
- Progress output: a solve prints one progress bar per pass (Arnoldi did too); one bar for the
  whole call needs nested progress scopes. After R1?
- **261, `del` of a large written temporary on Windows** (7-12 s for 12.8 GB: Windows writes a
  deleted file's modified pages when its mapping closes; no API discards them): close such
  mappings on a background thread now (`del` returns at once, the write continues), or after
  R1 with the docs as they are now?

## 6. Branch, pushing, the maintainer
Work on `main`, commit and push to `main`; no pull requests unless the maintainer asks.
**Push rarely, in batches.** Before a push, look for a sanitizer run in progress: a push
cancels it. Look at CI after every push (~6 min; ~35 when a header every unit includes
changed; Wheels ~12 min, only when the build files change: this batch changes CMakeLists.txt).
No PyPI uploads until the release. **Keep working without being told to continue**; stop only
for a decision that is the maintainer's. At the end of a turn: done, next, plan health, in
plain words; say plainly when the maintainer is wrong. **Never open a plot or browser window.**
**Absolute time is what counts** for speed, except per-element access and iteration.

## 7. Gates (before every commit)
```
PYTHONPATH=python python tools/pytest_shards.py 4 tests/engine tests/blockmatrix -q -p no:cacheprovider
PYCAUSET_LAZY=0 PYTHONPATH=python python tools/pytest_shards.py 4 tests/engine -q -p no:cacheprovider
PYTHONPATH=python python tools/pytest_shards.py 4 tests/atlas -q -p no:cacheprovider
ruff check <tracked python files>
PYTHONPATH=python python tools/gen_stub.py --check
NO_MKDOCS_2_WARNING=1 mkdocs build --strict      # never -q
```
`tests/engine/test_explicit_reads.py` is Windows-only (its n = 10^6 test behind
`PYCAUSET_LONG`). Run the gates in the background; never build while they run. After a binding
change: `tools/gen_stub.py`; after a docstring change: `tools/gen_api_docs.py`.

## 8. Working rules
- **Side work, standing (maintainer, 2026-12-06):** while a run is going and resources are
  spare, cut compile time, compile RAM and library size. Own R1 work first. MSVC now: ~1,400
  CPU-s; longest units Conversions 43 s, LinearAlgebra, bind_matrix, bind_vector,
  CompareScalar ~39-40 s each (LOG.md "Compile cost").
- Every fix: a regression test that fails before the fix, its docs in the same commit;
  comments say what and why, never which session. A test that changes a process-wide setting
  restores it; one asserting a wall-clock bound carries `@pytest.mark.timed`.
- No finding is explained away: fixed, deferred (listed) or accepted by the maintainer.
- Profile or bisect before guessing. Log what was done and found in LOG.md.
- The Windows machine's tables are its own; the VM's are `TIMING.md` and "Current numbers".

## 9. Leads that are not R1 (details in LOG.md, R1.md §7-8)
Block products for other classes; explicit reads on Linux; fast save; Ctrl-C with resume; 228;
the skew-symmetric solver; AVX-512; `diagonal` as a view; the R2 poset builder; BlockMatrix;
one progress bar per long call.
