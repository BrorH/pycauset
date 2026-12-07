# NEXT: start here (written 2026-12-07 morning, for today's Windows session)

This file is the current state only. **Rewrite it at the end of each session (keep it under
~160 lines); never append history to it.** History goes in LOG.md, decisions in R1.md §8.
Older handoffs are in git (`git show <commit>:review/NEXT.md`): session 19's is f6719d7 (main).

## 0. Takeover in one paragraph
Session 20 ran overnight on a Linux cloud VM, without the Windows machine. Its 37 commits are on
the branch **`claude/cool-franklin-vghdt0`**, not on main; **no CI has run on them and no MSVC
has compiled them.** Main has not moved since they branched (d632804), so they come in as a
fast-forward. Your first job is to bring them to main and make them build and pass on Windows;
then measure the block eigensolver on the 10^6 file (R1.md §8 deadline: **Thursday 2026-12-10
evening**); then 247 on Windows. Everything passes on Linux (gates in §7, a `-Werror` build,
ctest). The Linux session scanned the night's C++ for the CLAUDE.md Windows rules: no
`__int128`, no lambda nested in a generic lambda, BlasGuard's fork code behind `#ifndef _WIN32`;
it renamed two locals called `small` (a Windows SDK macro) in Reductions.cpp. It could not compile with MSVC.

## 1. Read, in this order
1. `CLAUDE.md`. 2. **`review/R1.md`** (§8 decisions win over everything in `review/`). 3. This
file. 4. **`review/VERIFY.md`**: 247 findings with their state. 5. LOG.md, "Session 20".
6. `review/features/BLOCK_EIGENSOLVER.md` (the new solver; §6-7 are yours to complete).

## 2. Where R1 stands
- **Deadline 2026-12-24.** From 12-18 only wrong results and crashes in core cells are fixed;
  last code changes 12-21. **R1 ships when two testing rounds in a row find no wrong result in
  a core cell.** The count starts at round 18 (paused for Windows: §3 item 5).
- **Block eigensolver built** (R1.md §8): `eigvals_arnoldi` of symmetric and antisymmetric input
  is block Krylov-Schur (CpuIterative.cpp); every value checked with a fresh product
  (RuntimeError on failure); the lazy closures k (C +- C^T) multiply 8 vectors a pass
  (`bit_rows_pass` with a width, CpuSolverMatvec.cpp `bit_rows_tile<W>`; bit for bit 8 single
  products). VM, n = 600,000 out of core: top 10 in 14 passes / 689 s against 31 products
  (~1,160 s). In RAM level with Arnoldi (accepted: §5). Spectra stays for non-symmetric input.
- **247 fixed on Linux / macOS** (temp files unlinked once mapped); **220 fixed on Linux**
  (BlasGuard.cpp: fork and exit wait for BLAS calls in flight; a no-op on Windows).
- **Speed 59-62 fixed**: 59 OpenBLAS never above the physical cores (qr n = 1500, 16 threads:
  6.6 s -> 0.17 s; confirm on the 10-core machine with 19-20 threads); 60 integer matmul past
  2^53 by split dgemms (int64 n = 1537: 52 s -> 0.27 s); 61 diagonal x any class scales rows /
  columns (470 -> 27 ms); 62 slices one strided copy (340 -> 23 ms).
- **Also fixed** (each with its regression test; VERIFY rows say how): 22 (rest) / 201, 58, 63,
  83, 89, 90, 91, 96, 103, 107, 128, 168, 185, 189, 190, 191, 218, 225, 233, 234, 243, 244;
  117 / 151 / 224 / 56 by docs. Atlas: no wrong cell (Linux).
- **R1 9(c) on Linux**: 58 deliberate one-line defects, each built and run against the suite:
  13 holes, each closed with a test that fails with the defect; a dead branch removed; 3
  equivalent (LOG.md). Queued, not run: §3 item 4.

## 3. Today, on Windows, in order
1. **Bring session 20 to main.** Ask the maintainer once: fast-forward, or a pull request they
   read first. Then `git fetch origin claude/cool-franklin-vghdt0` and
   `git merge --ff-only FETCH_HEAD`. Build with VS 2022 (§4; copy the .pyd) and compile with
   VS 18 into build/win_msvc18. Most likely to break on MSVC, biggest first: CpuIterative.cpp
   (Eigen block code), CpuSolverMatvec.cpp (`bit_rows_tile<W>`, `std::popcount`),
   LinearAlgebra.cpp (`diag_dense_*`), CpuMatmul.cpp (split dgemms, `pycauset::int128`),
   Reductions.cpp, ScalarKernels.hpp (complex diagonal sources), the bindings' element
   conversion. Fix on main what breaks; then the gates (§7, with `test_explicit_reads.py`),
   push, and watch CI (Windows, sanitizers) until green.
2. **The block eigensolver at n = 10^6** (explicit reads): top 10 with
   `pc._native._set_eigen_block_width(8)`, then `(4)`, against today's 31 products (623-801 s
   in earlier runs; `benchmarks/out_of_core.py`). Time one 8-wide pass
   (`pc._native._matrix_block_multiply(D, x)`, x of shape (n, 8)) against `D @ v`. MSVC leaves
   the w-wide loop in SSE2: if an 8-wide pass costs more than ~1.5 single passes, write it over
   AVX lanes chosen at run time, as `fused_lanes` in CpuSolverMatvec.cpp. Record the numbers in
   BLOCK_EIGENSOLVER.md §6-7 and set the default width from them. Report the NVMe temperature.
3. **247 on Windows**: after mapping, `SetFileInformationByHandle(FileDispositionInfoEx,
   FILE_DISPOSITION_FLAG_DELETE | FILE_DISPOSITION_FLAG_POSIX_SEMANTICS)` (both opens already
   share delete); un-skip `test_a_killed_process_leaves_no_temporary_file` (TerminateProcess).
4. **R1 9(c), queued defects** (one at a time: apply, build, run the suite and the atlas,
   restore with `git checkout`; a defect that passes is a hole: a test that fails with it):
   Decompositions.cpp `inverse_compute`: the identity's zero check `if (s == ...) return
   singular();` removed; the diagonal's `if (d[i] == ...)` skipped at i = 0;
   `is_exactly_symmetric`'s inner loop from `j = i + 2`; `is_exactly_antisymmetric`'s diagonal
   check removed. ScalarKernels.hpp: `(structural && nonfinite && dense_out) ? false` never
   true. By ctest: MemoryGovernor.cpp `read_cgroup_memory` choosing the loosest level (`<` to
   `>`), and v1's `"total_inactive_file"` read as `"inactive_file"`. Each cgroup test has only
   one limited level, so expect these two to pass (holes). **Windows-only, yours alone**:
   RangeReader.cpp `get`'s prefetch match without `pending_len_ == len`, its resident test
   `pos + len <= r_.resident` as `pos <= r_.resident`, and the >64 MB step loop's `lead`
   (judge: `test_explicit_reads.py`, with `PYCAUSET_LONG=1` for the 10^6 test).
5. Round 18's resume (medium and scale testers), then round 19.
6. Every open VERIFY row waits on a maintainer answer (§5); no speed item is open.

## 4. Windows notes
Build: `vcvars64.bat` (VS 2022 BuildTools) then `cmake -S . -B build/win_msvc -G Ninja
-DCMAKE_BUILD_TYPE=Release`, `cmake --build build/win_msvc`, copy the .pyd / .dll into
python/pycauset (one module: no core DLL any more). VS 18: the same into build/win_msvc18
(compile only). Known: the flaky element-access timing test, inv's slowdown under the
reserve. Python's `open()` does not share delete on Windows: a file a save may replace is read with `fs.open_for_read`.
- **Processes started from the Claude app that write to %LOCALAPPDATA%** land in the app's
  redirected folder (`...\Packages\Claude_pzs8sxrjxfjjc\LocalCache\Local`): a 58.2 GB
  `pycauset_exp\c1e6.bits` from 12-03 is there, not deleted (the maintainer's call). Put scale
  runs' files under a directory you name, and delete them when the run ends.
- **Temperatures**: LibreHardwareMonitor (CPU, NVMe); report the NVMe temperature with scale runs.
- Explicit reads: `_set_explicit_reads(mode, min_bytes)` (0 off, 1 auto, 2 always),
  `_explicit_reads_issued()`; `benchmarks/disk_read_probe.py` measures the drive alone.

## 5. Questions for the maintainer
- **Session 20's branch**: fast-forward main directly, or a pull request to read first?
- **The block solver in RAM** is level with Arnoldi, not faster (n = 100,000: 9.7 s against
  8.5 s on the VM); it is for files. Accepted in BLOCK_EIGENSOLVER.md §7: fine for R1?
- **94**, **77**: see their rows. The 58 GB leftover file (§4).
- **The zero signs** of 94 / 132 / 118 / 179 / 219: see their rows.
- **201's sum digits**: float sums add in the engine's order (a view sums its stored values and
  scales once), so they differ from NumPy's in the last digits; documented (Differences from
  NumPy). Accept?
- **58 (done, reversible)**: a non-negative integer result past int64 is uint64 now (int64
  [5, 7] + 2**63; it raised), as Value Bounds.md says. Side effect: an int64 result whose range
  *estimate* passes 2^63 is uint64 though its values fit int64 (matrix_power). Keep?
- Decided earlier: R1.md §8 (226, 228, Ctrl-C after R1, explicit reads in R1).

## 6. Branch, pushing, the maintainer
Work on `main`, commit and push to `main`; no pull requests (a cloud session pushes to its
assigned branch instead, and says so). **Push rarely, in batches.**
Before a push, look for a sanitizer run in progress: a push cancels it. A prose-only push
starts no sanitizer run. Look at CI after every push (~6 min; ~35 when a header every unit
includes changed; Wheels ~12 min, only when the build files change). No PyPI uploads until the
release. **Keep working without being told to continue**; stop only for a decision that is the
maintainer's. At the end of a turn: what was done, what is next, how the plan looks, in plain
words; product questions high level; say plainly when the maintainer is wrong. **Never open a
plot or browser window** (figures go to files; tell agents the same, and give their snapshots
the sitecustomize block). **Absolute time is what counts** for speed (microseconds and
milliseconds on small inputs do not matter; seconds do), except per-element access and
iteration, which must be fast because people loop.

## 7. Gates (before every commit)
```
PYTHONPATH=python python -m pytest tests/engine tests/blockmatrix -q -p no:cacheprovider
PYCAUSET_LAZY=0 PYTHONPATH=python python -m pytest tests/engine -q -p no:cacheprovider
PYTHONPATH=python python -m pytest tests/atlas -q -p no:cacheprovider
ruff check python tests benchmarks tools
PYTHONPATH=python python tools/gen_stub.py --check
NO_MKDOCS_2_WARNING=1 mkdocs build --strict      # never -q
```
`tests/engine/test_explicit_reads.py` is Windows-only (17 tests; its n = 10^6 one behind
`PYCAUSET_LONG`). Run the gates with `run_in_background`, never `( ... &)`; never build while
they run. After a binding change: `tools/gen_stub.py`; after a docstring change:
`tools/gen_api_docs.py`.

## 8. Working rules
- **Side work, standing (maintainer, 2026-12-06):** while a run is going and resources are
  spare, find where compile time, compile RAM and library size come from and cut them. Own R1
  work first; never push the machine for it. Results in LOG.md ("Compile cost"). Linux / GCC
  (session 20): 987 CPU-s, peak 1.75 GB (CpuIterative); the weight is the view readers and
  comparisons (Conversions, ViewRead*, CompareScalar*: a fifth), the binding headers ~5%.
- Every fix: a regression test in `tests/engine/test_regressions.py` (it must fail before the
  fix: check it) and its docs in the same commit; comments say what and why, never which
  session. A test that changes a process-wide setting restores it; one that asserts a
  wall-clock bound carries `@pytest.mark.timed`.
- No finding is explained away: fixed, deferred (niche cell, listed) or accepted by the
  maintainer. A finding that was the tester's (or your) mistake is withdrawn in VERIFY.md
  with the evidence (entry 26 is the example).
- Profile or bisect before guessing. Log what was done and found in LOG.md.
- The Windows machine's tables (`TIMING_WIN.md`, the dated Windows tables in BENCHMARKS.md)
  are its own; the VM's are `TIMING.md` and "Current numbers".

## 9. Leads that are not R1 (details in LOG.md, R1.md §7-8)
Block products for other classes; explicit reads on Linux; fast save; Ctrl-C with resume; 228;
the skew-symmetric solver; AVX-512; `diagonal` as a view; the R2 poset builder; BlockMatrix.
