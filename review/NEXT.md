# NEXT: start here (written in session 20, 2026-12-07 night, Linux cloud VM)

This file is the current state only. **Rewrite it at the end of each session (keep it under
~130 lines); never append history to it.** History goes in LOG.md, decisions in R1.md §8.
Older handoffs are in git (`git show <commit>:review/NEXT.md`): session 19's is f6719d7 (main).

## 1. Read, in this order
1. `CLAUDE.md`. 2. **`review/R1.md`** (§8 decisions win over everything in `review/`). 3. This
file. 4. **`review/VERIFY.md`**: 247 findings with their state. 5. LOG.md, "Session 20".
6. review/features/BLOCK_EIGENSOLVER.md (the new solver).

## 2. Where R1 stands
- **Deadline 2026-12-24.** From 12-18 only wrong results and crashes in core cells are fixed;
  last code changes 12-21. **R1 ships when two testing rounds in a row find no wrong result in
  a core cell.** The count starts at round 18 (paused on Windows: §3).
- **Session 20's work is on the branch `claude/cool-franklin-vghdt0`, not on main** (the cloud
  session may push only there). CI runs on main and pull requests only, so **no CI has run on
  it, and Windows has not compiled it**. Linux: every gate in §7 passes, plus a `-Werror`
  build with the C++ tests (ctest) in build/ci. Merge it to main (or open a pull request) first.
- **Block eigensolver built** (R1.md §8, deadline 12-10): `eigvals_arnoldi` of symmetric and
  antisymmetric input is block Krylov-Schur (CpuIterative.cpp), every value checked with a fresh
  product (RuntimeError on failure); the lazy closures k (C +- C^T) from 32,768 rows multiply 8
  vectors per pass (`bit_rows_pass` with a width; bit for bit the single products). Linux VM,
  n = 600,000 out of core: top 10 in 14 passes / 689 s against 31 products (~1,160 s). In RAM
  level with Arnoldi. Spectra's Arnoldi stays for non-symmetric input.
- **247 fixed on Linux / macOS** (temp files unlinked once mapped; Windows planned in VERIFY);
  **220 fixed on Linux** (BlasGuard.cpp: fork and exit wait for BLAS calls in flight).
- **Speed 59-62 fixed**: 59 OpenBLAS never above the physical cores, an explicit count too (qr
  n = 1500 on 16 threads 6.6 s -> 0.17 s; to confirm with 19-20 threads on the 10-core machine);
  60 integer matmul past 2^53 by split dgemms (int64 n = 1537 52 s -> 0.27 s); 61 diagonal x any
  class scales rows / columns (n = 4000 470 -> 27 ms); 62 slices one strided copy (340 -> 23 ms).
- **Also fixed** (each with its regression test; VERIFY rows say how): 22 (rest) / 201, 63, 83,
  90, 107, 128, 168, 185, 189, 190, 191, 218, 225, 233, 234, 243, 244; 117 / 151 / 224 / 56 by
  docs. Complex-infinity one-liners of 191 / 219 deferred (R1.md §8, 24b). Atlas: no wrong cell.
- **R1 9(c) started on Linux**: deliberate one-line defects, each built and run against the
  suite: tonight's kernels (11, 5 holes), older kernels (40, 6 holes and a dead branch: two bit-padding routes
  broke bits @ bits; every bit route now swept); every hole closed with a test (LOG.md). More batches welcome.

## 3. Next, in order
On the Windows machine:
1. **Bring session 20 to main**: merge `claude/cool-franklin-vghdt0` (or a pull request, if the
   maintainer prefers to look first); build with VS 2022 and VS 18 (CpuSolverMatvec.cpp's
   `bit_rows_tile<W>`, CpuIterative.cpp's Eigen code, BlasGuard.cpp's `_WIN32` branch,
   CpuMatmul.cpp's split dgemms (`pycauset::int128`), LinearAlgebra.cpp's `diag_dense_*`,
   ScalarKernels.hpp's complex diagonal sources); the gates; CI on main (Windows, sanitizers).
2. **The block eigensolver at n = 10^6** (explicit reads): top 10 with
   `pc._native._set_eigen_block_width(8)` and `(4)` against today's 31 products (623-801 s): on
   the VM 8 won (689 s against 801 for 4); with 20 threads and 3.4 GB/s the balance may differ.
   Time one 8-wide pass (`pc._native._matrix_block_multiply(D, x)`, x of shape (n, 8)) against
   `D @ v`. MSVC leaves the w-wide loop in SSE2: if the 8-wide pass costs more than ~1.5 single
   passes, write it over AVX lanes like `fused_lanes`. Record in BLOCK_EIGENSOLVER.md §6-7.
3. **247 on Windows**: after mapping, `SetFileInformationByHandle(FileDispositionInfoEx,
   FILE_DISPOSITION_FLAG_DELETE | FILE_DISPOSITION_FLAG_POSIX_SEMANTICS)` (both opens already
   share delete); un-skip `test_a_killed_process_leaves_no_temporary_file` (TerminateProcess).
4. Round 18's resume (medium and scale testers), then round 19.
5. Every open VERIFY row waits on a maintainer answer (§5: the zero signs of 94 / 132 / 118 /
   179 / 219; 201's sum digits). No speed item open (59 to confirm on the 10-core machine).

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
- **Temperatures**: LibreHardwareMonitor (installed 12-06, permitted) gives CPU and NVMe
  sensors; no cool-down pauses needed; report the NVMe temperature with scale runs.
- Explicit reads: `_set_explicit_reads(mode, min_bytes)` (0 off, 1 auto, 2 always),
  `_explicit_reads_issued()`; `benchmarks/disk_read_probe.py` measures the drive alone.

## 5. Questions for the maintainer
- **Session 20's branch**: merge to main directly, or a pull request to read first?
- **The block solver in RAM** is level with the Arnoldi one, not faster (n = 100,000: 9.7 s
  against 8.5 s on the VM); it is for files. Fine for R1?
- **128** (proposal in VERIFY), **94**, **77**: see their rows. The 58 GB leftover file (§4).
- **201's sum digits**: float sums add in the engine's order (a view sums its stored values and
  scales once), so they differ from NumPy's in the last digits; documented (Differences from
  NumPy). Accept?
- **58 (done, reversible)**: a non-negative integer result past int64 is uint64 now (int64
  [5, 7] + 2**63; it raised), as Value Bounds.md says. Side effect: an int64 result whose range
  *estimate* passes 2^63 is uint64 though its values fit int64 (matrix_power). Keep?
- Decided in session 19 (R1.md §8): 226 division by zero follows NumPy; 228 complex structural
  zeros after R1 (absolute zeros then); Ctrl-C with a choice (discard, or keep and continue
  later) after R1; promote shareable causal-set files as a selling point; explicit reads in R1.
  Advised (not a decision): an M.2 heatsink would let long out-of-core runs keep the ~1.9x.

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
Block products for other classes (a thin matmul: dense out-of-core symmetric matrices); explicit
reads on Linux; a fast save through the reader; Ctrl-C with resume; complex structural zeros
(228); the real skew-symmetric solver; AVX-512 kernels; `diagonal` as a view; the R2 poset
builder (Roadmap); BlockMatrix beyond experimental; resume after power loss.
