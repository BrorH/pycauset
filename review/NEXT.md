# NEXT: start here (handoff; rewritten at the end of session 13, 2026-12-03)

This file is the current state only. **Rewrite it at the end of each session (keep it under
~120 lines); never append history to it.** History goes in LOG.md, decisions in R1.md §8.
The long handoff of sessions 10-12 (every lead with its numbers) is in git:
`git show 4f3b2140:review/NEXT.md`. Read it only for an item you pick up.

## 1. Read, in this order
1. `CLAUDE.md`: build, test, the rules that are easy to break, the Windows rules.
2. **`review/R1.md`: what R1 is, the definition of done, the work queue.** It wins over
   everything else in `review/`. §7 is the after-R1 list: do not start anything on it.
3. This file.
4. For the item you pick up only: `documentation/project/protocols/Adding Operations.md` /
   `Adding Types.md`, `documentation/internals/Architecture.md`, the item's LOG.md entries.

## 2. Branch, pushing, the maintainer
Work on `main`, commit and push to `main`; no pull requests unless the maintainer asks. CI runs
Linux / macOS / Windows and the sanitizers on every push (ASan ~75 min; macOS is information
only, out of R1). No PyPI uploads until R1 is finished. Target: R1 before Christmas 2026.
The maintainer wants, at the end of every turn: what was done, what is next, how the plan
looks. Ask product questions in plain, high-level words.

## 3. Machines: which work needs which
- **Maintainer's Windows machine** (daytime only; off at night): i9-10850K (10 cores / 20
  threads, AVX2), 32 GB, C: Samsung 970 EVO 1 TB NVMe (~270 GB free), F: 3.7 TB USB SSD.
  MSVC 19.44 + Ninja, Python 3.12, NumPy 2.4. Build: CLAUDE.md (vcvars64, `build\win_msvc`,
  copy `_pycauset.pyd` + `pycauset_core.dll` into `python\pycauset\`). **The copy fails while
  any Python process has the package loaded: compare the DLL times in `python\pycauset\` and
  `build\win_msvc\` before measuring** (session 13 lost hours benchmarking a stale engine).
  Old binaries parked in `build\stale_package_binaries\`: never copy them back.
  Saved n = 10^6 causal matrix (62.5 GB, 4D diamond, seed 2026):
  `C:\Users\ireal\AppData\Local\pycauset_exp\c1e6.bits`, open with
  `pc._native._open_storage("triangular", "bool", n, n, path, 0, 0, 1.0, False, False)`
  (a private copy-on-write mapping, not registered with the write-behind).
- **Linux cloud VM** (nights; sessions 1-12): 4 cores, noisy timings, `tools/build.sh`. Setup
  without GitHub downloads: `git show 4f3b2140:review/NEXT.md`, section 3.
- **Needs the Windows machine:** R1 item 4(b) disk tuning and 4(d) residency measurements, the
  n = 10^6 and n = 200,000 out-of-core reruns, the Windows timing run of item 6.
- **Fine in the cloud:** item 4(c) (subspace size, measured by product counts in RAM), the
  design and Linux side of 4(d), item 6 on Linux, item 7 (docs, small build items), item 8
  (CI wheels), item 3's compile-cost lead.

## 4. Gates (before every commit)
```
PYTHONPATH=python python -m pytest tests/engine tests/blockmatrix -q -p no:cacheprovider
PYCAUSET_LAZY=0 PYTHONPATH=python python -m pytest tests/engine tests/blockmatrix -q -p no:cacheprovider
PYTHONPATH=python python -m pytest tests/atlas -q -p no:cacheprovider
ruff check python tests benchmarks tools      # tracked files: ~47 old untracked benchmark_*.py fail it
PYTHONPATH=python python tools/gen_stub.py --check
NO_MKDOCS_2_WARNING=1 mkdocs build --strict      # never -q
```

## 5. Working rules (learned the hard way)
- One build at a time; time nothing while a build or a test run is going. Import pycauset
  before NumPy when timing; `pc._native._set_derived_cache(False)` to time work, not cache.
- Never name a scratch script after a stdlib module (`bisect.py` broke every import of
  pycauset in that folder with "DLL load failed").
- Out-of-core runs: delete the backing directory afterwards (62.5 GB per n = 10^6 matrix).
  Long runs go in the background; watch them, never let two disk-heavy runs overlap.
- GCC accepts code MSVC and Clang reject (a type of the enclosing template inside a generic
  lambda): use a function template. Windows rules: CLAUDE.md.
- Every fix: a regression test in `tests/engine/test_regressions.py`. Docs change in the same
  commit as the code. Code comments say what and why, never which session or review item.
- No silent fallbacks, no NumPy behind a PyCauset call, one code path per operation, one
  templated kernel per family (CLAUDE.md). Values never depend on I/O hints or timing.
- Feature freeze (R1.md): if a task grows into a feature, stop and write it under R1.md §7.

## 6. State (end of session 13)
- `main` = the session-13 handover commit. CI (Linux / macOS / Windows, sanitizers, docs) green
  on a937d8aa (the bit_rows_pass kernel); later commits are docs, plan and a diagnostics switch.
- Windows gates on the current engine (handover): engine + blockmatrix 7,219 passed / 7
  skipped; lazy off (engine) 7,091 / 62 skipped; atlas 48 passed; ruff, stub check, strict
  mkdocs clean.
- Done in session 13: R1 plan; two tiers for scalar / element-wise / comparison / bitwise (core
  DLL 105 -> 72.9 MB, compile 4,643 -> 4,005 CPU-s); `benchmarks/causal.py` + BENCHMARKS table;
  write-behind (no machine freeze, `pc.set_memory_reserve`), Ctrl-C and progress
  (`pc.set_progress`); `bit_rows_pass` (one sequential, tiled pass for C x, C^T x and the
  Pauli-Jordan closure) with read-ahead; the bigger-than-RAM table at n = 10^6 (BENCHMARKS.md,
  README); readable comments; honest README.
- `pc._native._set_io_hints(write_behind, read_ahead)`: switches for measurements only.
- Last full timing (Linux, TIMING.md): 3,169 of 14,321 cells below 0.9x NumPy, median 1.79x.
  Not yet split by tier (`python -m tests.atlas.timing --tag <machine>` reports the R1 gate).

## 7. Next, in order (R1.md §6)
1. **Item 4(c), cloud-friendly:** `pc.eigvals_arnoldi(a, k, m, tol)` (api/compute.py; Spectra
   underneath): `m`, the subspace size, is required today and `benchmarks/out_of_core.py`
   passes 2k + 1 = 21 (36 products at n = 10^6). Count products for m = 21, 30, 40, 60 at
   k = 10 on the Pauli-Jordan closure `0.5 * (C - C.T)` at n = 20,000-200,000 in RAM; give `m`
   the measured best as a default (a basis vector is 8n bytes: memory is no limit), document
   it, use it in the benchmark. Same eigenvalues to tolerance; a test.
2. **Item 4(b): measured at handover, closed without a code change** (LOG.md, last entries):
   explicit unbuffered reads reach 3.45 GB/s, but through a file mapping no read-ahead shape
   beats today's (one 64 MB window per stream, ~1.9 GB/s): PrefetchVirtualMemory blocks its
   caller, a helper thread only moves the wait, and concurrent prefetches on one mapping are
   2-4x slower. The remaining 1.7x needs explicit reads (R1.md §7). Optional, 1 hour: confirm
   in C++ that two windows in flight do not help the product either; otherwise skip to 4(d).
3. **Item 4(d), 2 days max:** RAM residency in the storage layer. Probed at handover (LOG.md):
   `SetProcessWorkingSetSizeEx` (min = locked + 0.5 GB) + `VirtualLock` of 12 GB of a
   read-only mapping work for a normal user; the locked part scans at ~21 GB/s every pass.
   **But the streamed rest must be released behind the scan:** pages read through a mapping
   stay in the working set (available memory fell to 0.1 GB; the rest scanned at 1.3 instead
   of ~1.9 GB/s). Mappings of opened files (`private_` in MemoryMapper.cpp) are not registered
   with the write-behind, so today nothing trims them: a read scan of an opened bigger-than-RAM
   file squeezes the machine. Fix that first (release finished ranges in the scan kernels or
   register private mappings for trimming; a regression test), then residency: size it from
   available memory minus the reserve, exclude it from the trim. Linux: mlock's default limit
   may forbid it, record the gap.
   Then rerun `benchmarks/out_of_core.py --n 1000000 --ops sprinkle relations future chain
   layers topk` and n = 200,000 on Windows, update BENCHMARKS.md and the README sentence.
4. **Item 6:** full timing run split by tier; fix fast-tier operations below the gate, causal
   ones first.
5. **Items 7 and 8:** docs truth pass, the small build items below, CI wheels (no upload).

## 8. Open leads that matter for R1 (numbers in the old NEXT §6)
- Mixed-dtype dense element-wise (int8 + int16): 5-10x NumPy's time; the atlas does not time
  mixed dtypes.
- `diagonal` is a copy (median 0.43-0.50x) against NumPy's O(1) view.
- NumPy 2.5 raises for SVD / matrix_rank / pinv / norm(2) of a matrix with an inf: follow it.
- Small build items: pin pybind11 < 3 in CMakeLists as pyproject does; Eigen is downloaded even
  when a system copy exists; doc-snippet tests fail instead of skipping without plotly.
- The comparison units are the largest compile cost left (R1.md item 3).
- Watch: one lazy-off run hung once in session 11; if it recurs, `-o faulthandler_timeout=120`.
