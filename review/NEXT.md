# NEXT: start here (handoff; rewritten the morning after session 14, 2026-12-04)

This file is the current state only. **Rewrite it at the end of each session (keep it under
~120 lines); never append history to it.** History goes in LOG.md, decisions in R1.md §8.
Older handoffs are in git: sessions 10-12 `git show 4f3b2140:review/NEXT.md`; session 13
`git show 9cedd39:review/NEXT.md` (machine notes, how to open the n = 10^6 file).

## 1. Read, in this order
1. `CLAUDE.md`: build, test, the rules that are easy to break, the Windows rules.
2. **`review/R1.md`: what R1 is, the definition of done, the work queue.** It wins over
   everything else in `review/`. §7 is the after-R1 list: do not start anything on it.
3. This file. 4. For the item you pick up only: the protocols (`Adding Operations.md`,
   `Adding Types.md`), `documentation/internals/Architecture.md`, the item's LOG.md entries.

## 2. Branch, pushing, the maintainer
Work on `main`, commit and push to `main`; no pull requests unless the maintainer asks. CI runs
Linux / macOS / Windows and the sanitizers on every push (ASan ~75 min; macOS is information
only, out of R1); `wheels.yml` on build changes. No PyPI uploads until R1 is finished. Target:
R1 before Christmas 2026. At the end of every turn: what was done, what is next, how the plan
looks. Product questions in plain, high-level words.

## 3. Machines: which work needs which
- **Maintainer's Windows machine** (daytime): i9-10850K (10 cores / 20 threads, AVX2), 32 GB,
  C: 970 EVO NVMe, F: USB SSD; MSVC 19.44 + Ninja, Python 3.12, NumPy 2.4. Build: CLAUDE.md.
  **The copy of `_pycauset.pyd` / `pycauset_core.dll` fails while any Python process has the
  package loaded: compare the DLL times before measuring.** Saved n = 10^6 causal matrix:
  `C:\Users\ireal\AppData\Local\pycauset_exp\c1e6.bits` (how to open it: session-13 NEXT §3).
  **`build\win_msvc` fetched Eigen before:** CMake now prefers an installed Eigen 3.4; if one is
  found the include path changes and every unit recompiles once. To keep the fetched copy,
  configure with `-DCMAKE_DISABLE_FIND_PACKAGE_Eigen3=TRUE`.
- **Linux cloud VM** (nights): 4 cores (likely 2 x 2 hyperthreads), noisy timings (a full
  timing run 51 min), build 8-16 min. Setup: LOG.md, session 14's first entry.
- **Needs Windows:** 4(d), the n = 10^6 and 200,000 out-of-core reruns, 4(b)'s optional check,
  the Windows timing run of item 6.

## 4. Gates (before every commit)
```
PYTHONPATH=python python -m pytest tests/engine tests/blockmatrix -q -p no:cacheprovider
PYCAUSET_LAZY=0 PYTHONPATH=python python -m pytest tests/engine tests/blockmatrix -q -p no:cacheprovider
PYTHONPATH=python python -m pytest tests/atlas -q -p no:cacheprovider
ruff check python tests benchmarks tools      # tracked files: ~47 old untracked benchmark_*.py fail it
PYTHONPATH=python python tools/gen_stub.py --check
NO_MKDOCS_2_WARNING=1 mkdocs build --strict      # never -q
```
The two Ctrl-C tests (`test_sprinkle_releases_the_gil...`, `test_ctrl_c_stops_a_long_product...`)
are timing-based and fail on a loaded or slow VM: rerun them alone.

## 5. Working rules (learned the hard way)
- One build at a time; time nothing while a build or a test run is going (the build's copy
  overwrites the loaded engine too). Import pycauset before NumPy when timing;
  `pc._native._set_derived_cache(False)` to time work, not cache.
- Never name a scratch script after a stdlib module. Out-of-core runs: delete the backing
  directory afterwards (62.5 GB per n = 10^6 matrix); never two disk-heavy runs at once.
- Every fix: a regression test in `tests/engine/test_regressions.py`; docs in the same commit;
  comments say what and why, never which session or review item. CLAUDE.md's rules (MSVC
  and generic lambdas, no silent fallbacks, one kernel per family); feature freeze (R1.md §7).
- One cell timed as the harness does, with its kernel trace: `python -m tests.atlas.cell op
  structures dtypes views`; a subset run (`python -m tests.atlas.timing op ...`) replaces
  those ops' rows in TIMING.md.

## 6. State (end of session 14's night, Linux)
- **CI:** e616317 green everywhere. **c190856 broke the Windows build** (MSVC read a nested
  generic lambda's `decltype(kk)` as a reference: CLAUDE.md's rule); fixed in 8c3644a, whose CI
  was still running at the handover. **First thing: check that the Windows job is green on
  the latest commit.** macOS fails as on every run since a937d8a (information only).
- **Tonight's commits after the handover e616317** (all item 6; LOG.md has each with numbers):
  5bdc6ec complex symmetric-family views read the stored rows; 923fce2 `A.T / B.T` of triangles;
  667f133 bool operands into floats without a branch per element (`select_by_bytes`);
  c190856 a scaled operand compared with a scalar, as stored; 0cdc1ba complex views over spans
  (`view_values`), symmetric-family view spans, antisymmetric and transposed-pair compares;
  8c3644a conjugated complex triangle products (BLAS conj op), branch-free complex division
  (`true_divide`: 3x faster on one thread), complex `A / k` computed as NumPy divides (the view
  `A * (1/k)` differed in zero signs), the MSVC fix.
- **Linux gates on 8c3644a:** engine + blockmatrix 7,377 passed / 7 skipped; lazy off
  7,322 / 62; atlas 48; ruff, stub, mkdocs clean. **Not run on Windows yet.**
- **Item 6 (TIMING.md):** every fast-tier median passes (lowest solve 0.92). Cells below 0.5x:
  117 (444 in the baseline, 127 at the handover). The morning rerun was cut short: add ...
  eq (14 ops) are re-timed on 8c3644a; the other 29 ops keep the handover run's rows, which
  predate fixes measured since with the cell tool (ge_scalar scaled 0.38 -> ~1.0, lt / eq
  antisymmetric 0.22-0.45 -> 0.6-1.4, matmul conj triangles 0.40 -> 1.08, rdiv_scalar complex
  0.30 -> 1.5). Left, by cause: packed matvec / vecmat ~40 (FMA, §8); int8 / int16 cells
  ~40, mostly the value-range scan the harness pays with the cache off (§8); products of
  the symmetric family ~6 (write-out vs OpenBLAS's spinning workers, LOG.md); small calls
  under 0.2 ms; a few 1-2 per operation.
- R1 boxes checked: Readable code, Installs. Open: Correct, Fast tier, Workloads, Out of core,
  Build, Honest docs.

## 7. Next, in order (R1.md §6)
1. **Windows first:** pull; check CI; rebuild (§3 on Eigen; `core/ScalarUtils.hpp` changed, so
   every unit recompiles); the gates on this engine, the first Windows run of tonight's kernels.
2. **The out-of-core reruns:** `benchmarks/out_of_core.py --n 1000000 --ops sprinkle relations
   future chain layers topk` (top-k uses the default subspace: expect 31 products, ~980 s,
   against 36 / 1,137 s) and n = 200,000; update BENCHMARKS.md and the README sentence.
3. **Item 4(d), 2 days max: RAM residency** (session-13 NEXT §7 item 3 has the probe and the
   plan): first the trim of opened files' mappings (a read scan of an opened bigger-than-RAM
   file squeezes the machine today; a regression test), then a resident part sized from
   available memory minus the reserve, measured on the n = 10^6 run. Linux: record the mlock
   limit gap. 4(b)'s optional C++ check (two windows in flight) only if time is left.
4. **Item 6 on Windows:** `python -m tests.atlas.timing --tag win` (writes TIMING_WIN.md; 51
   min on the 4-core VM, nothing else running), then compare with TIMING.md cell by cell; the gate is
   per machine. Recheck there: the pool's idle spin and OpenBLAS's spinning workers around
   structured products (§8).
5. **Item 6, the cells left:** the maintainer's answers to §8, then `GATE_EXCEPTIONS`
   (tests/atlas/timing.py) with the reasons, or the kernel work they call for.
6. **Item 7:** the docs truth pass (README / BENCHMARKS claims re-measured). **Item 8:** the
   release decision is the maintainer's (wheels are green in CI).

## 8. Open leads and maintainer questions
- **Maintainer questions** (plain words in the end-of-turn summary):
  - *Fused multiply-add in hand-written kernels.* The build forbids it so results do not
    depend on the compiler or CPU; BLAS uses it anyway. Allowed, packed symmetric / triangular
    matrix-vector products at cache-resident sizes could pass the 0.5x floor (today ~0.2-0.5x:
    twice NumPy's instructions without it); results would then differ in the last bits
    between machines with and without FMA. Else: a written exception (~40 cells).
  - *Timing small integers with the value-range memory on.* Small-integer results never wrap
    (int8 100 + 100 is int16 200): each operand's exact range is checked, and remembered per
    matrix in the derived-value cache. The harness turns that cache off, so every int8 / int16
    cell pays a full scan per call (int8 `-(K.T)` 0.10 ms of which the scan is half). Time with
    the cache on (the repeat-call case), or keep the first-call cost and write an exception?
  - *`diagonal` as a copy:* NumPy returns a view (O(1)); ours copies. The cells left below
    0.5x are complex64 calls of ~4-5 us against 2: a written exception unless views are wanted.
- **Products of the symmetric family** (`K @ L`, `matrix_power(K.T, 3)`, 0.41-0.48x): both
  operands are written out dense, then ?gemm (NumPy's time). On one OpenBLAS thread the
  write-outs cost a copy; on four, twice that (the workers still spin from the last product on
  the VM's shared cores). Measure on Windows before changing anything.
- **Measured, not changed** (LOG.md): norm of scaled vectors; complex `2.5 * A` views
  (0.6-0.9x); integer antisymmetric `& | ^` under `.T`; mixed-dtype element-wise (not in the
  atlas); bool compares of packed operands; the pool's 200 us idle spin (ParallelUtils.cpp).
- **Compile cost:** the comparison units are the largest (R1.md item 3's lead). **macOS CI**
  (information only) times out at ~65% of the suite near test_linalg_views on every run.
  NumPy 2.5 raises for SVD / matrix_rank / pinv / norm(2) of a matrix with an inf: follow it.
