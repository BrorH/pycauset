# NEXT: start here (handoff; rewritten at the end of session 14, 2026-12-04)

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
- **Linux cloud VM** (nights): 4 cores, noisy timings (a full timing run 51 min), build 8-16
  min. Setup: LOG.md, session 14's first entry.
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

## 6. State (end of session 14, Linux)
- CI (Linux, Windows, ASan + UBSan, C++ tests, docs) green on 1c7fa13; macOS fails as on every
  run since a937d8a (§8). `wheels.yml` green on 0ddde80 (Linux 7,290 passed, Windows 7,282).
- Tonight: 5bbaa2c item 4(c) (`m` defaults to max(2k + 1, 30); packed matvec deterministic);
  bd35641 / 6edacc6 build items and CI wheels; 3930aaf the item-6 baseline; 28adab3 ...
  1c7fa13 item-6 fixes; e616317 the handover (closure cells, comments, the second full
  timing run); then complex views in the scalar kernels.
- Linux gates on the handover: engine + blockmatrix 7,366 passed / 7 skipped; lazy off
  7,311 / 62; atlas 48; ruff, stub, mkdocs clean. **Not run on Windows by hand** (CI's
  Windows job: green).
- **Item 6 (TIMING.md, full Linux run at the handover):** every fast-tier median passes (lowest
  solve 0.92); 125 cells below 0.5x (444 in the baseline), by cause in LOG.md's last entries:
  packed matvec / vecmat 40 (FMA, §8), ~25 calls under 0.2 ms (allocation and waking the
  pool), 6 integer antisymmetric `& | ^` under `.T`, 8 bool operands into floats, the rest
  1-7 per operation (the complex64 symmetric-family scalar ops fixed after the handover).
- R1 boxes checked tonight: Readable code, Installs. Open: Correct (Windows gates, the
  sanitizers are green), Fast tier (the cells), Workloads, Out of core (4(d), the reruns),
  Build (compile cost: the comparison units), Honest docs (item 7).

## 7. Next, in order (R1.md §6)
1. **Windows first:** pull, rebuild (§3 on Eigen), the gates on tonight's engine. Then
   `benchmarks/out_of_core.py --n 1000000 --ops sprinkle relations future chain layers topk`
   (top-k now uses the default
   subspace: expect 31 products, ~980 s, against 36 / 1,137 s) and n = 200,000; update
   BENCHMARKS.md and the README sentence.
2. **Item 4(d), 2 days max: RAM residency** (session-13 NEXT §7 item 3 has the probe and the
   plan): first the trim of opened files' mappings (a read scan of an opened bigger-than-RAM
   file squeezes the machine today; a regression test), then a resident part sized from
   available memory minus the reserve, measured on the n = 10^6 run. Linux: record the
   mlock limit gap. 4(b)'s optional C++ check (two windows in flight) only if time is left.
3. **Item 6 on Windows:** `python -m tests.atlas.timing --tag win` (51 min on the 4-core VM;
   writes TIMING_WIN.md), then compare with TIMING.md cell by cell; recheck the pool's idle
   spin there (§8). The gate is per machine: list what fails only on Windows.
4. **Item 6, the cells left** (§6): fix the kernel gaps; for what cannot pass without a rule
   change (FMA, diagonal as a view), the maintainer's answer, then `GATE_EXCEPTIONS`
   (tests/atlas/timing.py) with the reason.
5. **Item 7:** the docs truth pass (README / BENCHMARKS claims re-measured). 6. **Item 8:** the
   release decision is the maintainer's (wheels are green in CI).

## 8. Open leads and maintainer questions
- **Maintainer questions** (plain words in the end-of-turn summary):
  - *Fused multiply-add in hand-written kernels.* The build forbids it so results do not
    depend on the compiler or CPU; BLAS uses it anyway. Allowed, packed symmetric / triangular
    matrix-vector products at cache-resident sizes could pass the 0.5x floor (today ~0.3-0.5x:
    twice NumPy's instructions without it); results would then differ in the last bits
    between machines with and without FMA. Else: a written exception.
  - *`diagonal` as a copy:* NumPy returns a view (O(1)); ours copies. The 4 cells left below
    0.5x are complex64 calls of ~4-5 us against 2: a written exception unless views are wanted.
- **A span form of the view rule** in ViewValue.hpp (the factor tests hoisted, the complex
  product branch-free): complex views with a real factor still cost the rule per element
  (scaled complex64 scalar ops 0.52-0.63x). A full rebuild; same bits.
- **Measured, not changed** (LOG.md, session 14): norm of scaled vectors (bandwidth); integer
  `-K.T` with laziness off (the integer scalar kernels do not fold a view's factor for packed
  storage: 0.24 ms against `-K`'s 0.05); antisymmetric scalar compares (two passes and a bit
  transpose); bool `/` and bool * float (bits expanded to float); mixed-dtype dense element-wise
  (int8 + int16: 5-10x NumPy's time; the atlas does not time mixed dtypes).
- **The pool's idle spin** (200 us, ParallelUtils.cpp): halves small parallel ops on 4 cores;
  structured matmul possibly 10-20% slower (spinners and OpenBLAS share the cores). Recheck
  on 10 cores.
- **Atlas snapshot** regenerated in faf0768: 148 cells fast -> written-out, 47 back. Bool
  compares of packed or transposed operands write the operand out as bits (eq bool symmetric
  0.36x): out of the timed tier, not fixed.
- **Compile cost:** the comparison units are the largest (R1.md item 3's lead). **macOS CI**
  (information only) times out at ~65% of the suite near test_linalg_views on every run.
  NumPy 2.5 raises for SVD / matrix_rank / pinv / norm(2) of a matrix with an inf: follow it.
