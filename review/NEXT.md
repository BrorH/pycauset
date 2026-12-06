# NEXT: start here (written in session 19, 2026-12-06 evening, Windows)

This file is the current state only. **Rewrite it at the end of each session (keep it under
~130 lines); never append history to it.** History goes in LOG.md, decisions in R1.md §8.
Older handoffs are in git (`git show <commit>:review/NEXT.md`): session 18's is 1d7398f.

## 1. Read, in this order
1. `CLAUDE.md`. 2. **`review/R1.md`** (§8 decisions win over everything in `review/`).
3. This file. 4. **`review/VERIFY.md`**: 246 findings with their state. 5. LOG.md, "Session
   19" and "Session 19, part 2", for the detail.

## 2. Where R1 stands
- **Deadline 2026-12-24.** From 12-18 only wrong results and crashes in core cells are fixed;
  last code changes 12-21. **R1 ships when two testing rounds in a row find no wrong result in
  a core cell.** Rounds 16 and 17 found core wrong values at the edges (inf / nan / overflow
  meeting structural zeros, rectangular identities, float32 with float64): all fixed. The count
  starts at round 18, which has not run to the end yet (its first run died with the Claude Code
  process; §3).
- **Explicit reads landed** (46ba167e; maintainer: "focus all our attention on that"): the
  out-of-core scans on Windows read the file with direct overlapped reads instead of through the
  mapping. n = 10^6: one Pauli-Jordan pass 27.3 -> 14.6 s, row sums 26.8 -> 14.5, chain / layers
  29.5 -> 22.9; the 12-minute top-10 eigenvalues gain only ~10% on this machine because its NVMe
  (970 EVO, no heatsink) throttles after ~2 min at 2.5+ GB/s (Out of Core.md, BENCHMARKS.md).
  Linux keeps the mapped route in R1. Design history: review/features/EXPLICIT_READS.md.
- **One native module** (library size, the maintainer's side request): the engine is linked into
  `_pycauset` (an object library), nothing exported but its init function; Windows 5.2 + 19.5 MB
  -> 13.8 MB. Linux: hidden visibility and a version script; check `nm -D --defined-only` on the
  first Linux build. A Linux tree with an old `python/pycauset/libpycauset_core.so` must delete it
  (tools/build.sh does).
- **CI**: green on 5aa0c051, Wheels included (VERIFY 246: the Linux wheel's GCC 12.2 left a
  complex64 view's last element unrounded; the wheel now builds with gcc-toolset-13, CI's major
  version).

## 3. Next, in order
1. **Round 18, from the start**: a new snapshot from HEAD that carries `sitecustomize.py`
   (webbrowser stubbed, `PLOTLY_RENDERER=json`, `MPLBACKEND=Agg`: no window may open on the
   maintainer's screen); the focused testers in parallel first, then the scale tester **alone**
   (n = 10^6 out of core; a crowded run measured 1.2-2.3x from contention). Testers leave no
   background loops (round 18's `run_big.sh` relaunched itself). Scopes: the explicit-read path
   (fresh results, element writes, loaded files before and after a write, a save over a loaded
   file, Ctrl-C, routes in `pc.last_io_trace`, values against `_set_explicit_reads(0)`);
   integer and bool edge values on every route; views of views (k * M.T[1:3], conj of slices);
   the neighbourhoods of the round 16-17 fixes (229-245).
2. **220 (hang, Linux)**: with 2+ threads, `os.fork()` or interpreter exit while another thread
   is in BLAS / LAPACK deadlocks (Windows: does not reproduce). The pool's fork handlers.
3. **One-liners left**: 201, 191, 219, 224's thread-count bits, 185's remainder; niche 225,
   233, 234, 243, 244.
4. **Speed**: 218 (`bool + bool` 8.7x NumPy on one thread), 189, 190, 59, 60.

## 4. Windows notes
Build: `vcvars64.bat` (VS 2022 BuildTools) then `cmake -S . -B build/win_msvc -G Ninja
-DCMAKE_BUILD_TYPE=Release`, `cmake --build build/win_msvc`, copy the .pyd / .dll into
python/pycauset (one module: no core DLL any more). VS 18: the same into build/win_msvc18
(compile only). Known Windows items: the
flaky element-access timing test, inv's slowdown under the reserve. Python's `open()` does not
share delete on Windows: a file a save may replace is read with `fs.open_for_read`.
- **Processes started from the Claude app that write to %LOCALAPPDATA%** land in the app's
  redirected folder (`...\Packages\Claude_pzs8sxrjxfjjc\LocalCache\Local`): a 58.2 GB
  `pycauset_exp\c1e6.bits` from 12-03 is there, not deleted (the maintainer's call). Put scale
  runs' files under a directory you name, and delete them when the run ends.
- **Temperatures**: LibreHardwareMonitor (installed 12-06 with the maintainer's permission)
  gives the CPU package and NVMe sensors; the Windows thermal zone does not. The maintainer is
  fine without cool-down pauses while at home; report the NVMe temperature with scale runs.
- Explicit reads: `_set_explicit_reads(mode, min_bytes)` (0 off, 1 automatic, 2 always) and
  `_explicit_reads_issued()` for A/B runs and tests; `benchmarks/disk_read_probe.py` measures
  the drive alone.

## 5. Questions for the maintainer
- **128** (proposal in VERIFY), **94**, **77**: see their rows. The 58 GB leftover file (§4).
- Decided this session (R1.md §8): 226 division by zero follows NumPy; 228 complex structural
  zeros after R1 (absolute zeros then); Ctrl-C with a choice (discard, or keep and continue
  later) after R1; promote shareable causal-set files as a selling point; explicit reads in R1.
- Advised (not a decision): an M.2 heatsink would let long out-of-core runs keep the ~1.9x.

## 6. Branch, pushing, the maintainer
Work on `main`, commit and push to `main`; no pull requests. **Push rarely, in batches.**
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
  work first; never push the machine for it. Results in LOG.md ("Compile cost"); leads so far:
  a precompiled header for the binding units (~5-6 s header floor each), ScalarKernels' source
  type cross product, CpuIterative (16.8 s alone).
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
A block eigensolver (several vectors per pass: fewer passes over the file, the one lever left
for long out-of-core runs, which are disk- and heat-bound); explicit reads on Linux; a fast
save through the reader; Ctrl-C with resume; complex structural zeros (228); the real
skew-symmetric solver; AVX-512 kernels; `diagonal` as a view; the R2 poset builder (Roadmap);
BlockMatrix beyond experimental; resume after power loss.
