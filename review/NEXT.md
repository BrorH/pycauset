# NEXT: start here (written 2026-12-08 evening, end of session 23, the maintainer's Windows PC)

This file is the current state only. **Rewrite it at the end of each session (keep it under
~160 lines); never append history to it.** History goes in LOG.md, decisions in R1.md §8.
Older handoffs are in git (`git show <commit>:review/NEXT.md`): session 22's last one is 7ca3edd.

## 0. Takeover in one paragraph
Session 23 took over on Windows from the Linux cloud session. It built with VS 2022 and VS 18,
fixed a Windows-only gate failure in the memory-safety code (the write budget's report steps,
then reported bytes counted per file: 428, 438), ran the **Windows memory-safety proof** (the
`machine` case **passed**; the `balloon` case passed later, and the 2M run completed: VERIFY 298 closed), re-ran round 38's fuzzer
(it found wrong values: round 38 is **not clean**) and fixed everything it found (429-437), and
ran round 39: tester B (threads / storage) found no wrong value; tester A found a data loss
this session had introduced (439: a loaded identity re-saved into a file load refused; fixed),
so round 39 is **not clean** either. Everything round 39 found is fixed or documented and
listed (439-448). **Clean-round count: 0 of 2.** VERIFY 324's dgemm check holds on Windows.

## 1. Read, in this order
1. `CLAUDE.md`. 2. **`review/R1.md`** (§8 decisions win). 3. This file.
4. `review/features/MEMORY_SAFETY.md` §5a and §6. 5. `review/VERIFY.md`, rows 398-438 (the
section "Session 23"). 6. LOG.md, "Session 23".

## 2. Where R1 stands
- **Deadline 2026-12-24.** From 12-18 only wrong results and crashes in core cells are fixed; the
  last code changes are on 12-21. **R1 ships when two testing rounds in a row find no wrong
  result in a core cell.** So far 0 of 2. Round 38's wrong values were in corners: astype to
  uint64 past its range on Windows (NumPy's MSVC build differs from its GCC one), -A of int64
  -2^63, real structured matrices times complex vectors holding inf. The O(n^2)-on-O(n)-classes
  family (diagonals, uint64 past 2^63) keeps turning up: check every diagonal / identity route.
- **Memory safety (item 11)**: proven on Linux and Windows. Windows: `machine` case passed (n = 906,012, a 48 GB
  file on the 32 GB machine in use: never below the floor, no stall, max unwritten 434 MB, a 16 MB
  allocation p99 13 ms, min available 6.56 GB). The `balloon` case passed (min available 3.85 GB) and the 2M run completed (233 GB file, min
  available 3.65 GB): VERIFY 298 closed. Long unattended runs here: half the threads and a
  temperature guard (LOG.md, session 23).
- **Definition-of-done boxes open** (R1.md §5): honest docs (f); verified beyond its own tests
  (the clean rounds); the five additions (the named Pauli-Jordan function waits on the
  maintainer); "no operation takes seconds" (to re-measure on a quiet machine); the machine stays
  usable: shown (left only the speed check at full speed).

## 3. Next, in order
0. **First: CI on the long-call commit** (Ctrl-C and progress everywhere, VERIFY 456-457). It was
   gated on Windows (engine, lazy 0, atlas, ruff, stub, mkdocs: all pass) but **not compiled with
   VS 18 locally**: CI's Windows runner is the first VS 18 build of WorkEstimate.cpp, LongRun.cpp
   and the panelled BLAS, and Linux CI the first GCC build. Fix there first. Also watch for a
   hang: every call over 2^18 elements now runs on a worker thread (a deadlock would show as a
   CI timeout). The earlier one-off hang on 3212c7a (Linux engine job, near test_fancy_indexing's
   concurrency tests) did not repeat on 9d4a22c; if it repeats, reproduce on Linux
   (`-p no:randomly`, that test alone in a loop) before anything else.
   Not re-run after the last change (a warnings helper, no engine change): the Ctrl-C audit and
   the 1,865-object print sweep (both clean just before it). A speed reproduction of 424 / 425
   (bool identity times a column, int8 symmetric plus a row, n = 2000) sat for a long time with
   no output and was stopped: rerun it with `python -u` under a timeout to rule out a hang.
1. **Queue item 12 (R1.md §8, the maintainer's laptop notes)**: done 2026-12-08, and widened at
   the maintainer's request (VERIFY 456-457): Ctrl-C and a named progress line on every call over
   2^18 operand elements (core::run_watched; names in `_internal/operation_names.py` and the
   bindings); loops / products / LU / inverses / triangular solves stop within ~1 s, a single
   LAPACK routine at its end with an immediate notice and a learned estimate
   (compute/cpu/WorkEstimate). Printing swept over 1,865 objects. Left: a memory refusal before a
   LAPACK call that would not fit, and the comparison broadcast message (446). Land by 12-17.
   Then reinstall PyCauset on the maintainer's Linux laptop from main (it ran 0.6.2.dev79). Round
   40's B should include Ctrl-C at random moments of long calls (the result must be either
   KeyboardInterrupt with nothing changed, or the full right result; no hang, no half-written
   object kept) on Linux too: the watcher thread is new code.
2. **Testing rounds** until two in a row are clean. Briefs: `review/TESTERS.md` (on Windows: the
   rules in this session's briefs: a watchdog for every script, `WATCHDOG_DISK_GB`, files under
   ~10 GB at once, the machine in use). Each round: A, the differential fuzzer with a
   "concentrate on" list naming the code changed since the last round; B, one area per round
   (rotated: indexing / interop / persistence; linear algebra / causal sets / block matrices;
   lazy evaluation / reductions / broadcasting; threads / storage (round 39); speed: round 40).
   New seeds each round (40: 5400-5599). Round 40's A concentrates on 439-446's code and the long-call machinery (every operation now
   runs on a worker thread past 2^18 elements: thread-locals, traces, exceptions): save of
   identities / unit vectors, diagonal_row routes (bool / signed diagonals with bools, scalars,
   bitwise), scaled half diagonals in products, load's metadata checks, mask reads (410), the
   write budget's per-file counts. Before a fix: the old-vs-new sweep (session 23's
   `sweep.py` pattern: pickle every dtype x class x view of the touched ops on both builds,
   compare), then the regression test against the old build (`../pc_old` worktree, built with
   the same VS 2022 commands into its own build dir).
2. **Memory safety is done on Windows** (balloon case passed, 2M run completed; VERIFY 298
   closed). Left: §6's speed comparison at full speed, and the top-k row's "passes over C 0".
3. **Open rows**: 447 (a deleted sprinkled file's space comes back 15-50 s later on Windows: find
   what the asynchronous close still has to write after the write-behind's passes; a dense file
   filled in one pass takes 1-2 s), 445, 446's comparison wording, 448, 443 / 444 (deferred), 424 (float64 D * column 3.5x here), 425 (at NumPy's speed here: Linux 7-22x),
   411 (bool symmetric + row 5.7x, in a matmul 4.7x the dense product: write the bool operand out
   as dense bits and take the popcount kernel, ~19 ms against 76 at n = 2000), 412, 409, 422
   (negated / scaled float16 exports 3.7x, complex32 ~8x), 305 (the maintainer's), 311, 284, 323
   (not R1), 314, speed leads 277, 280, 330, 331, 345. All under the 10x bar on Windows.
4. Re-measure "no operation takes seconds" (R1.md §5) with `tests.atlas.timing`, quiet machine.

## 4. Notes for either machine
- `tools/int_sweep.py [seed]`: every integer dtype pair x integer structures x `+ - * @` with
  extreme values against exact integers. A VALUE line is a bug; the 3 RAISE lines (seed 5200)
  are the documented product range rule (the same on the old build).
- `tools/extreme_sweep.py` (`PYTHONPATH="python;."` on Windows): 15 lines, all strict_triangular
  with f64huge: documented structural zeros under inf (the same on the old build).
- **Windows** (the maintainer's PC, in use while agents work): `vcvars64.bat` (VS 2022), `cmake
  -S . -B build/win_msvc -G Ninja -DCMAKE_BUILD_TYPE=Release`, `cmake --build build/win_msvc`,
  copy `_pycauset.pyd` into python/pycauset; VS 18 (`C:\Program Files (x86)\Microsoft Visual
  Studio\18\BuildTools`) into build/win_msvc18, compile only, after a header change.
  Temperatures: LibreHardwareMonitor's CSV log (`%USERPROFILE%\Tools\LibreHardwareMonitor`).
  Bash scripts that run while you edit them break (bash reads them as it goes): write a new file.
- Windows frees a deleted, just-unmapped big file's space lazily (minutes): two scale runs back
  to back can hold both files on the disk at once.
- **Testers hold a private copy of the package** (`cp -r python/pycauset <scratch>/pkg/`).
- `tools/pytest_shards.py` exits 1 when no `timed` test is selected (the atlas): read the counts.
- CI runs `-m "not timed"`; the sanitizer job skips every timed test; wheel tests too.

## 5. Questions for the maintainer (open)
- **The named Pauli-Jordan function** (one of the five additions): its name and what it returns.
  It blocks R1.
- **305**: float16 (and complex32) times a complex Python scalar: complex32 or NumPy's complex64?
- **297**: `(A * 1e10) * 1e-20` of 1e300 is inf now, as NumPy's. Say so if you wanted the fold.
- **Block width 4 as the default** and the block solver in RAM: fine for R1?
- **94**, **77**, the zero signs (94 / 132 / 118 / 179 / 219 / 284), **201**'s sum digits,
  **58**'s uint64 side effect: their VERIFY rows.

## 6. Branch, pushing, the maintainer
Work on `main`, commit and **push to `main` without asking** (maintainer, 2026-12-07); before a
push: `git fetch`, check `origin/main` is an ancestor (fast-forward), and that no sanitizer run is
in progress (a push cancels it). Look at CI after every push (~16 min; ~25-35 when a header every
unit includes changed). No PyPI uploads. **Keep working without being told to continue**; stop
only for a decision that is the maintainer's. At the end of a turn: done, next, plan health, in
plain words. **Never open a plot or browser window.**

## 7. Gates (before every commit)
```
PYTHONPATH=python python tools/pytest_shards.py 4 tests/engine tests/blockmatrix -q -p no:cacheprovider
PYCAUSET_LAZY=0 PYTHONPATH=python python tools/pytest_shards.py 4 tests/engine -q -p no:cacheprovider
PYTHONPATH=python python tools/pytest_shards.py 4 tests/atlas -q -p no:cacheprovider
ruff check $(git ls-files python tests benchmarks tools | grep '\.py$')
PYTHONPATH=python python tools/gen_stub.py --check
NO_MKDOCS_2_WARNING=1 mkdocs build --strict      # never -q
```
Run them in the background, each step's output in its own file; **never build while they run**.
After a binding change: `tools/gen_stub.py`; after a docstring change: `tools/gen_api_docs.py`.
A test that changes a process-wide setting restores it; the write-behind's counters are shared by
every test in a process (flush with `_write_behind_flush_now()` before resetting its stats).

## 8. Working rules
- **Safety is the product's job** (maintainer, 2026-12-07): no external tool makes a run safe;
  PyCauset's own guards do, and `tests/scale/test_memory_safety.py` proves it. (A watchdog may
  still fence a run as a last resort; if it fires, the run failed.)
- Every fix: a regression test that fails before the fix (check it against the old build), its
  docs in the same commit; comments say what and why, never which session. A test asserting a
  wall-clock bound carries `@pytest.mark.timed`.
- No finding is explained away: fixed, deferred (listed) or accepted by the maintainer.
- Testers: docs-only Agent subagents (they may not read the sources or tests); every finding
  re-run by the session before acting on it.

## 9. Not R1 (R1.md §7, R2.md)
Coordinates instead of stored causal matrices and a new operator layer (R2.md); block products
for other classes; explicit reads on Linux; fast save; Ctrl-C with resume; AVX-512; `diagonal` as
a view; the poset builder; BlockMatrix; a finer ParallelFor grain for Ctrl-C in long loops.
