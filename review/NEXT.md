# NEXT: start here (written 2026-12-11, session 24 start, the maintainer's Windows PC)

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
**The rule since 2026-12-11 (R1.md §8): no more dtype x structure x view polishing.** Fix only
wrong results / crashes in core cells and any hang, freeze or data loss; record the rest in
VERIFY.md as "after R1". Finish R1 fast.
0. CI is green on 9c27bac (the long-call commit: Linux, Windows VS 18, sanitizers, wheels) and
   on 29b0cf1. Rerun the 424 / 425 reproduction with `python -u` under a timeout once, only to
   rule out a hang (it sat with no output; probably buffered output).
1. **Queue item 13** (R1.md §6, by 12-13): bit matrices print 1 / 0; `pc.causet(C)`; `pc.plot(c)`;
   plotly required; the Causal Sets guide (spacetime wording; examples with results and a
   picture; note: the guide uses `x, y = 0, c.n - 1`, not x = y, but the pair may be unrelated
   for the seed: pick a related pair and show the output).
2. **Left of item 12**: a memory refusal before a LAPACK call that would not fit (an eigh at
   n = 40,000 must refuse up front, not swap the machine); the comparison message (446).
3. **Two testing rounds, aimed at a physicist's use** (TESTERS.md briefs, rewritten to this):
   the workloads (sprinkle, order methods, `C @ C`, Pauli-Jordan, eig / top-k, save / load, out
   of core), the causal-set API and docs, Ctrl-C at random moments of long calls (KeyboardInterrupt
   with nothing changed, or the full right result; no hang). Fast-tier dtypes only; no
   combinatorial fuzzing of storage-tier dtypes, views and classes. Round 40 seeds 5400-5599 for
   the workload fuzzer if used. Two clean in a row = release candidate.
4. Release lines (R1.md §5 honest docs (f)), reinstall on the maintainer's laptop from main,
   the maintainer's check, upload (the maintainer decides).
5. **After R1, not worked on now**: VERIFY 424, 425, 411, 412, 422, 397, 305, 311, 284, 323, 314,
   277, 280, 330, 331, 345, 443, 444, 445, 448 (dtype / class corners and speed leads), 447
   (Windows frees a deleted file's space late), 455 (a flaky Windows save / load race: fix only if
   it repeats), MEMORY_SAFETY §6's full-speed comparison, the top-k row's "passes 0" counter.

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
- CI runs `-m "not timed"`; the sanitizer job skips every timed test; wheel tests too.

## 5. Questions for the maintainer (open)
- Item 13's choices (the session's proposals, 2026-12-11): 1 / 0 for every bool-dtype object,
  not only causal matrices; `pc.causet(C)` reads a fully set diagonal as reflexive (dropped) and
  refuses a matrix that is not upper triangular (natural labelling is R2); plotly required.
- The dtype questions (305, 297, 94 / 132 / 118 / 179 / 219 / 284's zero signs, 201, 58) are
  after R1 under the 2026-12-11 rule: no answer needed now.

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
