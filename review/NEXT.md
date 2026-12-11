# NEXT: start here (written 2026-12-11, end of session 24, the maintainer's Windows PC)

This file is the current state only. **Rewrite it at the end of each session (keep it under
~160 lines); never append history to it.** History goes in LOG.md, decisions in R1.md §8.
Older handoffs are in git (`git show <commit>:review/NEXT.md`): session 23's is 1dd546cd.

## 0. Takeover in one paragraph
Session 24 (Windows, the maintainer at home) finished R1's work queue. Top-k eigenpairs were
pulled into R1 by the maintainer and are done and tested hard: `pc.eigh / eig / eigvalsh /
eigvals` with `k`, out of core (VERIFY 460-463). Then came a documentation pass (465), the
maintainer's Windows notes (464, the parts they chose; the rest is in R2.md §1b), and the last
queue items (466-467): sizes as whole-number floats, `c.L`, an up-front MemoryError for a dense
LAPACK call that cannot fit in RAM, NumPy's broadcast message for comparisons, and a Ctrl-C
sweep across long operations. The sweep found `solve` / `inv` at 3.2x NumPy at n = 9,000 (fixed:
0.8x). **The maintainer's plan from here (2026-12-11):** their own big code-base review, then
a documentation update (they will run it with Ultracode; do not start it unasked), then they
expect to call R1 complete.

## 1. Read, in this order
1. `CLAUDE.md`. 2. **`review/R1.md`** (§8 decisions win). 3. This file.
4. `review/VERIFY.md`, rows 458-467. 5. LOG.md, "Session 24".

## 2. Where R1 stands
- **Deadline 2026-12-24.** The work queue (R1.md §6) is done. Open: the maintainer's code review
  and what it finds, the documentation update, and the release lines.
- **The rule since 2026-12-11 (R1.md §8):** no more dtype x structure x view polishing. Fix only
  wrong results / crashes in core cells and any hang, freeze or data loss; record the rest in
  VERIFY.md as "after R1".
- **Definition-of-done boxes (R1.md §5):** the two clean testing rounds were 0 of 2 when the
  maintainer set the plan above; whether their code review replaces them is their call (§5).
- Measured today on the maintainer's PC (quiet machine): sprinkle n = 100,000 0.63 s; C @ C at
  n = 40,000 28 s; a lazy C @ C saved at n = 45,000 45 s (4.1 GB); eigh(iD, k = 10) 1.8-19x
  SciPy's eigsh (n = 1,000-10,000); inv / solve at n = 9,000 8.1 / 8.5 s (NumPy 10.1 / 10.9);
  every long operation stops within about 0.6 s of Ctrl-C except inside one LAPACK routine
  (documented, with a notice of the time left).

## 3. Next, in order
1. **The repo-health code review**, by a new Ultracode session: its brief is
   `review/HANDOFF_CODE_REVIEW.md` (placement, size, dead and outdated code, comments, the
   long-untouched files; and a recommendation for a work tracker and a better handover).
2. **The documentation update** (the maintainer runs it with Ultracode): not before they say so.
3. Release lines (R1.md §5 honest docs (f)), reinstall on the maintainer's laptop from main, the
   maintainer's check, upload (the maintainer decides).
4. **After R1, not worked on now**: VERIFY 424, 425, 411, 412, 422, 397, 305, 311, 284, 323, 314,
   277, 280, 330, 331, 345, 443, 444, 445, 448 (dtype / class corners and speed leads), 447
   (Windows frees a deleted file's space late), 455 (a flaky Windows save / load race: fix only if
   it repeats), MEMORY_SAFETY §6's full-speed comparison, the top-k row's "passes 0" counter,
   R2.md §1a-§1b (structure symmetry down to a repeated-eigenvalue warning, the rest of the
   maintainer's Windows notes).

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
- Do the two clean testing rounds of R1.md §5 still stand before R1 is called complete, or does
  the code review take their place?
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
