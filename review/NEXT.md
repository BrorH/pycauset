# NEXT: start here (written 2026-12-11, end of session 25, the maintainer's Windows PC)

This file is the current state only. **Rewrite it at the end of each session (keep it under
~160 lines); never append history to it.** History goes in LOG.md, decisions in R1.md §8.
Older handoffs are in git (`git show <commit>:review/NEXT.md`): session 24's is 9663f321.

## 0. Takeover in one paragraph
Session 25 ran the repo-health code review (brief: `HANDOFF_CODE_REVIEW.md` at the tag
`review-archive`; report:
**`review/CODE_REVIEW.md`**). Nine area reviewers, each checked by an independent refuter, gave
171 findings; 103 were applied (dead code, history comments, stale CI / build wiring, contract
fixes) and six bugs fixed with regression tests (det with an inf and a zero pivot, Ctrl-C in a
sprinkle's serial phase, set_backing_dir onto a file, causal-matrix validation exporting the
whole matrix, CausalSet's spacetime check, inconsistent size / index parsing). The large file
splits are proposed for R2's start (CODE_REVIEW.md Part B). Part A answers the maintainer's
question about how the project is run: keep R1 on the markdown system, move state to GitHub
Issues + a Projects board and checkable rules to hooks / CI / skills at R2's start. The
maintainer dropped the two clean testing rounds (R1.md §8, 2026-12-11 night).

## 1. Read, in this order
1. `CLAUDE.md`. 2. **`review/R1.md`** (§8 decisions win). 3. This file.
4. `review/CODE_REVIEW.md` (the review: what was done, what is proposed, what is the maintainer's).

## 2. Where R1 stands
- **Deadline 2026-12-24.** The work queue (R1.md §6) and the code review are done. Open: the
  maintainer's answers to CODE_REVIEW.md "For the maintainer to decide", the documentation update
  (the maintainer runs it with Ultracode), the release lines.
- **The rule since 2026-12-11 (R1.md §8):** no more dtype x structure x view polishing. Fix only
  wrong results / crashes in core cells and any hang, freeze or data loss.
- **The PC froze on 2026-12-11 18:20-18:30** with the disk at 100% while test suites ran as four
  processes side by side (review/WINDOWS_TEST_NOTES.md, last entry). Until that is understood,
  run the gates **one process at a time** on this machine (§7).

## 3. Next, in order
1. CODE_REVIEW.md's decisions are all answered (R1.md §8, 2026-12-11).
2. **The documentation: in progress. Read `review/HANDOFF_DOCS.md` first**: the maintainer's
   feedback of 2026-12-11, the rules, and the work left. (Earlier note: the documentation update: done 2026-12-11 (home page and story, guides rewritten, 15
   how-to recipes, the file-format page, a routines tree, figures; every example runs in the
   doc-snippet test); the maintainer rejected its voice, see the handoff.)
3. Release lines (R1.md §5 honest docs (f)), reinstall on the maintainer's laptop from main, the
   maintainer's check, upload (the maintainer decides).
4. **At R2's start:** the move to GitHub tracking with a walkthrough for the maintainer
   (R2.md §1c, CODE_REVIEW.md Part A), then the proposed splits (Part B table).
5. **After R1, not worked on now**: VERIFY 424, 425, 411, 412, 422, 397, 305, 311, 284, 323, 314,
   277, 280, 330, 331, 345, 443, 444, 445, 448, 447, 455, MEMORY_SAFETY §6's full-speed
   comparison, R2.md §1a-§1b.

## 3b. Found by the documentation pass (2026-12-11; after R1 unless the maintainer says otherwise)
Documented as the code behaves; each is a candidate for R2's operator layer or a small fix:
- Results that lose their structure: `S @ S` and `inv(S)` of SymmetricMatrix, `cholesky` / `lu` /
  `qr` factors, `1j * HermitianMatrix`, `A - A.H` all return DenseMatrix; a SkewHermitianMatrix
  comes only from its constructor. `pc.hermitian(real)` returns a complex HermitianMatrix where
  the constructors refuse a real dtype.
- No `pc.get_backing_dir()`: a script that sets a temporary backing directory cannot restore the
  old one. `.copy()` of a seeded `causal_matrix` drops the seed (views and save / load keep it).
- Setters disagree on what they return (`set_memory_pool` the old value, `set_memory_threshold`
  / `set_memory_reserve` the new); `is_lazy` / `is_temporary` are properties, `is_transposed()`
  / `is_conjugated()` methods; `is_temporary` is True for RAM objects.
- Importing a transposed or negative-stride array is 2-3x slower than NumPy's copy (ms).
- `CausalSet` save writes the spacetime as MinkowskiDiamond unconditionally (one spacetime today).
- Unsourced numbers kept from older pages: the Ctrl-C stop times (0.5-1.3 s) and the 16 GB
  Linux memory-safety figures; re-measure or drop at the next measurement pass.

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
- None.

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
On the maintainer's PC run them **one process at a time** (`python -m pytest ...` instead of
`pytest_shards.py 4`): four at once saturated the disk and froze the machine (2026-12-11).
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
