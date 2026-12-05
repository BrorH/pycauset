# NEXT: start here (handover to the Linux cloud VM for the nightly run; written at the end of session 17, 2026-12-05, on the Windows machine)

This file is the current state only. **Rewrite it at the end of each session (keep it under
~130 lines); never append history to it.** History goes in LOG.md, decisions in R1.md §8.
Older handoffs are in git (`git show <commit>:review/NEXT.md`): session 15's Windows handoff
b9d661d; session 16's efcb2d9 (VM) and ac3a84e (to Windows).

## 1. Read, in this order
1. `CLAUDE.md`: build, test, the rules that are easy to break.
2. **`review/R1.md`**: what R1 is, the definition of done, the queue, **§8 decisions** (nine
   new ones on 2026-12-05). It wins over everything else in `review/`.
3. This file. 4. **`review/VERIFY.md`**: every finding of the verification phase, with its
   state. 5. **`review/drafts/INDEX.md`**: drafted fixes for the open entries, not applied.
6. LOG.md from "Session 17 (2026-12-05, Windows)" for the detail.

## 2. Where R1 stands
- **Deadline 2026-12-24** (the maintainer's subscription ends on the 25th). Calendar (R1.md
  §8): from 2026-12-18 only wrong results and crashes in core cells are fixed; last code
  changes 2026-12-21; release candidate and the maintainer's check 22nd-23rd; release 24th.
  **R1 ships when two testing rounds in a row find no wrong result in a core cell.**
- **Core cells** (maintainer): the fast-tier dtypes (bool, int8-int64, float32, float64,
  complex64, complex128) in dense, triangular (incl. the causal bits), symmetric,
  antisymmetric, Hermitian, diagonal, identity, vectors, and their views. Niche cells
  (unsigned / half dtypes, skew-Hermitian) fixed when cheap, else deferred in VERIFY.md.
  **BlockMatrix is experimental in R1** (docs say so; no further work on it).
- Boxes checked: Correct, Fast tier (Windows run of session 17), Workloads, Out of core,
  Build (core 105 -> 19 MB), Readable code, Installs. **Open:** Honest docs (f), *Verified
  beyond its own tests*, *the additions* (now four: named Pauli-Jordan function, Hermitian
  stays packed, NumPy 2.5's inf errors, Windows export list; the skew solver is after R1),
  *speed where it costs seconds* (per-element access and iteration within ~2-3x NumPy:
  fundamental, people loop; dense row gather `A[idx]` 6x slow at n = 8000).
- Today's API changes (maintainer): `pc.array` (vector or matrix by dimension), `pc.matrix`
  2-D only, `pc.causet(n)` positional, float16 with a wider float widens as NumPy.

## 3. Tonight's work, in order (the VM: build with tools/build.sh, GCC)
1. **CI** (`gh run list`): red first. efbfce4 carries the float16 promotion change (C++):
   check its run.
2. **Apply the drafted fixes** (`review/drafts/INDEX.md`, 124 rows, patches in
   `review/drafts/patches/`, full drafts and reviews in `verify_fixes.json`). Each was drafted
   on a9339992 by one agent and reviewed by another. Per entry: use the reviewer's corrected
   patch when there is one ("changes" in the index; read its listed problems in the JSON and
   check they are addressed); `git apply --check` first (drafted on a CRLF checkout: add
   `--ignore-whitespace` if needed); some entries say "code is in NN's combined patch" (42 for
   50a-50n, 44a for 44b-44e, 51a for 51b-51g): apply the combined one once. Append the
   `_test.py` file to tests/engine/test_regressions.py, check it FAILS before the code change
   and passes after, build, gates, mark the VERIFY entry fixed with the test's name, commit
   in batches of a few entries. **Where a draft is needs-maintainer or carries a maintainer
   question, apply the conservative choice it drafted and list the question in VERIFY.md
   under a new heading "Questions for the maintainer"** (the main ones: 24b, 38, 42, 46, 47,
   49; the index's last section has all 42). Order: wrong values first (40, 41, 23, 24a, 32,
   48, 21, 25, 22), then calls that raise (27, 28, 30, 34, 35, 36, 43, 44), then arguments
   and messages (42, 50, 51, 6, 7), then docs (12-15, 37, 39, 45, 53). **The maintainer answered the main ones
   (R1.md §8, 2026-12-05 night): 47 raise, 46 verify on load by default (apply the draft),
   42 refuse, 38 one rounded value by every route (needs code: the draft is analysis only),
   24b stays Hermitian with the diagonal's imaginary part a structural zero (needs code),
   49 deferred (docs: state the practical dimension limit; do not change the sampler).**
3. **Speed designs** (`review/drafts/speed_designs.json`, all three finished; each is a
   design plus an adversarial review with its problems listed):
   - **Element access** (reviewed sound, 10 problems to address): part 1 removes waste in the
     pybind path (an empty NumPy array built on every key: ~0.45 us), part 2 installs CPython
     mapping slots for `M[i, j]`, `v[i]` and their writes (projected 0.04-0.12 us, NumPy
     0.06-0.13). Extend the same to iteration (`for x in v`, `for row in M`, so `enumerate`).
     Correctness test over every core dtype, class and view; Windows timing later.
   - **Fancy / mask indexing** (reviewed NOT sound as drafted: 9 problems, the review gives
     the corrections, keep its core idea: one copy-on-write check, then pointer loops).
   - **Save** (reviewed sound): apply the patch, **keep the fsync** (the durability step chosen
     deliberately in F-129; it is most of what is left, a few ms a save, and the maintainer's
     rule makes milliseconds not matter). Small saves stay a few ms; large ones are near
     np.save already.
4. **More random testing rounds** (the main work of the phase): independent agents that may
   not read tests/ or the C++ sources, each on a snapshot copy of the package (not the
   working tree), new seeds, sizes and scopes. Not yet covered: out-of-RAM sizes, pickling /
   multiprocessing, the bindings' error paths, Ctrl-C during long runs, Linux at 4 threads.
   Earlier testers' code to borrow: `review/verify_repro/` (fuzz/fz.py, causet/).
5. `python -m tests.atlas.large` (36 min on Windows; now judges its ill-conditioned cells by
   residuals) and `python -m pytest tests/scale` (9 min) after kernel changes.

## 4. Still running on the Windows machine at handover (results come later)
- **Deliberate-bug run** (mutation testing) in the detached worktree
  `C:/Users/ireal/Documents/Projects/pycauset_mutants`; its missed mutants become tests.
- **The large-size random tester** (200-6000, every thread count, file-backed).
The Windows session records their results in VERIFY.md / LOG.md and pushes: **pull before
starting and before every push** (`git pull --rebase`); keep commits small.

## 5. Branch, pushing, the maintainer
Work on `main`, commit and push to `main`; no pull requests. **Push rarely, in batches.**
Before a push, look for a sanitizer run in progress: a push cancels it. A prose-only push
starts no sanitizer run. Look at CI after every push (~6 min; ~35 when a header every unit
includes changed). No PyPI uploads until the release. **Keep working without being told to
continue**; stop only for a decision that is the maintainer's. At the end of a turn: what was
done, what is next, how the plan looks, in plain words; product questions high level; say
plainly when the maintainer is wrong. **Never open a plot or browser window** (figures go
to files; tell agents the same). **Absolute time is what counts** for speed (microseconds
and milliseconds on small inputs do not matter; seconds do), except per-element access and
iteration, which must be fast because people loop.

## 6. Gates (before every commit)
```
PYTHONPATH=python python -m pytest tests/engine tests/blockmatrix -q -p no:cacheprovider
PYCAUSET_LAZY=0 PYTHONPATH=python python -m pytest tests/engine -q -p no:cacheprovider
PYTHONPATH=python python -m pytest tests/atlas -q -p no:cacheprovider
ruff check python tests benchmarks tools
PYTHONPATH=python python tools/gen_stub.py --check
NO_MKDOCS_2_WARNING=1 mkdocs build --strict      # never -q
```
Windows, last run (a9339992): 7,498 passed / 13 skipped; lazy off 7,370 / 68; atlas 48.
After a binding change: `tools/gen_stub.py`; after a docstring change: `tools/gen_api_docs.py`.

## 7. Working rules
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

## 8. Leads that are not R1 (details in LOG.md, R1.md §7)
The read path without memory mapping (~1.7x on every out-of-core pass; the maintainer wants
disk-bound work to count: decide after the bug list whether it fits before the 21st); the
real skew-symmetric solver; AVX-512 kernels; `diagonal` as a view; the R2 poset builder
(Roadmap); BlockMatrix beyond experimental; resume after power loss.
