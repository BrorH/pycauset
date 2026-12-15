# `review/`: Codebase Review & Health Overhaul workspace

This directory coordinates the review, cleanup and restructuring of PyCauset that started on
2026-11-24. It is written for **agents and humans picking up the work cold**. Read this file
first, then the ones it points to.

## Read in this order
**Start with [R1.md](R1.md)** (what R1 is, the definition of done, the work queue: it wins over
every other file here), then **[NEXT.md](NEXT.md)** (the current handoff: machines, gates,
working rules, state). Everything else is reference, read for the item you pick up:

- `documentation/project/protocols/Adding Operations.md` and `Adding Types.md`: the procedures
  every change to an operation or type follows.
- `documentation/internals/Architecture.md`: the map of every moving part.
- [VERIFY.md](VERIFY.md): the findings list (every surprise found by a check the project's own
  tests did not make, with its status).
- [LOG.md](LOG.md): session-by-session history.
- [R2.md](R2.md): R2 planning. [TESTERS.md](TESTERS.md): the docs-only tester briefs.
  [CODE_REVIEW.md](CODE_REVIEW.md) and `codereview/`: the repo-health code review.
- [WINDOWS_RUN.md](WINDOWS_RUN.md), [WINDOWS_TEST_NOTES.md](WINDOWS_TEST_NOTES.md),
  [LINUX_TEST_NOTES.md](LINUX_TEST_NOTES.md): runs and test notes on those machines.

Closed workstreams (PLAN, FINDINGS, INVENTORY, TESTS, DEADCODE, BASELINE, RESTRUCTURE, areas/,
drafts/, verify_repro/, scripts/) are in git: `git show review-archive:review/<file>`.

## Directory layout
```
review/
  README.md              this file
  R1.md                  what R1 is, definition of done, work queue: start there
  R2.md                  R2 planning: decisions so far, estimates (nothing started before R1 ships)
  NEXT.md                the current handoff (rewritten each session, short)
  VERIFY.md              the findings list: fixed / open / accepted, with sources
  LOG.md                 session log
  TESTERS.md             the docs-only tester briefs (random programs, a physicist, large sizes)
  CODE_REVIEW.md         the repo-health code review: report and decisions
  codereview/            the review's data (file inventory and its generator, findings)
  features/              specs for features accepted into the overhaul (LAZY, VALUE_BOUNDS, ATLAS,
                         BIT_PLANES, DERIVED_CACHE, ONE_OPENBLAS, INTERRUPT_RESUME, ...)
  atlas/                 the operation atlas and timing reports (written by tests/atlas)
  WINDOWS_RUN.md         the first Windows run
  LINUX_TEST_NOTES.md    test notes from a Linux machine
  WINDOWS_TEST_NOTES.md  test notes from a Windows machine
```

## Rules for anyone working here
1. **Log every session** in LOG.md: what you did, what you found, what's half-done.
2. **Every issue found by a check goes in VERIFY.md** (fixed with its regression test, open, or
   accepted by the maintainer with the date). The older ids `F-001`... stay valid as names; their
   file is `review/FINDINGS.md` at the tag `review-archive`. Never reuse ids.
3. **Keep `documentation/internals/Architecture.md` true.** If your change moves, adds, deletes or rewires a
   component, update the map in the same commit. Undocumented code is lost code.
4. **Pre-alpha policy:** no backwards-compat shims. Removing something means
   removing its code, tests and docs entirely. Git is the archive.
5. **Behaviour-preserving moves and logic changes go in separate commits.**
6. **Regression test first** for every bug fix.
7. **GPU/CUDA is on hold:** the code is in `experimental/cuda`; don't invest in it.
8. **Disk and RAM safety:** never run doc examples or large-N scripts without a size cap
   (`tests/scale` and NEXT.md say how heavy runs are fenced).
9. **Roles:** the maintainer is creative director (product scope, what PyCauset
   offers); the technical lead decides technical questions and records them in R1.md §8.
   Ask the maintainer only product questions, in plain language.
10. **R1 priority is the engine** (linear algebra, NumPy parity, storage). Physics
   gets smoke tests and glaring-bug fixes only until after R1.
11. **Guesses may inform, never decide.** Results (values, dtypes, success/failure) must be
   deterministic and exact: no sampling or heuristic may change them. Guesswork *is* welcome
   where it can't make a result wrong: warnings ("this may overflow"), advice, diagnostics, and
   explicit statistical operations whose documented purpose is to sample (a future
   `pc.sample_mean`, say). If a value can't be guaranteed, accept the larger dtype or raise.
12. **Dead code is a first-class target.** CI runs `tools/check_dead_code.py`; if you touch a
   file, remove the code nothing references.

## Current status
R1.md §5 (the definition of done) and NEXT.md §2 (where R1 stands). Do not keep a status
narrative here.

## Keeping the records healthy
- **One governing page** (R1.md), short, edited in place. A maintainer decision changes R1.md
  (and the Roadmap / docs it affects) in the same commit, plus one line in R1.md §8.
- **NEXT.md is rewritten, not appended**, at the end of each session, under ~120 lines.
- **LOG.md is the only append-only file**; keep an entry to what the next agent needs (what
  changed, numbers, what is half-done), not a narrative.
- **Code comments carry no session numbers or review ids**; commit messages do.
- Before starting work, check that R1.md, NEXT.md and the Roadmap agree; fix drift first.

## When the overhaul is finished
VERIFY.md becomes the project bug log, and this directory is deleted.
