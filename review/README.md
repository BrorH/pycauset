# `review/`: Codebase Review & Health Overhaul workspace

This directory coordinates the full review, cleanup and restructuring of PyCauset
that started on 2026-11-24. It is written for **agents and humans picking up the
work cold**. Read this file first, then the ones it points to.

## Read in this order
**Start with [R1.md](R1.md)** (what R1 is, the definition of done, the work queue: it wins over
every other file here), then **[NEXT.md](NEXT.md)** (the current handoff: machines, gates,
working rules, state). Everything else is reference, read for the item you pick up:

- `documentation/project/protocols/Adding Operations.md` and `Adding Types.md`: the procedures
  every change to an operation or type follows.
- `documentation/internals/Architecture.md`: the map of every moving part.
- [PLAN.md](PLAN.md): the phases of the overhaul with their detail (mostly closed).
- [FINDINGS.md](FINDINGS.md): every concrete issue with ID, severity, repro and status.
- [RESTRUCTURE.md](RESTRUCTURE.md) §3: decisions made before session 13.
- [LOG.md](LOG.md): session-by-session history. [WINDOWS_RUN.md](WINDOWS_RUN.md): the first
  Windows run. INVENTORY, TESTS, DEADCODE, BASELINE: closed workstreams.

## Directory layout
```
review/
  README.md         this file
  R1.md             what R1 is, definition of done, work queue: start there
  R2.md             R2 planning: decisions so far, estimates (nothing started before R1 ships)
  NEXT.md           the current handoff (rewritten each session, short)
  HANDOFF_CODE_REVIEW.md  the brief of the repo-health code review (2026-12-11)
  TESTERS.md        the docs-only tester briefs (random programs, a physicist, large sizes)
  ARCHITECTURE.md   pointer: the map is documentation/internals/Architecture.md
  PLAN.md           phases & checklists
  FINDINGS.md       issue log, F-001...
  RESTRUCTURE.md    cleanup proposal + decisions
  INVENTORY.md      per-file catalog + review status
  TESTS.md          new test-suite design + migration rules
  DEADCODE.md       dead-code program (tools, pipeline, candidates)
  BASELINE.md       numbers + reproduction recipes
  LOG.md            session log
  areas/            per-area deep-review notes (Phase 3), one file per area
  deadcode/         snapshots of dead-code/coverage reports (regenerate per DEADCODE.md §2)
  features/         specs for features accepted into the overhaul (LAZY, VALUE_BOUNDS, ATLAS, BIT_PLANES,
                    DERIVED_CACHE, ONE_OPENBLAS)
  probes/           runnable investigation scripts (candidates to become tests)
  scripts/          inventory generator, coverage analysers (Python + C++)
```

## Rules for anyone working here
1. **Log every session** in LOG.md: what you did, what you found, what's half-done.
2. **Every issue gets an F-id** in FINDINGS.md before or alongside its fix. Fix
   commits mention the id (`fix(F-001): ...`). Never reuse ids.
3. **Keep `documentation/internals/Architecture.md` true.** If your change moves, adds, deletes or rewires a
   component, update the map in the same commit. Undocumented code is lost code.
4. **Pre-alpha policy:** no backwards-compat shims. Removing something means
   removing its code, tests, docs and plan references entirely. Git is the archive.
5. **Behaviour-preserving moves and logic changes go in separate commits.**
6. **Regression test first** for every bug fix, ideally promoted from a probe.
7. **GPU/CUDA is on hold:** inventory it, don't invest in it.
8. **Disk safety:** never run doc examples or large-N scripts without the size caps
   described in BASELINE.md.
9. **Roles:** the maintainer is creative director (product scope, what PyCauset
   offers); the technical lead decides technical questions and records them in
   RESTRUCTURE §3.1. Ask the maintainer only product questions, in plain language.
10. **R1 priority is the engine** (linear algebra, NumPy parity, storage). Physics
   gets smoke tests and glaring-bug fixes only until after R1.
12. **Guesses may inform, never decide (maintainer, 2026-11-24, clarified).** Results
   (values, dtypes, success/failure) must be deterministic and exact: no sampling or
   heuristic may change them. Guesswork *is* welcome where it can't make a result wrong:
   warnings ("this may overflow"), advice, diagnostics, and explicit statistical
   operations whose documented purpose is to sample (a future `pc.sample_mean`, say).
   If a value can't be guaranteed, accept the larger dtype or raise.
11. **Dead code is a first-class target** (DEADCODE.md). If you touch a file, check
   its never-executed list.

## Current status
R1.md §5 (the definition of done) and NEXT.md §6 (the state). Do not keep a status
narrative here.

## Keeping the records healthy (session 13)
The workspace grew to ~21,000 lines in two weeks, and decisions recorded in one file went
stale in others. So:
- **One governing page** (R1.md), short, edited in place. A maintainer decision changes R1.md
  (and the Roadmap / docs it affects) in the same commit, plus one line in R1.md §8.
- **NEXT.md is rewritten, not appended**, at the end of each session, under ~120 lines.
- **LOG.md is the only append-only file**; keep an entry to what the next agent needs (what
  changed, numbers, what is half-done), not a narrative.
- **Code comments carry no session numbers or review ids**; commit messages do.
- Before starting work, check that R1.md, NEXT.md and the Roadmap agree; fix drift first.

## When the overhaul is finished
(ARCHITECTURE.md has moved into `documentation/internals/`.) FINDINGS.md becomes the
project bug log, and this directory is deleted.
