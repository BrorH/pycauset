# `documentation/dev/`: plans, the bug catalog, design records

Working records for whoever develops PyCauset. They name decisions, dates and record numbers,
so they are not part of the documentation site (`exclude_docs` in `mkdocs.yml`) and are not
checked by `tools/check_docs_style.py`. The site's developer pages (`documentation/internals/`,
`documentation/project/`) describe how the code is; these files say what is planned, what is
broken and why the code is built the way it is. How the code fits together is the engine map,
[../internals/Architecture.md](../internals/Architecture.md), and its chapters.

| File | What it is |
|---|---|
| [R2.md](R2.md) | **the plan for Release 2**: its scope in order (§0, it governs), the decisions behind it, estimates, open questions |
| [FINISH_R2_WEEK.md](FINISH_R2_WEEK.md) | **the plan of record until 2026-12-24 22:00 Paris**: memory and disk as one system, the scorecard, the lanes' queues (live state: issue #216) |
| [DOGFOOD_LOG.md](DOGFOOD_LOG.md) | the docs-dogfooding rounds (one per release: a fresh agent builds one new thing from the documents alone and logs every guess; protocol: Docs Dogfooding): what was built, how many gaps, and the kind due next |
| [PATTERN_REVIEW_R2_WEEK.md](PATTERN_REVIEW_R2_WEEK.md) | the memory week's findings (catalog 468-617) grouped by root cause: the rule that removes each group, what removed it, what is still open |
| [BUG_CATALOG.md](BUG_CATALOG.md) | the bug catalog: every finding by number ("catalog 424"), fixed (with its regression test), open, or accepted (with the date). Generated from `catalog/` (one file per finding): do not edit it |
| [R1.md](R1.md) | the record of Release 1 (0.8.0, 2026-12-15): what it promised, its definition of done, and its decisions (§8), which stand until R2.md changes them |
| [Dtype Exceptions.md](Dtype%20Exceptions.md) | every compile-time type branch outside the dtype rulebook that `tools/check_dispatch.py` counts: where it is, what it tests, why it stays |
| `design/` | one design record per feature (the operator layer, the order layer, the dtype tiers, lazy evaluation, value bounds, the derived-value cache, memory safety, explicit reads, explicit I/O everywhere past RAM (`EXPLICIT_IO.md`, decided 2026-12-22), Ctrl-C with a choice and resume, the block eigensolver, eigenvalues and eigenvectors past RAM (`EIGEN_PAST_RAM.md`, a design with its baseline, 2026-12-23), the BLAS, the atlas, bit planes, Pauli-Jordan spectra, fields on relations; the residency audit of 2026-12-18; the audit of the "how to add" documentation of 2026-12-21 (`ADDING_THINGS_AUDIT.md`: what it fixed and what is open); the memory plan, its proposed revamp; vectors as ndim-1 matrices, `VECTORS_AS_MATRICES.md`, a design awaiting a decision): why it is built this way, alternatives, measurements. Code comments cite them |
| `atlas/` | the operation atlas (`ATLAS.md`, `atlas.json.gz`: the regression snapshot `pytest tests/atlas` compares against) and the timing tables (`TIMING.md`, `TIMING_WIN.md`), written by `tests/atlas`. Do not edit by hand |

How to keep them:

- **R2.md is edited in place**, not appended to. A decision changes R2.md (and the Roadmap or
  the docs it affects) in the same commit.
- **A finding gets the next free number** and keeps it; numbers are never reused. It is one file,
  `catalog/<number>.md`; [Testing and Bug Tracking](../project/protocols/Testing%20and%20Bug%20Tracking.md)
  has the procedure. Nobody edits BUG_CATALOG.md: CI rebuilds it on r2 after each merge, so two PRs
  that each add a finding do not conflict.
- **A new feature's design note goes in `design/`** (Adding Operations, "No family fits"). When the
  feature is built, its internals page holds the description of record and the note keeps the
  why.
- Code comments carry no session numbers or record ids; commit messages do.

## History

These files and the rest of the R1 review workspace (`review/`: the session log `LOG.md`, the
handoffs `NEXT.md`, the repo-health code review `CODE_REVIEW.md` and its data, the tester
briefs, the Linux and Windows test notes, the first Windows run `WINDOWS_RUN.md`, the
documentation workflow) are in git as they were on the day the workspace was dismantled:

```
git show cdc4319:review/LOG.md          # any file: git ls-tree -r --name-only cdc4319 review/
```

The older closed workstreams (PLAN, FINDINGS, the verification reproducers) are at the tag
`review-archive`. Where a record here names `LOG.md`, `NEXT.md`, `CODE_REVIEW.md` or a test-notes
file, it means that copy.
