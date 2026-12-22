# What changed on r2, and where to return to

One short page for picking r2 up after a busy stretch: the restore points, what changed and why,
and the debts left behind. The plan of record is [FINISH_R2_WEEK.md](FINISH_R2_WEEK.md); the
wrong results still open are in [BUG_CATALOG.md](BUG_CATALOG.md). Last updated 2026-12-22, 13:00 UTC.

## Restore points

Each is an r2 commit that passed the merge gate (r2 is never force-pushed, so the commit stays): CI green on the PRs it contains,
the engine and block-matrix suites (both lazy modes), the atlas and the read gate no worse than
the committed snapshot. "Passed the gate" is not "free of wrong results": the ones known at the
time are listed with it.

| Name | Commit | What it contains | Known wrong at the time |
|---|---|---|---|
| `r2-gated-2026-12-22` | `5ee3a67` | the access planner through step 5 and the reductions' column lanes (348), the write sink, the scan family, block-matrix fixes 355 / 361 / 363 | int `min % -1` crashes (SIGFPE); int64 products off by one near 2^53; in-place `^=` / `-=` cases and `out=` of comparisons with a bit operand (catalog, W4-W7) |

To go back: `git switch -c rescue 5ee3a67`. Tag it once (`git tag r2-gated-2026-12-22 5ee3a67`, then push the tag) if a name helps.
`main` (2026-12-18) is far behind r2 and is not a restore point for this work.

## The week in numbers (r2, 19 to 22 December)

| Area | Net lines | Note |
|---|---|---|
| Engine (src, include) | 48,279 -> 56,433 (+17%) | 125 engine PRs: 107 grew it, 11 shrank it |
| Tests | +6,543 | proof harnesses (expression fuzz, linear algebra proof), read and write tests |
| Documentation | +14,542 | about 11,000 of it the generated atlas (ATLAS.md) |
| Benchmark database | +720 runs (34 MB) | every run is kept (BENCHMARKS.md, "The database") |

## What changed, and why

The week had one goal: memory and disk behave as one, on Linux and Windows. A result is written
to disk once, at disk speed; a file is read about once per pass; the engine reads the blocks it
needs, not what the pager faults in; one budget decides RAM or disk. What landed for it:

- **One write path.** Results past the memory go through one sink (`RangeWriter`) that writes
  stripes in file order, on both systems.
- **The access planner.** `include/pycauset/math/Access.hpp`: `access::Layout` is the one place
  that computes stored offsets, and products, solves, gathers, masks, conversions and reductions
  take their rows from it in stored order ([ACCESS_PLANNER.md](design/ACCESS_PLANNER.md)).
- **The memory plan, steps 4 to 11.** A tiled product and a panel product past the RAM, lazy
  results read by panels, `A += x` and `out=` written into the matrix, a write-behind held in the
  memory budget ([MEMORY_PLAN.md](design/MEMORY_PLAN.md)).
- **The read gate.** Every atlas cell's reads of its storage are counted and compared with a
  budget, so a change that reads too much fails a test instead of a benchmark.
- **Proof.** An expression fuzz against NumPy, a linear-algebra backward-error proof, and the
  atlas's past-memory column. They found the wrong results listed in the catalog.
- Also: the scan family (`cumsum`, `cumprod` and their nan forms), one GIL and Ctrl-C path in
  progress, Windows SSE2 / AVX lanes for loops MSVC leaves scalar.

## Debts left behind, and the moves that pay them

The four design reviews (project notes, `analysis/summary.md`) found one pattern behind most of
what is wrong: a shared piece gets built and the old sites are not all moved onto it. At r2
`4f6df32` that left twelve operand ladders in the bindings, fourteen places that ask the memory
budget, nine copies of "give me the next stored rows" and three ways to write a result.

Since 22 December moving the old copies comes before new features (Bror, 11:13 UTC). The moves,
their owners and their real net lines are tracked in the project's `week-plan/consolidation.md`.
Explicit reads and writes for every operand past the RAM are part of R2 (Bror, 11:51 UTC): one
`StoredRows` source (layout x route x policy) for every streamed operand, the `RangeWriter` sink
for every streamed result, and the plan deciding resident or streamed once per call; the old
panel loops, `keep_resident` for streamed data and most of the write-behind go. The
vectors-as-matrices move (about 2,000 lines fewer) waits until after the week because it has no
safe halfway point; its design is [VECTORS_AS_MATRICES.md](design/VECTORS_AS_MATRICES.md).

## The rules that keep it from happening again

Growth is fine; second copies are not (Bror, 22 December). `tools/check_pr_rules.py`, on every PR:
a migration does not grow the engine; a PR that grows it by more than 150 lines names the shared
piece it extends (or why none fits) and carries the `net-positive-ok` label; an engine PR that adds
a file or more than 60 lines changes its page under documentation/ (or carries `docs-unchanged`).
`tools/check_dispatch.py` ratchets, per file, the structure, dtype and class questions outside the
shared layer, and `tools/check_memory.py` the memory-and-disk decisions outside core/ (budget
questions, read and write loops, raw file I/O): none may be added, and each count only falls.
