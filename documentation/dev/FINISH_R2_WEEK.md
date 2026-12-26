# Finishing the week: one story, one list (written 2026-12-19, 23:50 Paris)

Read this first. It replaces the project's `week-plan/PLAN.md` as the plan for the rest of the week (PLAN.md and the briefs
stay as reference). All times are Paris time. The usage runs out **Thursday 24 December, 22:00**.

## 0. The goal, in your words (19 December, 23:48)

"Our work and focus is to unify the memory and the disk behavior before Thursday, making sure
that things build to disk correctly in the right speed, that we read at the right speed, we read
the right blocks." That is the only goal until Thursday 22:00. Every item below serves it in one
of four ways, and each item says which:

- **[write]** a result goes to disk only when it must, once, at disk speed;
- **[read]** a file is read at disk speed, about once per pass the algorithm needs;
- **[blocks]** the engine reads the blocks the operation needs (tiles, panels, strips), not what
  the pager happens to fault in;
- **[one rule]** one budget and one plan decide RAM or disk, the same way on Linux and Windows.

Anything that serves none of the four is not this week's work (section 6).

## 1. The story in one paragraph

PyCauset's promise is "NumPy for causal sets, also when the matrix is bigger than your RAM". On
Friday the week turned, on purpose, from adding NumPy functions to testing that promise, and the
test failed in two ways: the engine decided where data lives in six places with six different
rules, and it let the operating system's pager do the out-of-core work, so many operations read a
file dozens of times or filled the machine. Everything since then is one project with one
question: **does every common operation on a matrix larger than the RAM finish safely, reading its
data about once, on a real machine?** The memory plan (`MEMORY_PLAN.md`, steps 1-11) is the fix,
the bug hunt is the measurement, and the freeze guard is the safety net. The week is done when a
fixed list of operations, the **scorecard** below, has been measured old-vs-new at real scale on
the cloud and on your PC, and every row is either fixed or explicitly deferred with a reason.

## 2. Why the last days felt like chasing ghosts (and what changes)

Three honest causes:

1. **Measurements under an artificial memory cap.** Until Saturday most out-of-core numbers came
   from a 1-3 GB cgroup. That cap exaggerated some problems and hid others: several claimed
   speedups did not hold at a real 17 GB on a 15 GB machine, and `A + A.T` looked fine under the
   cap while it took over 25 minutes for real. Work went into problems the cap had made up.
2. **No finish line.** The bug catalog grew by about 80 entries (468-546) with no rule for when
   the hunt is over, so each thread found the next thing and chased it.
3. **Linux and Windows in turns.** Windows runs happened whenever a question came up, so the
   work seemed to jump between machines. From now on both machines measure the same scorecard,
   the PC whenever it is on, as one goal with two columns.
4. **Too many queues at once.** Eight workstreams started on Thursday and were paused halfway on
   Friday for the memory focus. Their finished PRs (142, 146, 198) and patches are still lying
   around, so the board looks busier and messier than the work really is.

What changes from tonight:

- **Only one kind of number counts:** old build against new build, in the same session, on the
  same file, with no cgroup cap, past the real RAM (the cloud's balloon at about 3x, or your PC),
  recorded in `benchmarks/db`. Caps are kept only for correctness tests (`test_no_quadratic_ram`),
  never for speed claims. Today's real gains by that rule: step 6 (PR 212), `A @ A` past RAM
  (354 s vs 1,303 s), `A @ X` thin (507 s, 40 passes, down to 10.8 s, 1 pass), and since tonight
  `A + A.T` (39 s vs over 600 s) and `A.T.copy()` (50 s vs over 600 s) at 3.3x RAM.
- **One finish line:** the scorecard (section 4). A thread's work is done when its scorecard rows
  are green, not when the catalog runs dry.
- **Three lanes, never more** (section 3), each with its own ordered queue and a hand-off at every
  merged step.
- **A new issue does not redirect the work** (section 5a): it gets a slot in the queue, and the
  queue keeps going.

## 3. The three lanes (at most 3 threads at any time)

| Lane | One thread at a time | Owns | Finish line by Thursday |
|---|---|---|---|
| **A. Build** | memory plan steps | engine code of `MEMORY_PLAN.md` steps 7-11 | steps 7, 8, 9, 11 merged; 10 if time |
| **B. Prove** | real-scale measurement | the scorecard, `residency.py`, the PC runs, the catalog (BUG_CATALOG.md and its mirror) | every scorecard row measured old-vs-new on cloud and PC |
| **C. Land and write** | short, part-time | stale PRs, benchmark batches, the pattern review, the final report | nothing green left unmerged; review and final report written |

Lane A never measures its own speed claim alone: Lane B re-runs it old-vs-new at real scale before
the claim goes into a PR text, BUG_CATALOG.md or a summary. Lane C runs only when it has an item, so
most of the time two threads run, sometimes three. That is the even pacing: about 2.3 threads on
average over 4.9 days, which also leaves room for the 20% cut you asked for on 18 December.

Safety rules for every past-RAM run (PR 207, PR 209): always under the guard
(`residency.py --guard-each <floor>`); never more than one past-RAM file plus its result on the
cloud disk (60 GB allowance, 10 GiB reserve); on your PC only through Remote Control, under the
guard, and never two big runs at once.

## 4. The scorecard (the finish line)

A row is **green** when it reads its data at most 1.5 times per declared pass (MEMORY_PLAN §7),
writes no file for a result that fits, and is no slower than the old build; **deferred** when it
has a written reason. Cloud: a 17 GB file on 15 GB with the balloon (about 3.3x). PC: the 23 GB
file on 34 GB RAM (0.68x) and whatever past-RAM size the disk allows.

| # | Operation | Catalog | Fixed by | State tonight |
|---|---|---|---|---|
| 1 | `A @ v`, `A.T @ v`, `sum(A)`, `sum(A, axis)`, `A + 1`, `save(A)` | 468 | #163, steps 4-6 | green on cloud (same as old, disk speed) |
| 2 | `A @ X`, 2-64 columns | 496 | PR 215 | green on cloud (10.8 s vs 507 s); needs merge |
| 3 | `A @ A` past RAM | 522 | step 5 | green on cloud (354 s vs 1,303 s) |
| 4 | `A + A.T`, `A.T.copy()`, symmetry check | 470, 494, 469 | step 6 (PR 212) | green on cloud (39 / 50 s vs >600 s) |
| 5 | `eigvalsh(S, k=4)` dense and packed | 528, 544 | steps 4, 6, PR 213 | open: 197 passes at 1.6x; PC 348 s vs 173 s being re-run tonight |
| 6 | `trace(A @ B)` | 493, 524 | step 7 (in progress) | open |
| 7 | `save` / `load` / `save_npy` / `convert_file` / `load_npz` in one pass | 502, 525, 530-534 | step 8 | open |
| 8 | `A += x` and `out=` | 526 | step 9 | open |
| 9 | lazy sums and grids consumed whole: `(A + B) @ v`, `sum(C, axis)`, `(C + 2C) @ v` | 486, 499, 523, 524 | step 10 | open (stretch) |
| 10 | write-behind and resident parts on the budget; Windows file space and `A + 1` pressure | 521, 545, 546 | step 11 | open; Windows measured on the PC |
| 11 | refusals before work: `det` / `solve` / `inv`, `eigh` with large k, `eigvals_skew` | 471, 472, 539 | #157, PR 146 (L2), step 3 | 471 green; 472 waits for PR 146; 539 open (small) |
| 12 | in-RAM product speed no worse than before the plan | step 5's 7% | panel height from the budget | open |

Lane B turns rows 1-12 into one `residency.py` group named `scorecard` (today they are spread over
`past_ram`, `past_ram_linalg` and `thin_ram`; rows 6-11 need cases added), so a single command
gives the whole table for any two builds.

## 5. The queues (no day slots)

There is no calendar. Each lane works through its queue in order and starts its next item the
moment one is done, so nothing waits for "tomorrow". Pacing comes from the thread cap (at most
three at once), not from dates. Two fixed points only: **engine work freezes Thursday 14:00**, and
**the final report is due Thursday 21:00**. If usage runs ahead of pace, the coordinator pauses
Lane C first, then drops A5; if behind, the stretch items start earlier. Nobody starts a fourth
thread.

Each item has a **done when**. Every thread pushes, opens its PR and keeps going without waiting
for CI; green PRs are merged by whoever notices first; every benchmark run goes into
`benchmarks/db`; a thread writes a hand-off in the project's `handoff/` (`lane-a-N.md`,
`lane-b-N.md`, `lane-c-N.md`) at every merged step or when its conversation gets long, and the
coordinator starts the next thread from it. Progress is ticked on issue #216 (section 8),
not only in a hand-off.

### Lane A: build (memory plan steps, in order)

- **A1. Step 7: `trace(A @ B)` without the n² temporary** [blocks] (running). Done when merged and
  row 6 is green in Lane B's old-vs-new run.
- **A2. Step 8: save and load in one pass** [write] [read] (`stream_into` with the checksum,
  `save_npy` streamed, `convert_file` mapped, `load_npz`; deletes the second checksum pass and
  io.py's copy routes). Done when merged with its net line delta and row 7 is green.
- **A3. Step 9: in place and `out=`** [write] (`__iadd__` and the rest; `out=` with your rule of
  18 December: exact class, dtype and shape). Done when merged and row 8 is green.
- **A4. Step 11: the write-behind on the budget** [write] [one rule] (resident parts and the dirty
  budget as claims; `resident_share`'s own reading deleted). Done when merged and row 10 is green
  on both machines, or 545 is documented as an operating-system effect.
- **A5. Step 10: producers** [blocks] (lazy sums, grids and pending relations as panel producers).
  The largest step and the first cut if time runs short. Done when merged and row 9 is green, or a
  hand-off says exactly where it stopped.
- **A6. Fixes Lane B hands over** (row 5's packed passes, row 12's panel height), each the next
  item after the one in progress.

### Lane B: prove (measurement, cloud and PC)

- **B1. Finish hunt round 3 on the cloud** (running): merge PR 215, the cloud `eigvalsh(S, k=4)`
  at 1.6x, the catalog PR. Done when 215 is merged and the runs are recorded.
- **B2. The scorecard as one command**: a `scorecard` group in `residency.py` with rows 1-12, old
  and new build, guard on. Run it on the cloud, r2 against 84da1db. Done when the run is recorded
  and the table is in BUG_CATALOG.md under "The scorecard".
- **B3. The scorecard on your PC** whenever the PC is on (Remote Control, under the guard, one big
  run at a time), starting with `eigvalsh(S, k=4)` after PR 213 (173 s old, 348 s new before it).
  Done when rows 1-5 have a PC column.
- **B4. Rows 5 and 12 explained**: the 197 passes of packed `eigvalsh(k=4)` at 1.6x (528), and the
  7% in-RAM product regression of step 5. Done when each has a fix handed to Lane A or a measured
  explanation in BUG_CATALOG.md.
- **B5. Verify each Lane A step** old-vs-new at real scale as it merges, and re-check rows 1-4 for
  regressions. Done when every merged step has its run recorded.
- **B6. The final scorecard**, cloud and PC, on the final r2 (Thursday, after the freeze).

### Lane C: land and write (part-time; runs only when it has an item)

- **C1. Land the two stranded memory PRs** [one rule]: PR 146 (top-k memory check, closes 472)
  and PR 198 (Windows out-of-core catalog 535-537). Done when merged or closed with a reason.
- **C2. A benchmark batch** (full, bit-packed included) after every five or so merged PRs, and one
  on the final r2. Done when recorded and any regression is forwarded to its thread.
- **C3. The pattern review**: the catalog grouped by root cause, which plan step removed each,
  what is left. One page in `documentation/dev/`. Done when posted for you; written once Lane A has
  merged A2 and A3, so it reviews real results.
- **C4. The documents after the freeze**: `MEMORY_PLAN.md` "As built" for each step, BUG_CATALOG.md and
  the catalog mirror, `Architecture.md` kept true. Done when merged.
- **C5. The final report and hand-off by Thursday 21:00**: what R2 now promises past RAM (the
  scorecard), what is deferred and why, no green PR left unmerged, where R2 picks up after.

### Stretch (any lane that runs dry before the freeze, in this order, all on the goal)

(a) 539 `eigvals_skew` refuses before its skew check [one rule]; (b) 538, a write to a matrix with
a live view copies the whole storage [write]; (c) 487, a transposed scaled integer copy written
out first [blocks]. Each a separate PR with old-vs-new numbers.

### The meters first (2026-12-25, renewed focus to 2026-12-31)

The engine's own accounts must match what each system measures, on Linux and on Windows, before
any further memory or byte fix is judged. Until then a fix's "planned against measured" has no
measured side on Windows. In order:

1. **The memory account checks itself** (MEMORY_PLAN.md §10 step 1): every governing plan's claims
   against the process's private memory (Windows commit and private working set, Linux RssAnon),
   gated in CI on both runners and recorded by `residency.py`. The first gap it names is
   OpenBLAS's per-thread buffers, committed on Windows: a standing hold of the commit room.
2. **The I/O ledger counts on Windows**: the PC's 54k `inv` read 47.5 GB and wrote 52.4 GB with the
   ledger at 0, because every read and write went through the mapping (0 bytes of ReadFile and
   WriteFile). The ledger records each storage's read route and why, counts what the engine asked
   for through the shared reader and writer, and splits the measured side into the engine's
   traffic and the system's own (mapped write-back, page faults), per step, on both systems.
   *Built (2026-12-26):* the ledger counts `mapped_read` (bytes the shared reader and the value
   reader hand out of a file's mapping) and `mapped_written` (bytes written into one and reported
   to the write-behind), and records each storage's read route with its reason;
   `residency.py` records those totals beside the device's with every run. On Linux the same
   inverse was 0 explicit, 72 MB mapped read and 72 MB mapped written, matching the device
   (tests/engine/test_ledger_equals_device.py). Still open: why the PC's reads took the mapping
   (the next PC run's `routes` says), the writers that report nothing (a product's result: the
   W-list), and a split per step inside a call.
3. Then the byte fixes, each judged by those meters at real scale on the PC: first the shared
   reader releasing the pages of a Streamed operand it has read (MEMORY_PLAN.md §10).
   The whole plan, every way a byte escapes the plan and the shared fix and gate for each, in
   order: `design/PLAN_TRUE.md`.

## 5a. How a new issue gets slotted in (instead of redirecting the work)

When you (or a thread) raise a new issue during the week:

1. **It goes in one line into the catalog** (a new `documentation/dev/catalog/<number>.md`, `python tools/catalog.py new`; and the mirror) with the goal tag it
   serves, if any. The running threads keep working on their current item.
2. **The coordinator sorts it, in one reply to you:**
   - it breaks a scorecard row, or makes a machine freeze or fill its disk: it becomes the **next**
     item of the lane that owns the row (Lane A for code, Lane B for measurement), after the item
     in progress, never in place of it;
   - it serves the goal but breaks no row: it becomes a new scorecard row or a stretch item, at the
     end of the queue;
   - it does not serve the goal: it goes to "after the week" (section 6), and the reply says so.
3. **Only a freeze or a corrupted result interrupts** an item in progress.
4. **Each slotting is written into this plan and the tracking issue** (the lane's queue, with its id), so the plan
   stays the single source of what happens next. If you disagree with a slot, say so and it moves.

## 6. Dropped or deferred (not this week)

- **Spacetimes (workstream 7): dropped** (your call tonight). PR 28 and question 7 stay parked.
- **NumPy features (workstreams 1 and 2): deferred** since your pause of 18 December: B10-B12,
  B14-B18, P8. One exception worth knowing: `__array_function__` (B12, catalog 473) would also stop
  `np.where` / `np.std` / `np.dot` from silently pulling a file-backed matrix into RAM. It is the
  first item after the week, not this week.
- **Products and dtypes (workstream 3): deferred** (P4, P5, P6).
- **Block matrices (workstream 4): deferred** (zero blocks, grid as an operator, block solvers).
  Grids enter this week only through step 10.
- **Kernel speed (workstream 5): deferred**, including PR 142 (popcount) and the patches in
  `handoff/ws5/`. They are real in-RAM gains but not memory and disk behavior.
- **Linear algebra for physics (workstream 6): deferred** except PR 146's memory check: L3
  (Krylov-Schur, `ws6-L3-wip.patch`), L5, L7, L16-L18, the Sorkin-Yazdi route and its questions.
- **Robustness (workstream 8): deferred.** Its code landed (PRs 141, 151, 170); what is left needs
  your wording.
- **Ctrl-C keep-or-discard and resume: shelved** (PR 211).
- **The lazy algebra of 488, 489, 491, 492, 497, 538, 540, 541:** outside the memory plan (§8);
  recorded in the catalog, deferred to after the week.
- **The product planner (approved by you on 20 December, after the week):** one front end for
  matmul, matvec, vecmat and dot, one question per stage, and a CI lock in
  `tools/check_dispatch.py` (product guards outside the planner counted; the baseline only goes
  down). Plan: https://claude.ai/artifact/QxhSbq7p3w5K21DofyYUFi. The first item after the
  week, with `__array_function__`.
- **The dtype rule for solvers, and a lazy astype (Bror, 22 December, R2; slot 4 owns it):**
  float32 in means float32 work, never a silent promotion for accuracy; a user asks for more
  with `astype` or a `dtype=` argument. `dtype=` lives in the shared layer (one place, the
  conversion astype uses, no per-function code): the operand is read in that dtype through the
  shared typed reader, tile by tile, and no float64 copy is stored. `astype` becomes lazy the
  same way: today it is lazy only until the first read, which writes the whole copy (n = 6,000
  float32: +289 MB on one element read, and on `eigvalsh(A.astype("float64"), k=5)`).
  Operations that factor in place (dense LU, a full eigh, the matrix functions) still need a
  real copy in the working dtype. The iterative eigensolvers turn it on first, with the default
  tol 1e-10 for float64 / complex128 (float32 keeps today's), and a warning, once per call site,
  where float32 is predictably inaccurate and float64 costs little, naming `dtype="float64"`.
  The `dtype=` of every other operation comes later, on the same piece.
 instead of a
  separate `VectorBase` model (about 140 conversion sites, `bind_vector.cpp` re-implementing
  indexing and operators, about 80 Python vector / matrix branches). The element-wise operator
  front's leftovers in the bindings (about eight operand ladders, four scalar rules; `M + [1, 2]`
  raises where `M // [1, 2]` works) go in with it, or with group B's `where=` / `errstate`,
  whichever comes first.
- **New hunting outside the scorecard:** stopped. A new finding goes into the catalog in one line
  and is fixed this week only if it breaks a scorecard row.

## 7. What you will see each morning

One short message from the coordinator: the scorecard rows that turned green, the PRs merged,
anything that needs you (only real decisions), and whether usage is on pace. No other check-ins.

## 8. Where this plan lives (so it does not get lost)

- **The plan of record is this file in the repo**: `documentation/dev/FINISH_R2_WEEK.md` on r2.
  CLAUDE.md and R2.md point to it, so every thread reads it before touching code. The copy in the
  project's `week-plan/FINISH.md` is a mirror.
- **The live state is GitHub issue #216** (https://github.com/BrorH/pycauset/issues/216), with one
  checkbox per scorecard row and per queue item. Threads tick it as they merge; closing it ends
  the week.
- **The scorecard is a command**, not prose: `python benchmarks/residency.py --cases scorecard`
  (from B2 on), so the table is always regenerated from recorded runs.
- A change to the plan is a commit to this file, made in the same PR as the work that needs it.
