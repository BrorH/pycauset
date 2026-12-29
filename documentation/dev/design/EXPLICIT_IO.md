# Explicit I/O everywhere past RAM

**Status:** decided (maintainer, 2026-12-22: "we 100% finish it everywhere and make it the default"), part of R2.
Not built yet beyond its first pieces. The evidence and line references are in the memory-and-disk review of
2026-12-22 (sections 4 to 6 and 9). This page is the principles and the order of work.

Past RAM, every matrix is read and written the explicit way, on Linux and Windows, as the default. The old way, a
kernel computing on a mapped file while the operating system pages it in and out, is deleted, not kept beside it.

## Why it is only partly done

Explicit reads were built for one workload (the causal-matrix scans of a 62.5 GB file, on Windows) and explicit writes
for one bug (mapped writes at half speed on Windows), each inside the loop that needed it. The loop "give me the next
stored rows" exists about nine times, and only one of them (`RangeReader`) can hand out a buffer instead of a pointer
into the mapping. Finishing the work is making the nine loops one, not adding nine features.

## Principles

1. **Each operand of a call is resident or streamed, decided once** by the plan at the operation's entry. Resident: in
   RAM, or a file that stays in memory for this call; the kernel gets a pointer, as today. Streamed: it does not fit,
   and no kernel touches it through a mapped pointer. Nothing below the plan asks the budget again.
2. **One source for streamed operands**: `StoredRows(layout, route, policy)` hands out stored rows [r0, r1) in storage
   order as spans, with the next piece already on its way. *layout* is `access::Layout` (where stored row r is);
   *route* is how the bytes arrive (an explicit read into a pooled buffer; the only code that differs between Linux and
   Windows); *policy* is the piece size and what stays in memory between passes, a named constant passed in by the
   routine. `for_each_panel`, `RangeReader`'s users, the order layer's `RowSource`, `make_rows`' tail and the five
   private copies all become this. The access planner and the value reader above it stay as they are.
3. **One sink for streamed results**: every result past RAM is written through `RangeWriter` (products tile by tile,
   gathers band by band, the order layer's rows, the solvers' outputs, and `save`, whose payload is a streamed result
   with the file as its destination). A streamed result never has a dirty mapped page. The sink's open stripes are
   bounded and counted in the budget.
4. **A kernel never knows its route.** It receives spans and writes spans, the contract `RangeReader` and
   `RangeWriter` already have.
5. **Values never depend on the route.** The piece boundaries that group a floating-point sum depend on shape and dtype
   only and are frozen; I/O sizes (read-ahead, stripes, reads in flight) are a separate set of constants, free to tune
   per machine, in the same header but apart. Exact operations are compared bit for bit between resident and streamed,
   iterative solvers to their tolerance.
6. **The old code goes in the PR that replaces it**: the private panel loops; `read_soon` / `read_done` /
   `keep_resident` for streamed data; the resident part and its ledger entry; the flush before explicit reads as a
   special case; the write-behind's dirty budget, pause and growth heuristics for streamed results. A check in `tools/`
   counts raw mapped-pointer reads and writes of file-backed storage outside the source and the sink, with a baseline
   that only goes down, to zero.
7. **What mapping keeps**: files that fit in memory, and true random access (single elements, scattered fancy
   indexing, in-place writes into an existing file). Copy-on-write loading of a saved file stays.
8. **Repeat scans keep their cache in the source**: an eigensolver reads the same file many times, and the source keeps
   the first part of it in memory between passes, sized from the plan's claim. This replaces the Windows-only resident
   part with one rule on both systems.
9. **Measured per route**: each family's switch merges with an old-against-new run past RAM, with no cap, on the cloud
   and on the PC, recorded in `benchmarks/db`. The read gate becomes "the source handed out each stored byte about
   once", counted on both systems, and runs in the Windows CI job too.

## Order of work (each step a PR that deletes what it replaces)

1. **The source**: the nine loops onto `StoredRows`, every policy constant unchanged and passed in, each loop's route
   as today. No behaviour change: the scorecard and the atlas must not move.
2. **The Linux route** (`pread` into the pooled buffers, PR 388 is its start), then the default for streamed operands
   switched family by family, each with its measurement: reductions and element-wise first, then the products'
   panels, then the mirror pieces of transposed and packed operands (many short runs: the measurement decides between
   one gathered read per band and the mapping with run requests).
3. **The sink everywhere**: products, gathers, the order layer, `save`, and the bound on open stripes; then the
   write-behind's parts that no streamed writer uses are deleted.
4. **The plan carries the classification** for every operand and result; the families that make no plan today get
   the trivial one; a check forbids budget questions outside core and the plan.
5. **The raw-pointer check reaches zero**; the resident part, `keep_resident` and the hint functions for streamed data
   are deleted.

Steps 1 and 2 remove most of the Linux and Windows difference in reading; step 3 fixes the open Windows write rows;
steps 4 and 5 keep it fixed.

## The end state, and what an operation writes (maintainer, 2026-12-22, firm)

Reading stored data, writing stored data and deciding what fits in RAM are each **one shared solution used by every
operation**. An operation may have a special kernel where it is faster; it may not have its own version of these three.

| Basic | The one piece | Lives in | Replaces |
|---|---|---|---|
| Read | `io::Stored`'s `read` and walk forms (the `StoredRows` source), under the access planner and the value reader | `core/Stored.hpp` | every private panel loop, `RangeReader`'s class, the read hints called from kernels |
| Write | `io::Stored`'s `write` / `done` (typed view `rows<T>()`, today `map::OutRows`; the sink's stripes are its route) | `core/Stored.hpp` | mapped writers that report to the write-behind |
| Read back and rewrite | the same object: a second `write`, and a `read` that sees the call's earlier writes (gap G1 below) | `core/Stored.hpp` | `SlabLu.cpp`'s `Loader` / `write_rows`, the Krylov basis file, the integer product's result sweeps |
| Does it fit | `core::Plan`, made once at the entry; everything below asks the plan | `core/MemoryPlan.hpp` | every `budget::` call and every `is_file_backed()` route switch outside core |

**One object, not three (revision of the same evening).** The source, the sink and the read-back piece are one
object in core, `io::Stored`, opened from the plan for an operand or a result. It takes any piece of stored rows, in
any order, any number of times: `read`, `write`, a second `write` and a `read` of what was written are the same
calls. Pieces that complete stripes in file order are written in one pass as the sink does now; any other order is
written in place within the plan's bound; a read of a range sees every earlier write to it in the same call. Order is
a speed property the object exploits, never a rule an operation must follow. A new structure adds its
`access::Layout` and nothing else; a new dtype adds nothing.

**What a new operation writes to get all three:**

- *An operation in a family* (a functor or an accumulator): nothing. The family makes the plan, reads through the
  reader and writes through the sink.
- *An operation with a route of its own*: (1) a `Cost` as its first statement: its operands (storage, byte range, how
  many passes), its result's bytes, and each route's working memory; then `core::Plan plan(cost)`. (2) Its reads: a
  `StoredRows` walk whose pieces are a function of shape and dtype, or the value reader / the planner's pieces above
  it. (3) Its result: storage from the plan's placement, written through the sink in stored order; a result it must
  read back, through the same object (G1).
- It never writes: a `budget::` call, `is_file_backed()` to choose a route, a read hint (`read_soon`, `read_done`,
  `keep_resident`), a write-behind report, a system call on a file, or a refusal text of its own.
  `tools/check_memory.py` fails the PR that adds one (below).

## Coverage on r2 at 5d78283, by the code (2026-12-22)

Every site outside core that reads stored data past RAM, writes it, or decides what fits; the step that replaces it.
"None" is a gap: it gets a step in the next section. Counts are `tools/memory_ratchet.json`.

**Reads**

| Site | What it is | Step | State |
|---|---|---|---|
| `ooc/Panels.hpp` `for_each_panel` and its seven walks (`PanelProduct.cpp`, `TiledGemm.*`, `CpuMatvecHalf.cpp`, `CpuMatvecPacked.cpp`, `CpuSolverMatvec.cpp`) | the panel loop, hints and the let-go rule | E1a, E1b | PRs 420, 426 open |
| `RangeReader` users: `order/StoredBits.cpp`, `bind_persistence.cpp` (save's payload, load's checksum), `ReduceFamily.hpp`'s bit lines | explicit reads, pull form | E1c | started, stacked on 388 |
| `Values.hpp` (the value reader's read-ahead) | hint on raw mapped rows | E1d | no owner yet |
| `ReduceFamily.hpp` pending-operand loop | private panel loop | E1e | no owner yet |
| `Elementwise.cpp` `make_rows` tail (hints, `keep_resident` once per panel) | private loop | E1f, inside consolidation move 10 | not started |
| `Access.hpp` `access::read` (the planner's pieces, `read_soon`, `read_soon_runs`) | pointers into the mapping for every transposed, mirrored and packed read | **none** | G3 |
| `Gather.cpp` run requests (points, bands) | scattered reads | **none** (principle 7 keeps the mapping, but the request is a private call) | G3 |
| `ooc/SlabLu.cpp` factor chunks (reads back what the call wrote) | windowed walks of the stored-rows source (`Pieces::cols`), the route chosen after the writes they read | `core/StoredRows.hpp` | done (the `Loader` removed) |
| `CpuProductPanels.cpp` (integer product), `Gather.cpp` 32 x 32 tiles | raw pointers, no hints: invisible to a text check | E5; the read gate | after the week |

**Writes**

| Site | What it is | Step | State |
|---|---|---|---|
| map, scan, zip (byte results), one gather path, `order/families/Materialise.cpp` | through the sink | done | |
| `bind_persistence.cpp` 286-312 (`pwrite` / `WriteFile`) | save's own writer | E3 (consolidation move 8) | done (W3): through `io::Stored` on the section |
| `TiledGemm.*`, `CpuMatmul.cpp` (mapped writes, reported) | product tiles | E3 | **no owner** |
| Gather's grids, four order-layer writers, zip's bit results (mapped, unreported) | results past RAM | E3 | **no owner**; zip's bit results were not on E3's list |
| LAPACK and solver outputs placed in a file (eigenvectors, factors), unreported | results past RAM | E3 ("the solvers' outputs") | **no owner** |
| `ooc/SlabLu.cpp` `write_rows`, the solve's X, the unpack (5 reports) | written, read back, rewritten | **none** | G1 |
| Block Krylov's basis file (restart in place), the integer product's result (swept once per k-panel) | rewritten in place | **none** | G1 |
| In-place operators, `out=`, element and scattered writes | random writes into existing storage | stays mapped (principle 7), under the write-behind's bound | by design |

**Does it fit**

| Site | Step | State |
|---|---|---|
| The 22 sites of the E4 note (placement, the cost functions' own `room()`, the mapper's `fits`, the route choosers, `keep_resident` x4, the order product's claim, the export guards) | E4 steps 1-4 | step 1 is PR 430; 2 at risk for the freeze; 3-4 after |
| `is_file_backed()`: 39 uses in 14 files (26 in 12 when E4 was written; `Decompositions.cpp` 10 from PR 390, which passes the flag into the slab routines) | E4 step 4, each owner's move | ratchet now |
| Memory the engine holds between calls (the write-behind's resident part on Windows, `Held::dirty`, `Held::closing`, the buffer pool) counted as taken when a plan asks for room | **none** for the general rule (E4 site 14 covers one result's resident part) | G2 |
| Refusals: the plan's text does not say which figure bound it (the limit or the machine); the export guard has its own rule and text in Python; `eigvals_skew(D, k)` allocates with no `Cost` (catalog 539) | partly E4 site 20 | G4: one text (`budget::refuse`) for the plan, a claim and the export guard, which keeps one rule and one ceiling in the engine (the Python copy deleted); 539 fixed by PR 247 |
| The budget is not a ledger (untouched RAM, claims counted twice once allocated, a result's share taken by the first storage) | memory review F5 | after the week |

## Gaps the plan did not have (added 2026-12-22)

- **G1. Read back and rewrite within one call.** The source assumes the bytes do not change during a walk; the sink
  writes each byte once. A slab factorisation, a solve that updates X slab by slab, a Krylov basis restarted in place
  and a product that adds into its result need both on one storage. Today each has loops of its own (`SlabLu.cpp`
  merged on 22 December with a private reader and writer; the plan had no place for it). **Consolidation move 22**:
  not an object of its own: `io::Stored` (the source's route and the sink's route on one file handle) hands a
  piece out as a buffer and takes it back; it owns coherence (a piece read after it was written is the written one,
  on every route) and its buffers are in the plan's claim. Pieces stay the routine's (shape and dtype only). Until it
  exists, these sites sit in the ratchet and no new one is added.
- **G2. Held memory is reclaimable memory.** Whatever the engine keeps by choice between calls (the write-behind's
  resident part, pooled buffers, a cached derived value's storage) is entered in the budget as *held*, and the room a
  plan is offered includes it; making the plan takes it back (the holder lets go), never in the middle of a call. One
  rule in `MemoryBudget`, no per-holder arithmetic. The resident part's pages are clean file pages (the system's
  cache): they stop being counted against a plan's room, with no new mechanism, since step 5 deletes the resident part. The Windows MemoryError of 22 December (`cholesky` and `slogdet` at n = 60,000 refused with
  25 GB free) is the suspected instance: confirm with the PC probe, then fix it there, not in the slab code.
- **G3. The planner's reads go through the source.** `access::read` and Gather's run requests become requests to
  `StoredRows` (a piece of several runs; the source chooses between one gathered read and the mapping with run
  requests, by measurement). **New step E1g**, after E1b.
- **G4. One refusal** (done: `budget::refuse`, `core/MemoryBudget.hpp`). Only the plan raises MemoryError for a fit, with one text that names what bound it (the
  machine's free memory or `set_memory_limit`) and both figures. The Python export guard asks the plan (PR 430) and
  keeps no rule of its own; an entry that allocates working memory without a `Cost` is a bug
  (`tests/scale/test_no_quadratic_ram.py` should take its operation list from the atlas, not a hand-written list).
- **G5. E3 needs owners.** (Designed since as moves W1-W10 and U1-U6 of the one object below: `map::OutRows` becomes
  its typed view, its buffers are bounded by the plan, and it takes pieces in any order.) Only `save` has one. Products, gathers, the order layer's writers and the solver outputs
  are assigned in the plan of record before anything else new starts in those files.

## The guard

The compiler's list (`tools/check_doors.py`, `tools/doors.json`; LAYER_ENFORCEMENT.md §2.6) names every place outside core
with a `budget::` question, `is_file_backed()`, a read hint, a write-behind report or a storage pointer.
`tools/check_memory.py` (CI: `ci.yml`, `pr-rules.yml`) keeps a count per file, in `tools/memory_ratchet.json`, of raw file
system calls and of the Python side asking the budget. (The access planner, `math/Access.hpp`, is a layer file: its own read hints and
`is_file_backed()` are not counted.) A file above its count fails; a file below it fails until the ratchet is
lowered in the same PR. So the list above can only shrink, and a new private read loop, write loop or fit question
cannot merge. Neither sees pointer arithmetic on a mapped file once the pointer is taken: the read gate counts those reads, and step 5
removes them.

## Order of work around the freeze (Thursday 2026-12-24 12:00 Paris)

The right column is scheduled at high priority directly behind the work in flight (maintainer, 2026-12-22); it is an
order, not a list of things left out. The freeze stands unless the maintainer lifts it.

| First (each is no-behaviour-change, or small and shared) | Directly behind |
|---|---|
| The guard (PR 431) | E1d, E1e, E1f, E1g (the remaining readers) |
| The shared writer's front and bound, the integer product in result bands, the order layer's writers (W1, W2, W4, W5) | The products' tiles and the gathers through the sink (W7, W8) |
| E1a + E1b (PRs 420, 426): every panel loop on the source | Step 2's switches to explicit reads, family by family, measured on both systems |
| E1c: `RangeReader`'s users on the source | Step 3 beyond `save`: products, gathers, order writers, solver outputs |
| E4 step 1 (PR 430): one placement call, the plan on pool workers, the export check through the plan | E4 steps 3 and 4 (operands through the source; the remaining sites) |
| G2's fix for the resident part, once the PC probe confirms it | Move 22 (G1): rewrites and read-back in `io::Stored`, then `SlabLu.cpp`, the dense Gram mirror and the Krylov basis onto it |
| `save` through the sink (move 8), if PR 384 lands by Wednesday | Step 5, and the budget as a ledger |
| At risk: E4 step 2 (one write-route decision, the sink's bound); needs a measurement past RAM on both systems | G4's single refusal text |

## Risks

- **Speed in RAM must not move**: a resident operand takes none of this; step 1 is checked by the in-RAM timing atlas.
- **A copy per block** where BLAS today computes on the mapped file: memory speed, small next to the read, measured per
  family in step 2.
- **Short runs** (mirror pieces, windows): an explicit read per run may lose to the mapping. The source may gather a
  band's runs in one vectored read, or keep the mapped route for that piece kind if the measurement says so; the route
  is chosen in the source, never in a kernel.
- **Windows writes in any order, as POSIX** (since 2026-12-23): the explicit route marks its file sparse when it is
  picked, so NTFS fills no gap with zeros; the sink has four writers on both systems, and no byte of a sparse file
  goes through the mapping over a unit it did not write first (Out of Core.md, "sparse from the explicit pick on").
- **About thirty measured fixes sit in the loops being merged**: step 1 changes no constant and no boundary, and its
  gate is "nothing moved".

## The let-go rule (review of PR 401)

Every routine that scans a file repeatedly needs to let its panels go (catalog 528), so the rule is shared. Its input
was wrong: `keep_resident` and `room_for_files` applied the memory limit to the clean pages of a mapped file, which are
the system's cache, not PyCauset's memory. They go by the machine's available memory only, never by the limit; tests
that need "no room for file pages" get a test-only override of the available figure. Under the explicit source the rule
disappears for streamed data, since the buffers are the engine's own (principle 8), so the mapped rule is not tuned
further than that fix.
