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

## Risks

- **Speed in RAM must not move**: a resident operand takes none of this; step 1 is checked by the in-RAM timing atlas.
- **A copy per block** where BLAS today computes on the mapped file: memory speed, small next to the read, measured per
  family in step 2.
- **Short runs** (mirror pieces, windows): an explicit read per run may lose to the mapping. The source may gather a
  band's runs in one vectored read, or keep the mapped route for that piece kind if the measurement says so; the route
  is chosen in the source, never in a kernel.
- **Windows writes in file order** (NTFS fills gaps with zeros): the sink keeps its one-writer rule, and products hand
  over their tiles in an order it can bound.
- **About thirty measured fixes sit in the loops being merged**: step 1 changes no constant and no boundary, and its
  gate is "nothing moved".

## The let-go rule (review of PR 401)

Every routine that scans a file repeatedly needs to let its panels go (catalog 528), so the rule is shared. Its input
was wrong: `keep_resident` and `room_for_files` applied the memory limit to the clean pages of a mapped file, which are
the system's cache, not PyCauset's memory. They go by the machine's available memory only, never by the limit; tests
that need "no room for file pages" get a test-only override of the available figure. Under the explicit source the rule
disappears for streamed data, since the buffers are the engine's own (principle 8), so the mapped rule is not tuned
further than that fix.
