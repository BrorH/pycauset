# R2: one memory plan (design; approved 2026-12-18)

The week's speed and memory hunt (bug catalog 468-502, 520-534; BUG_CATALOG.md, "The week's speed and
memory hunt") and the residency audit (RESIDENCY_AUDIT.md, #173) found the same two root causes
behind most of their entries. This page proposes the revamp that removes them: one memory budget
that every placement and kernel draws from, a plan made at the operation's entry that knows the
cost before any work starts, and a small set of shared out-of-core routines that every operation
uses once its data is past the memory. Nothing in it is built yet; the rewrite starts after the
maintainer's review (§9). **Approved 2026-12-18** (the maintainer: "I trust our design choices. You decide"): every §9 decision takes its recommended option, and the migration (§6) has started.

## 1. Where we are (r2 at dc79a54)

- **Correct, and safe for the machine.** MEMORY_SAFETY.md's pressure signal, write-behind,
  dirty-data budget and pause hold on Linux and Windows (the 2,000,000-element run completed).
  Values never depend on where data lives. This design keeps all of that.
- **Nobody owns the decision "RAM or disk".** RESIDENCY_AUDIT.md lists the deciders: a fixed
  1 GiB threshold (`placement_threshold`, StorageUtils.cpp:14) and its per-thread override (the
  block layer's `storage=`, carried into watched threads by LongRun.cpp), the governor's
  `can_fit_in_ram`, TempBudget for matrix-vector products (`matvec_temp_budget`: 2x operands, or
  half the free memory), `require_lapack_ram` with its own table of copies, and seven kernels
  that read the free memory and take a fraction of it for themselves: CausalMatrix.cpp (1/2,
  twice), order/families/Products.cpp (1/4), CpuBlockKrylov.cpp (1/2), matrix_indexing.cpp
  (1/2), RangeReader.cpp (size + reserve), the two NumPy export guards (all of it). None of them
  sees the others' claims, and until #177's fix of 521 they disagreed about what PyCauset's own
  files cost.
- **Past the memory, the OS pager is the algorithm.** Kernels written for RAM run unchanged on
  mappings. Where the access is one front-to-back pass this is fine; everywhere else it thrashes:
  dense GEMM reads its inputs 60x (522), a transposed operand 30-48 passes (470, 494), thin
  products 2-16 passes (496), top-k eigen one full read per single-vector product (528).
- **Where a kernel was given explicit panels the cost drops to about one pass**, every time:
  #163's 64 MB row panels for `?gemv` (468: 7.1 -> 1.03 passes), #157's tiled symmetry check (469:
  10.8 -> 1.10), #137's integer k-panels (474), #176 / #178's storage-order axis sums (495, 527:
  300 s -> 1 s). Each is a private loop with its own constant (64 MB, 64 x 64, `kPanelBytes`), in
  its own kernel. The fix works; it is not shared.
- **Save and load pass over the data twice.** `save` reads the payload once to copy it and once
  for its checksum (502, 533); a result made to be saved is first written to its own temporary
  file (530); `load_npy`, `convert_file` and `load_npz` copy what they could map (525, 532, 534);
  `save_npy` exports the whole object to NumPy first (531).

The catalog's two root causes, in the audit's words:

1. **Residency is decided per object, by fixed or locally chosen numbers, before the use is
   known** (520, 521, 529, 530, the per-kernel fractions).
2. **Past RAM, kernels rely on OS paging instead of planned chunked or tiled passes** (468, 469,
   470, 493, 494, 495, 496, 501, 522, 527, 528).

## 2. The design in one paragraph

The governor's reading becomes **one budget**: the memory PyCauset may still use, counted once,
from which every placement and every kernel's working memory is **claimed** and returned. Every
operation's entry (the shared step "memory for the result" of OPERATOR_LAYER.md §3.3) makes a
**plan** before any byte is written: it declares the result's size, the working memory it needs
(a minimum and a wanted size), and how many passes over each operand each of its routes costs;
the planner picks the route, the panel size and the result's place from the budget, or refuses
with the numbers before anything is allocated. Every route that is not one front-to-back pass
over a file is one of **five shared out-of-core routines** built on one panel source (the value
reader of OPERATOR_LAYER.md §3.1 at panel size, over RangeReader): storage-order streams,
mirror tiles for transposed operands, a w-wide panel product (matvec is w = 1), a tiled GEMM, and
a streaming writer into a destination (copies, save, export) that checksums in the same pass. A
kernel's inner loop stays the RAM kernel it is today, applied to a panel.

## 3. The pieces

### 3.1 The budget (`include/pycauset/core/MemoryBudget.hpp`)
```cpp
// The memory PyCauset may still take: the governor's available figure (PyCauset's own file
// pages counted once: only their part not yet resident, process_file_resident) less the
// reserve, less every live claim. One process-wide ledger; pressure "rising" halves what new
// claims may take, "high" grants only minimums.
class Claim {                       // RAII: returned on destruction
public:
    uint64_t bytes() const;         // granted, in [min, want]
    Claim sub(uint64_t min, uint64_t want, const char* what);  // a nested call draws from its caller
};
Claim claim(uint64_t min, uint64_t want, const char* what);  // throws storage_error below min
uint64_t room();                    // diagnostics and the planner; never read by a kernel
```
- **One figure.** `get_available_system_ram()` is read in one place, the budget. The seven
  kernels that take their own fraction take a claim instead (CausalMatrix's row bits, the order
  layer's product panels, the block Krylov basis, an index gather, the export guards). A tool
  check (`tools/check_memory.py`, as `check_dispatch.py`) counts direct reads of the governor's
  figures outside core/; its baseline only goes down and ends at 0.
- **Claims nest.** A call inside a call (a product inside a solve, a leaf inside a grid) draws
  from its caller's claim, as TempBudget's outermost scope does today, but for every kind of
  memory, not only matrix-vector temporaries.
- **What is claimed.** RAM-backed storage (results and temporaries), panel buffers, LAPACK
  workspace, the resident part of a mapping (Windows), the write-behind's dirty budget. Clean
  mapped pages are not claimed (MEMORY_SAFETY.md §2.2: the OS reclaims them at once).
- **The machine stays first.** The budget never grants below the reserve, and the pressure
  signal shrinks it while the run is on (claims already granted are kept; the write-behind's
  pause still applies). Values never depend on the budget, only routes and places do.

- **One account (2026-12-25).** Every figure of room (`room`, `machine_room`, `room_for_files`,
  `room_giving_back_files`, `room_for_held`, `keep_resident`, `fits`, the refusal's text) is
  arithmetic on one `Account`: one reading of the OS (the governor's `PressureReading`) and the
  engine's own ledger (claims, how much of them the pool has lent, the holds, the limit). Before,
  each figure combined the readings and the ledger its own way, read the OS several times at
  different ages, and each fix of the record restored one term of one figure (521, 607, 615, 638,
  660, 688, 723, 831). One term was still wrong on the machine's bound: a claim was counted again
  once its memory was allocated (607 had been fixed under the limit only, PR 649), so a call that
  claimed and then allocated B lost 2B of room. By the account's rule a drawn claim is in the
  process's memory once. The invariants are tests against the OS's real figures, on the Linux and
  Windows runners (`tests/engine/test_room_conservation.py`): holding B bytes lowers the room by
  B once; a deleted value, a closed claim, a finished call give it back; every figure moves with
  the same ledger; and a write-behind pass never releases a range a running call's plan holds
  resident (`Plan::held`: the pass writes those pages and leaves them; the third invariant of
  §4.10, "nothing acts on a call's memory but its plan", with a control in which the same pass
  releases them; on Windows the same for the resident parts given back before a refusal,
  `write_behind_release_resident`). One stays open as an xfail: a freed block the pool keeps is no room until
  a refusal gives it back (660's fix); counting it as room now would let a plan count it for a
  file's pages, which the pool cannot hand out, so it waits for owned buffers.
  `tests/engine/test_ledger_equals_device.py` holds the I/O ledger against the device's counters
  per call past RAM (Linux reads and writes, Windows writes): the routes that still move bytes
  through a mapping are its strict-xfail record (LAYER_ENFORCEMENT.md §4.10).

### 3.2 The plan (`include/pycauset/core/MemoryPlan.hpp`)
An operation declares its cost as data, next to its algebra and dtype rule:
```cpp
struct Route {
    const char* name;           // "ram.gemm", "ooc.tiled_gemm", "ram.slab_lu", ...
    uint64_t work_min, work_want;   // working memory, bytes
    double passes(uint64_t work);   // reads of the operands' storage, given the working memory
};
struct Cost { uint64_t result_bytes; Route routes[4]; int n_routes; };
Plan plan(const Cost&, Destination dest = {});  // the route, its claim, the result's place
```
- **Before any work.** The plan is made on the calling thread before the first allocation;
  past every route's minimum it raises MemoryError naming the operation, the need and the room
  (`require_lapack_ram`'s message, for everything). 471 and 472 become impossible by
  construction, not by a check placed early enough.
- **The route.** When every operand and the result fit beside the working memory: the RAM
  route, unchanged. Otherwise the route with the fewest passes at the granted claim.
- **The result's place, with its use.** RAM when it fits the room left after the route's claim;
  a file otherwise; the given destination when there is one (a save's section, an `out=`, the
  operand of an in-place operator). Placement is still made once (kernels hold raw pointers,
  F-120), but at the plan, when the use is known, not at an absolute threshold.
- **Temporaries are part of the plan.** A write-out (a window copied for `?gemv`, an operand
  converted for a product) is a declared temporary of its route, so its cost is compared with a
  route without it, and it shows in the trace. No route may hold an undeclared n^2 temporary.
  The file a plan's result will take past the memory (where it is not claimed) is checked
  against the backing directory's disk when the plan is made (`require_storage_room`, E6d): a
  call refuses before its result's file, not halfway into it. Every governing plan's result
  that is a new file there is checked, the entry plans' too (`entry_plan`: an element-wise, map,
  scan or gather result refuses with the same message before anything is made); save's payload,
  written into the file being saved, is not (`Cost::result_file`). Declared temporaries are a bound,
  not a forecast, and are not checked against the disk.
- **Every family's entry makes one.** The linear algebra entries declare their own cost; the
  element-wise, scan and reduce families make theirs at their one entry each
  (`entry_plan`, include/pycauset/math/EntryPlan.hpp: `zip::run` in ZipEntry.hpp, `map::made`,
  `stream::run`, `reduce::run`, the gather entries' one front (`gathered`, Gather.cpp), and save's and `save_npy`'s write into their payload,
  bind_persistence.cpp: E4 site 6), from the operands' storages (a pending operand by the storages it is made
  from) and the result's class: no line per operation (E4 site 31). The result's bytes are its
  class's own layout (`ObjectFactory::storage_bytes`, each class's static `storage_bytes`: a bool
  row's word padding, a triangle's 64-bit row alignment), the bytes its storage will take, so the
  plan never places a result it undercounted (a scan's plan is made once its result's structure
  is known).
- **A small call has the trivial plan**, whichever way its entry states its cost (`small_call`, EntryPlan.cpp): where
  each storage it reads or makes and its working memory are below 1 MiB, there is nothing to weigh, no figure of the
  machine's memory is read, and the answers are the same. A composed cost is small where each of its parts is, and they
  then plan for themselves. A request for files (`storage="disk"`) is not small: a routine then has a route to choose. In a preview, a
  small call that reads what an earlier step would have made is a step too, so the preview goes on past it.
- **A step's working memory is the plan's too.** A band of rows past 64 MB of a file
  (`access::bands`: the element-wise, map and reduce families' band loops and the gathers') holds
  `Plan::step`: its floor always (`min`, granted past the room and recorded on the claim as an
  overdraft: two pages of each stored row, catalog 487; within half of the larger of the free memory and
  PyCauset's own file pages in memory, which it replaces, and never past what `set_memory_limit` leaves: catalog 712), up to half the room past it, claimed, and taken off the room the governing plan's Resident
  records still have; the caller keeps it for the loop (E4 sites 34-35: it was a claim beside the
  plan, and a gather's was dropped before its first band).
- **One record per storage (`Plan::of`: Resident or Streamed).** The plan classifies each
  declared operand once, against the room it read less its claim, each Resident file drawing
  that room down; a storage it did not declare is classified on its first ask and kept. A
  nested plan's operands go to its caller's record (it inherits and only narrows). The read
  route (core/RangeReader.cpp) reads the record: a call never re-decides halfway. With no plan,
  the budget's room now, the same rule.
- **Asked once a call (as built, E4).** How much of a file stays in memory between its uses is
  `Plan::keep(p, bytes, in_flight)`: under the governing plan the first answer for a range is the
  call's, so a routine that asks per panel or per operand pays one page scan of the range, not one
  each time (the page scan of a 16 GB file is 60 ms: `(A + A) @ v` spent 30 s of 44 asking it per
  64 MB panel; PR 472). The stored-rows source, the slab loader and the panel product ask it.
  A band of stored rows read by pieces is asked for once (`io::ask_band`, in
  `src/core/StoredRows.cpp`): inside its `core::AskedScope` the pieces' own small asks are
  skipped, so the disk reads the band's long runs (the zip square routes and `trace(A @ B)`).
- **A new file's write route, decided once (E4 step 2).** `Plan::writes(bytes, share)`: Mapped
  while the file fits in what is left of the room the governing plan read (less its claim), its
  bytes drawn from that remainder and given back when the file goes; Explicit past it. The mapper
  asks it once, when a fresh file is mapped, and keeps the answer: it pre-faults a Mapped file,
  keeps a write handle for an Explicit one, and the sink (`RangeWriter`) writes it by the same
  answer, on Linux and Windows alike (four budget readings before, a moment apart).
- **Observable.** `pc.last_io_trace(op)` gains `plan`: the route, the claim, the declared
  passes and the result's place. `benchmarks/residency.py` checks measured passes against the
  declared ones (§7's gate). In the tests the read gate records the most passes any plan declared
  while it ran (`read_gate::Counts::declared`, from `Plan`), and
  `tests/engine/test_declared_passes.py` fails a multi-pass routine whose measured reads exceed
  them: a routine that sizes its passes from the shape alone, outside the plan, is caught there.
- **Every multi-pass routine takes its passes from the plan** (2026-12-24, catalog 851-852): a
  route whose reads depend on the memory it holds declares `Route::passes_at`, and the routine
  sizes the blocks it holds from what the plan grants, never from the shape alone. The tiled
  product (strips held), the slab LU and Cholesky (`slab_group`: the earlier groups read
  P / (2 G) times), the slab solves (`solve_group`: X's blocks a group at a time, the factor read
  once a group, the groups from the plan's work on either route). Shapes still fix the BLAS calls
  (slabs, blocks, chunks), so values never depend on the grant. The block Krylov solver and
  `trace(A @ B)`'s blocks declare their operands (`Cost::operands`), so their residency is the
  plan's from the start.
- **The plan decides by predicted device bytes** (2026-12-25; LAYER_ENFORCEMENT.md §4.3). A cost
  lists every storage the call touches: its operands (`Cost::operands`), the temporaries it makes
  and sweeps and its results (`core::Stores`, §3.6), and each route says what it does to each of them past
  the memory (`Route::sweeps(store, work)`: reads and writes in multiples of its bytes; by default
  an operand read `passes` times, a temporary written and read once, the result written once).
  The plan evaluates every candidate, the RAM route on the same footing as the others: a route
  (one per part, below), a working memory (each route's least and wanted, and the room past each
  set of storages that could be kept), and what stays in memory. A kept operand costs its one
  load, a kept temporary or result nothing; a streamed storage its bytes times its sweeps. The
  fewest predicted device bytes win (a tie, within a MiB or a millionth, goes to the earlier route,
  then the larger work). What stays is one rule: what a route needs in memory first (a result
  factored in place, `result_in_ram`), then by bytes saved per byte kept (the swept most stays,
  the written once goes to disk first), then what saves nothing while room is left (a storage
  read once keeps its pages). Where a RAM route's result goes to a file and what is left does not hold
  its writer's stripes, the storage kept first is given up instead and the rest chosen again: the result
  may then stay (an inverse just over its need keeps its result, not its identity). A first candidate that
  keeps everything ends the search. The decision places the call's storage: each declared temporary
  and result goes where the decision put it (kept: drawn from the claim; else a file) when the plan
  makes it (§3.6); the
  operands' records (`Plan::of`) are the decision's. It replaces `Route::temps_in_ram` (PR 775's
  special case: the RAM route only while the factor fit beside the result).
- **Costs compose** (`Cost::parts`). An entry that runs other entries (the inverse: the factor,
  then the solve) declares them as parts, each with its own cost and the map of its storages to
  the composed cost's (the factor's result is the inverse's temporary F, the solve's operand):
  `core::Composed` holds the maps, filled from the storages' names (`cost.add(factor, {0}, {{factor.factor, f}})`);
  a routine's cost that others compose is a `core::CostOf<Ids>`, the cost with its storages' names.
  The map names declared storages by their index (`Cost::index`); one that a part makes and the
  composed cost declares is made once, by the composed plan, whichever of the two is asked. A storage
  no part names is the call's own (written once; a temporary read once too).
  The composed plan decides every part's route and work and places the shared storages once; each
  part's own plan, made inside the call, is handed its part (`Plan::part(i)`) and takes
  that route and work instead of deciding again, claiming nothing (E4: a call never re-decides
  halfway). For `inv` past one slab at n = 54,000 with room for one of A, F and X: F (read once
  a group of X's blocks) stays and X (written once) goes to its file, written a large group of
  columns at a time; the run before kept X and read F from a file 7 times.
- **One record of the decision** (`core::Decision`, `Plan::decision()`): each part's route and
  work, each storage's place and predicted read and written bytes, the peak, and the routes'
  arithmetic where they declare it (`Route::arithmetic`: multiply-adds for the products, the slab
  LU and the solves; recorded for the time-left estimate, not weighed by the choice). The trace prints it
  (`plan: ...` in the kernel log); the I/O check compares each operand's reads with its predicted
  sweeps past the memory.
- **Preview.** `Plan::preview(cost, room)` is the decision as a pure function (the constructor
  is that function at the budget's figures). `Plan::Steps(room)` previews every step of the calls
  made while it lives: each governing plan records its decision at `room` and throws
  `Plan::Previewed`, so the step unwinds before any work, and the call goes on to its next plan with
  what the step would have given. Two shared places do that, and a routine says nothing of it
  elsewhere. `Plan::outcome(f)` (every binding, through `without_gil`; the importers) answers with a
  matrix or vector of the plan's declared result, where the decision put it, whose values throw when
  read; what earlier results hold in memory is off the later steps' room. `Plan::answer(f, most)` is for a
  value the rest of the call is planned by (a mask's count, a matrix's extremes, a structure check): `most()`
  is the answer whose rest costs the most, and the steps after it are marked `at_most`. A lazy
  operand is a step too, and is lazy again afterwards; nothing is kept in the derived-value cache.
  A small call has no plan, so it runs, also after a step that was unwound. It can change nothing the user holds:
  a storage knows the preview it was made in, and the doors to its bytes (the write gate `PersistentObject::written`,
  the writable pointer, `RangeWriter`) give a previewing thread, and the pool workers of its loops, only the
  storages of that preview; at any other they throw `Plan::Previewed`, which ends the call
  (`MemoryMapper::refuse_previewed_write`); `close` asks the same. An imagined storage has no bytes to read on those threads either, and a
  file being saved does not take its name (`_refuse_in_preview`). An error raised after an assumed answer ends the
  preview too: it may be that answer's. `Plan::Steps()` records the steps of a real run the same way.
  From Python, `_pycauset._plan_preview(fn, room)` returns the whole call as a dict (its bytes summed,
  the largest peak, each step under `steps`; None when the call made no plan; `whole`: false when
  the call read a value a preview does not have, or had several results, and so ended there), and
  `_pycauset._plan_steps(fn)` the run's. `tests/engine/test_plan_steps.py` runs both for every public
  operation: the preview is never under what ran. CI dry-runs the plan at sizes it cannot run.

### 3.3 The panel source (`src/compute/ooc/Panels.hpp`)
One way for every routine to read an operand past the memory: the value reader (Values.hpp),
asked for panels instead of tiles, over the operand's RangeReader route.
- A panel is a run of **stored** rows (or 64-row bit blocks, or packed rows), in storage order,
  double-buffered (the next read in flight while the current panel is computed: RangeReader's
  `prefetch`), sized from the routine's claim, delivered as a span in the compute type.
- A view is read **as stored**: a transpose is a panel of stored rows that the routine uses as
  columns (the rule #176 / #178 applied by hand to `sum_axis`); a window is a panel with the
  base's stride (500); a scaled or conjugated view is its base's panel with the factor (501,
  487); a reversal is a panel read backwards (501, once a negative-stride view exists, LAZY.md
  L1).
- **Producers.** An operand without storage of its own gives panels from what it is: a lazy sum
  the sum of its terms' panels (524, 499), a grid its leaves' panels in their own dtype and class
  (486; no `tile_of` conversion), a closure or a pending relation its rows from the order layer
  (`build_for_rows_on_demand`, with a claim instead of half the free memory). A pending product
  is realized under its consumer's plan (#176's rule), so it is a declared temporary.

### 3.4 The shared out-of-core routines (`src/compute/ooc/`)
Five routines, each templated on the family's functor like the family kernels (one code path per
operation, the operation a template argument of the innermost loop only):

1. **Stream** (`stream_rows`): one front-to-back pass over every operand's panels; the map, zip
   and reduce families' out-of-core route (element-wise ops, copies, casts, sums, norms,
   extremes, axis reductions read as stored). The reduce family's per-op transposed cases
   (#176, #178) become this routine's rule.
2. **Mirror tiles** (`mirror_tiles`): an operand read together with a transposed one (`A + A.T`,
   `A.T.copy()`, `trace(A @ B)`'s `B^T`, the symmetry check): square tiles (i, j) and (j, i)
   read in storage order of the panel source, the pair sized so both fit the claim (#157's
   check, made the routine). Each file is read about once (469: 1.10 passes).
3. **Panel product** (`panel_product`): `A @ X` with X of w columns (w = 1 is the matvec): X and
   the result in RAM, A streamed once by row panels, one `?gemm` / `?gemv` / bit kernel per
   panel (#163's loop, generalized). The top-k eigensolvers' block product of width 4 for every
   stored structure (528: 4 products a read), thin products (496), windows and scaled views
   (500, 501), integer k-panels (#137's `read_panel`, 474) and the order layer's w-column
   products all run here.
4. **Tiled GEMM** (`tiled_gemm`): `C = A B` past the memory: a row strip of A (b x K) held while
   column strips of B (K x b) stream past it, each C tile one `?gemm` over the full K and written
   once (no K split: the values are the RAM route's, rules below). A is read once and B about
   m / b times, with b from the claim (b ~ claim / (2 K x element)): at n = 16,000 float64 and a
   1 GB claim, b ~ 4,000, so about 5 reads of B and 1 of A (~10 GB), against 236 GB measured (522;
   the catalog's square-tile estimate, ~3 reads each, needs a K split and is not bit-identical).
   Integer and bit operands keep their exact inner products and may also split K.
5. **Stream into** (`stream_into`): values computed or copied straight into a destination (a
   save's section, a `.npy` payload after its header, an `out=`) with the container's checksum
   folded in the same pass, the write accounted to the write-behind's dirty budget (one ledger
   with 479's sprinkle accounting).

Rules: every routine checks Ctrl-C and reports progress per panel (LongRun) and runs its panels
in parallel through ParallelFor.

**A route never changes a value.** The route and the panel size depend on the budget, which is
machine state, so they must not decide a single bit (CLAUDE.md: estimates never decide a value;
LAZY.md §3, tier A rule 1: never on machine state). Three rules keep every route bit-identical
to the RAM route:
- **A panel never splits a sum whose order the RAM route fixes.** Untransposed products split
  their outputs only (each dot product is the one `?gemv` / `?gemm` computes, as #163 does);
  the tiled GEMM splits C into tiles over full-K strips of A and B (A's row strip b x K, B's
  column strip K x b; the minimum claim is two strips of 64), never K, for float and complex
  dtypes. Integer and bit products are exact, so any split gives the same values.
- **Where a sum must be split** (a transposed matvec's panels adding into y, an axis sum read
  as stored, a stream's reduction tiles), the split points are a function of shape and dtype
  only (today's 64 MB of stored rows, the reduce family's tiles), and the RAM route uses the
  same split. The claim decides how many fixed panels are in flight and buffered, never where
  their boundaries are. (Today #163 splits a transposed matvec only when the matrix is
  file-backed, so its last bits depend on placement: this rule fixes that too.)
- **The route tests compare bits**, not tolerances (§7).

### 3.5 Save and load: one pass
- **Save.** `save(x)` is a plan whose destination is the payload section: an existing object is
  streamed into it with the checksum computed in the copy (502, 533: one read); a lazy or
  pending result is computed into the section, never into a temporary first (530). The separate
  `_payload_checksum` pass goes.
- **NumPy formats.** `save_npy` / `save_npz` (stored) write the header, then `stream_into` the
  payload: no `to_numpy`, no export guard (531). `load_npy` and `convert_file` map a C-ordered
  `.npy` copy-on-write as `.pycauset` files are (525, 532; §9 decision 2 on the default).
  `load_npz` maps an uncompressed member and streams a compressed one into one storage (534).
- **The derived-value cache is unchanged**: sections are written by the same stream.

### 3.6 In place and `out=`
`A += x` (every augmented operator) and `pc.add(A, B, out=C)` give the plan a destination: the
operand's own storage when it has one owner (copy-on-write's `use_count`, already there), else a
new one (526).

An assignment (`A[...] = x`) writes into a matrix too, and opens it with its plan:
`PersistentObject::open_write(runs, bytes, whole, cost)` gives the plan under which the write runs. It declares
no new bytes, unless the matrix shares its storage with another object (or is a loaded file whose written
pages do not fit): then the storage of its own is declared with the write, made by the plan, and filled by an
explicit copy, which the plan counts as an operand read. The write's values go into the copy as it is made
(`core::CopyEdit`): one write of the new file. Where its positions come in no order the copy is made first
and the plan counts the write after it too. A write that covers every stored byte copies nothing (881).

The declaration is the request. A call declares each storage it makes in its cost, before its plan:
its shape and how it is written (`core::Stores`: `cost.result(shape, How, reads)`, `cost.temp(name,
shape, How)`), and asks the plan for it by the id it got (`plan.make(id)`):

- The bytes are the class's own, asked once (`ObjectFactory::storage_bytes`) for the claim, the bound
  and the placement. A plan places what it makes by its id; nothing is matched by size.
- `cost.result` asks the destination first. Where it takes the result the call declares no new bytes,
  so its plan claims none for it, and `make` returns the matrix over the destination's storage. The call
  says how it reads its operands (`Reads`): element by element, each before the result's there is written
  (over an operand of the result's own layout), or whole (a product: over no operand's storage).
- A temporary is written once and read once past the memory, or as the route's `sweeps` says.
  `cost.block<T>` declares rows of a type no matrix holds (a product's 128-bit sums), and
  `plan.make_block<T>` hands them out as T.
- `How` says what the plan does to the memory: `Once` (every stored byte written once by the call: not
  cleared) or `Placed` (values among zeros: cleared). The tests fill `Once` storage with a pattern
  (`_fill_new_storage`, on in every suite), so a byte left unwritten shows.
- An id is made once; a second time, or an id the cost did not declare, is a `logic_error`.
- A call with several results declares each (`cost.returned(name, shape, How)`: never a destination's):
  its first is the one the routes' sweeps speak of, a later one is written once. Each is kept or put in a
  file by itself, and all that go to files are checked against the disk together before any work.
- A temporary its kernel works on as memory (expm's square buffers) is no storage but a buffer of the call's grant,
  counted in the route's `work` (§3.9).
- A storage only known below the entry (C^T's bits for a closure's lower half) is declared in a plan
  of its own there, nested in the call's: its own decision places it, its bytes are charged to the call,
  and what a nested plan may create is added to what the call may create (the bound below).

The loop families and what stands behind them are on it (`EntryCost`, math/EntryPlan.hpp): zip, map,
scan, reduce (each line reduction's vector), the conversions, `linear_vector`, `diagonal`; the
products: `A @ B` on every route (its result, the operands' digits of an exact integer product), `A @ v`,
`kron`, the blocks of a trace; and the factorizations, the solves, the eigen problems (`pinv` and the top-k
solvers too) and the matrix functions, each routine with its own cost: `slab_lu_cost`, `slab_unpack_cost`,
`slab_cholesky_cost`, `slab_solve_cost`, `cpu::eigh_cost`, `eig_cost`, `qr_cost`, `svd_cost`, `solve_cost`,
`lstsq_cost`, `expm_cost`, `schur_cost`, `block_krylov_cost`; `lu` and `inv` compose theirs. The first four
write their own routes, the others state their bytes and storages to a shared cost (`lapack_cost`,
`krylov_cost`). Where a product's rule is chosen below the entry, its one storage is made
there by a plan of its own (`made_matrix`, `made_vector`, math/EntryPlan.hpp). Under
their plans the call's storage is bounded by what it and the plans nested in it declared, and storage of 1 MiB or
more placed any other way is a breach of the I/O check ("undeclared").

Indexing and the bindings are on it too: every gather (`gathered`, Gather.cpp), NumPy imports, `pc.zeros` and the other
constructors, the values of an indexed assignment (`new_matrix`, `new_vector`, math/EntryPlan.hpp: one new storage and
its plan, never the destination's, since an operand is often read in while the call's destination is open). A result
whose length is not known before is counted first: `positions_of` (nonzero, argwhere, a mask) counts the set bits under
one plan, then declares its vectors at their exact length in a second. Nothing is sized by a guess.

The order layer makes its causal matrices the same way (`order::family_triangle`: the relations read, and the stored bits
of the result), and a save asks its plan whether the payload is made in RAM (`Plan::in_ram`) before it opens the file's
section for it. No other way to make storage is left: `key::New` (LAYER_ENFORCEMENT.md §2.4). The dominance links of a
sprinkling (`dominance_links`, Sweeps.cpp) collect lists of a length that is not known before, in heap vectors: working
memory, not a storage, and not claimed yet.

### 3.7 The write-behind and the resident part
MEMORY_SAFETY.md's mechanisms stay. Their inputs come from the budget: the dirty-data budget is a
claim, the resident part of a mapping (Windows `resident_share`) is a claim sized from `room()`
instead of its own reading, and `short_now` (WriteBehind.cpp) reads the one figure (521's fix
becomes the budget's definition, not a special case).

### 3.8 A call's scratch: the grant (`core/BufferPool.hpp`, `src/core/MemoryPlan.cpp`)
A kernel's working buffers (`core::PoolScratch<T>`) come out of one account per call, the **grant** of its governing
plan. It holds two figures: what the plans of the call allow, and what its threads hold of it. A buffer asks it before
it is allocated: inside the grant that is one atomic addition, with no lock and no figure read, and giving it back is
another. Nothing is asked per element or per row.

What widens the grant, each as far as its plan was really given, and only while that plan lives:

| Who | States | Where the room is short |
|---|---|---|
| a cost's route | its `work` | as the route says: refused, or as far as it goes |
| a cost, `cost.scratch<T>(count, Per::Thread)` | buffers of a fixed size the kernel holds whatever happens | granted past the room (an overdraft), so every other figure sees them |
| a family's loop (`Plan::loop(parts, per_part, shared)`) | what each part takes | at least one part; **fewer parts run side by side** (`Plan::side_by_side`, asked by the parallel loop each time it starts) |
| a kernel whose route is known only below the entry: `scratch_plan<T>(count, per)`, `reading_plan<C>(a, h, w)` (blocks of a matrix read on every thread), `past_work(held, work)` (the least a kernel sized by its `work` holds) | as `cost.scratch` | as `cost.scratch` |
| the value reader | nothing itself: `Reader::scratch_bytes(h, w)` says what a read takes beside the caller's buffer, and the loop over it counts that | |

A buffer that fits nowhere in the grant (1 MiB of small tiles aside) is **late**: it is claimed from the budget, or
refused, before it is allocated, and the I/O check records it ("late: ..."), so a test run under the check fails. A
calling thread with no governing plan (small calls make none) has a grant of its own that allows nothing, and the pool's
workers carry it as they carry a plan: a grant is never shared by two calls. `Plan::last_scratch` is the meter.
A declaration under 1 MiB makes no claim, unless the call holds so much already that the two together pass it.

A reader of stored rows draws its buffers (`Plan::draw_work`) from the governing plan's own `work` alone, never from what a
loop or a kernel was granted for buffers it names. A bare `budget::Claim` grants nothing: only the plan and the makers of raw
blocks (the range writer, the row source) hold one.

No working buffer of rows x columns is on the C library's heap: a counter under `malloc` finds no block of 1 MiB or more
that the engine takes there in any operation (`tests/engine/test_heap_blocks.py`). What a call makes and keeps (a set's
points, an `Edges` object's lists) is not scratch. A list whose length is known only once it is made (the links a sweep
finds) is granted a stated bound while it grows, a block at a time, and what it holds past that once it is made.
Nor is one of a value a line: a reduction along the rows holds 256 rows' running values a thread and writes their
results as they are known (`stream::LineSink`), where it held every row's (320 MB for 20,000,000 x 2, in no plan). Down
the columns, and for the packed kinds and diagonals, every line stays open to the last row, so those walks hold a value a
line, and count it. Both tests (a counter under `malloc`, the late buffers) run on 700,000 lines too.
The block eigenvalue solver works in Eigen's own matrices, which no grant hands out: its plan states them, and the same
test compares what the solver holds at one time with that claim.

The grant is asked afresh by every buffer and every parallel loop. Nothing keeps its size, so a later step can change
it during a call (§10.6) without the kernels knowing.

### 3.9 In memory, or refused (`core/Ram.hpp`, `core/InMemory.hpp`, `math/Load.hpp`)
A BLAS or LAPACK routine reads and writes its arrays over and over, in its own order. On a file's mapping it runs by page
faults. So the typed routines (`compute/cpu/Blas.hpp`) take no pointer but a `core::Ram<T>`, a place in memory, and one
comes only from:

| From | For |
|---|---|
| `core::PoolScratch<T>` | a buffer of the grant: a factor overwritten in place, a work matrix |
| `core::InMemory<T>`: `load<T>(a)` an operand, `ResultInMemory<T>(out)` a result | a whole matrix the routine works on: its own memory when it is in memory, else a buffer of the grant, read in once or written out once |
| `core::Line<T>` | one row, a diagonal, pivots, eigenvalues: as long as the shorter side of a matrix the call holds, and at most 256 MiB; past that the routine has to work in pieces (`std::logic_error`). A vector as long as the long side (the row order of a tall matrix) has no bound: `core::VectorInMemory<T>`, counted in the plan |
| `OperandPieces<T>` (`math/ViewRead.hpp`), `ResultPieces<T>` (`math/Load.hpp`) | the two vectors beside a matrix read in pieces of rows, asked for by parts: where they are when they are in memory, else a buffer of the largest part asked for, which the plan grants whatever the room. A result's parts go to its file through the shared writer. `BitsInMemory`: a bool vector's words |
| `io::RowPiece::block<T>()` | a piece of a walk over stored rows, which reads a file as its plan decided |
| `core::as_it_lies(core::Lies::..., p)` | a storage used where it is, a file's mapping too |

The buffer that stands in for a file is counted in the routine's `work` (`load_staging`, and a result's by its cost), so the
plan refuses before any work and says what was needed and what there was. An operand in the routine's own number type is not
converted first and copied again: a LAPACK routine that overwrites its input gets the one copy, `load_copy<T>(a, order)`.

**The list that only shrinks.** A call that finishes today on a file that looks like memory, and has no way to work in
pieces yet, keeps running (maintainer, 29 December 2026). Those places name a value of `core::Lies`, and a bare pointer
does not compile in a BLAS call. The list counts reasons, not the lines that use them: a new line needs the raw pointer, which
the compiler's list (`tools/doors.json`) counts.

| `Lies::` | What | Goes at |
|---|---|---|
| `ProductOperands`, `ProductResult` | a dense product whose operands or result one BLAS call a block reads or writes in place | step 6, tiles |
| `DigitProduct` | an integer product's float64 digits | step 6, tiles |
| `TriangularSolve` | `?trsm` on a triangle's dense form and the solution | step 5, slabs |
| `CausalPropagator` | `compute_k`'s dense a I + C, inverted in place | step 5, slabs |
| `DotBlocks` | blocks of 8,192 values read once in order | step 6, tiles |
| `KrylovVectors` | an eigensolver's small projected problem, in Eigen's own matrix, and the vectors Spectra hands a product | step 7, sweeps |

**The vectors of a matrix-vector product.** One is as long as a stored row, and every piece of rows needs all of it; the
other follows the rows and has no bound. The second is asked for a piece at a time. The first is held whole where the kernel
holds rows or lanes as long already; the product of a dense matrix takes the columns in windows where a stored row is longer
than 256 MiB (the bound of a `Line`), so neither vector has a length a product refuses.

**An export to NumPy** is an array in memory or a refusal that points to `pc.convert_file`, for every class (maintainer, 1
January 2027). Values that are not plain dense storage are written out into a storage the plan makes in memory
(`Plan::make_in_ram`), after the guard let its bytes through (`Plan::require_export`); the array owns it. `allow_huge=True`
skips the ceiling and the safety margin, not the memory the machine has free (`budget::Margin::none`).

## 4. What stays, what goes

| Stays | Goes (replaced by the budget, the plan and the routines) |
|---|---|
| MemoryGovernor's readings and the pressure level (MEMORY_SAFETY.md §3.1-3.2) | `placement_threshold`, `set_memory_threshold`, `PYCAUSET_MEMORY_THRESHOLD`, the per-thread override and its LongRun hand-over (a user's `storage="disk"` stays, as a request) |
| WriteBehind's passes, dirty budget and pause | TempBudget.hpp / .cpp, `matvec_temp_budget`, `set_temp_budget_ram_fraction` |
| RangeReader and the explicit-read route (under the panel source) | `require_lapack_ram` and its copies table (each LAPACK entry declares its cost) |
| The value reader, ParallelFor, LongRun | the seven per-kernel fractions of the free memory; the export guards' own figure |
| RAM kernels: BLAS, LAPACK, bit kernels, the order layer's families, the family loops | #163's private panel loop in CpuSolverMatvec.cpp, CpuProductPanels' `read_panel` / `kPanelBytes`, #157's tiled check loop, `sum_axis`'s transposed cases (all become routines) |
| The container format and the derived-value cache | persistence.py's second checksum pass; io.py's `to_numpy` save and copying loads |
| `storage=` / `set_backing_dir` | `matrix_block_width`'s closure-only rule (every stored structure is w-wide) |

## 5. Every cataloged bug and what removes it

"Removed by" names the piece of this design; "not this design" names the owner where the entry
is not a memory question (it stays with its family, the lazy layer or the order layer). Fixed
entries are listed with what their fix becomes, since the revamp must keep them fixed while it
deletes their private code.

| # | Status | Removed by |
|---|---|---|
| 468 | fixed #163 | §3.4.3: #163's panels become the panel product; every matvec route gets them |
| 469 | fixed #157 | §3.4.2: the tiled check becomes the mirror-tile routine |
| 470 | open | §3.4.2 mirror tiles for the transposed operand; §3.2 places the result with the strip's claim counted, so a RAM result no longer starves the pager |
| 471 | fixed #157 | §3.2: refusal before any allocation for every operation; `require_lapack_ram` deleted |
| 472 | open | §3.2: the block Krylov basis is a declared cost (refused with the numbers, or file-backed) and a claim instead of half the free memory |
| 473 | open | not this design: `__array_function__` (ops B12). The export guard reads the budget |
| 474 | fixed #137 | §3.4.3: the k-panels run in the panel product; `kPanelBytes` becomes a claim |
| 475 | fixed #137 | not this design (map family) |
| 476 | fixed #137 | §3.3: the lazy operator is a panel producer; no change in behaviour |
| 477 | fixed #136 | not this design (import) |
| 478 | fixed #136 | not this design (LU kernel) |
| 479 | fixed #145 | §3.7: the sprinkle's accounting is the budget's dirty claim |
| 480 | fixed #159 | not this design (sprinkler) |
| 481, 482, 484 | fixed | not this design (CI) |
| 483 | fixed #136 | not this design (BLAS arguments) |
| 485 | fixed #174 | §3.2: a write-out in another dtype is a declared temporary, so a route that needs one shows in the plan and loses to one without |
| 486 | open | §3.3: a grid is a panel producer of its leaves in their own class; `grid @ v` is the panel product (with blocks item 4) |
| 487 | open | §3.3: a transposed scaled view is read as its base's panels with the factor; the write-out goes |
| 488 | open | not this design: `matrix_power` consumed by a matvec (LAZY.md L3.3). The plan shows the n^3 integer temporary |
| 489 | open | not this design for the algebra (the order layer's Gram of a transposed operand); §3.4 for Ctrl-C, per panel |
| 490 | fixed #176 | not this design (threads) |
| 491 | open | not this design: integer consumers of a pending product (LAZY.md L3.1) |
| 492 | open | not this design: the diagonal / window consumers of a product (LAZY.md L3) |
| 493 | fixed (step 7) | §3.4.2 + §3.4.1: `trace(A @ B)` as blocks of A against mirror tiles of B, summed; no `A * B.T` matrix |
| 494 | open | §3.4.2: a transposed copy by mirror tiles |
| 495 | fixed #176 | §3.4.1: storage-order streams are the reduce family's rule; the special case goes |
| 496 | open | §3.4.3: X resident, A read once by row panels |
| 497 | open | not this design: structure algebra (strict upper times strict upper; BinaryAlgebra) |
| 498 | open | not this design: the order layer's consumers of a closure sum |
| 499 | open | §3.3: a lazy sum is a panel producer, so `(C + 2C) @ v` streams its terms (LAZY.md L3.4 through the routine); no int8 triangle on disk |
| 500 | open | §3.3: a window is a panel with the base's stride; no copy |
| 501 | open | §3.3: the scaled view's panels with the factor (2 * A: one pass); the reversal once a negative-stride view exists (LAZY.md L1) |
| 502 | fixed (step 8) | §3.5: one read, the checksum in the copy (as 533) |
| 520 | open | §3.1-3.2: the threshold goes; RAM while the result fits the budget |
| 521 | fixed | §3.7: the one figure is the budget's definition |
| 522 | fixed (step 5) | §3.4.4: tiled GEMM past the memory |
| 523 | open | §3.2 removes the file write while memory is free; the bits themselves go only with the order layer's row and column counts as a producer (§3.3) |
| 524 | open | §3.3 producers (sums, windows) + §3.4.1 streams + 493's trace route |
| 525 | fixed (step 8) | §3.5: `load_npy` maps by default (§9 decision 2) |
| 526 | fixed (step 9) | §3.6: in-place operators write into the owner's storage |
| 527 | fixed #178 | §3.4.1: as 495 |
| 528 | open | §3.4.3: a w-wide block product for every stored structure |
| 529 | open | §3.2 for the files (RAM while it fits); the dense `P` is a decision (§9 decision 4) |
| 530 | first write gone (#183) | §3.5: the section is the plan's destination; a pending product computed into it waits for step 9's destinations |
| 531 | fixed (step 8) | §3.5: header, then the payload streamed |
| 532 | fixed (step 8) | §3.5: the source mapped |
| 533 | fixed (step 8) | §3.5: checksum in the copy |
| 534 | fixed (step 8) | §3.5: uncompressed members mapped, compressed ones streamed into one storage |

Of the 50 entries: 29 are removed or kept removed by this design alone, 6 need it together with
another layer's consumer (486, 489, 499, 501, 523, 524), 15 are not memory questions.

## 6. Migration (PR-sized; each deletes what it replaces and reports its net line delta)

Each step's gate: the atlas 0 wrong; the workloads (benchmarks/causal.py) no slower; the
residency benchmark (benchmarks/residency.py, recorded in benchmarks/db) no worse on any
pattern and better on the step's entries; `tools/check_memory.py`'s baseline lower or equal.

1. **The budget, readings only.** MemoryBudget with claims; `check_memory.py` and its baseline.
   The seven kernels' fractions and the two export guards take claims; RangeReader's
   "fits in memory" asks `room()`. Deletes the direct reads. (472's half.)
   *As built:* `budget::room()`, `fits(bytes, Margin)`, `derived_share()` (bits built only to
   speed the passes after: half the room, one rule for the three sites that had it; since the
   ratchet's leftovers, `Plan::derived_fits(bytes)`, asked by the order layer's planner itself) and `Claim`
   (the order layer's product waves, the one site that sizes working memory from the free
   memory). The placement check (`can_fit_in_ram`) counts live claims. `check_memory.py` has no
   baseline: it allows no direct read outside core/ and the governor's diagnostic bindings.
   `require_lapack_ram` and `matvec_temp_budget` read `room()` until step 3 deletes them (it did).
2. **Placement from the budget.** `place_in_ram` asks the budget; the threshold, its setter,
   environment variable, per-thread override and LongRun's hand-over are deleted, the block
   layer's `storage=` becomes a placement request. (520, 529's files, 530's first write while
   memory is free.)
   *As built:* `budget::place_in_ram(bytes)` is the one placement rule (the thread's request,
   then below 1 MiB always RAM, then the room with the pressure rules that were
   `MemoryGovernor::can_fit_in_ram`, which is deleted; its two other callers, the pre-fault of a
   new file, ask `budget::fits`). `budget::set_limit` is decision 1's cap (`pc.set_memory_limit`,
   `PYCAUSET_MEMORY_LIMIT`): the room is also at most the limit less `process_private` less the
   claims. The per-thread override became `budget::set_thread_request` (`storage="disk"`,
   `max_in_ram_bytes`, and the tests' way to force files: `_native._set_thread_placement`),
   still handed to LongRun's watched thread.
3. **The plan at the entry.** `Cost` / `Route` / `plan()`; the shared entries (ZipEntry.hpp, the
   map and reduce entries, MatVec, the LAPACK entries) declare costs; TempBudget and
   `require_lapack_ram` are deleted into it; `plan` in the trace. (471 kept, 472, 485 kept.)
   *As built:* `core/MemoryPlan.hpp`: `Route` (work min / want, declared temporaries, passes;
   `passes` is a number for now, a function of the claim once step 4 has routes
   that depend on it), `Cost` and `Plan`, an RAII object that picks the route, holds its claim and
   governs the storage created on its thread: a new storage is drawn from the outermost plan's
   claim first (so `budget::place_in_ram` puts it in RAM: `Plan::place(bytes)`, the one placement
   call, which also answers with the trivial plan, the budget alone, when no plan governs), and the
   pool's workers run their chunks under the caller's plan (`Plan::OnWorker`, ParallelUtils.cpp and
   LongRun's watched step: E4 step 1), and it is refused
   past the larger of the declared result + temporaries and the room at the plan (TempBudget's
   bound, the free-memory share now all of the room: decision 3). The matvec entries and the
   LAPACK entries plan (`cpu::lapack_cost`: the factorizations from LAPACK's workspace queries,
   the rest by their copies, each routine its own cost); the zip, map and reduce entries plan with their out-of-core routes (steps 4-7), where a
   second route exists to choose. 472 stays with step 4 (the block Krylov basis's claim).
   `pc.last_io_trace(op)["plan"]`.
4. **The panel source and the panel product.** Panels.hpp over the value reader and RangeReader;
   #163's loop and CpuProductPanels' `read_panel` move onto it and are deleted; `matrix_block_width`
   is w-wide for every stored structure. (468 kept, 474 kept, 496, 500, 501's scaled half, 528.)
   *As built:* `src/compute/ooc/Panels.hpp` (`kPanelBytes`, `panel_rows`, `panel_starts` for rows
   of varying length, the panel loop with the next panel's `read_soon` (now `io::StoredRows`), `read_block`: the
   k-panel reader that was CpuProductPanels' `read_panel`) and `PanelProduct.cpp`: dense storage
   of T read as stored (transpose, window with the base's stride, factor as alpha, conjugation)
   by one `?gemv` (w = 1, `cpu::dense_gemv`: #163's loop, deleted from CpuSolverMatvec.cpp) or
   `?gemm` a panel, the panels now on every placement (the transposed sum's split no longer
   depends on the file); `cpu::block_product` for the eigensolver: dense float64 or integer
   storage and the packed kernel (CpuMatvecPacked.cpp) w columns wide for a float64 triangle,
   symmetric or antisymmetric class (the width a template argument of its inner loop, its rows a
   panel at a time). `matrix_block_width` is 4 for those classes as for the closure (528);
   `matrix_block_multiply`'s OneDigit sums take them, Exact stays single products. The matvec
   entry's plan reads the matrix once, what a walk of its file holds its working memory (as far as the room goes). The block Krylov basis (472) is a Cost:
   one route, `block_krylov`, with V and W its declared temporaries (`block_krylov_cost`:
   V read every pass and written once, W written a block an expansion, that block read back, and
   read whole only at a restart), each kept or put in a file by the plan beside A by the device
   bytes it saves (it was three routes, both in RAM, W a file, both files, which left the bases
   out of the comparison); the scratch claimed is 4 m^2 + n (min(m, k + 2w) + 4w)
   doubles (the projected problem, the Ritz vectors, a few blocks), counted past one panel. V and
   W are `Eigen::Map`s over the two storages the plan makes, and a restart
   multiplies them in place. Not yet: thin
   products through matmul (496, with step 5's tiled GEMM: the matmul entry's route), a packed
   window, float32 operators (their products stay float32's single products).
   *After step 4 (528's 1 GB cliff):* the panel loop (now `io::StoredRows`) keeps the
   `budget::keep_resident` bytes of a file that does not stay in memory whole (the end its next
   walk reads first) and lets each panel past them go after use. keep_resident is the room plus
   the range's pages in memory, at most the machine's or cgroup's total less the private memory,
   other files' pages and the claims, less two pieces in flight; the user's memory limit does not
   cap it (it caps what PyCauset allocates, not clean file pages), and a range that fits
   whole is kept whole, with no in-flight deduction (PR 408). Letting go is `core::read_done`
   (Linux: MADV_PAGEOUT where a part is kept, MADV_COLD was not enough to protect it in a 512 MiB cgroup;
   nothing where none is, so a machine with memory still finds the pages, and marking them cold only slowed
   the next pass: catalogs 859, 861; Windows trims the working set), so
   each pass reads only the rest. The packed kernel, whose values do not depend on the panels, reads a file
   that stays in memory as one panel (`io::path_of`, as every stored-rows walk); `?gemv` keeps its panels on every
   placement, its last bits depending on the row count.
5. **Tiled GEMM.** The out-of-core matmul route, dense and packed operands, real and complex;
   integer and bit operands through their exact inner products. (522.)
   *As built:* `src/compute/ooc/TiledGemm.cpp`, for dense float and complex operands (the R5
   kernel's DenseMatrix operands: a packed operand is still written out first, a declared
   temporary). The held strip is the operand whose strip is strided in its storage (op(A)
   transposed or op(B) untransposed), copied once; the other streams by its stored rows straight
   from the mapping (`io::StoredRows`: read ahead, let go past the resident prefix), or copied
   when it is strided too. The strips' widths come from the claim (the streamed strip at most a
   panel and a quarter of it). Bits: K blocking alone was not enough. OpenBLAS's AVX2 kernels
   partition a call among threads and edge kernels by its shape, so a tile of a larger call gives
   other last bits (a split at the RAM panels and 64-column alignment held on AVX-512 and failed on
   CI's CPU; `OPENBLAS_CORETYPE=Haswell` reproduces it). So both routes make the same calls:
   `ooc::gemm_grid` (row panels as before, each in blocks of 2,048 columns; a Gram product's
   panel squares, `?syrk` on the diagonal one), and the tiled route's strips are whole blocks;
   its lower triangle is copied a strip
   at a time. The matmul Cost: `ram.gemm` (no working memory of its own: the copies of operands are
   steps with their own plans; it still runs below the tiled minimum, passes one of B per RAM panel) and
   `ooc.tiled_gemm` (minimum a held strip and two streamed ones a block wide, passes one of B per
   held strip at the room). n = 16,000 in 3 GB: 59.9 s, 11.4 GB read, 2.8 GB written (was 388 s,
   236 GB, 42.7 GB); in RAM 32.5 s (30.2 s in whole rows; 2,048 columns cost 4-8%, 512 cost 31%). Integer products keep their exact k-panels; bit products
   their kernels.
   *Known limit (decided 2026-12-25):* below the tiled minimum (one grid block of A's rows held,
   two of B's 2,048-column strips streamed: 364 MB at n = 8,000) the product runs `ram.gemm`,
   which reads B once per row panel of the grid (3 passes of the operands at n = 8,000, whatever
   the room), past the read class's bound at rooms of 0.3 and 0.6 of a matrix (the plan's grid
   test lists both). A room-sized part would need a finer grid (in RAM about 8-26% slower from the
   extra BLAS calls) or a K split (other summation bits on that route), so the grid and the bits
   stay; the plan predicts and the trace shows the 3 passes.
6. **Mirror tiles.** The routine; #157's check moves onto it and is deleted; the map / zip copy
   of a transposed operand uses it. (469 kept, 470, 487, 494.)
   *As built:* first `src/compute/ooc/MirrorTiles.hpp`, now the access planner
   (`include/pycauset/math/Access.hpp`, ACCESS_PLANNER.md §3: `access::kTile` 512; a mirror piece
   gathered from X's stored rows, a run of each, asked for first when X is a file); `values::Reader::tiles()` / `block()` for a transposed dense operand. The zip family's
   two-operand and N-ary loops, the map family and the symmetry check (`mirrored_pair`, #157's
   file branch deleted) read such an operand in square tiles, a band of rows at a time, in RAM
   and in a file alike. `ReadAroundOff` is deleted: with read-around off the tiles read the
   file once at a third of the disk's speed. Measured past the memory with no cap (a 17 GB file,
   n = 46,000, on a 15 GB machine, against r2 at 918b3ac on the same file; runs 20261219T205531Z
   and 20261219T201924Z; the check's tiles narrowed to 256 columns after, run 20261219T213650Z):
   `A + A.T` 17.0 s against 27.0 s, the symmetry check 17.6 s against 43.4 s, `eigvalsh(A, k=4)`
   33.8 s against 65.8 s (its symmetry check), `A.T.copy()` 40.6 s against 47.1 s (its 16 GB
   write dominates). Not yet: 487.
7. **Streams for the families.** The map, zip and reduce families' out-of-core route is
   `stream_rows`; `sum_axis`'s transposed cases are deleted; `trace(A @ B)` as panels against
   mirror tiles. (493, 495 / 527 kept, 524's trace.)
   *As built:* the map, zip and reduce families already read a file front to back once past the
   memory (a 17 GB file on a 15 GB machine: `sum(A)`, the axis sums, `sum(A.T, axis=0)` 16.9 GB
   read each, `A + 1` 16.9 read and written; run 20261219T160141Z), and #178 made every axis
   reduction read a transpose as stored, so no `stream_rows` routine was added beside their loops.
   `trace(A @ B)` (Reductions.cpp `sum_of_product_blocks`) is sum(A * B^T) by blocks: one panel
   (64 MB: RAM even while the pressure is high) of whole rows, or 512 rows by as many columns; each
   block the zip of A's window against B^T's (mirror tiles) and the reduce family's sum, the blocks
   in parallel, their sums added in order (shape and dtype only). No n^2 temporary. Past the
   memory with no cap, against r2 at b4da79a on the same files: two 9.25 GB operands (n = 34,000,
   18.5 GB together, 15 GB machine) 14.1 / 14.8 s against 15.7 / 16.4 s (r2 held A * B^T, 9.25 GB,
   in RAM), runs 20261219T230222Z, 20261219T230317Z / 20261219T225811Z, 20261219T230259Z; two
   17 GB ones (n = 46,000) 24.0 s against 64.4 s, 32.6 GB read against 48.5, nothing written
   against 16.2 GB (runs 20261219T230534Z, 20261219T230600Z). Blocks one after another (each
   block in parallel) read at about 1.0-1.1 GB/s: 19.5 s (512 rows), 19.8 s (2,048 rows), 22.4 s
   (whole rows, 246); a block larger than 64 MB went to a file under pressure (24.3 s, 2.6 GB
   written). In RAM n = 16,000: 0.30 s against 0.43 s.
   *Then (550):* `trace(A @ A)` read A twice (as L and as R^T) and its block products went to
   files at 3.3x the RAM (the balloon: high pressure, little room): 72.1 s, 48.6 GB read, 12.8 GB
   written (run 20261220T012509Z; 43.3 s before #218). Now R^T over L's own storage takes square
   8 MB tiles (I, J >= I), an off-diagonal one counted twice (each element read once), and every
   block's product is written into a scratch matrix per thread made once in RAM under the call's
   plan (a destination, step 9): 15.8 s, 19.7 GB read, nothing written (20261220T014018Z). In RAM
   n = 12,000 0.083-0.088 s against 0.15-0.19; trace(A @ B) unchanged (two 9.25 GB files 14.4 s
   against 14.7, 20261220T014121Z / 20261220T014105Z).
8. **Save and load in one pass.** `stream_into` with the checksum; save of a lazy result into its
   section; `save_npy` streamed; `load_npy` / `convert_file` mapped; `load_npz`. Deletes the second
   checksum pass and io.py's export and copy routes. (502, 525, 530-534.)
   *As built:* save's write (bind_persistence.cpp `write_payload`) hashes each 64 MB chunk as it
   copies it (`PayloadHash`, the same checksum; the separate pass after the copy is gone), reads
   the storage through the stored-rows source (`StoredRows::Cursor`) and writes it through the
   shared writer (`io::Stored` on the payload's section, W3: its own `pwrite` / `WriteFile` loop
   is gone), the copy on a worker while the chunk is hashed. `save_npy` /
   `save_npz` write NumPy's header, then the payload a 64 MB panel of rows at a time (each the
   engine's export of a row window, any class, dtype and view; a transposed matrix as its stored
   rows, in Fortran order), or a plain storage straight through `write_payload`; the file is
   staged and renamed as `save`'s is (no export guard, no whole array; `allow_huge` is gone).
   `load_npy` maps by default (§9 decision 2; `mmap_mode=None` copies), `convert_file` maps its
   source, and `load_npz` maps a stored member whose data is aligned to its elements (`save_npz`
   pads its member to 64 bytes) or streams the rest, a compressed member (and a bool or
   byte-swapped `.npy`) into one storage a panel at a time. io.py's copy route
   (`_array_to_pycauset`) is deleted. Past the memory with no cap, a 17 GB matrix (n = 46,000)
   on a 15 GB machine, against r2 at b4da79a: `save` 15.4 s against 29.6, 16.2 GB read against
   32.2 (runs 20261219T235600Z / 20261219T234014Z); `save_npy` 15.3 s, one read and one write,
   against a MemoryError (20261219T235620Z / 20261219T234440Z); `load_npy` 1 ms against 21.8 s
   and 16.1 GB written, `load_npy` + `sum` 8.2 s against 32.0, `convert_file(.npy)` 16.1 s and
   16.1 GB written against 57.9 s and 32.3 GB (20261219T235638Z / 20261219T234122Z,
   20261219T234223Z). With the memory free (a 1.95 GB file, n = 16,000): `save` 2.10 s against
   2.35-2.45, `convert_file` 2.18 against 2.5-2.7, `save_npy` 1.83 against 1.56-1.68 at half the
   peak memory (1.95 GB against 3.9): it now syncs the file before the rename, as `save` does
   (1.39 s without the sync); `load_npz` of a 512 MB `np.savez` member (its data at byte 63, so
   streamed) 0.34 s and +634 MB against 0.50 s and +978 MB (20261220T004546Z / 20261219T234503Z;
   `save_npz` pads its member's local header so its data is aligned and maps)
   (20261219T235138Z / 20261219T235146Z).
   A pending product saved past the memory (530, after step 9): the payload section of the
   staging file is mapped as a section being written (`SectionStorage`: shared, writable, its
   header not read) and is the call's destination while the product's producer runs
   (`MemoryMapper::produce`); the product's dense result takes it (declared with the
   destination open, everything else with it aside: `product_now`, so operand copies never do), the checksum is read back, and after the
   rename the lazy object takes the saved file's payload, mapped copy-on-write as a load maps it.
   A product the budget places in RAM is computed there and written once, as before (a file
   mapping's first writes fault page by page: 2.9 s against 0.74 at n = 12,000, run 20261220T021226Z). A realize inside
   another call sets the destination aside (`A += B @ C` computes B @ C into its own storage). The
   17 GB `save(X @ Y)` on a 15 GB machine, no cap: 39.5 s, 17.0 GB written against 54.9 s and
   33.3 GB (runs 20261220T021016Z old, 20261220T021517Z new); n = 12,000 in RAM 0.77 s against
   0.74.
9. **In place and `out=`.** `__iadd__` and the rest, `out=` on the ufunc entries. (526.)
   *As built:* a destination (core/Destination.hpp) is the one rule, read where the two
   element-wise families create their result (zip::run, map::made): the first result of exactly
   the destination's class, dtype, shape and diagonal, written whole, is an object over the
   destination's storage, which must hold its storage alone, not be a loaded snapshot, a window,
   a transpose or a view over bits, and have no operand reading it at other positions (`A += A.T`
   gets a new storage). Any other result is taken over: the destination adopts its storage and
   view (`assign`, O(1): `A *= 2` stays a factor; a grid takes the result's grid). Python's
   `inplace.py` holds the scope: `A op= x` (all but `@=`) and `out=` on `pc.add` / `subtract` /
   `multiply` / `divide`, the element-wise math and binary functions and NumPy's ufuncs; the
   result must have the output's class, dtype and shape (no casting; a dense output takes any
   class), else TypeError / ValueError with the output unchanged. A route that wrote an
   intermediate into the destination raises (a bug, not a fallback); the tests check `A op= x`
   against `A op x` bit for bit on ~4,000 atlas cells. Against r2 + steps 7-8 (0c00dc4, the old
   Python package on the same engine): n = 8,000 in RAM, `A += 1` 0.019 s and +0 MB against 0.043
   s and +488 MB, `A *= B` 0.025 against 0.056, `A += A` 0.016 against 0.049 (runs
   20261220T011006Z / 20261220T010957Z); a 17 GB computed matrix on a 15 GB machine, no cap,
   `A += 1` 15.0 s, peak +0.8 GB, 6.4 GB read and no second file against 22.9 s, +6.8 GB, 15.7
   GB read and a new 17 GB file; `A *= A` 18.2 s against 25.4 (20261220T011159Z /
   20261220T011045Z). A loaded file still gets a new storage (its written pages would be
   private memory). Net +207 lines in src and include, +134 in python/_internal (new code:
   nothing was replaced).
10. **Producers.** Lazy sums, grids and pending relations as panel producers (with the lazy and
    block layers' owners). (486, 499, 523's file, 524.)
    *As built:* a lazy sum (LAZY.md L3.4: now `ElementwiseRecipe`, `lazy_zip` in Elementwise.cpp, sharing
    `pending_result` with the lazy product) is consumed by the matrix-vector products term by
    term, each term on its own route (no n^2 sum formed; tier A rounding, as products), and the
    axis sums go through them; a grid's leaf keeps its own class where the product's float
    dtype is the same, and a 1-column product is the leaf's matrix-vector product; a pending
    relation's axis sums take the product route (its row and column counts) and its extremes
    the bit count. Two stored dense terms of the sum's dtype take the panel route
    (then `cpu::sum_gemv`, now `cpu::rows_gemv`): the sum's stored row panels made from one read of both terms, then the
    panel product's BLAS call, so the values are the eager sum's product bit for bit and each file
    is read once. Cloud, 17 GB file with the balloon: `(A + A) @ v` 29.5 s, one pass and nothing
    written, against 43.9 s and 16 GB (`A @ v` 28-29 s in the same session; runs
    20261220T073138Z, 20261220T073618Z; the term-by-term route made two passes: 54-56 s on this
    disk, PR 242); `(C + 2C) @ v` at 100,000 0.10 s against 10.5 s and 4.8 GB; `sum(C, axis=1)`
    at 150,000 0.11 s against 1.46 s and +1.36 GB (runs 20261220T050922Z, 20261220T050954Z).
    *Then (A22, catalog 574):* the producer generalized. `A * B` and `abs(A)` are deferred too,
    and the symmetric family joins dense and triangles. A pending element-wise result whose
    operands share its storage (`elementwise_rows`, LinearAlgebra.hpp) gives any byte range of
    its storage from theirs (`make_rows`: one operation of its dtype an element; an operand of a
    narrower dtype of its kind read converted, row by row in its own layout). Three panel
    readers take it: the dense panel product (`cpu::rows_gemv`, replacing `sum_gemv`), the packed
    kernel (`packed_t`) and the reduce family (`stream::made_total`: the stored result's parts and
    calls, so the same value). A scaled view of packed storage measures its magnitudes on the
    packed kernel's read (`cpu::packed_gemv`), as 501's dense one. 2 GB float64 packed file,
    `--balloon 13` (runs 20261221T022333Z old, 20261221T025120Z new): `(S + S) @ v` 3.82 s and
    2.0 GB written -> 1.92 s, nothing written; `sum(S * S)` 3.34 -> 1.98; `sum(abs(S))` 10.98 ->
    1.72; `max(abs(S))` 9.30 -> 1.79; `abs(S) @ v` 7.81 -> 1.60; `(2 * S) @ v` 2.40 s, two passes
    -> 1.54, one (`S @ v` 1.40). int8 file (`--balloon 12.5`, run 20261221T031041Z): `(S + S) @ v`
    (int16) and `sum(S * S)` 4.1-4.9 s, nothing written; the old build ran out of memory. Open:
    `sum(B & B)` of bool symmetric bytes (the result is dense bits: 1.3 GB written), integer
    abs, complex abs, a dense integer sum times a float vector (term by term).
    *Then (A24, catalog 576):* a conversion joins them. `A.astype(dt)` into a float / complex
    dtype of a whole plain matrix is deferred (`lazy_cast`, Conversions.cpp: op `Cast`), its
    operand of any dtype the conversion reads converted row by row into each panel
    (`Rules<T>::cast`, the eager cast's one rounding). 2 GB packed files at `--balloon 12.5`
    (runs 20261221T043321Z-043734Z old, 043813Z new): `S32.astype(f64) @ v` 24.4 s and 3.9 GB
    written -> 1.7 s, nothing written; `I8.astype(f64) @ v` 56.2 s, 15.6 GB written -> 3.8 s;
    `F16.astype(f64) @ v` 40.2 -> 2.6 s; `H64.astype(c128) @ z` 26.8 -> 1.8 s;
    `save(S32.astype(f64))` 29.5 s, 7.8 GB written -> 6.3 s, the file only.
11. **Write-behind on the budget.** Resident parts and the dirty budget as claims; `resident_share`'s
    own reading deleted. (521 kept, 479 kept.) Windows measured by the maintainer's machine, as
    MEMORY_SAFETY.md §5a.
    *As built:* the budget's ledger holds two standing figures besides the calls' claims
    (`budget::hold`, `Held::dirty` / `Held::resident`, counted in `claimed()` and so in `room()`):
    the write-behind's unwritten reported bytes (at most its dirty budget; the whole budget held
    while nothing was written took a small room from the tiled product's claim) and the views'
    resident parts. The dirty budget is sized from `room_for_held()` (the room with those two
    given back): two seconds of writing, at most a quarter of it, at least 256 MB, 64 MB under high
    pressure (it was at most 1/16 of the RAM, whatever was free). `resident_share` (Windows) takes
    three quarters of the same figure: its own reading of the governor (available less twice the
    reserve) is deleted. The passes' `short_now` compares the files to come with
    `room_for_files()`, the budget's available-less-reserve within the cap (`set_memory_limit`
    now makes the passes run; the claims are not taken off, since what they allocated is already
    out of the available figure: 521). Linux, the 17 GB matrix on 15 GB with the balloon, against
    the build before the step (bb365cb): `A + 1` 23.6 s both, `A + A.T` 39.2 against 42.0, `save(A)`
    16.1 both, `A += 1` 22.7 against 24.1 (runs 20261220T025657Z / 20261220T025456Z): the same, as
    expected where the resident parts are Windows only. Not measured on Windows (the PC was off):
    545 and 546 stay open for the PC run.
    *A6 (Lane B's rows 5 and 12, BUG_CATALOG.md "Rows 5 and 12 explained"):* the eigensolver's block
    width is 16 for a stored class of 8 GB stored or more (`matrix_block_width`), with a basis of 16
    blocks (256), a fact of the matrix: the 8.5 GB packed n = 46,000 on 15 GB with the balloon
    675 s and 761 GB read against 1,128 s and 1.68 TB (runs 20261220T040815Z / 20261219T223930Z).
    The known price: such a matrix held in RAM pays about four times the work per pass (at n =
    30,000, 3.6 GB, below the size: 60 s at w = 16 against 29 at 4). A product's grid makes a row
    panel per 2 x 10^11 flops (was 2 x 10^10): n = 8,000 in RAM 20 BLAS calls instead of 124,
    3.50-3.56 s against 3.97-4.19 (runs 20261220T031104Z-031137Z); past the RAM the products of
    rows 3 and 6 already had 64 panels (the cap) and keep them.

Steps 1-3 are the root cause 1 and go first, in order. Steps 4-8 are root cause 2 and depend on
3 only; 4 before 5-7 (they reuse the panel source). 9-11 can go in any order after 3. Expected
size: the engine loses its decision points and private panel loops (TempBudget, the threshold,
`require_lapack_ram`, the seven fractions, three private panel loops, the save's checksum pass,
io.py's copies) and gains the budget, the plan and five routines; I will measure the net delta
per step rather than promise a number.

## 7. How we know it worked

- **The residency benchmark is the gate.** Each pattern of benchmarks/residency.py (the audit's,
  plus one per entry above) records passes, bytes written and wall time; the target for every
  out-of-core pattern is at most 1.5 passes per declared pass, and no file written for a result
  that fits.
- **The plan is tested, not trusted.** A test per route forces the out-of-core route (a budget
  override, as `tests/engine/test_out_of_core.py` forces files today) and compares the values, bit for bit, with
  the RAM route, for every family, dtype group and view the atlas covers.
- **MEMORY_SAFETY.md's test** (`tests/scale/test_memory_safety.py`) still passes on Linux and
  Windows, with the balloon and the cgroup limit.

## 8. What this design does not do

- Move a live object between RAM and disk (kernels hold raw pointers, F-120): places are chosen
  later, at the plan, instead.
- An out-of-core LU / Cholesky (blocks-ooc item 9, a maintainer decision): with the plan, `solve`
  and `det` past the memory keep refusing, with exact numbers.
- The lazy algebra of 488, 491, 492, 497, 498 and the GPU question.

## 9. Decisions (maintainer, 2026-12-18: the recommended option of each)

1. **`set_memory_threshold`.** (a) Delete it: the budget decides, `storage="disk"` and
   `set_memory_reserve` remain the user's controls. (b) Keep it as a cap on the budget
   (`set_memory_limit(bytes)`), for sharing a machine. **Decided: (b), renamed `set_memory_limit`**, since a cap
   is a real need on shared machines and costs one line in the budget; the absolute placement
   rule itself goes either way.
2. **`load_npy`'s default.** Mapping is 700x faster and uses no disk, but a `np.save` over the
   same file while it is mapped kills the process with SIGBUS (525). (a) Map by default, document
   the hazard (NumPy's `mmap_mode` has the same one). (b) Keep the copy by default, streamed in one
   pass. **Decided: (a)**, since out-of-core users load large `.npy` files and the copy doubles
   their disk.
3. **How much of the budget one call may take.** (a) All of the room (a top-level call claims what
   it wants; nested calls share it). (b) A fixed share (e.g. 3/4), leaving room for the Python
   side. **Decided: (a)** with the reserve as the margin, since the reserve already exists
   for exactly that.
4. **`lu`'s permutation (529).** (a) Keep a dense `P` (SciPy's default) but place it by the budget.
   (b) Return the permutation as indices (a permutation class or `p_indices`, as SciPy's
   `permute_l` / `p_indices`). **Decided: (b)**: 1.15 GB for 12,000 indices is not worth
   keeping, and pre-alpha allows the change.

## 10. Next: a true plan, then a plan that follows the machine (R2, Bror 2026-12-25/26)

The plan of record for "make the plan true" (FINISH_R2_WEEK.md, "The meters first"). Each step is a
shared fix: it closes one way a byte can escape the plan *for every routine*, and a gate keeps it
closed. A step is done only once the PC confirms it at real scale (§10.5).

### 10.1 The idea

The engine decides memory and disk in one place: the governing plan (this document). It picks
what stays in RAM and what streams, the slab and band sizes, and where each new storage goes. When
the plan knows every byte a call uses, that machinery already keeps the call inside the room: no
freeze, reads of the right size, the same on Linux and Windows. What goes wrong today goes wrong
because the plan is blind to some bytes. So the work is:

1. **Measure** how far the plan is from what each system sees (the meters, §10.2).
2. **Close every way a byte can exist without the plan knowing**, one shared mechanism per way,
   each moved onto by every routine that fits (§10.3).
3. **Gate** it: the meters become CI checks, so no new routine or change makes the plan wrong
   again (§10.4).
4. Only then **let the plan follow the machine during a call** (§10.6: the lease, the
   moving margin). That is the long-term answer to freezes, and it needs true numbers.

Where the plan stands today: a call's claim, route and block sizes are fixed when its governing plan is made (§3.2:
"the call never re-decides halfway"), and the margin is the fixed reserve (min(10% RAM, 2 GiB)).
Only the write-behind, `keep_resident` and each new storage's placement react during a call.
Bror's requirement: when another program takes memory the run gives way, and when memory is freed
it takes it back. Measured on the PC (54k `inv`, 2026-12-25; the freezes of that day were a BIOS
overclock, catalog 857): process private 24.64 GB against 23.29 GB claimed, so the account itself
misses 1.35 GB (6%) on Windows; on Linux at n = 12,000 `inv` stayed under its plan.

### 10.2 The meters (built: PR 888)

**The memory account.** Each governing plan records its peak claim next to the
process's measured peak private memory (Windows `PrivateUsage`, Linux `RssAnon`); a gate on
both systems over a set of past-memory calls, `measured <= claimed + max(64 MB, 3%)`, and the
same column in the PC scorecard. First term to attribute: OpenBLAS's per-thread buffers
(committed whole on Windows; `lapack_cost` counts 12 MiB of them, the slab costs nothing).
*Built (2026-12-25):* `Plan::last_account` (`_native._plan_account`). While a governing plan
lives, one sampler thread reads the process's private memory every 5 ms (and at the plan's
start and end) beside `budget::claims()` and the pool's kept blocks; per sample, the private
growth less the pool's growth past the claims' growth is memory the account does not hold, and
the record keeps its largest value over the call, for the commit figure and the resident one.
Watched: plans whose claim or result is 64 MiB or more, and every plan under
`_account_check(True)` / `PYCAUSET_ACCOUNT_CHECK=1`. The gate is
`tests/engine/test_memory_account.py` (18 calls in memory, 13 past it, on both runners), and
`benchmarks/residency.py` records the worst plan's figures of each run (`account`).
Attributed on the PC (4000 x 4000, 20 threads): the gap is commit charge, not RAM. The private
working set stays near the pool while the private bytes are 1.5 GB above it: OpenBLAS's
per-thread buffers, about 23 MB a thread committed at the first level-3 call and 17 MB at the
first factorization, with NumPy's own copy of OpenBLAS adding 32 MiB a thread at import.
Next: the engine's copy counted as a standing hold of the commit room (Windows), replacing
`lapack_cost`'s 12 MiB. (It counted 32 MiB until 2027-01-01. Measured alone, in a process of its own on Linux, each of
the dense routines touches 1 to 9 MB of OpenBLAS's memory on 1 to 20 threads; 24 MB of the old figure were the speed
probe's three blocks, which its own plan claims now: WorkEstimate.cpp.)

| Meter | What it compares | Where | Works for | Does not see (yet) |
|---|---|---|---|---|
| Memory account | each governing plan's claim against the process's private memory (Windows `PrivateUsage` and private working set, Linux anonymous resident), sampled every 5 ms | `Plan::last_account`, `_native._plan_account`; gate `tests/engine/test_memory_account.py`; `benchmarks/residency.py` (`account`) | every call that makes a governing plan | calls with no plan (§10.3.1); mapped file pages in the working set (§10.3.4) |
| I/O ledger | bytes the engine read and wrote per storage, explicit and through mappings, and each storage's read route | `IoLedger.hpp` (`mapped_read`, `mapped_written`, `routes`); `tests/engine/test_ledger_equals_device.py`; `residency.py` (`ledger`) | reads through the stored-rows source, the cursor and the value reader; writes reported to the write-behind | reads of the mapping by code that holds a read pointer and does not report (§10.3.2); writers that report nothing (the W-list) |

Measured on the PC (r2 e515f85e, 2026-12-26; GB; memory = plan peak / peak private commit / peak
working set; read = plan / device / ledger):

| Call | Memory | Read | Verdict |
|---|---|---|---|
| det 54k | 23.3 / 24.8 / 24.2 | 23.3 / 24.3 / 23.3 | true but for +1.5 commit (OpenBLAS, §3.3) |
| solve 54k | 23.3 / 24.8 / 24.8 | 23.3 / 23.5 / 23.3 | the same |
| cholesky 40k packed | 6.8 / 8.2 / 13.2 | 0 / 6.4 / 6.4 | operand read missing from the plan (§10.3.1); working set 2x (§10.3.4) |
| eigvalsh 40k k=4 | 6.4 / 1.5 / 6.6 | 6.4 / 6.4 / 0 | ledger blind (§10.3.2) |
| A @ A 30k | no plan | ? / 7.2 / 0 | no plan (§10.3.1), ledger blind (§10.3.2) |
| save_npy 54k | 23.3 / 1.3 / 20.0 | 23.3 / 23.3 / 23.3 | the .npy it writes is not in the plan (§10.3.5) |

### 10.3 The ways a byte escapes the plan, and the shared fix for each

### 10.3.1 A routine makes no plan, or an incomplete one
*Seen:* A @ A at 30k (no plan); cholesky (its operand's read not in its cost); the slab LU at low
room (its streamed factor read 2.4x, undeclared: a plan declares passes for operands only).
*Cause:* about 30 engine files each build their plan by hand from a cost they write.
*Fix:* the shared entry plan (`entry_plan`, math/EntryPlan.cpp: the zip, scan, reduce, conversion
and kron families' today) becomes the only maker, at the operator layer every call passes
through: it makes the plan from what the call
really gets and makes: its operands (from the arguments) and every storage it creates (each
placement takes a slot of the plan; the slot carries its predicted passes, which the ledger
holds the storage to). A routine's own cost only refines that plan (routes, passes, work).
*Gate:* a call that creates or reads 1 MiB or more with no governing plan fails (today only
under the I/O check: `Plan::place`'s "unplanned" breach).
*Built:* every plan of a routine with its own cost (27 made by hand, in 8 files) is now made by
`entry_plan({operands}, cost)`: a storage the call reads and its cost does not name is declared
there, read once (the LAPACK routines, cholesky, the panel product). No engine file outside the
layer makes a `core::Plan` (the `plan` doors, 0 on tools/doors.json). Left with no operand handed
over: the order layer's row pass (its
buffers only: its caller's plan has the bits). Still written in the routines: the costs
of the routines with more than one route, whose bytes and sweeps are their algorithm's (`own_costs` counts 9 places: slab
LU, slab Cholesky, the slab solve, `matmul_cost`). A routine with one route states its figures to `core::one_route`.
*First piece (built):* a temporary the decision put in a file has its predicted passes declared
to the ledger, as an operand has (`record()`, MemoryPlan.cpp); it was judged "undeclared" before.
*Built:* the maker (§3.6): the plans of the loop families, the products, the factorizations, the eigen problems
and the matrix functions make every storage of their calls; then indexing, the bindings, the order layer and the saves,
and new storage takes a key that only the plan's factory makes.
*Report when done:* every routine moved, and any left out with the reason.

### 10.3.2 Code reads the mapping without the ledger seeing it
*Seen:* eigvalsh (0 of 6.4 GB), A @ A (0 of 7.2 GB).
*Cause:* the ledger counts at the shared readers; code that holds a read pointer (BLAS on a mapped
operand, packed kernels) reads past them.
*Fix:* every read of storage already takes the read key (#816, `key::Read`). The point that
grants the key reports the range handed out, so any code that can read is counted; the grants
list gets a ratchet like the write key's.
*Gate:* `test_ledger_equals_device.py` over the scorecard's operations: ledger within 15% of the
device on Linux, the same column on the PC.

### 10.3.3 Memory that is not the engine's own
*Seen:* +1.5 GB commit on Windows on every BLAS-using plan (det, solve, inv).
*Cause:* OpenBLAS commits its per-thread buffers (about 23 MB a thread at the first level-3 call,
17 MB at the first factorization); `lapack_cost` counts 32 MiB in all.
*Fix:* the plan holds them as a standing claim of the commit room, sized from what was measured,
from the first BLAS-using plan on. Then `test_blas_buffers_are_in_the_account` turns strict on
Windows.

### 10.3.4 Mapped pages kept against the plan
*Seen:* the 54k inv held 13 GB of its operand's pages beside 15 GB private (available 0.6 GB, every
thread on page faults); cholesky's working set twice its plan.
*Cause:* when the plan marks an operand Streamed, nothing on the read path gives its pages back;
`Plan::keep` asked the machine's room instead of the plan's decision.
*Fix:* a Streamed storage keeps nothing (`Plan::keep`), and the shared readers give back what
they have read: `rows_as`, the value reader's rows, each band after it is copied
(`io::let_go_streamed_rows`), and a reader walking a file's pieces, the piece two behind
(`StoredRows::reached`). On Linux "given back" is the first to be reclaimed, not evicted (catalog 859). Not covered: transposed dense views (a page holds many of their rows) and
bit rows.
*Gate:* the PC's working set within the plan's peak plus the margin (residency.py's column).

### 10.3.5 Files a call writes outside the engine
*Seen:* save_npy at 54k writes 23.35 GB the plan does not know.
*Fix:* one store kind for "a file this call writes" (not an engine storage), declared by every
export through the shared writer, so its write-behind and room are planned.
*Done for the files:* `file_plan` (bind_persistence.cpp) declares the storage read and the file written
(`Stores::over`) in one cost; `save`'s payload takes it, and `save_npy` holds it over its three ways
(`_file_plan`, a `Plan::Around`: in a preview the panels inside it go on, previewed, and the arrays a panel is held in,
which no plan claims, are in the step's peak: `holds`). Left: an export into NumPy's memory (a copy whose target is not a file).

### 10.3.6 The claim is granted less than the decision needs
*Seen:* the 54k `inv` on the PC, 1,826 s against 1,105 (r2 e515f85e): the plan kept the factor in
memory and the factor was read from a file 39 times.
*Cause:* the plan reads the room, decides, then claims, and grows its working memory to fill the
room. The machine's free memory fell in between: 24,440,512,512 bytes granted of 24,440,651,776.
The 136 KB came off the kept storage, so all 23.3 GB of it went to a file, under the route for
memory with that route's 17 MB of work.
*Fix:* a claim granted short is decided again within the grant (Plan's constructor), so the route,
the work and what is kept always fit what the call has. Every plan gets it.
*Gate:* `tests/engine/test_plan_short_claim.py`.

### 10.4 The gates (what keeps the plan true)

- Memory: `measured <= claimed + max(64 MiB, 3%)` per plan, both CI systems
  (`test_memory_account.py`), and the PC scorecard's account column.
- Bytes: the I/O check (`PYCAUSET_IO_CHECK`): each storage read no more than its declared passes;
  the ledger against the device (`test_ledger_equals_device.py`).
- Coverage: no storage of 1 MiB or more without a plan (§10.3.1); no read key without the ledger
  (§10.3.2).

### 10.5 Done means

Each step is reported done only when the PC's scorecard shows it at real scale (54k dense, 40k
packed): plan, commit, working set, and plan, device, ledger within the gates' tolerances, for the
scorecard's operations (det, solve, inv, cholesky, eigvalsh, A @ A, save_npy), on r2.

### 10.6 Then: the plan follows the machine during a call

2. **Nothing grows against a running plan.** While a plan governs, the write-behind's resident
   parts may shrink but not regrow past what the plan gave them; memory the pool lent but that is
   not yet resident stays owed (§3.1's `owed()`), not dropped at lending.
3. **The claim is a lease renewed at step boundaries.** The decision (route, places) stays; the work
   is a lease in [work_min, the pick] that a routine renews at each step it already has (slab-LU
   group, solve group, product band, reduction pass; `Plan::step`). Less room: the next step is
   smaller and reads more (`passes_at(work)` says how much; the progress line can say so). More
   room: it grows back. Values never depend on it. A step of the 54k `inv` is about a minute.
4. **A margin that follows the machine.** The reserve plus a term from the last minute of readings
   (how fast available falls, the other programs' share), one function in MemoryBudget.cpp read by
   every placement and renewal.

### 10.7 Order

1. Meters (built: PR 888).
2. Streamed pages released and temporaries' passes declared (§10.3.4, the first piece of §10.3.1).
3. The operator layer makes every plan (§10.3.1).
4. The ledger counts at the read key (§10.3.2).
5. The export store kind (§10.3.5).
6. OpenBLAS's commit held by the plan (§10.3.3; sized from the PC's numbers).
7. §10.6, steps 2-4: the plan follows the machine during a call.

Heat and power stay the firmware's: the engine reads no sensors (catalog 857). Analysis and data:
the project files' `analysis/pc-freeze-2026-12-25/` (FINDINGS.md, DESIGN-dynamic-memory.md).
