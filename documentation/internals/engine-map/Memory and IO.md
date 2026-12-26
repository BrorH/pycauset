# Memory and I/O

Chapter of the [[internals/Architecture|engine map]]. Memory and I/O are the shared layers of `include/pycauset/core` and `src/core` that decide where
bytes live and how they move: the governor (the operating system's figures), the budget (the one
room figure and its claims), the plan (`core::Plan`: route, claim, placement, write route,
residency, steps), the storage objects (`PersistentObject`, `MemoryMapper`, `ObjectFactory`), the
reads (`io::StoredRows`, the read route, the read hints) and the writes (`io::Stored`,
`RangeWriter`, the write-behind, `Destination`). This chapter follows one storage from creation to
close, lists every `core::Cost` and every `budget::Claim`, and names every reader and writer that
touches file-backed storage outside the shared source and sink.

## Charts and components

### Memory and I/O: who decides where bytes live

```mermaid
flowchart TB
    subgraph OS["Operating system"]
        osmem["available RAM, commit room, cgroup, PSI, dirty bytes"]
        disk["files on disk, page cache"]
    end
    subgraph BUDGET["Budget"]
        gov["MemoryGovernor: readings every 20 / 50 ms, reserve, pressure level"]
        bud["MemoryBudget: room, fits, Claim, refuse, place_in_ram, keep_resident, held ledger"]
        giveback["give_back: closer drain, resident parts, pool, file pages"]
    end
    subgraph PLAN["The call's plan"]
        entry["entry_plan (families, gathers, save) and the linear algebra Costs"]
        plan["core::Plan: route, claim, bound, E6d disk check, records"]
        step["Plan::step: a band's claim"]
        stat["Plan::place, writes, of, keep, derived_fits, require_export"]
        tls["thread-local governing state, OnWorker, Outside, serve_only"]
    end
    subgraph OBJ["Objects and storage"]
        fac["ObjectFactory: class for (structure, dtype), storage_bytes"]
        po["PersistentObject: initialize_storage, write gate, copy on write"]
        mm["MemoryMapper: heap or mapped file, section, pending, version, cache, handles"]
        closer["Closer thread: async unmap of large temporaries"]
        pool["BufferPool and PoolScratch"]
        su["StorageUtils: backing directory, temp names"]
    end
    subgraph READ["Reads"]
        srows["io::StoredRows: pieces, passes, made rows, for_each, together"]
        cursor["StoredRows::Cursor: two pooled buffers, prefetch"]
        rroute["choose_read_route: explicit or mapped, once per operand"]
        hints["read hints: read_soon, runs_ahead, AskedScope, read_done"]
        gate["ReadGate (tests): page faults counted"]
    end
    subgraph WRITE["Writes"]
        stored["io::Stored: write, done, finish; rows, bits; write_rows, write_whole"]
        rw["RangeWriter: 8 MiB stripes, 4 writer threads, bound, spill"]
        wroute["choose_write_route: explicit or mapped, once per call"]
        copyinto["copy_into: whole copies"]
        wb["WriteBehind thread: dirty budget, passes, throttle, resident parts"]
        dest["Destination: out= and in place"]
    end
    osmem --> gov --> bud
    bud --> giveback
    entry --> plan
    plan -->|"claims"| bud
    step -->|"claims"| bud
    plan --> tls
    fac --> po
    po -->|"Plan::place"| stat
    stat --> bud
    po --> mm
    po --> su
    mm -->|"Plan::writes at map time"| stat
    mm -->|"heap blocks"| pool
    mm -->|"register views"| wb
    mm --> closer
    mm --> disk
    srows --> rroute
    rroute -->|"Plan::of"| stat
    srows -->|"Plan::keep"| stat
    srows --> cursor
    cursor -->|"pread or ReadFile"| disk
    cursor -->|"aligned buffers"| pool
    srows --> hints
    srows -->|"claim: explicit reads"| bud
    gate -->|"covers: Streamed"| stat
    stored --> rw
    rw --> wroute
    wroute -->|"written_mapped"| mm
    rw -->|"claims: stripes, queue"| bud
    rw -->|"pwrite or WriteFile"| disk
    rw -->|"mapped puts reported"| wb
    copyinto --> rw
    dest -->|"open: skips E6d"| plan
    wb -->|"held dirty, resident"| bud
    closer -->|"held closing"| bud
    pool -->|"pool_in_use"| bud
```

### The lifecycle of one storage

```mermaid
sequenceDiagram
    participant E as entry (src/math)
    participant P as core::Plan
    participant B as budget
    participant F as ObjectFactory and class ctor
    participant O as PersistentObject
    participant M as MemoryMapper
    participant W as io::Stored and RangeWriter
    participant WB as WriteBehind
    participant R as StoredRows and ReadRoute
    participant C as Closer
    E->>P: Plan(Cost) or entry_plan
    P->>B: room, give_back, Claim(min, want)
    P->>P: route, bound, E6d require_storage_room, records of declared operands
    E->>F: create_matrix(rows, cols, dtype, structure)
    F->>O: initialize_storage(bytes)
    O->>P: Plan::place(bytes): charge, bound check
    P->>B: place_in_ram(bytes, covered)
    alt RAM
        O->>M: MemoryMapper(":memory:") takes a pool block
    else file
        O->>M: MemoryMapper(temp name, create_new)
        M->>P: Plan::writes(bytes, share): Mapped or Explicit
        M->>M: fallocate, mmap, MAP_POPULATE if Mapped, write fd if Explicit
        M->>WB: write_behind_register(view)
        O->>M: set_temporary(true): name unlinked
    end
    E->>W: io::Stored(result, whole) or write_rows
    W->>M: choose_write_route: take_write_handle if fresh and Explicit
    alt mapped
        W->>WB: write_behind_account(bytes) on each put
    else explicit
        W->>B: Claim stripes and queue
        W->>W: stripes complete, 4 writers pwrite or WriteFile
    end
    W->>W: finish()
    Note over E,R: a later call reads the storage
    E->>P: Plan of the reading call
    R->>P: Plan::of(storage): Resident or Streamed, once a call
    R->>M: read_handle, flush_for_reads
    R->>P: Plan::keep(range) for Passes::again
    R->>R: Cursor get and prefetch, or mapping with read_soon and read_done
    Note over O,M: a write through a view that shares the storage
    O->>O: ensure_unique(runs): holders, fork, admit_private_write
    O->>M: copy_storage_now: new mapper (Plan::Outside), ParallelCopy
    O->>M: bump_version: cache cleared, private mapping made writable
    Note over O,C: last owner goes
    O->>M: mapper destroyed
    M->>WB: write_behind_unregister
    alt temporary of 64 MiB or more
        M->>C: offer(view): unmapped on the closer thread, Held closing
    else
        M->>M: munmap or pool_release
    end
```

### Components

| Component | Files | Owns or decides | Key entry points | Called by | Calls | Deeper doc |
|---|---|---|---|---|---|---|
| MemoryGovernor | `core/MemoryGovernor.hpp/.cpp` | the OS figures (available, commit room, cgroup, process private and file pages, PSI, dirty), the reserve, the pressure level | `instance`, `get_available_system_ram`, `get_commit_room`, `read_pressure`, `set_safety_margin`, test overrides | budget, write-behind | `/proc`, cgroup files, PSI, Windows memory APIs | `MEMORY_SAFETY.md`, Memory and Data "The Memory Governor" |
| MemoryBudget | `core/MemoryBudget.hpp/.cpp` | the one room figure; claims; the held ledger (dirty, resident, closing); the limit; the thread's placement request; the refusal text; how much of a file stays | `room`, `fits`, `Claim`, `refuse`, `place_in_ram`, `keep_resident`, `room_for_files`, `room_for_held`, `room_giving_back_files`, `set_limit`, `set_thread_request`, `give_back` (defined in MemoryMapper.cpp) | the plan, StoredRows, RangeWriter, BufferPool, WriteBehind, MemoryMapper, export guard | governor, pool counters, write-behind's resident part | `MEMORY_PLAN.md` §3.1 |
| core::Plan | `core/MemoryPlan.hpp/.cpp` | at the entry: the route, the claim, the storage bound, the result file's disk check (E6d), each storage's residency once a call, each range's keep answer once a call, a new file's write route | `Plan(Cost)`, `route`, `claimed`, `working`, `floor`, `place`, `writes`, `of`, `keep`, `step`, `derived_fits`, `require_export`, `OnWorker`, `Outside`, `serve_only` | every entry with a Cost (table b), PersistentObject, MemoryMapper, ReadRoute, StoredRows, Values, Gather, CpuIterative, RelationMatrix, numpy export guard, ParallelUtils, LongRun | budget, `require_storage_room`, Destination::open, ReadGate, DebugTrace | `MEMORY_PLAN.md` §3.2 |
| EntryPlan | `math/EntryPlan.hpp`, `src/math/EntryPlan.cpp` | the families' one-line plan: operands as records, the result's bytes, no working memory | `entry_plan`, `result_bytes_of` | ZipEntry, MapFamily, ScanFamily, ReduceFamily, Gather, bind_persistence | `Plan`, `ObjectFactory::storage_bytes`, `elementwise_rows` | `MEMORY_PLAN.md` §3.2 |
| ObjectFactory | `core/ObjectFactory.hpp/.cpp` | the class for (structure, dtype); a class's storage size | `create_matrix`, `create_vector`, `identity_matrix`, `one_element`, `storage_bytes`, `clone_matrix`, `clone_vector` | entries, kernels | `make_matrix`, `adopt_matrix` (DTypeDispatch) | Adding Types |
| PersistentObject | `core/PersistentObject.hpp/.cpp` | an object's storage handle and view metadata; placement call at creation; the write gate (read-only, order policy, copy on write, version bump); the copy-on-write copy | `initialize_storage`, `ensure_unique(runs)`, `ensure_unique_whole`, `copy_storage_now`, `adopt_storage`, `shared_mapper`, `is_file_backed`, `close` | every class constructor and writer | Plan::place, MemoryMapper, ParallelCopy, StorageUtils | Memory and Data "PersistentObject" |
| MemoryMapper | `core/MemoryMapper.hpp/.cpp` | one storage: pool block or mapped file (shared, copy-on-write, section), sizing and disk reserve, the write route taken at map time, read and write handles, freshness, pending storage and its producer, version and derived cache slots, temporaries, fork safety | ctor, `get_data`, `pending`, `ensure`, `produce`, `fulfil`, `bump_version`, `bump_version_whole`, `admit_private_write`, `take_write_handle`, `read_handle`, `flush_for_reads`, `cache_get/put`, `set_temporary`, `require_disk_room`, `require_storage_room` | PersistentObject, the plan (records), readers, the sink, Destination, LazyRecipe producers | Plan::writes, budget::fits, BufferPool, WriteBehind, Closer, IO hints | Memory and Data, Storage Semantics |
| Closer | `src/core/MemoryMapper.cpp:694-797` | large temporaries unmapped on a thread of their own, at most 4 waiting | `closer().offer`, `drain_closing_temporaries` | `close_file`, disk-room checks, `give_back` | munmap / CloseHandle, `budget::hold(closing)` | Memory and Data "PersistentObject" |
| BufferPool / PoolScratch | `core/BufferPool.hpp/.cpp` | freed RAM blocks kept for reuse, sizes, limit under the room; aligned I/O buffers | `pool_acquire`, `pool_release`, `pool_acquire_aligned`, `PoolScratch<T>`, `set_pool_limit`, `pool_in_use` | MemoryMapper (RAM storage), kernels' scratch, Cursor, RangeWriter, Stored | mmap / VirtualAlloc, budget::room | Memory and Data "The RAM buffer pool" |
| StorageUtils | `core/StorageUtils.hpp/.cpp` | the backing directory, UTF-8 paths, temporary names | `get_storage_root`, `set_storage_root`, `make_unique_storage_file`, `path_from_utf8` | PersistentObject, MemoryMapper, Python `set_backing_dir` | std::filesystem | Storage and Memory guide |
| PageRange | `core/PageRange.hpp` | page-aligned ranges for hints and drops | `pages_covering`, `pages_inside` | IO hints, WriteBehind | | |
| IO hints (IOAccelerator) | `core/IOAccelerator.hpp/.cpp` | OS read hints on any range; the asked-band scope; resident-byte probes. The class itself: `_io_prefetch` / `_io_discard` only | `read_soon`, `read_soon_runs`, `runs_ahead`, `AskedScope`, `read_done`, `resident_bytes`, `any_resident`, `IOAccelerator::prefetch` | StoredRows, Access, RawRows, ViewRead, Values, Gather, TiledGemm, SlabLu, budget | madvise, PrefetchVirtualMemory, mincore | Out of Core "Hints" |
| ReadRoute | `core/ReadRoute.hpp`, `src/core/ReadRoute.cpp` | per operand per call: explicit (pread / ReadFile) or mapped, with the reason; the Cursor's reads | `choose_read_route`, `set_explicit_reads`, `explicit_read_min_bytes`, `StoredRows::Cursor::get/prefetch` | StoredRows, walk_of, StoredBits, ReduceFamily, Elementwise, bind_persistence | Plan::of, MemoryMapper handles and flush, BufferPool aligned blocks, `read_ahead` | `EXPLICIT_READS.md`, Out of Core "Explicit reads" |
| StoredRows | `core/StoredRows.hpp`, `src/core/StoredRows.cpp` | a walk over stored rows: pieces, read-ahead, let go, kept part, explicit buffers' claim; made rows for pending element-wise operands | `StoredRows(layout, pieces, passes, made, route)`, `for_each`, `together`, `reached`, `walk_of`, `explicit_route`, `pieces_by_bytes`, `ask_band`, `dense_file_rows` | panel product, matvecs, map and reduce families, element-wise made rows, gathers, tiled GEMM, StoredBits, save and load | Cursor, Plan::keep, IO hints, budget::Claim | `EXPLICIT_IO.md`, `EXPLICIT_READS.md` |
| ReadGate | `core/ReadGate.hpp`, `src/core/ReadGate.cpp` | test only: page protection and a FIFO window that counts reads | `start`, `stop`, `covers` | tests/atlas/reads.py through `bind_diagnostics.cpp:201-216`; Plan::of | mprotect / VirtualProtect | `ACCESS_PLANNER.md` §2 |
| AccessCounter | `core/AccessCounter.hpp`, state in `ProcessState.cpp` | counts per-element virtual accessor calls (the atlas's "generic") | `access_counter::hit` | MatrixBase / VectorBase element accessors | | Testing & Benchmarks |
| io::Stored | `core/Stored.hpp`, `src/core/Stored.cpp` | the one writer object per storage per call: pieces, padding, structural diagonal, rectangles, held rows | `Stored`, `write`, `done`, `finish`, `rows<T>`, `bits`, `held_rows`, `write_rows`, `write_whole`, `fill_whole` | families, gathers, LAPACK outputs, integer panels, order writers, save payload, bit fills | RangeWriter, access::layout_of, Plan::step | `EXPLICIT_IO.md`, Out of Core "Explicit writes" |
| RangeWriter | `core/RangeWriter.hpp/.cpp` | the write route per call; stripes, bound, spill, read-back, 4 writer threads; whole copies | `choose_write_route`, `RangeWriter::get/put/read/finish/widen`, `least_held`, `copy_into`, `set_explicit_writes` | io::Stored, copy_into callers, the plan (`least_held`) | MemoryMapper handles, budget::Claim, WriteBehind, BufferPool | Out of Core "Explicit writes" |
| WriteBehind | `core/WriteBehind.hpp/.cpp` | dirty-page budget of mapped writes, passes that write and release pages, throttling writers, resident parts, flush for direct reads, read-ahead and random-access hints | `write_behind_register`, `write_behind_account`, `write_behind_tracks`, `write_behind_throttled/wait`, `flush_view_for_reads`, `read_ahead`, `random_access`, `write_behind_give_back` | MemoryMapper, RangeWriter, private writers (TiledGemm, CpuMatmul, SlabLu), ParallelUtils, LongRun, ReadRoute | governor, `budget::hold`, room_for_files / room_for_held | Out of Core "write-behind", `MEMORY_SAFETY.md` |
| Destination | `core/Destination.hpp/.cpp` | `out=` and in place: whether a family's result is the destination's own storage; `assign` | `Destination`, `take`, `open`, `Aside`, `assign` | inplace.py through bindings, zip::run, map::run, scan, matmul, BlockOps, save | ClassQuestions, BlockMatrix | `MEMORY_PLAN.md` §3.6 |
| ProcessState | `src/core/ProcessState.cpp` | one copy per binary of process-wide switches: lazy on, derived-cache counters and switches, access counter | `lazy_enabled`, `derived_cache::hits/stores/enabled/ranges_kept` | bindings, DerivedCache, LazyRecipe users | | Build System (Windows rule) |

### Every core::Cost

"Read back": whether the routine sizes its work from the plan (`route()`, `working()`,
`claimed()`), or from its own constants.

| Cost (file:line) | op | Routes: name (work_min / work_want, temp_bytes, passes) | Other fields | Read back |
|---|---|---|---|---|
| `entry_plan`, `EntryPlan.cpp:45` | caller's | `rows` (0 / 0, 0, 1) | operands declared; `bound_storage` false; `result_file` | no working memory to read; bands claim their own through `Plan::step` (`Access.hpp:248`, `Gather.cpp:223`) |
| `panel_cost`, `LinearAlgebra.cpp:1149` with `int_panel_route` (`CpuProductPanels.cpp:197`) | matmul | `ram.panels` (0 / panels' want, `kPanelBytes`, 1) | | yes: `panel_work` (`LinearAlgebra.cpp:1163, 1192`) into `int_product_panels` |
| `panel_cost` with `panel_route` (`CpuProductPanels.cpp:203`), `LinearAlgebra.cpp:1602` | matmul (thin float) | `ram.panels` (0 / want, 64 MB, 1) | | no: `cpu::product_panels(a, b, *res)` takes no work (`:1604`); sizes its own |
| `matmul_cost`, `LinearAlgebra.cpp:1213` (`:1608`, `:1644`) | matmul | `ram.gemm` (0 or `want` when thin and file / file bytes read, operand copies and int split buffers, strips formula); `ooc.panel_product` (0 / 128 MB, temps, 1, single_scan) when thin over a file; `ooc.tiled_gemm` (`tiled_gemm_min` / want + 128 MB, temps, `passes_at`) | no operands | part: `tiled_work` reads the route name and `claimed()` (`:1282-1285`) for the held strip only; the RAM route's grid is `gemm_grid` from shape; the thin route is chosen by shape, not by the route |
| `matvec_cost`, `MatVec.cpp:710` (`:987`, `:1376`) | matrix @ vector, vector @ matrix | `ram.matvec` (file / file, twice the operands + 64 MB, 1, `pages`); `ooc.panel_product` (0 / 2 panels, same, 1, single_scan) | no operands | no: kernels size 16 / 64 MB pieces; StoredRows claims its own buffers |
| `lapack_cost`, `CpuLinalg.cpp:148` | eigvalsh ... qr (table `:226`) | `ram.lapack` (need / need, 0, 1); `work_writing` for eigen, qr, svd | `bound_storage` false, why, hint | n/a (one route, in RAM); callers: `Decompositions.cpp:90, 523, 577, 633, 725, 833, 1464`, `MatrixFunctions.cpp:128`, `CpuIterative.cpp:401` |
| `slab_lu_cost`, `SlabLu.cpp` (`Decompositions.cpp`: lu_factor, lu_factor_u, lu, solve, inv) | lu_factor (lu, solve, inv's factor part) | `ram.slab_lu` (reader / reader, temps, 1, `result_in_ram`); `ooc.slab_lu` (one slab group / half the slabs, temps, 3) | operands: A (solve past one slab: A and B, each with its columns: a slab's run of each past the memory, its rows once in memory); lu: `temps_written` | part: `plan.working()` sizes the slab group; route label from `f->is_file_backed()` |
| `slab_cholesky_cost`, `SlabLu.cpp:106` (`Decompositions.cpp:197`) | cholesky | `ram.slab_cholesky` (work / work, 0, 1 + slabs / 3); `ooc.slab_cholesky` (work / half the slabs, 0, 2) | | part: `plan.claimed()` (`Decompositions.cpp:207`); route label from `lt->is_file_backed()` (`:200-201`) |
| `slab_solve_cost`, `SlabLu.cpp:122` (via `solve_plan`, `Decompositions.cpp:575-577`; `:603, 625, 688, 827`) | lu_solve, cho_solve, solve, inv | `ram.slab_solve` (work / work, temps, 1); `ooc.slab_solve` (work / work, temps, 1 + blocks) | | no: column blocks from `slab_columns(n, nrhs)`; slab or LAPACK chosen by `ooc::slabbed()` before the plan |
| `krylov_cost`, `CpuBlockKrylov.cpp` | caller's (eigh, eigvalsh, eig with k) | `block_krylov` (work / same, 0, mcap / w); Spectra's: its basis + work in RAM | `bound_storage` false, why, hint; `result_bytes` 0; the block solver's V and W declared temps (`krylov_bases`, sweeps V {passes, 1}, W {1, 1}) | V then W are placed by `Plan::place` (their temp slots) when their `DenseMatrix` is made |
| trace blocks, `Reductions.cpp:228` | trace | `blocks` (0 / threads x scratch, 0, 1) | `bound_storage` false | part: scratch count from `plan.claimed()` (`:235`); block size constant |
| order product, `Products.cpp:251` | the order layer's product | `order.rows_pass` (0 / 1 or 4 GiB, 0, 1) | `bound_storage` false | yes: waves from `plan.working()` (`:256`) |
| `Plan::step`, `MemoryPlan.cpp:304` | `access.bands`, `gather.transposed_bands`, `io.stored: held rows` | a claim of min (overdraft) to want, at most half the room | never governs | yes: `Access.hpp:249-250`, `Gather.cpp:224`, `Stored.cpp:114` |

### Every budget::Claim

| Site | Name | Purpose | Beside a plan's claim? |
|---|---|---|---|
| `MemoryPlan.cpp:179` | the call's op | the route's working memory, and the result while it fits | it is the plan's claim |
| `MemoryPlan.cpp:313` | `access.bands` (`Access.hpp:248`), `gather.transposed_bands` (`Gather.cpp:223`), `io.stored: held rows` (`Stored.cpp:113`) | a step's band, overdraft floor | yes, taken off the governing plan's resident room (`:316-319`) |
| `StoredRows.cpp:81` | `explicit reads` | the explicit route's two piece buffers | yes, not counted in the plan; a plan's RAM route over the same file claims its pages too (matvec) |
| `RangeWriter.cpp:184` | `explicit writes: held stripes` | the bound's floor and the per-worker slack | yes; the plan counts `least_held` for its RAM route only |
| `RangeWriter.cpp:293` | `explicit writes: held stripes` | the bound's growth, 256 MiB at a time | yes |
| `RangeWriter.cpp:187` | `explicit writes` | the writer queue (up to 36 stripes) | yes |

## How it works

### The plan (`core::Plan`, `MemoryPlan.hpp/.cpp`)

- **Only `entry_plan` declares operands.** `Cost::operands` is set in exactly one place,
  `src/math/EntryPlan.cpp:53`. `matmul_cost` (`LinearAlgebra.cpp:1213`), `panel_cost` (`:1149`),
  `matvec_cost` (`MatVec.cpp:710`), `lapack_cost` (`CpuLinalg.cpp:148`), the three slab costs
  (`SlabLu.cpp:85,106,122`), `krylov_cost` (`CpuBlockKrylov.cpp:434`), the trace blocks
  (`Reductions.cpp:228`) and the order product (`Products.cpp:251`) declare none. Their operands get
  a `Plan::of` record only on the first ask during the call (`MemoryPlan.cpp:82-90`), against
  whatever room is left by then, not against the room the plan read. So for the linear algebra the plan decides residency lazily, not once at the entry. `lapack_cost`'s `written` list (`CpuLinalg.cpp:149, 226-230`) is the converted copies'
  bytes added to the work, not operand records.
- **`entry_plan` claims no working memory.** Its one route is `Route{"rows"}`, work 0 / 0
  (`EntryPlan.cpp:48`), `bound_storage = false` (`:51`). The families' band memory is all
  `Plan::step` claims (`Access.hpp:248`, `Gather.cpp:223`, `Stored.cpp:113`), each a separate
  `budget::Claim`. The trivial plan is returned when the result and every operand are below 1 MiB
  (`EntryPlan.cpp:42-44`); a pending operand counts by the storages its element-wise recipe reads
  (`:24-33`); a pending product operand counts as nothing.
- **Two rooms of one reading.** The governing plan keeps `file_room` (for `Plan::writes`) and
  `resident_room` (for `Plan::of`), both set to `room - claimed()` (`MemoryPlan.cpp:199, 202`) and
  drawn down independently. A call can map new files Mapped up to the room and keep operands
  Resident up to the same room: the two answers together may promise twice the memory.
- **`Plan::step` takes room it never gives back.** A step's claim is taken off the governing plan's
  `resident_room` (`MemoryPlan.cpp:316-319`) and is not restored when the step plan ends
  (`~Plan`, `:224-227`, only handles governing plans). A call with many bands sees its later
  operand records classified against less room each time.
- **`Route::single_scan` is dead.** Declared at `MemoryPlan.hpp:51`, set in route initializers
  (`LinearAlgebra.cpp:1252,1264,1268`, `MatVec.cpp:723,727`, `SlabLu.cpp:93,98,115,116,130,131`,
  `CpuBlockKrylov.cpp:442,443`, `CpuLinalg.cpp:248`), never read by `Plan` or anyone else. The
  rule in `MEMORY_PLAN.md` §3.2, "A RAM kernel never runs over a file that does not fit unless its
  route says `single_scan`", is not enforced anywhere.
- **Which Cost fields have users.** `passes_at`: only `matmul_cost`'s tiled route
  (`LinearAlgebra.cpp:1270`). `result_in_ram`: only `ram.slab_lu` (`SlabLu.cpp:94`).
  `work_writing`: only `lapack_cost` (`CpuLinalg.cpp:249`). `Route::pages`: only `ram.matvec`
  (`MatVec.cpp:723`). `temps_written`: only `lu` (`Decompositions.cpp:291`). `result_file = false`:
  only save and `save_npy` (`bind_persistence.cpp:427,475`).
- **The E6d disk check is skipped by any Destination.** `if (!outer && cost.result_file &&
  !Destination::open())` (`MemoryPlan.cpp:188`). `Destination::open()` is true while any
  `Destination` lives on the thread (`Destination.cpp:31-42`), including one whose operand cannot
  be written in place (`g_dest` null: transposed, shared, a loaded snapshot, `Destination.cpp:20-26`).
  Then the result goes to a new file and nothing checked the disk for it. Nested plans (`outer`
  set) never check the disk either: a nested route's file is the caller's to declare.
- **A nested plan's claim.** It claims nothing when the caller's claim covers its `work_want`
  (`MemoryPlan.cpp:177`), so `claimed()` is 0 and `working()` returns the route's want (`:237`).
  `slab_factor` reads `plan.claimed()` (`Decompositions.cpp:236`), so `lu` inside its own plan
  (`:292`) gets one slab group; `tiled_work` reads `claimed() ? claimed() : work_want`
  (`LinearAlgebra.cpp:1284`) and does not have this problem. Two read-back rules for one question.
- **The bound's refusal has its own text.** `charge()` throws `storage_error("... refused:
  computing it this way would create ...")` (`MemoryPlan.cpp:248-254`), not `budget::refuse`.
  `Memory and Data.md` says every RAM refusal is the one `budget::refuse` text.
- **`Plan::place` as a question.** Save asks `Plan::place(payload)` to learn whether a pending
  result would be in RAM (`bind_persistence.cpp:428, 476`); the call charges the plan's `used`
  (`MemoryPlan.cpp:243-247`). A named file at creation is charged and its answer ignored
  (`PersistentObject.cpp:197`).
- **`Plan::derived_fits` ignores the plan.** It is `bytes <= budget::room() / 2`
  (`MemoryPlan.cpp:326`): the room now, not the governing plan's record. Callers:
  `RelationMatrix.cpp:253,261` (through `build_for_passes`, `build_planned`).
- **`Plan::of` callers below the entry.** `ReadRoute.cpp:180` (the read route), `Values.hpp:548`
  (the value reader's block function), `Gather.cpp:1183`, `CpuIterative.cpp:390` (Arnoldi versus
  block Krylov, by `Plan::of(*mp, bytes) == Streamed`). `choose_read_route` asks with the whole
  storage's size (`MemoryPlan.cpp:285`), never a view's window.
- **The read gate makes a storage Streamed.** `Plan::of` returns Streamed for any storage the gate
  covers (`MemoryPlan.cpp:289`), so the atlas's read counts measure the streamed routes.
- **The plan reaches pool workers and watched steps.** `ParallelUtils.cpp:314, 375`
  (`OnWorker` over `governing_state()`), `LongRun.cpp:318-326` (the thread's placement request and
  the plan carried into `run_step_watched`). Service threads mark themselves `serve_only`
  (`MemoryMapper.cpp:741` the closer, `WriteBehind.cpp:455` the write-behind); the RangeWriter's
  four writer threads and the explicit reader's `std::async` threads do not, and never place.

### Budget and governor

- **Every `budget::Claim` in the repository is made in core.** Six sites:
  `MemoryPlan.cpp:179` (the plan's claim), `:313` (`Plan::step`), `StoredRows.cpp:81`
  ("explicit reads": the explicit route's two buffers), `RangeWriter.cpp:184` and `:293`
  ("explicit writes: held stripes", the sink's bound and its growth), `RangeWriter.cpp:187`
  ("explicit writes": the queue). Outside core the claims are made through `Plan::step`:
  `Access.hpp:248` ("access.bands"), `Gather.cpp:223` ("gather.transposed_bands"),
  `Stored.cpp:113` ("io.stored: held rows", called by `CpuProductPanels.cpp:104`).
- **The reader's and the writer's claims are beside the plan's.** `StoredRows.hpp:305` says the
  explicit route's buffers are claimed "from the plan"; they are a plain `budget::Claim`
  (`StoredRows.cpp:81`) that only lowers `room()`. The plan itself counts the writer only for its
  RAM route with a file result (`RangeWriter::least_held`, `MemoryPlan.cpp:128-132`). So a matvec's
  RAM-route claim (`MatVec.cpp:723`) and its StoredRows claim coexist, and the same
  holds for every RangeWriter on the explicit route.
- **A claim under pressure.** `Claim` refuses on `room()` but grants from the room halved under
  rising pressure and zero under high (`MemoryBudget.cpp:256-263`): under high pressure every claim
  gets its minimum (0 for the reader and writer claims, which then fall back: the reader to the
  mapping, `StoredRows.cpp:87-91`).
- **`give_back` lives in `MemoryMapper.cpp:799-823`**, beside the closer: drains closing
  temporaries, releases the write-behind's resident parts, empties the buffer pool and
  `malloc_trim`s (glibc); `GiveBack::files` only while no call runs (`calls_running`,
  `MemoryBudget.cpp:69-71`). The plan tries held, then files, before refusing
  (`MemoryPlan.cpp:136-153`); `require_export` the same (`:298-302`).
- **The governor's readings.** Available and commit room polled at most every 20 ms, the pressure
  reading at most every 50 ms (`MemoryGovernor.cpp:340-345`); default reserve `min(RAM / 10,
  2 GiB)` (`:133-139`); pressure levels from available versus the reserve, Windows' low-memory
  notification, PSI stall shares and the machine's dirty bytes (`:443-450`). A reserve above half
  the RAM never makes the level high (`:443`).
- **The pool counts in the budget.** `pool_in_use()` feeds `claimed_untaken()`
  (`MemoryBudget.cpp:84-93`): claims are counted only past what running calls have taken from the
  pool. The pool keeps at most `max(room, 128 MiB floor)` and half its limit per block
  (`BufferPool.cpp:218-239`).

### Storage objects (`PersistentObject`, `MemoryMapper`, `ObjectFactory`)

- **RAM storage is the buffer pool's.** A `:memory:` mapper takes `pool_acquire(map_size,
  !UninitializedStorage::active())` (`MemoryMapper.cpp:1312`, Windows `:1022`) and gives it back
  in `close_file` (`:1431`); blocks of 32 MiB and more get `MADV_HUGEPAGE` (`:1321-1328`).
- **The write route is decided inside the mapper's constructor.** `written_mapped_ = create_new &&
  file && Plan::writes(data_size_, mapped_share_) == Mapped` (`MemoryMapper.cpp:82-83`), before
  `open_file`. A Mapped file is pre-faulted (`MAP_POPULATE`, `:1334-1341`; Windows a prefetch,
  `PersistentObject.cpp:214-216`), an Explicit one keeps a write descriptor (`:1365-1372`). The
  share is released when the mapper dies (`mapped_share_`, `MemoryMapper.hpp:357`). A section
  (`SectionStorage`) is never Mapped: always the explicit route (`:78-81`).
- **The POSIX read handle is decided by the budget, not the plan.** A file of at least 64 MiB gets
  a duplicated descriptor at map time when `!budget::fits(map_size)` (`MemoryMapper.cpp:1384-1388`),
  else one opened by name on first use. A second decider in core; harmless for values.
- **Every file mapping registers with the write-behind** (`MemoryMapper.cpp:1408`, Windows `:1068`)
  and unregisters in `close_file`; a copy-on-write mapping registers as not writable.
- **Closing.** A temporary of 64 MiB or more is unmapped on the closer thread, at most 4 waiting
  (`MemoryMapper.cpp:706-707, 730-786, 1453`); its resident pages are `Held::closing` meanwhile.
  POSIX unlinks a temporary's name as soon as `set_temporary(true)` runs (`:295`), which
  `initialize_storage` calls right after mapping (`PersistentObject.cpp:209`).
- **Pending storage.** `MemoryMapper::pending(producer, recipe)` (`:352-363`); every accessor calls
  `ensure()`; `realize` runs the recipe's `before_realize`, then the runner (the bindings' GIL
  releaser), `call_once` (`:377-386, 435-442`). The producer runs under `Plan::Outside`
  (`:396`: the user's storage, not the reading call's) and `Destination::Aside` (`:439`); `adopt`
  swaps every field (`:454-492`) and the producer's derived values are copied over
  (`:413`). `produce()` / `fulfil()` let save compute a pending result into its own section
  (`:422-433`). `count_recipe_read` is per storage (`MemoryMapper.hpp:173`).
- **Copy on write.** `gate()` copies the storage when it has other holders, is shared across a
  fork, or a loaded file's written pages would not fit (`PersistentObject.cpp:84`), then bumps the
  version (`:90`; `bump_version_whole` keeps a fresh storage fresh). `copy_storage_now` places the
  copy by the trivial plan (`Plan::Outside`, `:103-108, 130`) and copies with `ParallelCopy`
  through the mapping (`:138`). This is a decision, not a slip: `RangeWriter.hpp:118-121` keeps the
  split on the mapping because the write that split it goes on into its pages at once (written
  explicitly they were read back).
- **`is_file_backed()` is "the name is not `:memory:`"** (`PersistentObject.cpp:45-48`): a loaded
  file that sits whole in the page cache is file-backed. The five route decisions taken from it outside
  core take the file route for it.
- **Version and derived cache live on the mapper.** One process-wide counter
  (`MemoryMapper.cpp:23-26`), `bump_version` drops the cache and makes a private mapping writable
  (`MemoryMapper.hpp:221-233`); entries carry the version and optional `CacheCheck`s run once, at
  the first lookup (`:238-263`): a saved derived value is checked lazily, not at load.
- **`ObjectFactory` decides nothing about memory.** It forwards to `make_matrix` / `adopt_matrix`
  (`ObjectFactory.cpp:28, 79`); `storage_bytes` is the class's own size rule for plans
  (`:38-48`, used by `result_bytes_of`, `EntryPlan.cpp:15-19`). Placement happens in the class
  constructor through `initialize_storage` (`PersistentObject.cpp:143-227`).
- **`initialize_storage` refuses impossible shapes first** (`PersistentObject.cpp:157-175`) and maps
  a zero-byte opened storage as `:memory:` (`:190-192`).
- **`ProcessState.cpp` is not memory state.** It holds `lazy_enabled`, the derived cache's counters
  and switches and the access counter (`ProcessState.cpp:14-45`).
- **`StorageUtils`**: the backing directory defaults to `./.pycauset` (`StorageUtils.cpp:22`), is
  created with its first file (`:52`); temporary names are `<prefix>_<pid>_<n>.pycauset-tmp`
  (`:49`).

### Reads

- **The `IOAccelerator` class is nearly unused.** Its only callers are `_io_prefetch` /
  `_io_discard` (`bind_matrix.cpp:378-383`, used by `tests/engine/test_storage.py:308-314`) and the
  Windows prefetch of a Mapped new file (`PersistentObject.cpp:215`). The read hints the engine uses
  are free functions in the same header: `read_soon`, `read_soon_runs`, `runs_ahead`,
  `runs_ahead_at`, `AskedScope`, `read_done`, `resident_bytes`, `any_resident`
  (`IOAccelerator.hpp:22-90`), plus `read_ahead` and `random_access` in `WriteBehind.hpp:90-94`.
  Users: `StoredRows.cpp`, `Access.hpp`, `RawRows.hpp`, `ViewReadKernels.hpp`, `Values.hpp`,
  `Gather.cpp`, `TiledGemm.*`, `SlabLu.cpp`, `MemoryBudget.cpp`, `MemoryMapper.cpp`.
- **`choose_read_route`'s order** (`ReadRoute.cpp:165-201`): RAM; explicit reads off; a written
  copy-on-write file; `Plan::of == Resident` ("fits in memory"); no read handle; below the minimum;
  a flush held off; else explicit. Logged as `io.<reason>` for files only.
- **POSIX explicit reads use threads outside the pool.** A prefetch is a `std::async` per piece
  (`ReadRoute.cpp:353`) and a piece of 32 MB or more is read in up to 4 lanes, 3 of them
  `std::async` (`:117-149`). Windows bounds the process to 24 reads in flight (`:47`); POSIX has no
  such bound. Save's payload copies each piece on another `std::async` (`bind_persistence.cpp:333`).
- **The explicit route drops itself in two cases** (`StoredRows.cpp:71, 80-92`): a walk whose
  widest piece is more than an eighth of its bytes, and a walk whose two buffers the room cannot
  give (unless `ExplicitReads::Always`). Both log `io.mapped: no room for the read buffers` (the
  second) or nothing (the first).
- **A walk made again keeps its first rows on either route**: `keep_from` via `Plan::keep`
  (`StoredRows.cpp:116-126`), raised into `route_->resident` on the explicit route (`:97-100`);
  POSIX lets every page past it go after its `pread` (`ReadRoute.cpp:93-110`).
- **`Plan::keep` caches per (p, bytes, in_flight) for the call** (`MemoryPlan.cpp:328-337`).
  Callers: `StoredRows.cpp:120,144` and `SlabLu.cpp:169` (the slab loader: the one fit question
  outside core in the ratchet).
- **Readers that touch file-backed storage by pointer, outside StoredRows and the value reader**
:
  - Order layer: `Relation::cursor()` raw words (`StoredBits.cpp:114`), used in order walks
    `Intervals.cpp:66,107,180,248`, `Reduction.cpp:40` (in order) and `:94` (random),
    `Restriction.cpp:33`, `Closure.cpp:122` (random), `Edges.cpp:140`, `EmbeddedPoints.cpp:158`,
    `RelationMatrix.cpp:38,167,220`, `CausalMatrix.cpp:151` (natural labelling),
    `bind_order.cpp:253`; `StoredBits.cpp:31` builds the bit layout from `get_data()`.
  - Products: `CpuMatmul.cpp:708,714` (triangular GEMM unpack), `:773,780` (`triangular_kernel`,
    B's rows re-read per row of A), `:803`, `:989,999` (`bit_x_bit`); BLAS on the mapped operands
    (`attempt_direct_path`, `CpuMatmul.cpp:288-290`, `:330-332`); `capped_product` raw words
    (`LinearAlgebra.cpp:278-281`); `int_matmul_exact` reads b whole into a `std::vector`
    (`LinearAlgebra.cpp:143-144`, through `read_rows`: a value-reader call, but unplanned).
  - Solvers: `compute_k` (`CpuSolver.cpp:98`, in order; `:119`, column order); LAPACK in place on a
    plain dense operand (`cpu::lapack_reads_in_place`, `CpuLinalg.cpp:144-146`); the slab
    `Loader` (`SlabLu.cpp`, ratcheted).
  - Matvec and closures: `bool_symmetric_counts` (`MatVec.cpp:32-33,59`),
    `CpuMatvecPacked.cpp:474,530,859` (packed rows by pointer, inside a `walk_of`),
    `BitClosureMatrix.hpp:304-309, 477-482`.
  - Gathers: bit gathers read words from `a.data()` (`Gather.cpp:317,432,1124`),
    `Gather.cpp:849-852, 1497, 2290` (row pointers).
  - Element-wise: `Elementwise.cpp:708,734,761` (made rows' inputs and the zip's bit route).
  - Copies and export: `core::copy_into`'s source pointer (`RangeWriter.cpp:130-150`), its callers
    `Conversions.cpp:246` and `bind_matrix.cpp:857`; `copy_storage_now` (`PersistentObject.cpp:138`);
    NumPy export (`bind_matrix.cpp:188, 216, 221`), `bind_matrix.cpp:809` (bit export),
    `bind_order.cpp:498`, `bind_persistence.cpp:280-281` (edge lists), `:486` (W21's source).
  - The value reader itself reads bit words raw (`Values.hpp:605`) and the bit classes'
    `get`/`fill` (`DenseBitMatrix.cpp:139`, `TriangularBitMatrix.cpp:160`).

### Writes

- **`copy_into` is the sink for whole copies** (`RangeWriter.cpp:130-150`): `A.copy()` of the same
  class (`Conversions.cpp:246`) and unpickling (`bind_matrix.cpp:857`).
- **`choose_write_route`'s order** (`RangeWriter.cpp:91-128`): RAM; off; written in part; a
  copy-on-write file; below 64 MiB; `written_mapped()` ("fits in memory": the plan's answer at map
  time); scattered pieces; the write handle (fresh, never through the write gate); else mapped.
  Every branch but the explicit one ends freshness (`:126`).
- **The sink runs its own threads**: 4 `std::thread` writers per explicit-route sink
  (`RangeWriter.cpp:189`), created per call, beside the pool.
- **`io::Stored` cannot write bit vectors** (`Stored.cpp:40`: "a bit vector (its words keep the
  mapping)"), and rectangles that are not whole rows are copied row by row through a pooled buffer
  on `done` (`Stored.cpp:80-105`).
- **Private writers reporting to the write-behind** (the wiring's `write.private`): `CpuMatmul.cpp:138`,
  `TiledGemm.cpp:96`, `TiledGemm.hpp:61,67,154,164`, `SlabLu.cpp:233,562,690,733,734`.
- **Raw writers of storage outside the sink and the write-behind** About 30 once the seven `CpuMatmul` kernels are counted one by one; O(n^2) results first:
  1. `kron` / `outer`: `Kron.cpp:168` (`DenseMatrix::data()`, tiles in row order).
  2. `int_matmul_exact`: `LinearAlgebra.cpp:153`.
  3. capped `matrix_power`: `LinearAlgebra.cpp:281` (`capped_product` into `z.data()`).
  4. `D @ X` dense: `diag_dense_blocks`, `LinearAlgebra.cpp:1116`.
  5. `D @ T` per element: `typed.set(i, j, e)` in a loop, `LinearAlgebra.cpp:1544`.
  6. product with a non-finite factor: per-element zeroing of the whole result,
     `LinearAlgebra.cpp:889-892`; non-finite patches `:745, 782` (`set_value`).
  7. `CpuMatmul.cpp`: `bit_rows_product` (`:212`, with the mirrored column), the split-DGEMM
     result (`:573`), `triangular_gemm` (`:740`, `Lc.writable_row`), `triangular_kernel`
     (`:790`), `bit_x_dense_kernel` (`:853`), `bit_triangular_kernel` (`:984`), `bit_x_bit`
     (`:1024`); BLAS into the result's mapping on the direct path (`:290, 332`).
  8. checked int64 element-wise: `Elementwise.cpp:240` and structured `:313`; the structural-zero
     fix-up pass `Elementwise.cpp:489, 503` (`set_element_as_double`).
  9. `pack_as` to bit classes: `Conversions.cpp:212` (`L.writable_row`), with `map::out_row` /
     `packed_row` (`MapFamily.hpp:106-125`).
  10. closure views materialised: `BitClosureMatrix.hpp:307, 479`.
  11. `compute_k`: `CpuSolver.cpp:106, 158` (`writable_row`, the fallback column by column).
  12. `imaginary_closure_as_real`: `Decompositions.cpp:907`; real parts `Decompositions.cpp:1030`.
  13. `pinv`'s factors: `Decompositions.cpp:1483-1488` (`vs`, `uh`, written column-strided).
  14. LAPACK in place on its results: `lu_factor_t` (`CpuLinalg.cpp:423`), `lu_solve_t` (`:602`),
      `cho_solve_t` (`:641`), `solve_triangular_dense` (`:713-714`), `triangular_inverse` (`:795`),
      `symmetric_inverse` (`:818`).
  15. `expm`: `CpuMatrixFunctions.cpp:417` (final copy) and its U, V, X (`:301-302, 397`, placed
      storage used as scratch); `sqrtm` / `logm`: `:799, 822, 831`.
  16. top-k eigenvectors one column at a time: `CpuIterative.cpp:281-284`; the Krylov basis
      through an Eigen map over `basis_->data()` (`CpuBlockKrylov.cpp:180, 396-398`).
  17. NumPy import: `numpy_import.hpp:214, 217` (`pack_bools`, `copy_strided` into `o.data()`);
      assignment from an array into a new matrix `matrix_indexing.cpp:508, 516-519`; fancy-index
      results `matrix_indexing.cpp:1122-1136` (`write_chunk`).
  18. random bit matrices: `TriangularBitMatrix.cpp:197` (row offsets), `DenseBitMatrix.cpp:184`
      (`set` per bit); the bit classes' own element and row writers
      (`TriangularBitMatrix.cpp:98`, `DenseBitMatrix.cpp:115`).
  19. gathers with bit results: `Gather.cpp:319, 435, 1126, 1342`; `triu` / `tril` / band zeroing
      after the copy, a second pass through the mapping over a result the sink wrote
      (`banded`, `Gather.cpp:2033-2052`).
  20. `save_npy`'s fallback memcpy into a section: `bind_persistence.cpp:486`.
  21. scratch storage placed like a result and written raw: `bool_symmetric_counts`'s U
      (`MatVec.cpp:33, 56`), `closure_int_matvec` (`MatVec.cpp:298`), `complex_closure_matvec`'s
      `xv` (`MatVec.cpp:191`), `triangular_gemm`'s `ad`, `bd`, `cd` (`CpuMatmul.cpp:701-703`),
      the bit transpose (`CpuMatmul.cpp:240`).
  - In place by design (write in part, through `ensure_unique(runs)`): scatters
    (`Gather.cpp:1836, 1925`), element writes and slice assignment (`matrix_indexing.cpp:781, 800`).
  - O(n) or O(1), allowed: vector results (`CpuSolverMatvec.cpp:53,136,218,253,290`,
    `CpuMatvecPacked.cpp:750,773`, `PanelProduct.cpp:318`, `MatVec.cpp:107,201,415,491`,
    `VectorOps.cpp:126,174,182`, `ReduceAccumulators.hpp:1385`, `Reductions.cpp:116`), diagonal
    writes (`Decompositions.cpp:416,505,800,841,1389,1453`, `LinearAlgebra.cpp:956`,
    `Conversions.cpp:159,285,289`), `cross` (`VectorProducts.cpp:365`), pivots
    (`Decompositions.cpp:231,297`), `bind_core.cpp:123`, `bind_order.cpp:326`.

### Destination

- **Destination is thread-local** (`Destination.cpp:14-16`) and taken on the calling thread
  (`zip::run`, `map::run`, scan, matmul's `Aside::take`, grid sums, save sections). A taken
  destination that an operand reads ends its freshness (`Destination.cpp:91`), so it is written
  through the mapping; one no operand reads stays fresh and can take the explicit route.
- **`Destination.cpp` includes `matrix/BlockMatrix.hpp`** (`:6`) for `assign`'s grid case (`:149`):
  core depending on a class header.

## Adoption

Columns as in the [[internals/Architecture|engine map]], section 4. "Sink" is `io::Stored` / `RangeWriter`; "reader" the value reader.

| Routine (entry) | dtype | class | family / kernel | reads | plan | sizes | writes | scratch | progress | lazy / derived |
|---|---|---|---|---|---|---|---|---|---|---|
| new object (`initialize_storage`, `PersistentObject.cpp:143`) | n/a | n/a | n/a | n/a | yes: `Plan::place` under the governing plan, else the budget | n/a | n/a | pool block for RAM | n/a | n/a |
| new file's write route (`MemoryMapper` ctor, `MemoryMapper.cpp:82`) | n/a | n/a | n/a | n/a | yes: `Plan::writes` | n/a | decides mapped or explicit | n/a | n/a | n/a |
| copy on write (`gate`, `copy_storage_now`, `PersistentObject.cpp:68-141`) | n/a | n/a | own | mapping (`:138`) | part: trivial plan by design (`Plan::Outside`, `:106`) | n/a | mapping by design (`RangeWriter.hpp:118-121`) | n/a | blocking ParallelCopy | version bumped, cache dropped (`:90`) |
| `A.copy()` same class (`Conversions.cpp:246`), unpickle (`bind_matrix.cpp:857`) | given | given | `copy_into` | own: raw source pointer | no (the `pack_as` path has none) | n/a | sink | n/a | ParallelFor ticks | n/a |
| `full`, `ones`, `fill` (`write_whole`, `fill_whole`, `Stored.hpp:219`) | given | given | own chunks | n/a | no plan of its own (the creating call's) | own: chunk 64 KiB to 8 MiB by size | sink | n/a | ParallelFor | n/a |
| result filled in row order (`write_rows`, `Stored.hpp:181`) | caller's | caller's | caller's fill | caller's | caller's | own: 4 MiB bands | sink | caller's | ParallelBlocks | n/a |
| NumPy import (`numpy_import.hpp:203-282`) | NumPy table | dense | own copy | n/a (NumPy buffer) | no: placement by the trivial plan | n/a | **raw** `o.data()` (`:214, 217`) | n/a | blocking | n/a |
| NumPy export (`numpy_export_guard.hpp:71`, `bind_matrix.cpp:166-224`) | NumPy table | n/a | own | **own**: `stored_row().ptr`, ParallelCopy from the mapping | `Plan::require_export` | n/a | ndarray | n/a | blocking | reads a pending result's storage (realizes it) |
| `pc.save` payload (`_write_payload`, `bind_persistence.cpp:297-342`) | n/a | n/a | own | StoredRows Cursor + `choose_read_route` | no plan (map: "no") | own: 64 MB pieces | sink into a section | pooled cursor buffers; `std::async` memcpy per piece (`:333`) | blocking | checksum in the same pass |
| `pc.save` of a pending result (`_save_pending`, `:409-444`) | n/a | n/a | producer | recipe | yes (`entry_plan("save")`, `:427`) | n/a | section via Destination | n/a | producer's | read back for the checksum |
| `save_npy` own dtype (`:464-489`) | n/a | n/a | producer / memcpy | recipe or mapping | yes (`:475`) | n/a | Destination; fallback **raw** memcpy (`:486`) | n/a | blocking | n/a |
| `pc.load` (copy-on-write map, `stored.py:235`) | n/a | n/a | n/a | mapping (private) | n/a | n/a | private pages through the write gate | n/a | n/a | saved derived values checked lazily (`CacheCheck`, `MemoryMapper.hpp:238-263`) |
| load checksum (`bind_persistence.cpp:85-100`) | n/a | n/a | own | StoredRows Cursor | no | own: 64 MB | n/a | pooled | blocking | n/a |
| realizing a pending result (`MemoryMapper::realize`, `:377-442`) | recipe's | recipe's | producer | producer's | part: under `Plan::Outside`, the producer plans itself | producer's | producer's | producer's | runner releases the GIL | yes: the producer's derived values adopted (`:413`) |
| `out=` / in place (`Destination::take`, `Destination.cpp:44-95`) | n/a | exact match required | n/a | n/a | part: an open Destination skips E6d (`MemoryPlan.cpp:188`) | n/a | into the destination's storage, mapped when an operand reads it | n/a | n/a | version bumped by `assign` (`:135`) |
| `del` / `close` of a temporary (`close_file`, `MemoryMapper.cpp:1429-1459`) | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | async past 64 MiB (Closer) | cache goes with the mapper |
| a refusal (`budget::refuse`, `MemoryBudget.cpp:158`) | n/a | n/a | n/a | n/a | yes: plan, Claim, export | n/a | n/a | n/a | n/a | n/a |
| stored-rows walk (`StoredRows`, `StoredRows.cpp:57-107`) | n/a | n/a | n/a | yes | part: `Plan::keep` and `Plan::of`; buffers by a **separate** Claim (`:81`) | own: 4 / 64 MB pieces (`StoredRows.hpp:53-54`), 64 MB in flight | n/a | pooled aligned | caller's | made rows for pending element-wise operands |
| explicit read (`Cursor`, `ReadRoute.cpp:242-473`) | n/a | n/a | n/a | yes | n/a | own: 16 MB lanes, 64 MB per read | n/a | pooled aligned | POSIX `std::async` per prefetch (`:353`) | n/a |
| explicit write (`RangeWriter`, `RangeWriter.cpp:161-190`) | n/a | n/a | n/a | n/a | part: its claims are its own (`:184, 187, 293`) | own: 8 MiB stripes, 256 MiB floor | yes | pooled aligned, zeroed | 4 own threads | n/a |
| write-behind pass (`WriteBehind.cpp:326`) | n/a | n/a | n/a | n/a | n/a | own: 256 MiB slices, budget from measured speed | flushes mappings | n/a | throttles ParallelFor and watched steps | n/a |
| `set_memory_limit`, `set_memory_reserve`, `set_memory_pool`, `set_backing_dir` | n/a | n/a | n/a | n/a | n/a (settings) | n/a | n/a | n/a | n/a | n/a |

## Key call paths

- **A new result**: the entry's `core::Plan(cost)` (claim, or refusal by `budget::refuse`) ->
  the class constructor -> `PersistentObject::initialize_storage` -> `Plan::place` (RAM or file) ->
  `MemoryMapper` (pool block for RAM; for a file `Plan::writes` decides Mapped or Explicit at
  construction) -> registered with the write-behind.
- **Reading an operand**: `io::StoredRows` (or `walk_of`) -> `choose_read_route` (RAM, off,
  copy-on-write, `Plan::of == Resident`, no handle, small, flush held, else explicit) -> `pread` /
  `ReadFile` into the claimed buffers, or the mapping with read hints.
- **Writing a result**: `io::Stored` -> `choose_write_route` -> the mapping (accounted by the
  write-behind) or `RangeWriter`'s four writer threads; `copy_into` for whole copies.
- **The first write to a shared storage**: `PersistentObject::gate` -> `copy_storage_now`
  (`Plan::Outside`, `ParallelCopy`) -> `bump_version` (drops the derived cache).
- **A pending storage read**: any accessor -> `MemoryMapper::ensure` -> `realize` (`before_realize`,
  the runner, `call_once`, the producer under `Plan::Outside` and `Destination::Aside`) -> `adopt`.
- **Out of room**: `Plan` tries `give_back` (held, then files) before `budget::refuse`.

## Where to read more

- Budget, plan: `documentation/dev/design/MEMORY_PLAN.md` §3.1-3.2, §3.6 (destinations);
  `documentation/dev/design/MEMORY_SAFETY.md`; `include/pycauset/core/MemoryPlan.hpp` (every static's
  contract), `MemoryBudget.hpp`.
- Storage objects: `documentation/internals/Memory and Data.md`; `MemoryMapper.hpp` (pending
  storage, version, handles), `PersistentObject.hpp` (write gate, policies).
- Reads: `documentation/dev/design/EXPLICIT_READS.md`, `documentation/internals/Out of Core.md`
  "Explicit reads"; `StoredRows.hpp` (rules 1-5), `ReadRoute.hpp`.
- Writes: `documentation/dev/design/EXPLICIT_IO.md`, Out of Core "Explicit writes", `Stored.hpp`,
  `RangeWriter.hpp` (the sink's rules).
- Write-behind: Out of Core "Keeping the machine responsive", "The resident part"; `WriteBehind.hpp`.
- Persistence: `documentation/internals/Storage Semantics.md`, PyCauset Container Format.
- Read gate: `documentation/dev/design/ACCESS_PLANNER.md` §2, `tests/atlas/reads.py`.
