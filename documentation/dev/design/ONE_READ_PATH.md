# One read path: every stored byte a call reads comes through the stored-rows source

Status: design, 2026-12-24 (thread "Find why reads and writes repeat, part 3"). Measured by the
I/O ledger (IO_LEDGER.md). Builds on ONE_PASS.md (D1-D6) and the enforcement plan in
LAYER_ENFORCEMENT.md (key::RawStorage, the operator registry).

## The problem, measured

(The validation, `analysis/one-pass/VALIDATION.md` in the project files, agrees and sharpens it: a
mapped read is not extra bytes by itself. The byte overruns are the 219 re-reads and the raw
writers; the mapped reads are where unplanned re-reads hide, because nothing plans or counts them,
and how many device reads they cost depends on the free page cache, not on the plan: `trace(A @ A)`
read 1x, 3.1x or 5.6x at one memory limit. The 7.8 TB was 93% the skew check, a validation walking
the bits outside any plan with unplanned per-thread scratch of about 2 GB.)

The I/O column ran 2,788 float64 cells past the memory (operands in files, no room, explicit
routes forced). **1,974 cells read an operand through the file mapping**, past the stored-rows
source that has the fast route (explicit reads: ~3.45 GB/s on the maintainer's NVMe, against
~2 GB/s for page faults; on Windows every fault is a synchronous device read). By where:

| reads through the mapping | cells | why |
|---|---|---|
| packed classes (triangles, the symmetric family), plain view | 877 | the value reader hands kernels pointers into the mapping, row by row |
| packed classes, transposed view | 887 | the planner's tiles (`Reader::piece`) read the mapping |
| dense, transposed | 85 | the same tiles |
| dense, plain, first operand | 79 | row paths that are not the flat walk (scans, axis reductions, pack_as, getitem) |
| dense, second operand | 46 | the zip family's other paths (broadcasts, mixed dtypes) |

Only one shape reads on the explicit route: a dense operand stored as one flat span (the flat
walk, `map::flat_walk`, and the reductions' flat span). Everything else asks `values::Reader` for
a pointer and gets one into the mapping.

This is why tonight's 7.8 TB was possible and why nothing saw it: a mapped read is invisible to
every counter except a page-protection gate, and on Linux the page cache hides a repeat.

## Why it happened (the structural gap)

`values::Reader` is the shared reader: one per operand per call, every family reads through it.
But its interface is **random access** (`segment(i, j0, j1)`, `rows(i0, i1)`, `block(...)`,
`piece(...)` from any worker, in any order), and random access can only be served by the
mapping. The stored-rows source is **walk-shaped** (pieces in an order, the next one read while
this one is computed on), so the two never met: the source served the few routines that own their
walk, and the reader served everyone else from the mapping. Asking the source is optional, and
nothing fails when a routine does not.

## The design: the reader reads only what a walk holds

1. **Bands.** Every family's row loop becomes a walk over bands of the result's rows
   (`values::walk_bands(rows, readers, body)`). A band is a run of whole tiles (values never depend
   on it: the tiles inside are the same tiles as today). For each band, every operand's reader
   says which stored bytes the band needs (`Reader::needs(i0, i1)`), and the stored-rows source
   holds them: on the explicit route read into one of the walk's two buffers (the next band's
   read in flight while this one is computed on), in RAM or a file that stays in memory the
   mapping itself (no copy). That is `StoredRows::together`, which already walks several operands
   piece by piece, each on its own route.
2. **Held layout.** While a band is held, the reader's layout points into the held bytes
   (`base = held - first byte`), so every existing accessor (`segment`, `stored_bytes`, `rows`,
   `scaled_row`, the bit runs, the diagonal) computes the same offsets as today and lands in the
   held buffer. No kernel's loop changes; only where the bytes are.
3. **No mapping outside a walk.** A reader on the explicit route has no mapping pointer at all
   outside a held band: its layout's base is null, so a read outside a walk is a crash in the
   first test that runs it past the memory, not a slow route at full size. Under the I/O check it
   is a named error ("read outside a walk").
4. **Transposed and mirrored reads** (the tiles path: a transposed operand, the symmetric
   family's lower half). A band of logical rows is a band of stored columns, across stored rows.
   The planner already cuts it into pieces that read each stored byte about once over all bands
   (`access::bands`, `access::plan`); on the explicit route a piece's stored rows are read as their
   runs (`Pieces::run`: the bytes of each row the band uses), coalesced where a run is a page or
   more, into the walk's buffer, and the piece's layout is held there.
5. **Passes are declared, not discovered.** A routine that must read an operand twice (an axis-0
   reduction's two passes of `var`, Krylov products) says so through the plan (D3, PR 775); the
   band walk then asks `Plan::keep` for a resident share. An undeclared second walk of an operand
   in one call is a breach at the call boundary (IoLedger.hpp `call_end`).

## How big a change it is

The scope chosen on the evidence: the smallest change that closes the class. Not a rewrite of the
kernels: their per-row and per-tile math stays, and so do their values. The gap is one layer
(every kernel already asks the reader for its bytes; the reader answered from the mapping), so
that layer is what changes, and phase A's measurement (below) shows it closes cells by the
hundred without touching a kernel.
It is a **rewrite of one layer**, the reader's storage access (`src/math/Values.hpp`, ~1,000
lines; `ViewRead.hpp` / `ViewReadKernels.hpp`, its bulk row reads), and an **adoption** in the
families' outer loops: about ten files (MapFamily, ZipFamily, ReduceFamily, ScanFamily, Gather,
Reductions, StructureChecks, CpuSolverMatvec, the pack routines). Each family has one or two row
loops; each becomes a band walk. Estimated 1-2 weeks of work with the ledger measuring each step.

## Phases (largest group first), each counted by the I/O column

| phase | what | cells it should clear |
|---|---|---|
| A | bands + held layout in the row paths (plain view: packed and dense rows, second operands) | ~1,000 |
| B | the tiles path on the explicit route (transposed, mirrored) | ~970 |
| C | no mapping outside a walk (explicit-route readers lose their mapping pointer) and the read side of key::RawStorage (with "Audit routines bypassing shared layers") | the rest, and the door closed |
| D | the 219 re-readers by pattern: axis reductions' second pass, `pack_as` of a transposed triangle, `tensordot_crossed`'s temporary, scans | 219 |
| S | scratch from the plan (rule 6), checks as declared passes (rule 7), the save's checksum as it writes (rule 8) | the skew check's 93% |
| M | the routine sweep under a memory cgroup in CI, device bytes per call (the meter above) | the multi-pass routines' byte overruns, seen |
| R | three relations in the column, needing no bound: materializing (built, saved, loaded, realized) never raises a later call's bytes; a more specific class never costs more than the general one for the same values; a question asked twice of an unchanged value reads nothing the second time (LAYER_ENFORCEMENT.md §4.8) | eigvals_skew after save(C): 13 passes against 0 |
| E | the raw writers onto `io::Stored` (argwhere / nonzero / flatnonzero / where1 / mask_getitem: one "selection" writer; astype_bool, imag) | 94 |

### State (2026-12-25, part 4)
- **Bits on the band walk:** the reader's bit rows (dense bits, bit triangles, k * C and closures
  over them) are a band operand: `band_layout()` is the bits' rows of words, `bit_run` reads the
  held band.
- **B, the tiles path:** a tiled reader (`Reader::block` / `piece`: transposed dense, a triangle's
  transpose, the symmetric family into a dense result, transposed dense bits) of a file on the
  explicit route reads each piece's runs (`access::piece_runs`) into one buffer
  (`io::HeldPiece`, ReadRoute.cpp) and `access::read` takes them from there. A folded layout's
  direct piece and the mirror piece over the same stored rows share one read (`io::HeldTiles`;
  the planner ends its outside mirror pieces at the region's own rows so the two start together).
  A piece whose runs' sectors are more than an eighth over its bytes (a 4 KB column run of a
  square tile) stays in the mapping, whose pages the neighbouring tiles share: that is a tile
  geometry question (D), not a read route one.
- Column (Linux, all 12 dtypes, 21,736 cells): problem cells 5,465 -> 4,201, problems 9,485 -> 7,801,
  cells read through the mapping 5,131 -> 3,784 (bool + float64: 3,287 -> 1,984). 71 cells show a
  second pass the file cache used to hide (add_scalar of causal bits reads them for its extremes,
  then to map; a closure's lower half; `tensordot_crossed` of bits): now counted, each a D item.
- Left on the mapping: `planned_rows` (RawRows.hpp: raw_rows' transposed and mirrored rows, called
  inside parallel tiles, so it needs its route from the caller), the narrow-run tiles above,
  Reader::ahead_rows_, FileRows, Gather, ViewRead read_rows.

### State (2026-12-25, part 5)
- **D, nanmean read twice:** the sum and the count were two calls. `reduce::Both<A, B>`
  (ReduceAccumulators.hpp) runs two accumulators over one read (one of them exact, so the other's
  values and lane order are its own); `nansum_count` / `nansum_count_axis` are nanmean's one call.
  Any reduction made of two (a mean with its count, extremes with a sum) uses it.
- **D, scans left the walk:** a scan's read buffer of up to 256 rows is its tile, and a band of a
  walk is whole tiles; past an eighth of the operand the walk reads in the mapping (StoredRows).
  `values::walk_tile(rows, tile)` caps a family-chosen tile at rows / 32 (at least 32), so the walk
  holds it. The scan cells of dense and triangular rows read once on the explicit route now.
- **M, the device meter caught the product step:** a matrix-vector product (the Krylov solvers'
  step) past the memory read its file through the mapping, with no breach, two ways. (1) Its
  walk's two buffers were claimed again on top of the plan's claim, which already held them for the
  route ("no room": the mapping). `core::Plan::draw_work` lends a step's working memory from the
  governing plan's work part; StoredRows takes its buffers there first. (2) Its 64 MB panels are
  past the explicit route's eighth of any file under 512 MB. Not changed: smaller panels change
  the bits of a same-dtype product in RAM (OpenBLAS splits each gemv's rows by its threads; the
  panels are NumPy's one gemv today, tests/engine/test_products_promotion.py). The fix is the
  mixed-dtype route's: NumPy's thread split as the blocks (gemv_row_blocks), pieces of whole
  blocks (CpuSolverMatvec.cpp) for the same-dtype product too.
- **Left: narrow runs** (the symmetric family's scans 2.99x, a transposed operand's flat scan
  2.0x, bits 6.6-8x). A bulk band of 512 rows reads a 4 KB run of every stored row above it, and an
  unaligned 4 KB run is two pages: past the memory each page is read by two bands. Wider runs need
  a wider band (32 KB runs: 4,096 rows, 3.2 GB at n = 10^5), so the band is a plan question
  (`Plan::step(min = today's band, want = 32 KB runs)`), and the gate, which gives no room, would
  still see the minimum; or the walk keeps each stored row's last page for the next band (n pages).
  Not built: it needs a real-size measurement first.
- **D, selections** (nonzero, argwhere, flatnonzero, where(c), a[mask]) count, then fill: two reads
  of the mask, because the result is made at its exact size. A one-pass form needs a result that
  grows (positions are 16 bytes a set bit, so the mask's second read is at most 1/128 of the
  result's bytes for a dense mask): declare the two passes, or let the sink grow the result.

### State (2026-12-25, part 6)
- **M, the matrix-vector product reads once on the explicit route:** every untransposed product
  (dense ?gemv on storage of the vector's dtype, another dtype's blocked rows, a selection, a
  pending element-wise result) runs its rows as `ooc::gemv_row_blocks` (Panels.hpp): NumPy's one
  ?gemv's thread ranges, split at multiples of 4 rows, each block below OpenBLAS's threading size
  so it runs single-threaded. Their sums are that one call's whatever the blocks' size, so the
  pieces (`ooc::gemv_pieces`, whole blocks) are free: a file read by pieces takes a sixteenth of
  itself (within the walk's eighth, so files under 512 MB read explicitly too), anything else one
  piece, which is the one ?gemv itself. NumPy's bits now at every size (the 64 MB panels were
  separate gemv calls past 64 MB: 122 MB float64, 95 MB float32 and 488 MB float64 differed).
  test_ledger_equals_device's matvec case moved up (device = ledger).

### State (2026-12-25, part 7: D2, results onto the writer)
- **The suites' "made a file ... past the shared writer" kinds 24 -> 8** (KNOWN 53 -> 38 with the
  one kind it uncovered). One band writer (`io::write_rows`, Stored.hpp) now sizes its bands by the
  layout's bytes, so any storage goes through it: a bool matrix's rows of words, a packed row
  (`io::write_each_row`, a row at a time with its padding zeroed). On it: the one NumPy importer
  (`pc.matrix`, `pc.vector`, every builder that imports: symmetric, hermitian, antisymmetric, causal
  matrix), pack_as of bits (causal matrices from data), kron (each result row once, `io::Stored`),
  the random bool matrices (dense and causal: their rows in the generator's order, `io::Bits`).
- **The slab kernels' results** (LU factor and its unpacked L and U, Cholesky's L^T, the solves'
  X) put every piece through a sink (`core::RangeWriter`, its mapped route: the factor's slabs are
  read back by later slabs, so not the explicit route's write-once stripes). The in-memory solves
  (lu_solve, cho_solve) solve in a buffer and write X once; inv's B is the identity class.
- **zeros / empty** write nothing: `io::zeros_are_content` tells the ledger a new storage's zeros
  are its whole content.
- **Uncovered: lu's L written twice past one slab** (the later slabs' interchanges: the fix-up
  pass of SlabLu.cpp reads and rewrites L's rows below each slab). It was always so; now counted
  ("LU decomposition wrote a file # times"). Fold the interchanges into the unpack / the solve's
  own order so L is written once.
- Left, each a raw path of its own: the dense product's tiles and thin panels (gemm into C's
  mapping: "matrix product", "computing a lazy result", "vector-matrix product"), the Krylov
  basis (eigvalsh(k), eigvals_arnoldi, the skew solvers), an eigh workflow's copy, an export's bit write-out (Gather's bit
  sinks: the same family as flip / reshape / where on bools in the column).

A phase counts only when the I/O column's snapshot (documentation/dev/atlas/io.json.gz) loses
its cells: the snapshot may only shrink (CI's `--ratchet`).

## Beyond reads: scratch and checks (from the validation)

6. **Scratch is planned.** A `core::PoolScratch` (or any buffer) of 1 MiB or more inside a call is
   claimed from the call's plan; under the I/O check one taken with no plan, or past its claim, is a
   breach, as an unplanned placement already is (`Plan::place`). The skew check's 2 x 64 rows x n x
   16 B per thread could not pass.
7. **Checks are operations.** A validation (`require_skew`, `has_structure`, the causal input
   check) never re-verifies what the class guarantees (`by_class`), and one that must read is a
   declared pass of the call's plan, through the band walk like any other read.
8. **The save's checksum is taken as the sink writes**, not by reading the section back.

## The meter that cannot be bypassed

The in-engine ledger attributes (which operand, which route); it only sees what passes through the
shared layer. The judge must not depend on the code it judges, so the gates measure from outside:

- the I/O column (every atlas cell) under the read gate's page protection, which counts every
  page read through a mapping, evicting as a page cache under pressure would (the in-process form
  of a capped machine);
- the routine sweep (`tools/io_ledger_sweep.py`: products, solves, eigensolvers, save and load,
  causal sets) in a memory cgroup on the Linux runner (`systemd-run --scope -p MemoryMax=`), its
  operands' pages evicted before each call (`posix_fadvise(DONTNEED)`), each call's device bytes
  from `/proc/self/io` and its peak memory from the cgroup, against the same default: each operand
  once, the result once, scratch within the plan. This is the validation's method, made a CI job.
- The operations are enumerated from the operator registry ("Audit routines bypassing shared
  layers"), so a new operation is in both gates from its first commit; a coverage test fails on a
  public operation no gate ran.

## What stops this coming back

- **Every public call is checked** at its boundary under `PYCAUSET_IO_CHECK` (on for the test
  suites): each storage read at most once unless a plan declared more, each file the call made
  written once and through the writer. A new operation is covered without opting in, because the
  boundary is the outermost operation name, which every public function, method and operator has.
- **Every atlas cell is measured past the memory on every PR** (the I/O column in CI), against a
  snapshot that may only shrink.
- **Planted violations** (a double read, a read past the source, a double write, a raw write;
  `tests/engine/test_io_gate.py`) must be caught by both gates, so a gate that stops biting fails.
- After phase C, a read past the source does not compile (key::RawStorage) and, past the memory,
  has no mapping to read.
