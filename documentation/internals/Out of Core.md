# Out of Core

Box in the engine map: [[internals/engine-map/Memory and IO|Memory and I/O]] and [[internals/engine-map/Linear algebra|Linear algebra]] ([[internals/Architecture|Architecture]], sections 5.2 and 5.3).

How PyCauset works with matrices larger than RAM: the storage is memory-mapped and the
kernels run on it; the operating system pages data in and out.

## Placement

Each object is placed once, when it is made ([[internals/Memory and Data|Memory and Data]]): in
RAM when it fits the memory budget (the free RAM less the reserve and the working memory of
running calls, within the memory limit if one is set; the container's or batch job's cgroup
limit counts), otherwise in a memory-mapped temporary file.
Nothing is moved later.

## Execution

Every kernel reads its operands' storage and writes its result's in place, mapped or not.
For file-backed objects the OS reads pages on first touch and drops clean ones under memory
pressure. Results of a call that does not fit in RAM are placed in files, so element-wise
operations, reductions, matrix-vector products, `eigvals_arnoldi`, matmul and the causal-matrix
products work on data larger than RAM (as fast as the disk and the access pattern allow). The
kernels that scan a causal matrix front to back read it with explicit reads instead (below).

Products with a few vectors read their matrix by **panels** (`src/compute/ooc/Panels.hpp`,
MEMORY_PLAN.md §3.3): runs of about 64 MB of stored rows in storage order, the next panel's
bytes asked for while the current one is computed, so a file is read front to back once a
product. The panel product (`src/compute/ooc/PanelProduct.cpp`) is `M @ v` for dense storage
(any transpose, factor, conjugation and window: one `?gemv` a panel, the view in its
arguments) and the top-k eigensolvers' block product `M @ X` (four vectors a read: one `?gemm` a
panel for dense float64 or integer storage, the packed kernel w columns wide for a float64
triangle or symmetric / antisymmetric class). The panels are the same in RAM and in a file (they
depend on the shape and the dtype only), so the values never depend on where the matrix lives.
The matrix-vector plan declares one read of the matrix, whether its file fits in the room or not
(`pc.last_io_trace(op)["plan"]`: its passes, and what it wants to hold of the file). The block solver's basis (2 n m
doubles) is planned too: in RAM while it fits, a file past the room, and refused with the
numbers when even its projected problem does not fit.

The panels are walked by **one stored-rows source**, `io::StoredRows`
(`core/StoredRows.hpp`): the routine gives the operand's `access::Layout`, its pieces (stored-row
boundaries it chose, so values never depend on the source) and the path of its walk; the source asks for each piece ahead, the first one
included, and lets used pieces go past what `budget::keep_resident` keeps. Every panel routine
walks through it (the panel products and the selection's, the tiled GEMM's strips, the half and
the transposed solver matvec, the packed product and substitution); a stored operand that is no
class's storage (a BLAS operand's strips, a selection's rows) gives `io::pitched_rows`.

The path comes from one table (`core/AccessPaths.inc`, read by `io::path_of`): a routine names the
style of its walk (`io::Style`: once through the whole operand, a stream front to back, sweeps, tiles of a
turned storage, rows written back where they are read, ...) and the table says how the bytes are reached
where they are now: in memory in place, in the mapping, or read past it. Nothing else chooses a read route, a
file's rows are not walked without a path, and a row that leaves the general path names its measurement.
`Path::by_pieces()` is what a routine may ask: whether to cut its walk into pieces, or use the bytes in
place at once. On the explicit route each piece is read into one of two pooled buffers while the one before it is
computed on. The reductions' flat span does (`sum`, `max`, `norm` ... of a dense file past the
memory: the 18.4 GB file's `sum` 10.8 s mapped, 7.2 s explicit, at the disk's speed, the same
bits), and so does a pending element-wise result's walk for its operands: each operand's piece is
read beside the made piece and `make_rows` takes its bytes from there (`io::held_at`; `sum(C * C)`
13 s mapped, 6.3 s explicit; `sum((C + C) * C)` 14.5 s, 7.1 s). An element-wise result's flat span
(`C + 1`, `C * D`: a dense operand stored as one span into a dense result) walks its stored
operands together (`stream::flat_walk`, `StoredRows::together`), and the panel product (`C @ v`, a
thin `C @ X`: `ooc::panel_gemm`) sweeps its operand. A routine that reads a file's rows in place when they stay in memory, and by the
source's pieces otherwise (`v @ H` of float16, `A @ v` of another dtype's dense file, a reduction
of a file's stored values), asks the path's `by_pieces()`. The explicit route's two buffers stay small beside the storage: a flat span's
pieces are at most a 32nd of it, and a walk whose widest piece is more than an eighth of its bytes
reads through the mapping (a 72 MB file past the memory). On Linux a piece is read as 4 MB preads,
8 in flight (one 64 MB pread stream got ~1 GB/s from a cloud disk that gives many 2 GB/s). On a
4-core cloud VM with a noisy disk (1.1-2.6 GB/s), the 18.4 GB file: `C + 1` 32.9 s mapped, 27.1 s
explicit; `C @ v` 20.2 s, 16.1 s; `C * C` 28.5 s, 27.2 s (read 18.4 GB, write 18.4 GB). The packed
matvec (`S @ v` of the symmetric family or a triangle) walks on the route too, each panel's layout
the walk's piece (a symmetric float64 n = 48,000, 9.2 GB read cold past the budget: 8.2 s mapped,
5.5 s explicit, 1.7 GB/s). Still on the mapped route: the tiled GEMM's strips (compute-bound; an
explicit streamed strip would add two strip buffers beyond the plan's work bytes), the half and
transposed solver matvecs (they read through a values reader, not the walk's piece). The packed
substitution (`solve_triangular` of a triangle) reads each block's rows from the walk's piece too
(a 9.2 GB float64 triangle, cold, past the budget: 7.2 s mapped, 5.2 s explicit, at the disk's
1.8 GB/s). An operand given twice (`C * C`) is walked once.

A dense float or complex **product** `A @ B` whose operands do not fit beside its result runs
**tiled** (`src/compute/ooc/TiledGemm.cpp`, MEMORY_PLAN.md §3.4.4): a strip of one operand (op(A)'s
rows or op(B)'s columns, the full inner dimension) is held in a buffer while the other operand's
strips stream past it, each C tile one BLAS call over the full K, written once. The held operand
is the one whose strip is strided in its storage (read once); the streamed one is read once per
held strip, by contiguous stored rows straight from the mapping where it can be. The matmul plan
names the route: `ram.gemm` (the BLAS product on the storage, as before) while the files fit,
`ooc.tiled_gemm` past it when it reads them fewer times (at least a held strip and two streamed
ones, a block of the grid wide). The values are the RAM route's bit for bit: both routes
make the same BLAS calls, C's blocks of `ooc::gemm_grid` (row panels of 256 rows or more, 2,048
columns each; a Gram product's panel squares, `?syrk` on the diagonal), a function of the shape
only. (OpenBLAS's AVX2 kernels partition a call among threads and edge kernels by its shape, so a
split of the same call changes last bits.) At n = 16,000 under a 3 GB limit `A @ B` reads 11.4 GB
(236 GB on the mapped files) in 60 s (388 s); in RAM 32.5 s.
Integer products keep their exact k-panels (`cpu::int_product_panels`). Their three panel buffers
(B's k-panel, A's row block, its product) are the working memory of the entry's
plan (`cpu::int_panel_bytes`): wanted a 64 MB panel each, shorter k-panels and row blocks with
less room (exact sums in any panels: the same values), at least 16 MB held whatever the grant. They
took 256 MB whatever the room, and a 300 MB container's int32 product at n = 6,000 was killed;
it runs there in 6 s. A float panel product's (`cpu::product_panels`, the thin
route) are the shape's alone, claimed by its plan (`cpu::panel_bytes`).

## Dense factorizations: the slab LU and Cholesky

`lu_factor` (and through it `solve`, `det`, `slogdet`, `lu`, `lu_solve`, `inv` of a dense result)
and `cholesky` have one code path at every size (`src/compute/ooc/SlabLu.cpp`; the LAPACK-copy
routines they replaced are deleted): left-looking by column **slabs** of the factor, at most about
256 MiB each, of equal width (`ooc::slab_columns`; 1 GiB slabs until 2026-12-23 made every factor
past the memory refuse below about 1.6 GB of room, stress finding S1). A factor of at most one slab is one slab: the kernel's whole call. The factor is
lu_factor's column-major F (SciPy's), so a slab is a run of F's stored rows: contiguous in its
file. Slab J is read from A through the value reader (any class, dtype and view, no converted
copy: a dense A stored by rows by bands of its rows, each row's run of the slab's columns read once
and turned into the slab's columns in memory; another class or a transposed view as rows of its
transposed view), brought up to date by every earlier slab K in order (K's row interchanges, the unit lower
solve with K's diagonal block, the product with K's L columns below it: `?trsm`, `?gemm`),
factored in memory by the LU kernel (LuFactor.hpp) and written once. Each slab's L is kept in the
row order it was factored in, so the earlier slabs' updates read it as they need it; the
interchanges of later slabs reach it in one pass at the end. The Cholesky is the same without
pivots (each update `?syrk` / `?herk` on the slab's diagonal block and `?gemm` below it, `?potrf` on the diagonal block, `?trsm` below it), written into the packed
L^T. A solve with a slabbed factor goes by blocks of the right-hand side's columns (all of them for
a vector), two passes over the factor's slabs each (forwards for L, backwards for U); `inv` solves
the identity's columns without writing the identity, and skips its zeros: it solves
Z = A^-1 P = U^-1 L^-1 (column c from P's column, which the interchanges take to e_c), so L^-1's
column c is zero above row c and the forward pass of a block from column c0 starts at row c0. The
chunks of L before a group's first column are not read (their interchanges are still made) and the
forward pass costs n^3 / 6 multiply-adds instead of n^3 / 2: the inverse's n^3 / 3 + n^3 / 2 + n^3 / 6
= n^3, a quarter less than with the identity taken as a full right-hand side (`slab_solve_cost`'s
`inverse` counts both). Z's column c is X's column p(c), so the result is the transposed view of
X^T's storage, each of Z's columns written whole as a stored row (no transpose step). (A^T Y = I
has the same zeros with no interchanges, but its passes are dot-product shaped: `?gemm` with A^T ran
at 74 against 104 G multiply-adds/s on the cloud box, and saved time only where its work fell by a
quarter.) At n = 8,000 under a 500 MB cap (640-column slabs, as at n = 54,000): 16.6 to 12.4 s,
2.8 to 2.1 GB read; previewed at n = 54,000 with 20.6 GB of room, 73.5 to 62.0 GB read and
2.1e14 to 1.6e14 multiply-adds. `solve` past one slab folds its forward pass
into the factor: it factors [A | B] (`slab_lu_factor`'s `rhs`), so B's columns come out as
L^-1 P B while each slab of L is in memory, and only U's backward pass reads the factor again
(`slab_lu_back`). solve, `det` and `slogdet` read U and the interchanges only, so they skip the
final pass that puts L's rows in LAPACK's order (`want_l` false, `lu_factor_u`). `inv` skips it
too: its solve's forward pass takes L in its slabs' order (`slab_lu_solve`'s `own_order`) and
applies each slab's interchanges to X's rows as it reaches that slab, as the factor's own updates
do. That is a read and a write of F fewer, and `slab_lu_cost(want_l)` leaves the pass out of the cost
(an inverse at n = 54,000 with 20 GB of room: 224 GB predicted before, 121 GB after, with the
next two changes). At n = 30,000
under 4 GB this took solve from 121 to 110 s and its reads from 29.7 to 20.7 GB. Past one slab
nothing reuses the factor: the derived-value cache keeps no factor that large. `cho_solve` with a slabbed Cholesky factor
goes by the same loop (`solve_by_chunks`: no interchanges, L forwards and L^H backwards, both from
L's columns, which it writes out dense first: only the factor's triangle is read).

The slabs are a function of the shape and the dtype only, so a matrix of several slabs is
factored by slabs on every route: in memory the slabs are F's own columns (no copy), past it each
is copied in and the next earlier slab is read on a thread of its own while one is used (the OS
asked for its pages first, used slabs let go past the part that stays). Both make the same BLAS
calls on the same shapes, so the values do not depend on where F lives. A matrix of one slab is
the LU kernel's whole call, with no chunk buffers. The plans name the route (`ram.slab_lu` / `ooc.slab_lu`,
`ram.slab_solve` / `ooc.slab_solve`, `ram.slab_cholesky` / `ooc.slab_cholesky`); past the memory
they need a slab, two quarter-slab chunks of the earlier ones (read and applied a chunk at a time) and
the reader's block (a sixteenth of a slab: about 400 MB in all for 256 MiB slabs) and refuse below that.
Past the memory the slabs go a **group** at a time, as many as the plan's claim holds
(`ooc::slab_group`; the route's want is every slab, and the plan weighs a group's room against the
earlier reads it saves: groups of half the slabs read F once more than 0.86 of a matrix of room
held. A nested plan, as `lu` inside `lu_factor`, claims nothing and gets one slab): the group's slabs are read from A, each
earlier group's chunks are read once and applied to every slab of the group, and the group's own
earlier slabs are used from memory (the Cholesky puts those chunks, whose grid crosses the slabs'
boundaries, into the layout a slab alone reads them in: one chunk buffer more). Each slab still
sees the same calls on the same shapes in the same order, so the group size changes the reads
only, never a value (tests/engine/test_slab_linalg.py's same-bits test at groups of 2, 3 and all).
Reads of the earlier slabs: each group reads every slab before it, about P / (2 G) passes over F
for P slabs in groups of G (P = the factor's size over a slab). The cost counts their exact sum,
with the groups ending at the last slab (the first the smallest), and A's rows in runs of a group's
width, which is what the factor reads; a slab at a time (G = 1) that was P / 2, 24 passes at n = 80,000 with
1 GiB slabs (1.2 TB of the 1.5 TB a Windows solve read in 47 min). The flops per byte read are
about a group's width over 4, so the factorization stays compute-bound on an NVMe drive. In memory at n = 16,000 (two slabs) the slab LU took 11.6 s against 11.2 s for the
recursive kernel on the whole matrix, the Cholesky 7.0 against 6.9 s (runs
20261222T095959Z / 20261222T100026Z, 20261222T095823Z / 20261222T095745Z). At n = 1000 to 4000
(one slab) against the deleted LAPACK-copy routines, interleaved runs (profiles `ab-old` /
`ab-new-slab-rows` of `dense_linalg.py`, three rounds in turns, 20261222T121950Z-122258Z): `cholesky` 20
to 30 % faster from n = 2000, `lu` 9 to 12 % faster at every n (the unpack writes each row across, in
parallel blocks of rows; its first form, 64 x 64 tiles, made `lu` 8 to 14 % slower), `lu_factor` the
same within this VM's noise.
Past the memory on Windows (a 34 GB machine, an engine limit of 15 to 16 GB, the operand and the
factor files on one NVMe drive; `linalg_past_ram.py`, profile `pc-gap-linalg`, a build of PR 447):
`solve` at n = 80,000 (a 51 GB operand) took 2827 s, error 1.8e-15, 1493 GB read (29 passes over
the operand's size); `cholesky` at n = 80,000 took 1284 s, 1.3e-15, 639 GB read (12.5 passes);
`slogdet` at n = 60,000 took 861 s, 451 GB read (15.7 passes) (runs 20261222T201622Z,
20261222T210613Z, 20261222T213020Z). That is about 0.5 GB/s of reads over the whole call, the
factor's 1 GiB slabs read back about P / 2 times. Before PR 447 all three were refused at the start
(bug catalog 638).

The factor's reads past the memory go through the stored-rows source (`io::StoredRows`), every
slab routine alike (the LU's earlier chunks and its fix-up of L, the solves' passes and the folded
right-hand side, the unpack, the Cholesky's earlier chunks): a chunk of the factor's columns is a
piece, and the rows it uses (from its first column down, or down to its last) are the piece's
**window** (`io::Pieces::cols`: columns [j0, j1) of each stored row, a packed row's from its first
stored column). On the explicit route only the windows' runs are read (runs whose sectors touch
as one read, up to four reads of a piece side by side), into the source's two buffers laid out as
the storage (a dense chunk's columns are the routine's leading dimension unchanged; the Cholesky
gathers its packed rows into the layout its updates read). The pages a fault would have read
around the rows a pass skips are not read, and the I/O ledger counts every read (Windows' trace
too). F is written and read back within one call (each group reads every earlier slab), so the
route is chosen per walk, once the bytes it reads are written (the mapping's writes flushed first on
Windows); the fix-up of L reads through the mapping (its runs asked for), since it rewrites the
bytes where it read them (a direct read let the pages go and the write faulted them in again). The
buffers are the routine's declared chunk buffers, drawn from its plan's grant (`Plan::draw_work`).
The solves' zero-pivot check reads the diagonal the same way (each chunk's diagonal block its
window): read through the mapping, every pivot's fault read the pages around it, the factor
whole (0.55 GB of inv's 2.7 GB at n = 8,000 under 500 MB).
The writes are still the slab code's (`write_rows` reporting to the write-behind): `RangeWriter`
writes each piece once, and the fix-up rewrites L's rows.
QR, lstsq, the SVD and the whole-spectrum eigenproblems still need the matrix in memory and refuse
past it.

## Explicit reads

Reading a file through its mapping stops at ~2 GB/s on the development machine's NVMe (Samsung 970 EVO),
whatever the prefetch shape, while the drive delivers ~3.45 GB/s to direct reads of
4 MB with about 20 in flight (`benchmarks/disk_read_probe.py`: 3.47-3.51 GB/s with 20 readers on
one overlapped handle; 32 readers 3.1, 64 readers 2.0). So the kernels that scan large storage
front to back, the bit row pass (`C @ v`, `v @ C`, row and column sums, the Pauli-Jordan
products of `eigvals_arnoldi`), the relation count and the chain-rank walk (`longest_chain`,
`layers`: 256-row blocks on the calling thread, the next block read while the column tasks
push the current one), and save's payload and load's checksum (plain bytes, 64 MB pieces),
read their rows through the stored-rows source's pull form, `io::StoredRows::Cursor`
(`core/StoredRows.hpp`; its reads in `src/core/ReadRoute.cpp`, the route in `core/ReadRoute.hpp`):
each worker walks its range's pieces (whole rows: `io::pieces_by_bytes`, ~4 MB, at least the
kernel's 128-row block) and gets a pointer, into the mapping or into the cursor's own buffer,
and asks for the next piece before computing on the current one (double buffering: every worker
keeps a read in flight). The kernel's loop is the same for every route,
and so are the values (the same bytes either way). The bit row pass spreads the ranges in the
resident part (below) evenly among those read from disk, so their compute overlaps the reads.

The route is chosen once per operand per call, on the calling thread, from the storage alone,
and recorded in the kernel log (`pc.last_io_trace`'s `kernels`): `io.explicit`, or
`io.mapped: <reason>`:

| Route | When |
|---|---|
| `mapped: RAM` (not logged) | RAM storage |
| `mapped: written copy-on-write file` | a loaded file written since it was loaded: its written pages are private memory, not in the file (save or copy it to read it explicitly again) |
| `mapped: explicit reads off` | switched off (`pc._native._set_explicit_reads(0)`, for measurements) |
| `mapped: fits in memory` | the file and the memory reserve fit in the available memory: the mapping reads it from the file cache at memory speed |
| `mapped: no read handle (...)` | a file below 64 MiB when it was mapped (`small when mapped`), a file that fitted when it was mapped and was renamed over since (`renamed since mapped`, Linux, whose descriptor for such a file is opened by name on its first explicit read: one kept per object would reach the process's limit), on a volume with sectors above 4 KiB (`sector size`, Windows), or the handle could not be opened (`reopen failed`) |
| `mapped: small` | below 64 MiB now (the minimum was raised after the file was mapped) |
| `mapped: a window of the file` | the walk's rows are not laid out from the storage's first byte (`A[5:, 7:] @ v`) |
| `mapped: a walk that stays in the mapping` | the walk's style has no explicit path in the table (`io::Style::Mapped`, `Rewritten`). The value reader's own rows (`Reached`) are not logged: it opens that walk beside its others and may never take it |
| `explicit` | otherwise (out of core, Windows and Linux) |

The rule and the reader are the same on both systems; only the lowest call differs. On Windows the
explicit reads are direct (`FILE_FLAG_NO_BUFFERING`), on one handle per file
opened for overlapped I/O when the file is mapped (`ReOpenFile` on the mapping's handle: never by
name, since a save may later rename another file over it). Direct reads cost the CPU nothing
(0.02 CPU-seconds per GB; a cached read of pages in the file cache cost ~1.5, taken from the
kernels' compute) and always run at the disk's speed; requests start on a 4 KiB sector and the
reader returns the piece at its offset in the buffer. They bypass the file cache, so before the
call reads a file through a shared mapping (a fresh result: the sprinkle writes through the
mapping; element writes) the mapping's dirty pages are written to the file
(`FlushViewOfFile`, under the write-behind's lock, retried while another write holds the pages;
any other failure raises). The resident part is read through the mapping (memory speed after the
first pass). At most 24 reads are in flight in the process. A read that fails or comes back short
raises `OSError` naming the file offset, never stale bytes and never a change of route.

On Linux the reads are plain `pread` calls through the page cache, on a duplicate of the mapping's
descriptor for a file that did not fit when it was mapped; for one that did, on a descriptor opened
by name on its first explicit read, kept only if it is still the mapped file (its device and inode,
taken at map time: a save may rename another file over the name). So every file of 64 MiB or more
is read the same way on both systems, whatever fitted when it was mapped (E4 site 28). They are coherent with a shared mapping, so
nothing is flushed first. The reader's prefetch of the next piece is its `pread` on a thread of its
own, straight into the other buffer, while the worker computes (a `posix_fadvise(WILLNEED)` hint
and a `pread` when the piece was asked for left the disk idle while each piece was copied out of
the cache: the 18.4 GB file's checksum 11.1 s, with the read on its own thread 6.9 s).
`O_DIRECT` was measured and lost (P16: synchronous direct reads leave the disk idle while each worker
computes, and the prefetch hint cannot help them). The mapping's own limit on Linux is the page
faults: a pass through it stays near 1.8-2.2 GB/s where `pread` reaches 3.1-3.6 GB/s on the same
file (cloud VM, 4 threads, `benchmarks/disk_read_probe.py`-style reads of 4 MB).

A walk made again (an iterative solver's products: `io::Style::Sweeps`) keeps its first rows in
memory on the explicit route as on the mapped one (`keep_from`, the plan's `keep`): they are the
route's resident part, read through the mapping, so the budget counts their pages as the process's.
On Linux every `pread` past them lets its pages go after the read (`posix_fadvise(DONTNEED)`, as the
mapped route's `let_go` does); kept, the streamed part pushed the kept part out of the page cache at
every pass and each pass read the whole file (`eigvalsh(S, k=4)` of the 8.5 GB packed n = 46,000 on
15 GB with a 10 GiB balloon: 1,027 GB read in 638 s, now 833 GB in 507 s). A walk's buffers are
claimed from the room; its own pages in memory (the kept part, clean, given up first) make up a
short claim when no memory limit is set, so the kept part never sends a later walk to the mapping.

Measured at n = 10^6 (the 62.5 GB causal matrix, 15.8 GB resident; 2026-12-06): a Pauli-Jordan
product (one pass of `eigvals_arnoldi`) 27.3 s mapped -> 14.6 s explicit, row sums 26.8 -> 14.5 s;
the disk at 2.8-3.0 GB/s for the whole pass, the CPU below half. Longest chain and layers
29.5 -> 22.9 s. The drive's temperature limits long runs: the development machine's 970 EVO (no heatsink)
slows itself to ~0.6-0.9 GB/s for minutes after about two minutes at 2.5+ GB/s (its controller
sensor near 100 C), so the top-10 eigenvalues (31 passes, 12 minutes) gained only 766 -> 696-801 s:
throttled 27-44% of the time, at ~2.35 GB/s otherwise. The mapped route's ~1.8 GB/s stayed below
that limit. A cooled drive keeps the full rate.

## Explicit writes

The mirror of explicit reads. A call writes stored data through one object, `io::Stored`
(`core/Stored.hpp`; design: documentation/dev/design/EXPLICIT_IO.md, week-plan shared-writer.md): it
asks where a piece of stored rows goes (`write`), writes it, says it is complete (`done`) and calls
`finish` after its loop; the typed view `rows<T>()` addresses a stored row's columns (a packed row's
padding and the class's structural diagonal set on the way). The route underneath is the sink
(`core/RangeWriter.hpp`), chosen once per call by `choose_write_route` from the storage and from
what the call writes; the loop is the same on every route. A result a call fills in order of its
rows goes through the one band writer on top of it, `io::write_rows<T>(out, row_work, [unit,] fill)`
(same header): bands of at most 4 MiB, at least 4 per thread, filled in parallel, a matrix's rows or
a vector's values. Its callers: the dense LAPACK kernels (`compute/cpu/CpuLinalg.cpp`: eigenvectors,
QR's Q and R, SVD's U and Vh, lstsq's X, computed in buffers of their own) and the gathers
(`math/Gather.cpp`: a dense grid `A[p]`, `A[:, p]`, `A.T[p]`, a dense line or point set, any class's
selected rows read in order, `ravel` and `reshape`). The gathers whose values land in any order (the
planner's pieces: `pieces_into`, `points_pieces`) write a band's rows straight into the writer's
bytes, its points through scratch in chunks of at most the band's claim, through `io::Stored` (the
bound below); a bit result's words keep the mapping. Rows or points in another order than the
result's are **scattered pieces**: the mapped route (stripes would each stay open until spilled),
past the memory with the random-access hint while the call writes (no read-around beside a fault:
it read back the pages the write-behind had paged out). At n = 20,000 (3.2 GB) under a 2 GB limit,
`A[p]` went from 6.0 to 4.7 s, `S[:, p]` of a symmetric file from 9-12 s to 3.4-4.6 s, and `S[p]`,
its rows in random order, from 8.2-10.9 s to 7.0-9.3 s (reads 2.3 to 1.95 GB;
benchmarks/gather_past_ram.py, PR 597). A transpose's rows out of order (`A.T[p]`, p a permutation)
go out in file order in tall bands (at least 64 MB, as tall as the plan grants:
`gather.transposed_bands`), a band's rows taken by position so that 32 of them read one run of each
stored row. In selection order each value was its own page walk (n = 40,000: 920 s on one thread,
150 s on 20, PC); as scattered pieces through the mapping the write-behind flushed them while the
call waited (33 s, 85% of it blocked there, against r2's 17 s). In file order at n = 28,000 under a
2 GB limit (Linux): 8.3-10.6 s, 6.27 GB written for 6.27 GB (r2 14.4 s).

- **Mapped** (RAM storage, a file that stays in memory, a call that writes only part of its result or some
  bytes twice, scattered pieces): the piece is the mapping's own bytes, and `put` reports them
  to the write-behind's dirty-data budget (below), so its budget and counters hold for every family.
- **Explicit**, for a fresh file-backed result past the memory that the call writes whole (a
  destination no operand reads too: `save_npy`'s payload, `out=` into new storage), and for a
  section being saved (`pc.save`'s payload and sections, which fit or not: synced as soon as written
  and not read back, so a mapping's page faults buy nothing; 1.15 GB saved in 0.87 s, 1.3-1.8 s
  mapped or through the old buffered `pwrite`): the pieces
  go into stripes of the file (8 MiB, aligned in the file), each its own buffer; a stripe whose bytes
  have all been put is written in one request by the sink's four writer threads (Windows: a direct,
  write-through `WriteFile` on a handle reopened from the mapping's; POSIX: `pwrite` on a descriptor
  kept from map time for such files only), and its buffer freed. Only whole 4 KiB units go straight to
  the file: the data's partial first and last units go through the mapping, so no page is written
  both ways (a mapped page dirty over direct bytes would overwrite them when written back). Workers
  wait only while 32 complete stripes wait for the writers.
- **Explicit, over a file's values**, for a file past the memory that holds values already and is written
  whole (`A += x`, `A[...] = B`, `out=`): the same stripes, written through the file cache on both systems, as
  the call's readers may hold some of the mapping's pages (`MemoryMapper::write_over_handle`). Through the mapping
  every page was read from the disk before it was written over. A stripe's old bytes go only when all its new ones
  are there, so each element is read before its place is written. Bytes no piece puts keep their values: a stripe
  that leaves early (the bound below, `finish()`) copies its pieces into the mapping. Whether the file stays in memory is its
  plan's record (`Plan::of`), which its reads follow too; a file that fitted in memory when it was made keeps the
  mapping. A call stopped half way leaves part of the
  new values, as it did through the mapping.
- **A write in part into a copy.** A write into a storage another object shares, or into a loaded file whose
  written pages do not fit, needs a copy first. Its values are put into each piece of the copy before the
  piece goes out (`core::CopyEdit`, `copy_into`), so the new file is written once, and a call stopped half way
  leaves the matrix as it was. That needs positions that rise (or fall) with the storage's bytes: a window, steps,
  sorted lists or pairs, a mask of an untransposed matrix. Others (a list in no order, a mask of a transposed matrix), and block
  writes into the packed classes, go into the finished copy through its mapping, and the plan counts both writes.
- **Any order, bounded.** The bytes the sink holds in open stripes are counted against a bound: a
  256 MiB floor, grown by claims of 256 MiB from the memory budget while it has room. A complete
  stripe is queued at once on every system. At the bound the sink makes room instead of growing:
  open stripes no piece is being written into are spilled, written at once as they are through the
  file cache (coherent with the mapping; on Windows the file's own handle, not the direct one), and every
  later piece of a spilled stripe goes into the mapping over those bytes, on the write-behind's
  budget. A producer's order (column blocks, tiles, a shuffle) changes its speed only, never its
  bytes, and nothing fails for it (`tests/test_range_writer.cpp`;
  `explicit_write_spilled_stripes`, `explicit_write_held_peak`). Where the budget does not grant the
  bound whole, the queue of complete stripes shrinks with its own claim. Where it has less than a stripe per
  worker and two more, nothing is queued: a complete stripe is on the disk before its worker goes on, and a
  copy (`copy_into`) fills one stripe at a time and takes it out of its own grant.
- **Builders that read their own rows back** (the closure and transitive percolation: each row,
  from the last up, ORs rows above it) open the sink with `read_back`: `RangeWriter::read` (and
  `io::Bits::row`) copies a range from its stripe while the sink holds it (open, or complete and
  not yet written), else from the mapping, and such a sink writes its stripes through the file
  cache (Windows: the file's own handle, as a spill), so the mapping sees them. Through the
  mapping, the rows written from the last up made NTFS zero fill the whole file below the first
  (4.95 GB written for a 2.50 GB causal matrix).
- **Windows: sparse from the explicit pick on.** Backing files are plain: `SetEndOfFile` reserves
  their clusters, so the open's room check (and the next file's) counts them. But NTFS keeps a
  plain file's valid data at its first bytes and writes zeros over the whole gap below the first
  write past them, synchronously (PC: one 4 KiB write at the end of a fresh 4 GiB file 1.7-3.7 s;
  16 GB shuffled 0.51 GB/s and 2.00x written). So when the explicit route is picked (a fresh file
  written whole, nothing written yet) `take_write_handle` marks the file sparse (`FSCTL_SET_SPARSE`:
  0.00 s for that write; 0.82 GB/s and 1.00x shuffled). Marking keeps the reservation until the
  first write past the valid data, which gives back the clusters not written (probe H): from then
  on, another writer filling the disk makes one of the sink's writes fail, an `OSError`, and the
  result is dropped. A write through the mapping into a hole of a sparse file on a full disk is no
  error but an access violation that ends the process (0xC0000006, probe G), so no byte of such a
  file goes through the mapping over a unit not written first: `take_write_handle` allocates the
  data's partial first and last units (one cached `WriteFile` of their bytes each), a spilled
  stripe is written before its later pieces go into the mapping, and `finish()` writes every stripe
  no piece reached. Every other writer (the mapped route) keeps the plain, reserved file and pays
  the zero fill until it moves onto the sink.

The reason: on Windows a result written through its mapping past the memory ran at about half the
disk's speed with up to one extra pass of reading, inside PyCauset and outside it (40 GB into a
mapped file 0.53-0.73 GB/s, 15-40 GB read back), while an unbuffered, write-through `WriteFile` wrote
the same bytes at 1.38 GB/s and read nothing (BUG_CATALOG.md on PR 258). A fresh result is "fresh" from
its creation until its one call takes the write handle, any other write route is chosen for it, it is
a destination that an operand reads or a write passes the write gate: a byte is never written twice on
the explicit route (a stripe asked for after it was written is a `logic_error`). The route is logged
as `io.write.explicit`, `io.write.explicit, over the file's values` or `io.write.mapped: <reason>`; `_set_explicit_writes(0 | 1 | 2)` switches it
off, to the automatic rule (the default) or on for every fresh file (tests), and
`_explicit_write_bytes()` counts the bytes written directly.

A producer with no operand that writes a storage whole (`full`, `ones`, `fill` of a whole dense or
bit storage, so a vector's too) goes through the same object: `io::write_whole(m, align, body)`
(`core/Stored.hpp`) hands out the stored bytes in chunks taken in order by the pool's workers,
`body` writes each, and every byte is put once; `io::fill_whole` is its form for one value,
`io::write_elements` for a value per stored element (a diagonal result). Its
chunks depend on the storage's size only. A bit matrix's padding words past its last column are
written as zeros in the same chunk, never in a second loop over the rows (that loop read a 10.5 GB
result back past the memory).

## Keeping the machine responsive: write-behind

Pages a kernel writes into a mapped result stay in the process until the OS evicts them, and
evicting a written page means writing it to disk first. A kernel writing faster than that
fills the free memory, and then every program waits for the disk: `C @ C` at n = 200,000 (a
77 GB result on a 32 GB Windows machine) froze the machine for minutes. Measured at n = 140,000
(a 39 GB result): the available memory fell at the write rate, ~170 MB/s, from 26.7 GB to the
1.2 GB floor in 163 s, with the process's private memory flat at 0.8 GB.

`core/WriteBehind.hpp` keeps the machine usable (documentation/dev/design/MEMORY_SAFETY.md). Its inputs are
`MemoryGovernor::read_pressure()` (none / rising / high, from the OS's own signals: on Linux PSI's
`some` and `full` stall shares, smoothed over about a second, from the cgroup's `memory.pressure`
where there is one, MemAvailable, Dirty + Writeback; on Windows the low-memory resource
notification, the available memory and the modified page list; on both, the memory reserve as a
floor: high below it, rising below twice it) and PyCauset's own share (private memory, the bytes
its writers reported, the resident parts). A background thread reads it every 200-500 ms and:

- runs a **pass** (write every registered mapping's dirty pages to disk, slice by slice, and
  release them from the process) while the part of the mapped files not yet in memory could fill
  the memory left above the reserve (the resident part is already outside the available figure,
  on every system: MemoryGovernor), while memory is rising or high, and whenever the writers reported half their budget;
  under pressure on Linux the 256 MB slices of a mapping that were written since their last pass also
  leave the page cache (`MADV_PAGEOUT`), so other programs find free memory instead of waiting for
  reclaim. A slice with nothing written since stays there, whatever is written beside it: its pages are clean, and the kernel takes them back by itself.
  Paged out too, a file that a call reads again and again came back from the disk after every pass,
  and the stalls of those reads kept the level up after its cause was gone (`eigvals_arnoldi` of a
  72 MB file: 9 s, not done in 55 s). Before a plan refuses a call for memory, the clean ones
  leave too (`write_behind_give_back`: once, with no call reading them);
- keeps the **dirty-data budget**: writers report their bytes (`write_behind_account`, in steps per
  thread of a quarter of the budget shared by the threads, 1-32 MB; the sprinkle reports each row) and wait past the budget, about two seconds
  of the passes' measured write speed (at least 256 MB, at most 1/16 of the RAM, 64 MB at high
  pressure). The matrix products into a file (the RAM route's panels, the tiled GEMM's) report
  each panel of the result they finish;
- **pauses** kernels between chunks (ParallelFor), and every other long loop at its progress
  tick (`core::LoopProgress`: the product panels, the tiled GEMM, save), while the level is high and PyCauset grew in the
  last interval (64 MB of private memory or reported bytes, or the machine's unwritten data while
  it holds writable files), and only while the pause can give something back: unwritten data (its
  writers' reported bytes, or the machine's growing) or a resident part. Private memory growing with
  nothing unwritten and nothing kept does not pause: past the memory a scan keeps the Linux level
  high by itself (PSI counts the page cache it streams through being reclaimed), and each band of a
  call writing through the explicit sink stood still for a second (A + A.T of a 16 GB file under a
  10 GiB balloon: 31.0 s, 17.3 s without). The pause ends when the level falls, or two seconds after PyCauset gave
  back all it can (nothing unwritten reported, no resident part): the shortage is then another
  program's, and PyCauset goes on at the minimal budget, pausing again when it grows. No time
  limit otherwise (the earlier five-second cap let a run with an 8 GiB reserve write until the
  machine had 2 GB left). Ctrl-C ends a pause (the calling thread polls it every 200 ms).

The release on Linux is `madvise(MADV_DONTNEED)` on the shared mapping after `msync` (only an
unmapping there: the pages are in the file and the page cache). It used `posix_madvise`, whose
`POSIX_MADV_DONTNEED` glibc ignores: a sprinkle into a 24 GB file on a 16 GB VM kept 12.6 GB of
mapped pages in the process, programs waited for memory up to 12% of the time and a 32 MB
allocation elsewhere took up to 1.5 s; with the release and the budget, 0.24 GB, 1.5% and 0.19 s,
and the sprinkle and the scan were faster (147 -> 114 s, 36 -> 18 s). An opened file's mapping
(copy-on-write) is never discarded; its pages are only marked first to reclaim (`MADV_COLD`).
Values never depend on any of it. The proof is `tests/scale/test_memory_safety.py`
(PYCAUSET_LONG=1): a file of 1.5x the memory, a 40% balloon process, a cgroup limit.

Reading fills the memory the same way: pages read through a mapping stay in the process until
something releases them. The passes therefore release read pages too, and cover opened files
(copy-on-write mappings: nothing to write, their untouched pages go back to the file cache).
Every file mapping registers once, on both systems: a shared one as writable, an opened file's
copy-on-write one to be released only (Linux registered shared ones only; Windows registered an
opened file twice once it was written, its read-only view and the copy-on-write one beside it).
Before that, scans of an opened 62.5 GB causal matrix on the 32 GB machine took the available
memory to 0.1 GB and 42-71 s each; with the release 36 s, at least 19 GB available.

## The resident part

A cyclic scan of a file larger than RAM (an eigensolver's matrix-vector products) finds
nothing of the previous pass in memory: when it starts again the file cache holds the end of
the file. Each file mapping therefore keeps its first bytes out of the release, as many as fit
in three quarters of the memory available above twice the reserve when it is mapped (less
what earlier mappings were given). Every pass then reads that part from memory and only the
rest from disk: 15.8 of the 62.5 GB on the 32 GB machine, 26 s a pass instead of 36. The parts
give way to the rest of the machine: none is given while the pressure is rising, they are halved
at every reading while it is rising and released whole while it is high, and grow back a slice
(256 MB) at a time once it is none and the available memory is above three times the reserve. The pages are not locked, so no
privilege or locked-memory limit is involved: where the system takes them anyway, the scan
reads them from disk again. On Linux the kernel's page cache decides what stays (clean file
pages are reclaimed without help), so the release and the resident part are Windows behaviour;
`mlock` would need a raised `RLIMIT_MEMLOCK` (64 KiB to 8 MiB by default) and is not used.
Values never depend on any of it.

## Ctrl-C and progress

`core/LongRun.hpp`. **Operations.** A call from Python is named on its thread
(`core::OperationName`: the Python layer wraps every public function, causal-set method and heavy
matrix method between `_native._operation_enter(name)` and `_operation_exit()`, `operation_names.py`; the bindings name the
operators, the export and lazy computations). **Watched calls.** The bindings' one adapter,
`without_gil` (and `watched`, its form for a whole binding), runs an engine call of 2^18 operand elements or
more through `core::run_watched`: the work on the calling thread, which watches it; only a
blocking step of 0.5 s or more (`cpu::blocking`) runs on a thread of its own.
Every 100 ms the watcher asks the registered poll function (Python's signals) for Ctrl-C; on one
it raises the operation's stop flag and shows a notice. **The promise.** A call says it is stopping
within 1 s of Ctrl-C and has stopped within 5 s. **Checks.** One function, `core::check_interrupt`, throws
`pycauset::interrupted` on any thread: the calling thread asks Python (at most every 100 ms), a pool
worker reads its loop's flag, raised when the calling thread or any chunk threw. It is called on every
path of the pool, also for a few items, on one thread and inside a worker (pieces grow while they are
short, so items of very different cost stay interruptible), in every walk over stored rows (between pieces,
or once per 4 MiB where a cursor hands out small ones),
and inside one item that can last (a path-count row, the blocks of an interval count). Steps outside both
(the LU's recursion, the panels of large ?gemm / ?trsm / ?trmm calls) call it between them. ParallelFor's
calling thread keeps checking while it waits for the workers. A stopped call that writes into an existing
matrix (`out=A`) leaves it part new, part old: undoing it would take a second copy. One LAPACK routine (?syevd / ?heevd,
?geev, ?gesdd, ?geqrf / ?orgqr, ?gelsd, ?potrf) runs to its end; the notice says so, with its
estimated time left. (`compute_k`'s one ?trtri, n <= 16,384, also runs to its end; it declares
no estimate, so the notice is the plain one.) **Progress.** Loops report
their share of items done to the operation (ParallelFor, panels); a blocking BLAS / LAPACK call
declares its estimate (`core::begin_blocking_step`, from `cpu::estimate_seconds`: the call's work
over the machine's matrix-product rate times a factor per kind, learned from each call). From 5 s
on the watcher draws the line twice a second (name, bar, share, time spent, time left; the
bindings' printer, `pycauset.set_progress`) and erases it at the end. The time left is
`core::TimeLeft` (TimeLeft.hpp), one estimator for every loop, step and owned progress: the rate
over the last half of the run (not the average since the start), a slowing rate extrapolated
(f ~ t^p over that window), a stall shown as a growing figure, and the figure smoothed (a
lower figure taken at once); its history restarts with each loop, step or phase. An iterative
solver reports in units of work (`core::report_work`): the block solver its block products done
and forecast (those done plus those its residuals' recent trend says are left), so the time left
is the products' steady rate over the products left; `core::expect_progress` makes the line say
"estimating time left..." until its first report. Calls outside a watched
operation (below the size threshold, C++-only use) keep the direct path: the loop's own thread
polls and reports. A blocking step of a second or more outside one starts one
(`cpu::blocking`).

## Hints

The block-matrix layer prefetches leaves and drops intermediate products (leaves stay resident). On the mapped route a
stored-rows cursor asks for read-ahead of the bytes to come (`core::read_ahead`, 64 MB, renewed when
half are read): the bit row pass, the relation count, the chain-rank walk, save and load's checksum.

## Observing it

With `pc.set_io_trace(True)` (off by default), `pc.last_io_trace(op)` lists each operand's storage (`"memory"`, `"file"`, `"temp"`) and the
kernels that ran. To exercise the out-of-core placement in tests, a huge safety margin makes
the governor see no free RAM (`tests/engine/test_out_of_core.py`).
