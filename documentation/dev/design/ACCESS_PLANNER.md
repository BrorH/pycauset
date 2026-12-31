# The read gate and the access planner (design, 2026-12-21)

Status: §2 built (the gate, PR 311); §3 built in part (`Layout` for dense, packed and bit storage,
`plan` / `read` over dense, the symmetric family and byte triangles, `bands`, in
`include/pycauset/math/Access.hpp`); §4 steps 1-3 and step 4 part 1 built (the "As built"
sections below), step 5 the plan for the rest of the week. Decision of record:
Bror, 2026-12-21 09:24 UTC: pause the memory/disk bug hunt and build these two pieces. Review that led
to it: the project's `handoff/access-planner-review.md`.

## 1. Why

About 25 of the bug catalog's entries since 2026-12-19 (470, 494, 527, 554, 555, 561, 564-566,
569-573, 581, 583, 586, 588, 589, 591, 593, 596, 598, 601, 602), nearly every freeze, have one
cause: **a kernel asks for logical row i of a storage whose logical rows are not its stored
rows** (a transposed dense matrix, the lower half of a packed symmetric / triangular kind, a
mirrored bit matrix), and reads a value or a short run from every stored row's page for each line.
In RAM that is only slower; past the memory each line faults the whole file again (4-48 passes,
hundreds of GB read). The rule ("read packed and transposed storage in stored order") is right, and
it has been applied about seven times, once per family: `mirrored_totals` (StreamFamily.hpp),
`Reader::block_symmetric` (Values.hpp), `reads_by_tiles` / `read_tile` (ViewRead.hpp, Gather.cpp),
`mirror_tile` / `straight_tile` (ooc/MirrorTiles.hpp), `mirror_lower` (TiledGemm.hpp), the
packed matvec / solve row readers (CpuMatvecPacked.cpp, MatVec.cpp, CpuSolver.cpp). Packed row
offsets are computed in about 25 files. Each fix closed one family x structure x view, and the
next hunt round found the next one. Two pieces close the class instead:

1. **A gate** that measures every cell's reads exhaustively, in RAM, in seconds: the class is
   closed when the gate's table is empty, not when a hunt round finds nothing.
2. **One access planner**: the only code that knows how a storage is laid out; every family asks it
   for a region and gets stored-order pieces. A new family or structure cannot re-derive the order.

## 2. The read gate (built)

`core/ReadGate.hpp` (Linux and Windows): `start(regions, window, cap)` takes every page of the operands'
storage away (`mprotect(PROT_NONE)`); a SIGSEGV on one of them gives that page back and counts a
read; only `window` pages are given back at a time, the oldest taken away again (first in, first
out: a page cache under pressure). So a stored-order pass reads each page about once, and a walk
across the stored order reads the same pages again for every line, as past the memory. Writes to a
gated page count the same (an in-place operator). The handler chains to the previous one
(faulthandler) for any other address. `cap` (16 reads) stops the counting and gives every page
back, so a failing cell finishes at RAM speed.

`tests/atlas/reads.py` runs it over every O(n^2) operation x structure x view (plain, T,
scaled_float, conj) of the atlas, for one dtype per element size and route (bool, int8, float16,
int32, float32, int64, float64, complex128), on operands of 2-16 MB (n = 4,096 for bits and
bytes ... 1,024 for 16 bytes) with a window of 1/8 of their pages (at least 256). The window is
smaller than one line across the stored order (a page or more of each of 1,024-4,096 stored rows),
so such a walk fails; a mirror tile band (512-element runs of every stored row, 1-2 pages each)
does not fit it either at these sizes, so a band's neighbour reads the shared page again: tiled
routes read about 2x here where they read about 1.1x at 17 GB (A.T.copy(), the bug catalog), and are listed
as `twice` (1.5-2.5 reads), not failed. `reads` = pages read / pages stored; a cell passes at
<= 1.5 (the scorecard's rule), fails above 2.5, or meets its `KNOWN` budget with a written reason.
Output: `documentation/dev/atlas/READS.md` (failing cells grouped by structure x view) and
`reads.json`.

What it does not see: the OS's read-around (a fault past the memory reads 128 KB: catalog 551's
32x for columns; asked-for runs, `read_soon_runs`, are the remedy and are not modelled), writes
of the result (the write sink's own rule), and O(n^3) linear algebra (copies into LAPACK are one
read; products past the memory are the tiled GEMM's, MEMORY_PLAN.md §3.4). Windows: no gate
(storage order is the same code on both systems; the Windows write-behind is out of scope here).

## 3. The access planner (to build)

One header pair, `include/pycauset/math/Access.hpp` / `src/math/Access.cpp`, with two parts.

**Layout** (the only place that computes stored offsets): built once per operand from its class,
`access::Layout L(const MatrixBase&)`: the stored kind (dense rows, packed upper rows, bit rows,
packed bit rows, diagonal), element size, base pointer, `stored_row(r) -> {ptr, first, last}`
(the stored columns of row r and where they are), the view's transposition, mirror (same,
negated, conjugated, negated conjugate) and window offset. The view rule's values stay
ViewValue.hpp's (`values::logical_span`); the layout says only where the stored values are.

**Plan** (`access::for_each_piece(L, region, want, f)`): given a logical region
`[i0, i1) x [j0, j1)` (or row / column lists, sorted by the planner, for gathers) and what the
consumer needs (`Rows`: whole logical rows in order, a band at a time; `Any`: pieces in any order
with their logical positions), it walks the stored rows that hold the region in stored order and
calls `f(piece)` with one of:
- a **stored run**: logical row i, columns `[j0, j1)` contiguous in storage (dense, a packed row's
  stored half);
- a **mirror tile**: logical `[i0, i1) x [j0, j1)` gathered from stored rows `[j0, j1)` (the
  transposed or mirrored half), the mirror's value rule applied by the caller's span function;
- a **stored band** for products and solves: stored rows `[r0, r1)` as one block with its stride
  (packed: per-row pointers), which the product uses as rows or, transposed, as columns.
Tiles are 512 (kMirrorTile) a side; a band of `Rows` holds its tiles until its rows are complete
(the band rule the gate checks). Each piece's runs are asked for (`read_soon_runs`) before
it is handed over, for files.

**Side measurements.** The walk carries optional accumulators over the stored values it hands out
(integer range, inf / nan, diagonal finiteness, a checksum, the variance's sums), so a measurement
the op needs is taken on its own read, never by a pass before it (catalog 501, 533, 557, 558, 562,
578, 587, 596, 597; PR 256's integer ranges are the first such accumulator). A mirror tile reads each
stored value once for both of its logical positions (589, 599: today twice).

Values never depend on the plan: pieces cover the region exactly once, and a reduction's split
points are the family's own (MEMORY_PLAN.md §3.4's rules).

## 4. Migration (each PR deletes what it replaces and reports its net line delta)

Order: the gate's failing cells, largest group first. Planned:
1. Layout + `Any` pieces; the zip / map families' `square` route (Values.hpp's `block_symmetric`,
   MirrorTiles.hpp's two tile functions) on it.
2. `Rows` bands; the reduce family's `mirrored_lines` and `line_mirror` on it.
3. Gathers: `reads_by_tiles` / `read_tile` and Gather.cpp's sorted-chunk order.
4. Products and solves: the packed matvec row readers (int, half, bool), the stored panels for
   transposed operands, the packed substitution; `mirror_lower` writes through the layout.
5. The remaining files that compute packed offsets (bindings' element access, conversions,
   order-layer readers) call `Layout::stored_row`; a check in `tools/` counts packed offset
   arithmetic outside Access.cpp, baseline only going down.

Done when READS.md is empty except for documented budgets, and the families above are gone.

### As built: step 1 (2026-12-21)

`Layout` (dense rows, a window's too, or the symmetric family's packed upper rows) and
`plan(L, region)`: pieces of whole stored rows in stored order, a row's direct run (handed over in
place) before the mirror piece over the same rows; mirror pieces of stored rows outside the
region's own rows are 128 stored rows wide, gathered 8 at a time in sub-bands of about 256 KB.
Where 128 dense rows are less than 32 KB (a transposed n x 4), a piece is 32 KB of whole rows instead: with one to four
values a row, a piece's own cost was up to 30 times its values'. A transposed matrix of one row or one column is read as
the plain matrix its storage is (`values::as_stored_line`), so no piece is planned for it. `ask_piece` asks for rows less
than a page apart as one range.
`bands`: a band's mirror runs are 32 KB of each stored row (8 pages), at least 512 rows, the
band's result under 256 MB. `values::Reader::block` (the zip family's square tiles, the symmetry
check, then gathers' `read_tile`: step 3 replaced it) and the map family's dense-result route read through it; Values.hpp's
`block_typed` / `block_symmetric` / `mirrored_part` and `ooc/MirrorTiles.hpp` are deleted. The
mirror's value rule stays `SymmetricMatrix::mirror_as`, the view's ViewValue.hpp's.

Found on the way: the antisymmetric group's cause was not antisymmetric. Every mirrored kind into
a dense result took the 512-tile route and read its storage 2.9-8.7 times through the gate (two
passes over the off-diagonal part, times the first and last pages that 1-8 KB runs share with the
next band); symmetric looked fine only because `S + 1` stays symmetric (`fliplr(S)` read 3.9).
Interleaving each band's direct rows with the mirror piece over them reads it once (1.00).

### As built: step 4, part 1 (2026-12-21): products and solves

The layout now covers every packed byte storage: `access::packed_layout(m, elem, base, bytes,
transposed)` takes any `TriangularMatrixBase` (a triangle with or without its diagonal: `skip`, so
stored row r holds columns `[r + skip, n)`; the symmetric family; bit rows with `elem` 0), and
`layout_of(TriangularMatrix<T>)` joins the dense and symmetric ones. `Layout::first(r)`,
`offset(r)` (stored row r's byte offset, `offset(stored_rows())` the storage's size: the panels'
boundaries), `stored_row(r)` and `rebased(p, r0)` (rows made into scratch, a pending element-wise
result's) are the only offset arithmetic a product or solve uses. (`plan()` / `read()` took dense
and symmetric-family layouts here; step 3 added byte triangles.)

On it: the packed product (`CpuMatvecPacked.cpp` `packed_t`: every packed class, integers, half
precision and bool bytes converted as their rows are read), the packed substitution
(`packed_solve_t`, now given a `Layout`) and the bool symmetric product's rows
(`MatVec.cpp` `bool_symmetric_counts`). Their own offset lambdas over `get_row_offset` are gone.
Panels stay `ooc/Panels.hpp`'s (`panel_starts` over `Layout::offset`), walked by `io::StoredRows`.

Transposed operands are read in stored panels in one round of the pool: each worker takes its
share of the output blocks through every panel in order, so the workers go down the stored rows
together and each panel's pages are read once (a round of the pool per panel, a barrier each, cost
1.4-2x the time in RAM; 16 MB panels walked by each block read RAM storage 16 times through the
gate's window):
- float16 dense `A.T @ x`, `x @ A` (`CpuMatvecHalf.cpp`): 256 KB panels read in
  place; a copied panel (a file's, a rounded view's values) stays 16 MB, copied across the pool.
  Read gate 16 -> 1.0; RAM 2.5-4x faster from n = 2,896 (0.37 vs 1.46 ms; n = 8,192 2.5 vs
  7.5 ms), the same at n = 1,024.
- bit matrices `A.T @ x` with a bool x (`order/families/Counts.cpp` `count_product`): bands of
  256 KB of selected rows (at least 64, a multiple of 8 for the adder tree). Read gate 8 -> 1.0
  (`x @ B` 2.2: the workers drift apart over 4,096 rows of 512 bytes); RAM the same to 1.3x
  faster (n = 32,768: 8.2 vs 10.8 ms).

A structured view whose values are rounded products (a scaled half or single view: `(2.5 * S) @ v`)
is made in its own class first, one pass in stored order, by the products' existing "values
first, class kept" rule (`MatVec.cpp`, matrix_vector_multiply and vector_matrix_multiply), which now
takes rounded views besides out-of-range factors, without the range test's scan; it was scanned,
then written out dense (3-16 reads -> 1.0; RAM 2-2.4x faster: `(2.5 * S) @ v` n = 2,896 17-21 vs
37-41 ms).

Gate, matvec and vecmat (550 cells): 18 over 2.5 reads -> 6. Left: `C + C^T` closures with a
bool vector (2.8-3.0: two bit passes, `C x` and `C^T x`, plus the closure's integer range), and
dense float64 `x @ (s A)` (3.0: OpenBLAS's transposed ?gemv reads a 64 MB panel twice through the
window, and the stored magnitudes are measured on the panel after it).

`tools/check_dispatch.py` counts `get_row_offset` / `row_offsets_data` outside the planner and
the classes that own the table (`packed_offsets`, baseline 61, only going down): step 5 moves
those files onto `Layout`.

For whoever adds a product or a solve: read a packed operand through `access::Layout`
(`stored_row`, `offset`, `at`), never the class's offset table; take its rows by
`io::StoredRows` over the `Layout`; read a transposed operand's stored rows a panel at a
time, the workers each with their output blocks through every panel in order (one round of the
pool, not one per panel); measure what the product
needs (magnitudes, integer range) on the product's own read; and run
`python -m tests.atlas.reads matvec vecmat` before and after.

### As built: step 5, part 1 (2026-12-21): offsets through the layout

`Layout::writable_row(r)` (a result's or scratch's rows the caller writes) and
`layout_of(TriangularMatrix<bool>)` (bit rows) joined the layout. The packed products and
solves that still asked the offset table now take their rows from a `Layout`: the triangular
product (`CpuMatmul.cpp`: the ?gemm unpack and pack-back, the row kernel, the integer bound and
the bit path counts), `compute_k` (`CpuSolver.cpp`), Cholesky's packing (`CpuLinalg.cpp`), the
real antisymmetric copy (`Decompositions.cpp`), the bit triangle written from dense bits
(`Conversions.cpp`), `natural_labelling`'s matrix (`CausalMatrix.cpp`), the reduce family's
made rows (`ReduceFamily.hpp`), and the bindings' bit triangle export and order words.
`tools/check_dispatch.py`'s `packed_offsets`: 61 -> 39. Left: Gather.cpp (step 3's), MapFamily,
Values.hpp, ViewReadKernels, RawRows, Elementwise's made rows, BitClosureMatrix and the order
layer's BitRows (its own table of the same offsets).

### As built: step 5, part 2 (2026-12-21): every packed row but Gather.cpp's

The rest of the engine reads and writes packed rows through a `Layout`: the map family's result
rows (`MapFamily.hpp` `out_row` / `out_bits`: `writable_row`), the diagonal reads
(`ViewReadKernels.hpp` `diagonal_at`: `at` for byte rows, `stored_row` for bit rows), the raw
rows of triangles, the symmetric family and the bit views (`RawRows.hpp`), the value reader's
bit runs and packed row spans (`Values.hpp`), the element-wise operands converted from another
element size (`Elementwise.cpp` `make_rows`: `packed_layout(...).offset` and `rebased`), the bit
views' packed forms (`BitClosureMatrix.hpp`), and the order layer's closure and restriction
outputs and its stored bits.

The order layer's producers (`Edges.cpp`, `EmbeddedPoints.cpp`) no longer compute their own copy
of the bit triangle's offsets: `Relation::strict_triangle(n)` takes the table from
`triangular_layout(n, false, 1, 64)` (TriangularMatrix.hpp), the one formula every triangle's
`init_layout` uses. A relation's rows are then a causal matrix's rows by construction, so the
three checks that compared the two tables row by row (`materialise`, `relation_matrix`,
`moved_matrix`) are gone. `packed_offsets`: 39 -> 9, all in `Gather.cpp` (step 3's lane).

A new kernel that reads or writes packed rows takes them from `access::layout_of(m)` (or
`packed_layout(m, elem, nullptr, bytes, false)` for a pending operand, whose data would be
computed by asking for it): `at(r, c)`, `stored_row(r)`, `writable_row(r)`, `first(r)`,
`offset(r)`. Never the class's `get_row_offset` / `row_offsets_data`, and never a table of its
own: `tools/check_dispatch.py` fails above the baseline.

### Known budgets (2026-12-21): products

The matvec / vecmat gate (550 cells, one thread, the full run): 7 cells over 2.5 reads, all of bit
storage, each a budget in `tests/atlas/reads.py` `KNOWN` instead of a kernel of its own:

| Cells | Reads | Why |
| --- | --- | --- |
| `C + C^T` (int) @ bool vector, matvec and vecmat, plain and T | 5.8 | The closure's extremes (the product's dtype), then `C x` and `C^T x` by popcounts: two bit passes. The one-pass `order::closure_product` sums doubles and is several times slower in RAM (0.9 ms at n = 4,096 now). |
| `x @ (s T)` of bits: causal, triangular, strict triangular | 4.8 (2.8 alone) | The exact product's lanes of a float `x` scattered over T's rows (`order::product`, transposed). |

The handoff's dense float64 `x @ (s A)` (3.0) no longer reads past 2.5 in this run.


`packed_layout()` sets `zeros` for every triangle (`Structure::TRIANGULAR`: byte and bit
triangles alike, whoever builds the layout), so no triangle is read as the folded symmetric family
(its unstored half as a mirror instead of zeros). `tests/test_access_layout.cpp` checks every
packed layout's elements against the classes' `get()` and fails without that rule.

### Known budgets: the crossed pair and a generic norm order (2026-12-22)

From PR 357 (`kron`, `norm(axis=)`, `tensordot`), measured against r2's snapshot. These are budgets
by rule in `tests/atlas/reads.py` `RULES`, not kernels of their own:

| Cells | Reads | Why |
| --- | --- | --- |
| `tensordot_crossed` (`sum(x * y.T)`): dense, triangular, strict triangular, causal; plain, T, scaled (53 cells) | 3.2-16 | The zip family's crossed pair, where one operand is read across its stored order. `x * y.T` on its own reads the same (5.0 for float32 dense), so this belongs to the zip's square route and not to tensordot. The fix is that route's band of pieces covering both operands. |
| `norm(x, p, axis)` of a generic p (`norm3_axis*`): bool of every structure, the 1-4 byte dense dtypes (23 cells) | 7-16 | `AbsPower`'s term is `pow(|x|, p)`, and the family's `Lane` interface is static (`lanes(z, x, len)` takes no parameter), so these columns are read by the transposed tiles. p = 1, ±inf and 2 have lanes and pass. A lane carrying its accumulator's parameters would remove the rule. |

### As built: step 3 (2026-12-21)

Every caller that read a matrix whose rows are not its stored rows by 512-square tiles now reads it
in the planner's pieces, a band of `bands` rows at a time. The 512-square tiles were the
common cause of the remaining gather, comparison and `where` cells: a tile's mirror runs are 512
values of each stored row (512 bytes of int8, 2 KB of float32), so the next band's tiles read
the same pages again (3-8 reads through the gate, 16 and more where whole rows were read).

- **Gathers** (`flip`, `ravel`, `reshape`, `S[p]`, `S[:, p]`; Gather.cpp's `rows_into`): selected
  rows sorted into bands, columns into spans, each band x span read by
  `read_pieces` / `for_each_piece_row` (ViewRead.hpp: the planner's pieces of a region, in
  parallel, each logical element once), its values scattered to their places. `read_tile` and
  `tile_chunks` are deleted.
- **Index results** (`nonzero`, `argwhere`, `flatnonzero`, `where(x)`; MaskBits'
  `nonzero_words`): a band's `!= 0` bits from the pieces, the words two pieces share OR-ed.
- **Mask selection** (`A[mask]`; `points_pieces`): many points (at least 1/64 of the matrix)
  sorted by row and column, read band by band; fewer points are still read one by one.
- **Bool gathers** (2026-12-23): a bool result is the same walk (`walk_pieces`, shared with
  `pieces_into`), its bits put through one `BitSink` (a matrix, a vector or a reshape: any place,
  OR-ed in atomically) instead of a row reader of int64 a row at a time. A bool symmetric matrix
  (a byte an element: Values.hpp's tiles, PR 622) is read by the pieces; the hand-written byte
  tiles and element reads of the bool symmetric words are deleted. A transposed bit matrix or
  triangle has no byte pieces: its runs of rows and columns, either way, go through the 64 x 64
  bit block transposes (`stored_bit_words`), flat results and flips included, and its masks
  gather a band of rows as a matrix first (`bit_band_rows`). Read gate: flatten / ravel /
  reshape / flip / fliplr / mask of these, 10-16+ reads to about 1 (37 cells). Left: `C + C.T`
  (an int8 closure of bits, whose lower half reads C's bits down its columns: no pieces) and the
  masks of plain bits (3 reads: the mask's positions are counted, then filled, then gathered). Row
  gathers and points share one band walk (`row_bands`: bands of `bands`' rows, a gap rule, each
  row's entries); only the scatter differs (a grid of rows x columns, or points).
- **The once-through loop's square route** (comparisons, `where`, every binary or n-ary op with a
  transposed or mirrored operand): `access::piece_tasks` / `by_pieces` (StreamFamily.hpp) list every band's
  pieces of the first such operand's layout in stored order; each piece's box is read from every
  operand by `Reader::block` and computed row by row. A packed mirror piece's box starts at its
  first stored row (from the band's first row it read every other piece's direct runs again: eq
  of two antisymmetric int8 matrices 16 reads). A bool result stored as bits is computed into a
  band of bytes and packed once the band is read (pieces share words at their edges). The
  512-square `Tiling` and `stored_in` are deleted.
- **Triangles**: `Layout::zeros` (a byte triangle, from the step 4 lane's `layout_of`): `plan()`
  takes it as a dense storage of its transposition and `read()` hands its structural zeros over
  (null direct runs, zeros in a mirror piece's scratch; Values.hpp writes the structural zero,
  +0 whatever the view). A triangle's transpose under a dense result is read by the planner
  (`Reader::tiles`) like a transposed dense matrix.
- **Integer add / subtract** of packed kinds: their extremes are measured on the operation's own
  read (`measured(..., packed = true)`), not by a scan first. `MeasuredReads` asks the layout,
  not the structure: a storage counts as read once its readers handed out `Layout::stored()`
  values, its logical extremes are theirs with the zeros a triangle's layout does not store
  (`Layout::zeros`) and their mirror by the class's rule (`Reader::mirror`, SymmetricMatrix's
  `mirror_as`; the same `mirror_run` the pieces apply).
  The gate now keeps value ranges as by default (`timing.keep_ranges`): it had measured every
  integer operation with ranges off, a scan per operand that real use does once.
- **Axis-0 reductions of a file** (`max(A, axis=0)`, every accumulator without lanes;
  `each_column`): one panel of whole rows per part. Page-wide panels still shared the pages at
  their edges: `max(A, axis=0)` of a 51 GB float32 file on Windows read 124-202 GB.

### As built: reductions' column lanes (2026-12-22)

- **Extremes and counts take lanes** (`RealExt`, `Count`; ReduceAccumulators.hpp): a column's
  running lo / hi (selects, branch-free; a nan kept in lo; `Lane{}` an empty lane) or its count,
  a row at a time, so `each_column` reads every operand in stored order with no transposed tiles
  (`max(A, axis=0)`, `count_nonzero(A, axis=0)`, `nanmax`, `ptp`, a triangle's and a causal
  matrix's axis 0, the `T` views' axis 1). RAM (benchmarks/db, `packed_lines`, float64):
  `count_nonzero(D, axis=0)` 1.7-2.5x faster at n = 1-6k, `max(D, axis=0)` the same; int8 and
  float32 `max(A, axis=0)` 2-3x faster at n = 4,096. Read gate (bool, int8, float64): 600 -> 527
  cells over 2.5, none worse.
- **Where lanes come first** (then per accumulator, `Count` from n = 3,000; since the reductions share the
  once-through loop, every size for a step that declares `kLightLanes`, STREAM_FAMILY.md):
  `each_row` reads a packed kind by `mirrored_lines` from that order; the extremes and the counts keep the
  reader's whole rows below `kMirroredRows` (their lanes there were 1.2-2x slower at n = 1-3k in
  RAM), and `mirrored_lines` uses lanes only for them. So the symmetric family's line
  reductions below n = 6,144 still read 16x through the gate's window: storage that small stays
  in RAM, and RAM speed decides there (the open item: a faster `mirrored_lines` below 6,144).
- Gather.cpp reads packed storage through `Layout` only (bit triangles' rows, the bool
  symmetric words, the packed principal window): `packed_offsets` 61 -> 52.

### As built: whole reductions of the mirrored kinds (2026-12-22)

`reduce::run` reads an antisymmetric, Hermitian or skew-Hermitian operand over its stored half for
every accumulator, each off-diagonal value standing for its mirror by the class's rule
(`mirror_of`, `mirrored_value`); before, only accumulators that took a negated or conjugated span
did, and the others read whole logical rows (the lower half a value of every stored row's page:
16 reads through the gate).
- **Positions** (`argmax`, `argmin`; `ArgOf`): `at(k, step)` places a span's element q at
  k + q * step, so a stored row's mirror is handed over as one span at its own positions, column i
  below the diagonal ((j, i) at j * n + i, step n). Those positions are out of C order; the
  accumulator keeps the first of equal values (and the first nan) in any order, and `run` stops
  early on them only while positions stay in order.
- **Products, variance, complex sums** (`FloatProd`, `SqDev`, `ComplexSum`): their mirrored span
  is exact from the span's own result: a product t times t, conj(t) and (-1)^count where the
  mirror negates; the variance's sums about the mirror's means (the same squared deviations);
  a complex sum's negated mirror v - v (0, or nan from an inf).
- RAM (min ms, old / new, 4 threads): argmax(A) of an antisymmetric float64 n = 2,048 2.78 / 0.74,
  n = 4,000 13.0 / 4.3; prod(H) of a Hermitian complex128 n = 4,000 40.0 / 9.8; var(H) 35.1 /
  9.3; sum of an antisymmetric complex128 22.6 / 5.4 (1.4-7.7x faster at n = 1-4k). Read gate,
  the reductions of every dtype: 1,167 -> 1,022 cells over 2.5, none worse (argmax, argmin, prod,
  var, std, mean, sum, nansum of the three kinds, every view: 16 -> 1.0).

### As built: counts' lanes, Hermitian extremes, and the gate's budgets (2026-12-22)

- **Counts** (`Count`: `count_nonzero`, nanmean's count) read a packed kind's rows by their lanes
  from n = 3,000 (now at every size: `kLightLanes`), and a count is the same under every mirror (`kMirrorBlind`: its
  mirrored spans are read as stored, no negated copy). RAM, `count_nonzero(S | A, axis=0 | 1)`:
  float64 n = 3-5.5k 2.0-2.5x faster, float32 1.4-2.4x, int8 the same (n = 5,500 of S 1.2x
  slower, 1.8 -> 2.2 ms), A's axis 0 of int8 2-4x faster at every size.
- **Complex extremes** take the Hermitian mirrors (`ComplexExt` `kConjugates`): `max`, `min`,
  `ptp`, `nanmax`, `nanmin` of a Hermitian or skew-Hermitian matrix over its stored half (16 -> 1.0).
- **Budgets** (`tests/atlas/reads.py` `RULES`, outcome `budget`, listed with their reason in
  READS.md; a budgeted cell that the snapshot had `ok` still fails CI): the symmetric family's line
  reductions below their order (`kMirroredRows` = 6,144, counts 3,000) read whole logical rows,
  a value of every stored row's page for each line: 16 through the gate. That storage is at most
  302 MB (complex128 at n = 6,143) and in RAM: a file-backed operand (placed in a file by its
  size or the memory limit) takes the stored rows at every size (`stream::line_totals`: the reader's `in_file()`;
  `test_a_file_reads_the_stored_rows_at_every_size`), so the budget never covers a read past the
  memory, and there the whole rows are 1.2-2.7x
  faster in RAM than the stored rows' pass (extremes' lanes, transposed tiles; fewer, taller
  blocks were 3x slower). From the order the stored rows are read once:
  `tests/engine/test_reduce_mirrored_reads.py` gates that route at n = 6,144 (1.0 reads for max,
  argmax, var, count_nonzero of S and A, plain and T).
- Read gate, every cell, against step 3's snapshot (1,602 cells over 2.5): 322 fixed (309 now
  read <= 1.5, 13 read 1.5-2.5), 744 budgeted at their reads (16: the rule above, not fixed), 536
  still over with no budget (below). None worse.

### Remaining reduction cells and their causes (2026-12-22)

What the reductions still read past 2.5 times through the gate after the budgets above, by cause
(the next items of §4; READS.md has every cell):
- **Bit-stored symmetric matrices** (bool symmetric, every line reduction): `line_mirror` takes no
  bit storage, so their lines are whole logical rows at every size. A mirrored bit pass (the bit
  blocks' transpose, as `each_column` does for bits) is the fix.
- **Dense axis 0 without lanes** (`argmax`, `argmin`, `var`, `std`, `prod`; plain and scaled
  views, and the `T` views' axis 1, which is the same pass): budgeted in RAM (below, "As built: one
  split for RAM and a file"); a file reads them in runs.
- **Whole `argmax` / `argmin` of a transposed dense or triangular view**: done (below, "As built:
  a transpose in stored order").
- **Bit matrices along axis 0**: done (below, "As built: one split").

### As built: one split for RAM and a file, a file's columns in runs (2026-12-22)

`var`, `std` and `prod` along an axis gave different last bits for the same data in RAM and in a
file (the memory and disk analysis, finding F1: 3,263 of 4,096 `var(A, axis=0)` columns of a dense
float64 at n = 4,096): `each_column` cut a file into one panel of whole rows and RAM into 64-column
panels, and the panel count set the row blocks and the tile height, so a float product or squared
deviation grouped its sums differently (MEMORY_PLAN.md §3.4: split points are the shape's). And
`each_row` read a symmetric-family file by its stored rows below `kMirroredRows`, RAM by whole rows.
- **One split**: `each_column`'s panels, row blocks and tiles come from the shape alone; a file
  reads that split in parts of whole panels 8-32 KB of a row wide (as many as make 32 parts,
  `ParallelForFew` below 32), its panels in turn within each tile, so a tile's pages are read about
  once (logged `reduce.columns: a file's runs`). `each_row` takes the stored rows at every size for
  an accumulator that counts in floating point (`kGrouped`: not `kExact`, so an integer operand's
  squared deviations too: a product, a sum of squares, squared deviations), and a complex factor
  other than +-1 on the antisymmetric and Hermitian kinds reads whole rows in both (`mirror(k x)`
  differs from `k mirror(x)` in a zero's sign; the prover's 307 cases, 0 now of 51,408).
  tests/engine/test_reduce_placement_bits.py: every line reduction bit for bit in RAM and a file
  (16 cells differed before).
- **Speed** (benchmarks/packed_lines.py, recorded, old = 377's head): a file's `argmax(D, axis=0)`
  float64 at n = 8,000 236 -> 46 ms (the old file route's 64 blocks of whole rows took tiles of 32
  rows), `var` 64 -> 49; RAM unchanged within the machine's noise (argF0, argD0, varD0). The
  symmetric family's `var` / `prod` along an axis below 6,144 now take the stored rows in RAM too:
  1.2-1.6x slower at n = 1,024-2,048 (0.29 -> 0.43 ms at 1,024), 1.3-1.7x faster at 4,000
  (run 20261222T103938Z: varS0, varS1, prodS1, varA1); the stored rows' pass is the one a file
  needs, and one route keeps the bits.
- **Bit matrices take whole rows** (RAM and a file): 64-column panels were 8 bytes of a row, so
  every panel's part read all of its block's pages (a bool triangle's `argmax(A, axis=0)` 7 reads
  through the gate, a dense bool 16), and a file's one part of 32 KB runs ran on one thread. Now
  blocks of at least 512 whole rows (a multiple of 64), the counts held by 64-column block (one
  flush of the whole width at a triangle's diagonal cost twice the counting): 55 gate cells to
  1.0, none worse. A causal file's `argmax(C, axis=0)` 2.0 -> 0.9 ms at n = 4,000, 17.1 -> 13.1
  at 16,000, `var` 22.1 -> 13.6; RAM `argmax(C, axis=0)` 1.07 -> 0.89 / 12.5 -> 13.1 (run
  20261222T111455Z, argCF0, varCF0, argC0; earlier runs on this machine moved 3x run to run).
- **RAM keeps the panels** (values, not bits): blocks of a tile's rows read each page once through the gate (168
  cells) but `argmax(A, axis=0)` of float32 at n = 4,000 took 1.8x its time (run
  20261222T102137Z, argF0 7.5 vs 4.0 ms); the gate budgets the RAM cells (RULES: a line
  reduction down the stored columns without lanes).

### As built: a file's bands, and odd sides in the gate (2026-12-22)

At sides that are not a whole number of pages a row (the prover's run at every side + 37), 44
int8 cells read more than at the gate's sides, all the same cause: `band_rows` (now `bands`) held a band to
64 MB of its result, and a 1-byte operand read into an 8-byte result (`A.T.astype(float64)`, a
float map of an antisymmetric int8 operand into a dense result) got bands of 64 MB / (8 n) rows.
A band's run of each stored row is its rows' values, here 2,029 bytes at n = 4,133: under a page,
so every band read every page (3 reads at n = 4,133, 7.1 at 12,000, and about 9 at n = 100,000 on a
file, where a band keeps its floor of 512 rows; 2 at the gate's side, which hid it as `twice`).
- **A file's bands are as tall as the runs ask** (`kRunBytes` of each stored row): `access::bands`
  claims the band's memory past 64 MB from the budget (`budget::Claim` "access.bands", at most half
  the room; the caller holds the claim for its band loop, so the write-behind, the derived cache
  and the result's placement see it), the height from what was granted (64 MB at least, unclaimed
  as before), logged as `access.bands: a file's` (tests/engine/test_file_bands.py: a file logs it
  and a RAM operand does not, the values equal NumPy's; under a memory limit the claim grants
  less and the bands are shorter). Gate cells at n = 4,133 and 12,000 with bands that tall: 3.0
  and 7.1 reads to 1.0. Past the memory the room is near zero, so the claim has a floor granted
  whatever the room (an overdraft, counted: `Plan::step`'s `min`, `budget::Min::overdraft`): two
  pages of each stored row, 8192 / elem rows, logged as `access.bands: a file's, floor N` (catalog
  487: a 6.4 GB int8 file's transposed copy fell to 512-row bands, 59 GB read in 84 s; 32 GB in 54 s
  with the floor). The floor is memory a band holds (the sink's rows, a reduction's scratch); the
  selections' pieces write straight into their result and take none (`access::Floor::none`): taller
  bands there only crowded the cache (S[::3] of a 4.2 GB packed int8 file: 6.5 -> 7.4 GB read).
  One rule for every band, file or RAM (catalogs 487 and 712): a band is as tall as the memory it
  holds (64 MB, or its claim), never taller, and a band shorter than its floor is logged as
  `access.bands: below the floor`. The floor's overdraft stays under `set_memory_limit`
  (`budget::room_giving_back_files`: the pages given back were not PyCauset's to hold), so a tall
  `A.T.copy()` under a limit takes what the limit leaves (an unclaimed 512-row floor went 265 MB past
  a 300 MB limit). RAM asks its floor's rows (at least 512) and gets what its claim is granted.
- **RAM keeps the 64 MB bands**: the RAM route's code is unchanged (an untimed trial of one band
  in RAM was slower; no committed run measures it). A
  file in the page cache, old vs new (benchmarks/packed_lines.py `I8FTf64`, recorded): 23.0 vs
  26.7 ms at n = 4,133, 98.7 vs 110.3 at 8,192, 232.6 vs 220.0 at 12,000; the same build's
  unchanged `DTcopy` moved by as much (28.3 / 26.7, 100.2 / 114.3), so within the machine's noise.
- **The gate's budgets** (tests/atlas/reads.py RULES): 1-byte values read across their stored
  order (a `T` view or the symmetric family) outside line reductions, in RAM: the count of the
  bands above at the cell's side, + 0.5 (2-3 bands into float64, 4-5 into complex128). The packed kinds' scans: 8 reads (7.5 at odd sides; was 7).
- **An odd side in CI**: the read gate runs a second time on int8 at every side + 37
  (`--plus 37 --out DIR`), held to the same snapshot, so a cell that passes at the gate's sides
  and reads again at an odd one fails.

### As built: one tiling for byte classes' whole rows (consolidation move 13, 2026-12-22)
`raw_rows` (RawRows.hpp), the reader's whole rows (`Reader::rows`, `read_rows`), read what lies
across the stored order through the planner: a transposed dense storage, a byte triangle (either
way) and the symmetric family go through `planned_rows`, which takes `plan()`'s pieces of the
tile's rows and copies `read()`'s runs (mirrored values through the kind's `mirror_as`, null runs
as the structural zero). Its own copies are deleted: `gather_dense_columns`, `gather_columns`, the
SSE2 16 x 16 byte and 8 x 8 word transposes and `lower_tiles` (RawRows.hpp: -212 / +39 lines).
Same bits (36 export / map / scan / reduce cases at n = 3,000 hashed old vs new, engine suite,
atlas), the same speed in RAM (A/B, three rounds at n = 3,000 and 5,000: every case within the
machine's noise, int8 included, where the SSE transposes had been measured against an element loop
and not against the planner's 8-row gather). What still reads whole rows and not `tiles()`: a
triangle's transpose into a triangular result, the bit classes and closures (the bit layouts,
after the week).

### As built: blocks of rows and parts of rows (cleanup Part B, step 1, 2026-12-28)
`raw_rows`, `read_rows_into` and `read_rows` take a range of columns, for every class: a routine asks
for whole rows side by side (short rows many at a time; stored rows that lie side by side are one copy)
or for a part of each row, and only that part is read and held. `Reader::segment` reads its part alone
too, where it read the whole row of a class with no stored row to point at (catalog 872's cause).
Moved onto it: Gather's row walks (`rows_into`, `rows_into_bits`, `points_rows`, `nonzero_words`), which
held 16 whole rows a thread (catalog 875), and the panels' `read_block`, whose window and whole-row
routes are deleted with the whole rows of scratch beside the panel product.
Which part is read depends on the selection alone: a run of columns, the span holding the picks, or,
where that span is long or the picks are few in it, the short parts holding them (`row_parts`).

### As built: a transpose in stored order (2026-12-23)
- **Positions** (ReduceFamily.hpp `Transposed`): `run` gives a positional accumulator of a
  transposed dense matrix or triangle (plain, scaled, conjugated) its storage, read in stored order;
  the adapter maps storage (i, j) to the logical (j, i), cuts a span at its stored row, and never
  stops early (positions come out of C order: the accumulator keeps the first of equal values, or
  the first nan, by position). `argmax` / `argmin` of these views: 16+ reads to 1.0 in the gate.
- **A triangle's transpose into a triangle** (Values.hpp `tiles()`): the mirror tiles take it for
  any result class, not only a dense one (`tril(T)` of an upper triangle is `pack_as(T.T).T`: it
  read T's columns, 16+ reads; `triu(T.T)` and the `pack_as` cells of `T.T` the same): 1.0-1.24.
  Left: a bit triangle under a float factor (`tril(C * 0.5)`, 14-15 reads: the bit layouts).

### As built: a transposed bit matrix into a result in memory by whole rows (2026-12-24)

A map of a transposed `DenseMatrix<bool>` (`B.T.astype(...)`, `square`, `round`, ...) reads B by
the planner's mirror pieces at every size (`values::Reader::piece_bits`, PR 677): one reader, no
second route (PR 706 read B by `raw_rows` in memory, and lost 20-35% on narrow results). What its
residency decides is only the shape of the walk. Where B stays in memory for the call
(`Reader::wide_pieces`: `core::Plan::of`) and the result is dense and in memory (`io::Stored::direct`:
its sink's bytes are the storage's own), the once-through loop (`stream::mirror_pieces`) takes whole rows: about 32 bands of 64-row
blocks, each band one piece as wide as the result, and a copy (`astype`) hands the piece the
result's rows as its block, so `piece_bits` writes the values in place. Pieces `kWide` stored rows
wide had the workers write parts of the same fresh rows, and a copy wrote each value twice.
Past the memory a band reads a part of every stored page of B, so a band's height is a pass over
B: the planner's bands and `kWide` pieces stay (in bands of 64 rows the read gate counts 16+
passes). The read gate stands in for past the memory: a storage it covers is Streamed
(`read_gate::covers`).

In RAM at n = 20,000 (old r2 vs new, in turns, best of 5): astype(float64) 643-722 -> 303-317 ms,
int32 435-461 -> 163-178, int8 195-221 -> 77-78, square 199-217 -> 68-70
(`benchmarks/bool_transposed.py --ram`). Past the memory (n = 60,000 under 300 MB) unchanged:
B read 30.3 times, about 20 s.
