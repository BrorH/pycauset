# The read gate and the access planner (design, 2026-12-21)

Status: §2 built (the gate, PR 311); §3 built in part (`Layout` for dense, packed and bit storage,
`plan` / `read` over dense, the symmetric family and byte triangles, `band_rows`, in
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
it has been applied about seven times, once per family: `mirrored_lines` (ReduceFamily.hpp),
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
int32, float32, int64, float64, complex_float64), on operands of 2-16 MB (n = 4,096 for bits and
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
`band_rows`: a band's mirror runs are 32 KB of each stored row (8 pages), at least 512 rows, the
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
Panels stay `ooc/Panels.hpp`'s (`panel_starts` / `for_each_panel` over `Layout::offset`).

Transposed operands are read in stored panels in one round of the pool: each worker takes its
share of the output blocks through every panel in order, so the workers go down the stored rows
together and each panel's pages are read once (a round of the pool per panel, a barrier each, cost
1.4-2x the time in RAM; 16 MB panels walked by each block read RAM storage 16 times through the
gate's window):
- float16 / complex32 dense `A.T @ x`, `x @ A` (`CpuMatvecHalf.cpp`): 256 KB panels read in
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
`ooc::for_each_panel` over `Layout::offset`; read a transposed operand's stored rows a panel at a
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

### As built: step 3 (2026-12-21)

Every caller that read a matrix whose rows are not its stored rows by 512-square tiles now reads it
in the planner's pieces, a band of `band_rows` rows at a time. The 512-square tiles were the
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
  sorted by row and column, read band by band; fewer points are still read one by one. Row
  gathers and points share one band walk (`row_bands`: bands of `band_rows`, a gap rule, each
  row's entries); only the scatter differs (a grid of rows x columns, or points).
- **The zip family's square route** (comparisons, `where`, every binary or n-ary op with a
  transposed or mirrored operand): `piece_tasks` / `by_pieces` (ZipFamily.hpp) list every band's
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
