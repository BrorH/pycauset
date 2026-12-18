# Block Matrices

**Experimental**: block matrices are not polished, and the Matrix Guide says so to users. Known
gaps: element assignment, `sum`, `max`, `copy`, `astype`, comparisons and `len` are missing, and
`eigh`, `det`, `inv`, `trace`, `norm`, `qr`, `lu`, `cholesky`, `pinv`, `cond` and `materialize`
refuse a block matrix with a clear error (`svd` works). The list is kept in documentation/dev/VERIFY.md.

Block matrices provide a **storage-first** way to represent a large matrix as a 2D grid of smaller matrices (“blocks”), potentially with heterogeneous dtypes.

The core goals are:

- Preserve structure and avoid global densification (“no silent densify”).
- Keep compute routed through the ordinary operations on the leaves (one engine path per operation).
- Support semi-lazy orchestration (thunked per-block results, evaluated only on triggers).
- Persist block matrices as a snapshot without writing a single giant dense payload.

## Where it lives

Python implementation:

- `python/pycauset/_internal/blockmatrix.py`: `BlockMatrix` container + orchestration: `block_matmul` for `@`, and `_tilewise` for every element-wise operation (operators, comparisons, scalars, negation, transposes), which takes the engine callable and applies it to each tile.
- `python/pycauset/_internal/submatrix_view.py`: `SubmatrixView` (no-copy rectangular view).
- `python/pycauset/_internal/thunks.py`: `ThunkBlock` (lazy, cached per-block evaluation).
- `python/pycauset/_internal/block_persistence.py`: `matrix_type=BLOCK` save/load support via a sidecar directory.

Integration points:

- `python/pycauset/_internal/api/construct.py`: `pycauset.matrix(...)` block-grid construction disambiguation.
- `python/pycauset/_internal/ops.py`: `pycauset.matmul(a, b)` routes to block orchestration if either operand is a `BlockMatrix`.

## Data model

### `BlockMatrix`

A `BlockMatrix` is a structural container of blocks laid out in a rectangular grid.

Invariants enforced at construction:

- Grid must be rectangular (every block-row has the same number of block-cols).
- All blocks in a **block-row** share the same height.
- All blocks in a **block-col** share the same width.
- A block may be empty (0 rows or 0 columns); the grid as a whole has at least one row and
  one column.
- The elements are matrices, not NumPy arrays: `pycauset.matrix` refuses a grid of NumPy
  arrays with `TypeError` (`BlockMatrix(...)` itself imports an ndarray leaf).

The container exposes:

- Elementwise indexing via `M[i, j]`.
- Block access via `get_block(r, c)` and `set_block(r, c, block)` (negative indices from the
  end; out of range is `IndexError`).
- Partition metadata via `row_partitions` / `col_partitions`.

### `SubmatrixView`

`SubmatrixView(source, row0, col0, rows, cols)` is a lightweight, no-copy rectangle.

- Element reads delegate to the source.
- `repr/str` are structure-only.
- A view-of-a-view composes deterministically into a single view.

In block orchestration, `SubmatrixView` is used to tile operands when block boundaries do not
align. When a tile is computed, it is the engine's slice of its leaf: a zero-copy window of a
dense leaf, a dense copy of just the tile of a structured one, a sub-grid of a nested block
matrix. A tile of a duck-typed matrix-like leaf raises `TypeError`: leaves that operations cut
must be PyCauset matrices.

Slicing a block matrix, `bm[r0:r1, c0:c1]` (step 1), refines at the slice bounds and returns
the sub-grid of those tiles (no copy). Other slices raise `TypeError`.

### `ThunkBlock`

A `ThunkBlock` represents a deferred computation that produces a concrete matrix-like object.

- It caches the computed result.
- It is thread-safe for single-eval concurrency.
- It is triggered by element access (`get` / `__getitem__`) or explicit `materialize()`.

Value semantics (R2, the engine's rule for lazy results, LAZY.md §2):

- An operation snapshots its operand grids when it is created (`_snapshot`): each engine leaf
  becomes a read-only clone sharing its storage (O(1); a later write to the leaf copies the
  written pages first, copy-on-write), a cut tile a tile of its source's snapshot, a nested grid
  a grid of snapshots, and a `ThunkBlock` operand is already fixed. So writing a leaf
  (`A[0, 0] = 1`) or `set_block` after the operation does not change its result, evaluated or
  not, and saving it never fails. Memory: nothing until a leaf is written, then one copy of
  that leaf's written pages, kept while the result is alive.
- A duck-typed leaf (no PyCauset storage) cannot be cloned: it is read when the block
  evaluates.
- Its cache is the one result cache outside the derived-value cache
  (documentation/dev/design/DERIVED_CACHE.md); it cannot go stale.

## Orchestration semantics

### “Once block, always block”

If either operand is a `BlockMatrix`, operations preserve block-ness by returning a `BlockMatrix` result (typically thunked):

- Matmul: `A @ B` or `pycauset.matmul(A, B)`
- Elementwise: `+`, `-`, `*`, `/`, with another matrix or a scalar (a scalar maps over the
  leaves, in the grid's dtype), and `-A`
- Transposes: `A.T`, `A.conj()`, `A.H` (the grid transposed, each leaf an engine view)
- Comparisons: `==`, `!=`, `<`, `<=`, `>`, `>=`, with another matrix or a scalar: a bool
  `BlockMatrix`, element by element as NumPy's (the engine compares mixed dtypes exactly). As
  with NumPy arrays, a block matrix is unhashable and `bool(A)` raises for more than one element.

A matrix operand that is not a block matrix is wrapped as a `1×1` `BlockMatrix`, then the
partitions are refined to align. Vectors are not block operands (`TypeError`; use an n × 1
matrix).

### Partition refinement

- `block_matmul` refines the shared dimension using `sorted(set(A.col_partitions) | set(B.row_partitions))`.
- Element-wise ops (`_tilewise`) refine both axes of every grid operand using the union of their row/col partitions; an operation of one grid (a scalar, negation, a transpose) is not refined, so its empty blocks stay. Each tile is an engine operand in its own grid's dtype, so the result equals the operation on the assembled matrices.

The refinement step creates `SubmatrixView` tiles when necessary. The union of boundaries
drops empty blocks; on an axis a refinement leaves as it is (the outer axes of a product),
the tiles are the blocks, empty ones included (`_tile_owners`).

### Leaf compute boundary

A "leaf × leaf" matmul of two engine operands (matrices, cut tiles) goes through
`pycauset.matmul`, so the engine's structure rules and its out-of-core decision apply to each
leaf product. Other operands (nested block matrices, other matrix-likes) use their own
`@`. The choice is by type (`_leaf_matmul`), never by trying one path and catching its error.
Each leaf product is an ordinary engine operation
([[internals/Compute Architecture.md|Compute Architecture]]).

### One dtype per grid

A block matrix has one dtype, `bm.dtype`: the engine's promotion over its leaves' dtypes (the
dtype rule of an addition, DType System; not the value bounds, which a later write changes). So
a `uint64` leaf beside a signed integer leaf is refused when the grid is built (ValueError: no
integer dtype holds both), whatever their values; convert one leaf first (`astype("int64")`). Every block operation resolves its result dtype once
from the two grids' dtypes, before evaluation, and each tile casts its leaves to it in the
engine first, so a block result equals the same operation on the assembled matrices (an int8
tile beside a float32 one computes in float32). The export (`np.asarray`, `to_numpy`) has the
grid's dtype. In a float or complex grid a stored leaf of another dtype is cast to the grid's
dtype when the grid is built (`BlockMatrix(...)`), so element reads, comparisons and slices see
the exported values too (a float64 leaf beside a float32 one is stored as float32); an integer
grid keeps its leaves' dtypes (each integer dtype holds its values exactly). A grid with a
matrix-like leaf that has no PyCauset dtype is `"mixed"`, and its tiles keep their own
operations.

Integer results: the engine chooses an integer result's dtype by its values (DType System
§5.1), which the block layer does not know before evaluation. A `ThunkBlock`'s dtype is the
one resolved from the operands' dtypes until it is evaluated, then its result's dtype, which
may be wider (int8 blocks of 100: `B + B` is int8 before and int16 after); a grid's dtype
promotes over these. An integer leaf is cast to an integer operation dtype only when that
dtype holds it (the engine's promotion of the two is the operation's dtype); a wider leaf (an
evaluated result) goes into the operation as it is. Float leaves and casts to a float dtype
are unchanged: the float promotion is not monotone (float32 with int32 is float64, float32
with float64 is float32), so skipping those casts put a float32 tile in a float64 grid. So no
block result wraps: elements, the export and a save / load agree. (Results were cast and
exported in the narrower dtype: `B + B` exported -56, and the 9th power of a block
`chain(100)` was wrong in its elements.) An operation's dtype is resolved when it is created,
from its operands' dtypes then: whether an integer operand was already evaluated can change
it (`(B @ B) + F`, `F` float32: float32 if `B @ B` was not evaluated, float64 if it was int32).

### Evaluation triggers (semi-lazy)

- Trigger evaluation of the minimal required block(s): element access, crossing the compute boundary, dense conversion (`np.asarray`), or persistence (`pycauset.save`).
- Non-triggers: `repr/str`, shape/partition metadata, and `get_block`.
- An evaluated block is kept and reused (its inputs are snapshots, so it is never stale).

Concurrency: each `ThunkBlock` evaluates once under a `threading.Lock`, so concurrent requests
compute once and reuse the cached block.

### Deterministic accumulation per output block

- Fixed `k` order for `Σ_k A_ik @ B_kj`.
- The result dtype is the engine's matmul dtype of the two grids' dtypes (see above); every
  term computes in it (or wider, for an integer term whose values need it), and the sum is
  the engine's addition of the terms.

### What is not offered

The functions that take one matrix (linear algebra, reductions, `materialize`) and `svd`,
`svdvals`, `solve`, `lstsq` refuse a `BlockMatrix` with `TypeError` (`ops._refuse_block`):
it is never densified implicitly. `outer`, `cross` and `vecdot` refuse it as a matrix. No
element or slice assignment, `copy`, `astype`, reductions as methods, `len`, iteration,
`abs`, `**`, bitwise operators, or vector operands. The user-facing list is in the
[[guides/Matrix Guide|Matrix Guide]].

## IO accelerator integration

Orchestrated evaluation performs best-effort IO hints:

- Prefetch the leaves before a product: `obj._io_prefetch()`
- Discard only temporaries: the previous accumulator, and a product that is not the
  accumulator. Inputs and fresh results stay resident (the caller reads them next).

These hooks are intentionally best-effort and should never be required for correctness.

## Persistence format

Saving a block matrix uses a **single `.pycauset` container file** plus a sibling **sidecar directory**:

- Container path: `bm.pycauset`
- Sidecar directory: `bm.pycauset.blocks.<token>/`, a fresh one per save, named in the manifest
  (`block_manifest.blocks_dir`). The parent file is replaced atomically, then the previous tree
  is deleted, so an interrupted overwrite leaves the old snapshot loadable. Files written before
  generations used `bm.pycauset.blocks/` and still load.

The container stores:

- `matrix_type = "BLOCK"`
- `data_type = "MIXED"`
- `block_manifest` with:
  - `blocks_dir` (the sidecar's name), `row_partitions`, `col_partitions`
  - `children`: a grid of `{path, payload_uuid}` entries

Child blocks are stored as `block_r{r}_c{c}.pycauset` files in the sidecar directory.

Snapshot integrity:

- Each manifest entry pins the child `payload_uuid`.
- Load validates the pinned UUID; mismatch errors deterministically.

Save policies (Release 1):

- An overwrite writes a complete new tree, replaces the container atomically, then deletes the
  previous tree (the one the old manifest named). A failed save removes its new tree and its
  partial container; the old snapshot stays loadable. Files beside the tree are never touched.

View blocks on save:

- Persisting a `SubmatrixView` block of a dense leaf writes it from an engine window; other
  view blocks are copied block-locally (no global densification).
- This avoids global densification while still producing stable on-disk storage.

## Debugging and traceability

Kernel trace:

- `pycauset._debug_clear_kernel_trace()`
- `pycauset._debug_last_kernel_trace()`

IO trace (separate channel):

- `pycauset._debug_clear_io_trace()`
- `pycauset._debug_last_io_trace()`

For device routing expectations and thunk trigger testing, prefer trace-based integration tests over timing.

## See also

- [[docs/functions/pycauset.matrix.md|pycauset.matrix]]
- [[docs/functions/pycauset.matmul.md|pycauset.matmul]]
- [[docs/functions/pycauset.save.md|pycauset.save]] / [[docs/functions/pycauset.load.md|pycauset.load]]
- [[guides/Matrix Guide|Matrix Guide]]
- [[internals/Compute Architecture.md|Compute Architecture]]
- [[internals/Memory and Data|Memory & Data]]
