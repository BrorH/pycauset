# Block Matrices

Box in the engine map: [[internals/engine-map/Objects, lazy and derived values|Objects, lazy and derived values]] ([[internals/Architecture|Architecture]], section 5.7).

A block matrix is an engine class, `BlockMatrix` (`include/pycauset/matrix/BlockMatrix.hpp`), a
`MatrixBase` with `Structure::BLOCK`. It holds a matrix as a rectangular grid of other
matrices (its leaves), never assembled. The design record is
`documentation/dev/design/BLOCK_MATRICES.md` §6.

## Data model

- **Grid.** `row_partitions` / `col_partitions` are the block boundaries, from 0 to the size.
  Every leaf of a block row has its height, every leaf of a block column its width; a leaf may
  be empty; the grid has at least one block row and one block column. A leaf is any engine
  matrix, a grid included (nested grids).
- **Value semantics.** The grid holds `shared_ptr` clones of its leaves (copy on write: O(1),
  pages copied only when one side writes). `set_block` stores a clone; `get_block` returns one.
  An element write (`BM[i, j] = x`) goes into the grid's own leaf (`writable_leaf`), behind
  the grid's write gate, so the derived-value cache sees it.
- **Storage.** The grid stores no values of its own (0 bytes, like an identity). Its version is
  its own; replacing or writing a leaf bumps it.
- **One dtype.** `dtype` is the leaves' common dtype (`promotion::common`, whatever their order; uneven
  rows of `pc.block` all take the whole grid's), or the dtype given to the constructor: what the
  leaves promote into, or a wider float. Results derived from a grid (windows,
  transposes, operation results) carry their dtype explicitly. A leaf keeps its own class and
  dtype and is read in the grid's dtype.
- **Views.** The generic view state (transposition, conjugation, scalar factor) lives on the
  grid like on any matrix. `resolved()` pushes it into the leaves (each leaf a view of itself,
  the grid transposed) and gives a plain grid; every consumer that walks leaves calls it first.
  `window(r0, r1, c0, c1)` is a sub-grid of cut leaves (no copy for dense leaves).

## Reading a grid

The value reader (`values::Reader`, `src/math/Values.hpp`) reads a grid like any other class: a
row segment is the leaves' segments laid side by side, each read in the grid's dtype. So every
operation that reads values through the reader (reductions, norms, `trace`, `det`, `inv`,
`eigh`, `solve`, the export, `rows_as`) takes a grid with no block rule of its own.

## Operations that return grids

`src/math/BlockOps.cpp` (namespace `pycauset::block`) is the one place that knows grids:

- `grid_of(m)`: the grid `m` is, or null (by its structure tag).
- `cut(m, r0, r1, c0, c1)`: a part of any matrix as an engine matrix: a sub-grid of a grid, a
  window of dense storage, a principal window of a structured class in that class, a dense copy
  otherwise.
- `tilewise(operands, fn)`: an element-wise operation of operands one of which is a grid. The
  partitions of every grid operand are refined to their union (a plain matrix operand is a
  1 × 1 grid; broadcasting follows NumPy), each tile cut from its operand and converted to the
  grid's dtype (class kept), and `fn`, the operation's own entry, applied per tile. So the
  result equals the operation on the assembled matrices, and each tile keeps the engine's
  structure rules (a triangular tile stays triangular).
- `matmul(a, b)`: the product, with the inner partitions refined to their union and each
  output block the sum of leaf products in fixed `k` order (deterministic), every product and
  sum the engine's own (`dispatch_matmul`, `add`).

Each operation's entry calls `block::tilewise` in one line before its own dispatch
(element-wise, compare, bitwise, scalar ops, negate, power, unary math, `astype`/convert);
`dispatch_matmul` calls `block::matmul`; matrix-vector products are the n × 1 product,
gathered. Sums of leaves are eager (written into the tile); a single dense float leaf product
can be pending, like any `A @ B`. A grid's derived values are per object: every clone or view of
a grid has its own storage and cache.

## Indexing (bindings)

`matrix_indexing.cpp`: `BM[i, j]` reads the element from its leaf (`BlockMatrix::element`, in
the grid's dtype) and writes into the grid's own leaf; a step-1 slice is a window (a grid);
other selections gather the values into a dense result. `bind_block.cpp` binds the class
(constructor, partitions, `get_block`, `set_block`, `refine_partitions`).

## Persistence

`pycauset.save` writes one container file: `matrix_type` `"BLOCK"` and, under `"block"`, the
partitions, the dtype and a grid of leaf descriptors. Each leaf is a section of the same file
(a nested grid is a nested descriptor), written by the ordinary section writer, so a leaf keeps
its class, dtype and storage. `load` rebuilds the grid. Pickling is `(BlockMatrix, (blocks,
dtype))`.

## See also

- [[docs/classes/matrix/pycauset.BlockMatrix.md|BlockMatrix]]
- [[guides/Matrix Guide|Matrix Guide]]
- [[internals/PyCauset Container Format.md|PyCauset Container Format]]
