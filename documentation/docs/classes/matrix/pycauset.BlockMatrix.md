# BlockMatrix

```python
pycauset.matrix(((A, B), (C, D)))   # a BlockMatrix: built from a grid of matrices
```

A matrix held as a 2-D grid of other matrices (its blocks), never assembled into one array.
Each block keeps its own class and storage: a block can be a `DenseMatrix` in RAM, a causal
matrix in a file, an `IdentityMatrix` that stores nothing. Block matrices are experimental in
this release; the [[guides/Matrix Guide.md|Matrix Guide]] has the full rules.

There is no public constructor: [[docs/functions/pycauset.matrix.md|pycauset.matrix]] (or
[[docs/functions/pycauset.array.md|array]]) returns a `BlockMatrix` when every element of a 2-D
grid is a matrix. The blocks of one row share a row count, those of one column a column count.

## Attributes

* **shape** (*tuple*): `(rows, cols)` of the whole matrix; also `rows()`, `cols()`.
* **dtype** (*str*): one dtype for the grid, the engine's promotion over its blocks.
* **block_rows**, **block_cols** (*int*): the size of the grid.
* **row_partitions**, **col_partitions** (*list of int*): where the blocks start and end, from
  0 to the size (`[0, 2, 4]` for two blocks of two rows).
* **version** (*int*): how many times `set_block` changed the grid.
* **T**, **H**, `transpose()`, `conj()`: block matrices of views (the grid transposed too).

## Element and block access

* `BM[i, j]` (also `BM.get(i, j)`): one element, read from the block that holds it.
* `BM[r0:r1, c0:c1]`: a sub-grid, itself a `BlockMatrix` (blocks cut where the slice cuts them).
* `BM.get_block(r, c)`: the block at grid position `(r, c)`, the object you passed (by
  reference: a write into it shows in the grid).
* `BM.set_block(r, c, block)`: replace a block by one of the same shape (`ValueError` otherwise).
* `BM.refine_partitions(row_partitions=..., col_partitions=...)`: the same matrix on a finer
  grid; the new partitions must contain the old ones.

## Operations

`@`, `+`, `-`, `*`, `/` (with another block matrix, a matrix or a scalar),
unary `-`, `.T`, `.conj()`, `.H` and the comparisons return a `BlockMatrix` whose blocks are lazy:
each output block is computed when it is first read (an element read, `np.asarray`, `pc.save`,
or another operation reading it). A lazy block remembers the versions of its inputs; reading it
after an input was written raises [[docs/classes/core/pycauset.StaleThunkError.md|StaleThunkError]].

The rest of the library does not take block matrices: `pc.inv(BM)`, `pc.eigvalsh(BM)` and a
vector operand raise `TypeError`. Convert with `pc.matrix(np.asarray(BM))` when the whole
matrix fits in memory.

[[docs/functions/pycauset.save.md|pycauset.save]] writes a block matrix as a file plus a
directory of its blocks (`bm.pycauset` and `bm.pycauset.blocks.<token>/`), and
[[docs/functions/pycauset.load.md|pycauset.load]] reads it back as a `BlockMatrix`.

## Example

```python
import numpy as np
import pycauset as pc

A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
BM = pc.matrix(((A, pc.zeros((2, 2))), (pc.zeros((2, 2)), pc.identity(2))))
print(type(BM).__name__, BM.shape, BM.block_rows, BM.block_cols)   # BlockMatrix (4, 4) 2 2
print(BM.row_partitions)                                           # [0, 2, 4]
print(BM[0, 1], BM.get_block(0, 0) is A)                           # 2.0 True

R = 2 * BM + BM            # lazy: nothing is computed yet
print(np.asarray(R))       # every block computed on this read
# [ [ 3.  6.  0.  0.]
#   [ 9. 12.  0.  0.]
#   [ 0.  0.  3.  0.]
#   [ 0.  0.  0.  3.]]
```

## See also

* [[docs/functions/pycauset.matrix.md|pycauset.matrix]]: builds a block matrix from a grid
* [[docs/classes/matrix/pycauset.MatrixBase.md|MatrixBase]]: the single-matrix classes
* [[docs/classes/core/pycauset.StaleThunkError.md|StaleThunkError]]: a lazy block whose inputs changed
* [[guides/Matrix Guide.md|Matrix Guide]]: block matrices in full
* [[guides/Lazy Evaluation.md|Lazy Evaluation]]
* [[internals/Block Matrices.md|Block Matrices]] (internals)
