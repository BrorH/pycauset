# BlockMatrix

```python
pycauset.BlockMatrix(blocks, dtype=None)
pycauset.matrix(((A, B), (C, D)))   # the same: a grid of matrices gives a BlockMatrix
```

A matrix held as a 2-D grid of other matrices (its blocks), never assembled into one array.
Each block keeps its own class, dtype and storage: a block can be a `DenseMatrix` in RAM, a
causal matrix in a file, an `IdentityMatrix` that stores nothing, or another `BlockMatrix`.
It is an engine class like the others: every function that takes a matrix takes it.

The blocks of one row share a row count, those of one column a column count; a block may be
empty (0 rows or 0 columns). The grid holds its own copies of the blocks (copy on write, so no
values are copied until one side is written): writing `A` afterwards does not change the grid.

## Parameters

* **blocks** (*list of lists of matrices*): the grid, row by row.
* **dtype** (*str*, optional): the grid's dtype, one every block promotes into (`float64` blocks
  can be read as `float32` or complex, not as `float16`, `bool` or an integer type; otherwise
  `ValueError`). Default: the engine's promotion of the blocks' dtypes, which refuses `int64` or
  a smaller signed type with `uint64` (no integer type holds both: convert a block first).
  Blocks of another dtype are read in the grid's dtype.

## Attributes

* **shape**, **dtype**, **T**, **H**, `conj()` and the other `MatrixBase` attributes.
* **block_rows**, **block_cols** (*int*): the size of the grid.
* **row_partitions**, **col_partitions** (*list of int*): where the blocks start and end, from
  0 to the size (`[0, 2, 4]` for two blocks of two rows).

## Element and block access

* `BM[i, j]`: one element, read from the block that holds it; `BM[i, j] = x` writes it there.
* `BM[r0:r1, c0:c1]`: a sub-grid, itself a `BlockMatrix` (blocks cut where the slice cuts them,
  no copy). Other selections (steps, index arrays or masks on one axis, a 2-D mask) give the
  selected values as a dense matrix or vector; two index arrays together (`BM[rows, cols]`)
  raise `TypeError`.
* `BM.get_block(r, c)`: block `(r, c)` (a copy; negative indices count from the end).
* `BM.set_block(r, c, block)`: replace a block by (a copy of) one of the same shape.
* `BM.refine_partitions(row_partitions=..., col_partitions=...)`: the same matrix on a finer
  grid; the new partitions must contain the old ones.

## Operations

Element-wise operations (`+`, `-`, `*`, `/`, comparisons, bitwise operators, scalars, `abs`,
`sqrt`, ..., `astype`) and products (`@`, with a block matrix, a matrix or a vector) give block
matrices, computed block by block with the ordinary operation on each block, so a triangular
block stays triangular and an identity block stays an identity. Every other function
(reductions, `det`, `inv`, `eigh`, `solve`, ...) reads the grid as the matrix it is. Results are
computed when the operation is called, as for every other matrix.

[[docs/functions/pycauset.save.md|pycauset.save]] writes a block matrix to one file, each block
a section of it, and [[docs/functions/pycauset.load.md|pycauset.load]] reads it back as a
`BlockMatrix` of the same blocks. Pickling and `copy` keep the grid too.

## Example

```python
import numpy as np
import pycauset as pc

A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
BM = pc.matrix(((A, pc.zeros((2, 2))), (pc.zeros((2, 2)), pc.identity(2))))
print(type(BM).__name__, BM.shape, BM.block_rows, BM.block_cols)   # BlockMatrix (4, 4) 2 2
print(BM.row_partitions)                                           # [0, 2, 4]
print(BM[0, 1])                                                    # 2.0

R = 2 * BM + BM            # a BlockMatrix, block by block
print(np.asarray(R))
# [ [ 3.  6.  0.  0.]
#   [ 9. 12.  0.  0.]
#   [ 0.  0.  3.  0.]
#   [ 0.  0.  0.  3.]]
print(pc.trace(BM), pc.det(BM))                                    # 7.0 -2.0
```

## See also

* [[docs/functions/pycauset.matrix.md|pycauset.matrix]]: builds a block matrix from a grid
* [[docs/classes/matrix/pycauset.MatrixBase.md|MatrixBase]]: the single-matrix classes
* [[guides/Matrix Guide.md|Matrix Guide]]: block matrices in full
* [[internals/Block Matrices.md|Block Matrices]] (internals)
