---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.block

```python
pycauset.block(arrays)
```

NumPy's `block`: a matrix from nested lists of blocks, as a `BlockMatrix` grid (no copy).

A list of lists is a grid: each inner list one block row, joined along the columns; the rows
joined along the rows. Block rows whose column boundaries all agree make one flat grid; others
a grid of the rows, each its own grid. A single list joins along the last axis (vectors end to
end into a new vector). A vector inside a list of lists is one row; a scalar a 1 x 1 block;
`None` a zero block of the height its block row and the width its block column give, which holds
no storage (an identity scaled by 0; a bool one is stored bits): `block([ [D1, None], [None, D2] ])`
joins two matrices. A zero block is a structural zero: products with it are 0 there, `inf` and
`nan` included (Differences from NumPy).

## Parameters

* **arrays** (*nested list of matrices, vectors, scalars, array-likes or None*): One or two levels; None (two levels only) is a zero block.

## Returns

* **BlockMatrix or DenseVector**: A grid; a new vector for one list of vectors.

## Raises

* **ValueError**: Empty lists, mismatched depths, more than two levels, or sizes that do not fit.

## Examples

```python
import pycauset as pc

A = pc.identity(2)
Z = pc.zeros((2, 2))
G = pc.block([ [A, Z], [Z, A] ])
print(type(G).__name__, G.shape)  # BlockMatrix (4, 4)
```

## See also

* [[docs/functions/pycauset.concatenate.md|pycauset.concatenate]]: join along an axis
* [[docs/functions/pycauset.matrix.md|pycauset.matrix]]: a block matrix from a grid of matrices
