---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.argwhere

```python
pycauset.argwhere(a)
```

The indices of the non-zero elements as rows of a matrix (NumPy's `argwhere`).

An int64 matrix with one row per non-zero element and one column per dimension (n x 2 for a
matrix, n x 1 for a vector), in row-major order. Written directly by the index tool: no pair
of index vectors is made first.

## Parameters

* **a** (*matrix, vector or array-like*): The operand.

## Returns

* **DenseMatrix**: int64, (number of non-zeros) x (dimensions of `a`).

## Examples

```python
import pycauset as pc

A = pc.matrix([ [0, 2], [3, 0] ])
print(pc.argwhere(A))  # [ [0 1] [1 0] ]
```

## See also

* [[docs/functions/pycauset.nonzero.md|pycauset.nonzero]]: the same positions as one vector per dimension
