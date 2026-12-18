---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.triu

```python
pycauset.triu(m, k=0)
```

NumPy's `triu`: the elements on and above the `k`-th diagonal, zero below.

A square matrix with `k = 0` (or `k = 1`) gives a `TriangularMatrix` (with its diagonal, or
strictly upper): half the storage. Other `k` and rectangular matrices give a `DenseMatrix`.
Every class, dtype and view; a transposed vector is its 1 x n matrix.

## Parameters

* **m** (*matrix or array-like*): 2-D.
* **k** (*int*): The diagonal: 0 the main one, > 0 above it, < 0 below it.

## Returns

* **TriangularMatrix or DenseMatrix**: Of `m`'s dtype.

## Raises

* **ValueError**: A 1-D input (NumPy broadcasts it to a square; PyCauset asks for a matrix).

## Examples

```python
import pycauset as pc

A = pc.matrix([ [1, 2, 3], [4, 5, 6], [7, 8, 9] ])
U = pc.triu(A)
print(type(U).__name__)  # TriangularMatrix
print(pc.triu(A, -1))
# [ [1 2 3]
#   [4 5 6]
#   [0 8 9] ]
```

## See also

* [[docs/functions/pycauset.tril.md|pycauset.tril]]: the lower triangle
* [[docs/functions/pycauset.tri.md|pycauset.tri]]: a triangle of ones
