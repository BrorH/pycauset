---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.diag

```python
pycauset.diag(v, k=0)
```

NumPy's `diag`: a diagonal matrix from a 1-D input, or a 2-D input's diagonal.

A 1-D input (a vector, list or NumPy array) gives a `DiagonalMatrix` with it on the diagonal, in
its dtype (written straight onto the diagonal: no n x n array). A 2-D input gives its `k`-th
diagonal as a vector (`diagonal(v, k)`).

## Parameters

* **v** (*vector, matrix or array-like*): 1-D or 2-D.
* **k** (*int*): The diagonal of a 2-D input (> 0 above the main one). For a 1-D input only 0 (NumPy places v on the k-th diagonal of a larger matrix; a DiagonalMatrix holds the main diagonal).

## Returns

* **DiagonalMatrix or DenseVector**: By the input.

## Raises

* **TypeError**: `k != 0` with a 1-D input.
* **ValueError**: Input of more than 2 dimensions.

## Examples

```python
import pycauset as pc

D = pc.diag([1.0, 2.0, 3.0])     # a DiagonalMatrix: 3 stored values
print(type(D).__name__)  # DiagonalMatrix
print(D)
# [ [1. 0. 0.]
#   [0. 2. 0.]
#   [0. 0. 3.]]
# the diagonal of a matrix
print(pc.diag(pc.matrix([ [1, 2], [3, 4] ])))  # [1 4]
```

## See also

* [[docs/functions/pycauset.diagonal.md|pycauset.diagonal]]: the diagonal of a matrix as a vector
* [[docs/functions/pycauset.identity.md|pycauset.identity]]: an identity matrix (no stored elements)
* [[docs/functions/pycauset.trace.md|pycauset.trace]]: the sum of the diagonal
* [[docs/functions/pycauset.matrix.md|pycauset.matrix]]: a matrix from 2-D data, or a block matrix from a grid
