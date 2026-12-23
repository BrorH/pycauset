---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.kron

```python
pycauset.kron(a, b)
```

The Kronecker product (NumPy's `kron`): the blocks `a[i, j] * b`, as a dense matrix.

`out[i*p + k, j*q + l] = a[i, j] * b[k, l]` for `a` of shape `(m, n)` and `b` of shape
`(p, q)`. Any dtype, structure and view of either operand. Two vectors give a vector of
length `len(a) * len(b)`; a vector beside a matrix is a `(1, n)` row, as NumPy's. Integer
results are exact: every pair of values is multiplied, so the dtype is the one the products
need (wider than NumPy's instead of wrapping; past 64 bits `OverflowError`). A scalar operand
scales the other.

## Parameters

* **a** (*matrix, vector, array-like or scalar*): The left factor.
* **b** (*matrix, vector, array-like or scalar*): The right factor.

## Returns

* **DenseMatrix or DenseVector**: Of shape `(m*p, n*q)`, in the dtype of `a * b` (PyCauset's: float32 with float64 is float32), integers wider where a product needs it.

## Raises

* **OverflowError**: An integer product past int64 / uint64.

## Examples

```python
import numpy as np
import pycauset as pc

A = pc.matrix([ [1, 2], [3, 4] ])
B = pc.identity(2, dtype="int64")
np.testing.assert_array_equal(np.asarray(pc.kron(A, B)), np.kron(np.asarray(A), np.eye(2, dtype=np.int64)))
print(pc.kron(pc.vector([1, 10]), pc.vector([1, 2, 3])))  # [ 1  2  3 10 20 30]
```

## See also

* [[docs/functions/pycauset.outer.md|pycauset.outer]]: the outer product of two vectors
* [[docs/functions/pycauset.multiply.md|pycauset.multiply]]: the element-wise product
