---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.inner

```python
pycauset.inner(a, b)
```

The inner product over the last axes (NumPy's `inner`): `a @ b.T` for matrices.

Two vectors: their dot product (no conjugation), as `dot`. A matrix and a vector: `a @ v`
(`inner(v, B)` is `B @ v`). Two matrices: `a @ b.T`, of shape `(a.rows(), b.rows())`, read
through the transposed view (no copy). The dtype and exactness are `matmul`'s. A scalar
operand scales the other.

## Parameters

* **a** (*matrix, vector, array-like or scalar*): The left operand.
* **b** (*matrix, vector, array-like or scalar*): The right operand; its last axis has the length of `a`'s.

## Returns

* **scalar, vector or matrix**: NumPy's shape: `a`'s leading axis, then `b`'s.

## Raises

* **ValueError**: Last axes of different lengths.

## Examples

```python
import numpy as np
import pycauset as pc

A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
B = pc.matrix([ [5.0, 6.0], [7.0, 8.0], [9.0, 0.0] ])
np.testing.assert_allclose(np.asarray(pc.inner(A, B)), np.inner(np.asarray(A), np.asarray(B)))
print(pc.inner(pc.vector([1.0, 2.0]), pc.vector([3.0, 4.0])))  # 11.0
```

## See also

* [[docs/functions/pycauset.dot.md|pycauset.dot]]: NumPy's dot
* [[docs/functions/pycauset.tensordot.md|pycauset.tensordot]]: sums over chosen axes
* [[docs/functions/pycauset.vecdot.md|pycauset.vecdot]]: the conjugate dot product of two vectors
