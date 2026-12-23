---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.tensordot

```python
pycauset.tensordot(a, b, axes=2)
```

The sum of products over chosen axes (NumPy's `tensordot`), for vectors and matrices.

`axes=N` sums `a`'s last N axes against `b`'s first N; a pair `(axes_a, axes_b)` names them
(one axis of `a` against each axis of `b`, in order). The result's axes are `a`'s remaining
ones, then `b`'s, at most two of them (PyCauset holds no 3-D arrays). The cases are engine
calls on the operands as they are: one summed axis is `matmul` of the operands or their
transposed views, two are `sum(a * b)` (or `a * b.T`), none is the outer product of two
vectors. Dtypes and exactness are those calls' (integer sums are exact).

## Parameters

* **a** (*matrix, vector or array-like*): The first operand.
* **b** (*matrix, vector or array-like*): The second operand.
* **axes** (*int or pair of int sequences, default 2*): The axes summed over.

## Returns

* **scalar, vector or matrix**: Of NumPy's shape.

## Raises

* **ValueError**: Summed axes of different lengths, more axes than an operand has, or a result of more than two dimensions.
* **numpy.exceptions.AxisError**: An axis outside an operand's dimensions.

## Examples

```python
import numpy as np
import pycauset as pc

A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
B = pc.matrix([ [5.0, 6.0], [7.0, 8.0] ])
print(pc.tensordot(A, B))  # 70.0, the sum of A * B
np.testing.assert_allclose(np.asarray(pc.tensordot(A, B, axes=([0], [0]))),
                           np.tensordot(np.asarray(A), np.asarray(B), axes=([0], [0])))
```

## See also

* [[docs/functions/pycauset.inner.md|pycauset.inner]]: the inner product over the last axes
* [[docs/functions/pycauset.dot.md|pycauset.dot]]: NumPy's dot
* [[docs/functions/pycauset.matmul.md|pycauset.matmul]]: the matrix product
