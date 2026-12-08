---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.subtract

```python
pycauset.subtract(a, b)
```

The element-wise difference `a - b` with NumPy's broadcasting (the `-` operator's function form).

Matrices, vectors, NumPy arrays and nested lists are accepted (array-likes are imported); one
operand may be a scalar. Shapes broadcast as NumPy's (equal or 1 per axis; a 1-D array or
vector is a row). The result keeps a structure when the operation does (two triangles: a
triangle).
Integer results are exact: the dtype widens when the operands' values could leave NumPy's
result dtype (no wrapping; past 64 bits `OverflowError`; DType System §5.1). Bool operands
count in int8 for `+` / `-` (NumPy keeps bool); `bool * bool` stays bool.

## Parameters

* **a** (*matrix, vector, array-like or scalar*): The left operand.
* **b** (*matrix, vector, array-like or scalar*): The right operand.

## Returns

* **matrix or vector**: Of the broadcast shape.

## Raises

* **TypeError**: Two scalars, or an operand of no supported kind.
* **ValueError**: Shapes that do not broadcast.

## Examples

```python
import numpy as np
import pycauset as pc

A = pc.matrix(np.arange(6.0).reshape(2, 3))
out = pc.subtract(A, np.ones(3) * 2)
np.testing.assert_allclose(np.asarray(out), np.subtract(np.arange(6.0).reshape(2, 3), np.ones(3) * 2))
```

## See also

* [[docs/functions/pycauset.matmul.md|pycauset.matmul]]: the matrix product
