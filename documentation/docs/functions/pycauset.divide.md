---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.divide

```python
pycauset.divide(a, b)
```

The element-wise quotient `a / b` with NumPy's broadcasting (the `/` operator's function form).

Matrices, vectors, NumPy arrays and nested lists are accepted (array-likes are imported); one
operand may be a scalar. Shapes broadcast as NumPy's (equal or 1 per axis; a 1-D array or
vector is a row). The result keeps a structure when the operation does (two triangles: a
triangle).
Two integer or bool operands give the float that holds both: float32 for bool and 8 / 16-bit
integers, float64 for 32 / 64-bit (NumPy: float64 always). A NumPy integer scalar divisor
counts by its dtype (`int8 A / np.int8(3)` is float32); a Python `int` as 64-bit (float64).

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
out = pc.divide(A, np.ones(3) * 2)
np.testing.assert_allclose(np.asarray(out), np.divide(np.arange(6.0).reshape(2, 3), np.ones(3) * 2))
```

## See also

* [[docs/functions/pycauset.matmul.md|pycauset.matmul]]: the matrix product
