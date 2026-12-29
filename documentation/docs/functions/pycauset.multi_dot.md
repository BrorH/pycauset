---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.multi_dot

```python
pycauset.multi_dot(arrays)
```

The product of two or more matrices in the cheapest order (NumPy's `linalg.multi_dot`).

The order is NumPy's: the cost of each parenthesisation counted from the shapes (rows x inner
x columns per product), the cheapest chosen (three matrices by NumPy's closed form, more by
its dynamic programme, ties broken as NumPy's), then the products by `matmul`. The first
operand may be a vector (a row), and the last (a column): the result then has one dimension
less, as NumPy's. Values are `matmul`'s, with exact integers; a float or complex result has the
dtype of all the operands together, whatever the order.

## Parameters

* **arrays** (*sequence of matrices*): At least two; every one but the first and the last two-dimensional.

## Returns

* **scalar, vector or matrix**: The product.

## Raises

* **ValueError**: Fewer than two operands, or inner dimensions that differ.
* **numpy.linalg.LinAlgError**: A middle operand that is not two-dimensional.

## Examples

```python
import numpy as np
import pycauset as pc

A = pc.matrix(np.arange(6.0).reshape(3, 2))
B = pc.matrix(np.arange(8.0).reshape(2, 4))
C = pc.matrix(np.arange(4.0).reshape(4, 1))
np.testing.assert_allclose(np.asarray(pc.multi_dot([A, B, C])), np.asarray(A) @ np.asarray(B) @ np.asarray(C))
```

## See also

* [[docs/functions/pycauset.matmul.md|pycauset.matmul]]: the matrix product
* [[docs/functions/pycauset.matrix_power.md|pycauset.matrix_power]]: the power of one matrix
