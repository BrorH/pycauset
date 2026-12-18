---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.flatnonzero

```python
pycauset.flatnonzero(a)
```

The flat indices of the non-zero elements (NumPy's `flatnonzero`): `i * cols + j`.

## Parameters

* **a** (*matrix, vector or array-like*): The operand.

## Returns

* **DenseVector**: int64, in row-major order.

## Examples

```python
import pycauset as pc

A = pc.matrix([ [0, 2], [3, 0] ])
print(pc.flatnonzero(A))  # [1 2]
```

## See also

* [[docs/functions/pycauset.nonzero.md|pycauset.nonzero]]: the positions as one vector per dimension
