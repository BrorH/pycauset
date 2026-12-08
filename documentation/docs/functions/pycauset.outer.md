---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.outer

```python
pycauset.outer(a, b)
```

The outer product of two vectors: `out[i, j] = a[i] * b[j]`, a dense matrix.

Any dtype and view of either vector; the lengths may differ. Array-likes are flattened, as
NumPy does. Integer results are exact (the dtype widens instead of wrapping).

## Parameters

* **a** (*vector or array-like*): The first vector.
* **b** (*vector or array-like*): The second vector.

## Returns

* **DenseMatrix**: Of shape `(len(a), len(b))`, in NumPy's multiply dtype or a wider integer.

## Raises

* **TypeError**: A PyCauset matrix operand.

## Examples

```python
import pycauset as pc

M = pc.outer(pc.vector([1.0, 2.0]), pc.vector([3.0, 4.0]))
assert M[1, 1] == 8.0
```

## See also

* [[docs/functions/pycauset.vecdot.md|pycauset.vecdot]]: the inner product
