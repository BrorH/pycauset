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

* **DenseMatrix**: Of shape `(len(a), len(b))`, in the dtype of `a * b` (PyCauset's: float32 with float64 is float32), integers wider where a product needs it.

## Raises

* **TypeError**: A PyCauset matrix operand.

## Examples

```python
import pycauset as pc

print(pc.outer(pc.vector([1.0, 2.0]), pc.vector([3.0, 4.0, 5.0])))
# [ [ 3.  4.  5.]
#   [ 6.  8. 10.]]
```

## See also

* [[docs/functions/pycauset.dot.md|pycauset.dot]]: NumPy's dot
* [[docs/functions/pycauset.matmul.md|pycauset.matmul]]: the matrix product
* [[docs/functions/pycauset.cross.md|pycauset.cross]]: the cross product of two 3-vectors
