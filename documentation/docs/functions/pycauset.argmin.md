---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.argmin

```python
pycauset.argmin(a, axis=None, *, keepdims=False)
```

The position of the smallest element: in the flattened (row-major) order, or along each row
or column (NumPy's `argmin`). Also the method `x.argmin(axis)`.

The first occurrence wins; a nan is smaller than everything (the first nan); complex numbers in
NumPy's lexicographic order.

## Parameters

* **a** (*vector, matrix or array-like*): The operand.
* **axis** (*int or None*): `None`: the flat index; `0` the row of each column's minimum, `1` (or `-1`) the column of each row's.
* **keepdims** (*bool*): With an axis: the positions as a 1 x n (axis 0) or n x 1 (axis 1) matrix.

## Returns

* **int or DenseVector**: The position (along an axis an int64 vector).

## Raises

* **ValueError**: Empty input (along an axis: an empty line).

## Examples

```python
import pycauset as pc

C = pc.causal_matrix(3)
print(pc.argmin(C))  # 0
```

## See also

* [[docs/functions/pycauset.argmax.md|pycauset.argmax]]: the position of the largest element
* [[docs/functions/pycauset.min.md|pycauset.min]]: the smallest element
