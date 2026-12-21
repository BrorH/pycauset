---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.argmax

```python
pycauset.argmax(a, axis=None, *, keepdims=False)
```

The position of the largest element: in the flattened (row-major) order, or along each row
or column (NumPy's `argmax`). Also the method `x.argmax(axis)`.

The first occurrence wins; a nan is larger than everything (the first nan); complex numbers in
NumPy's lexicographic order. Every structure and view is read in place (a causal matrix by its
first set bit, a transpose in its own row-major order).

## Parameters

* **a** (*vector, matrix or array-like*): The operand.
* **axis** (*int or None*): `None`: the flat index; `0` the row of each column's maximum, `1` (or `-1`) the column of each row's.
* **keepdims** (*bool*): With an axis: the positions as a 1 x n (axis 0) or n x 1 (axis 1) matrix.

## Returns

* **int or DenseVector**: The position (along an axis an int64 vector).

## Raises

* **ValueError**: Empty input (along an axis: an empty line).

## Examples

```python
import pycauset as pc

A = pc.matrix([ [1, 7], [7, 2] ])
print(pc.argmax(A))          # 1
print(pc.argmax(A, axis=0))  # [1 0]
```

## See also

* [[docs/functions/pycauset.argmin.md|pycauset.argmin]]: the position of the smallest element
* [[docs/functions/pycauset.max.md|pycauset.max]]: the largest element
