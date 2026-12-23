---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.count_nonzero

```python
pycauset.count_nonzero(a, axis=None, *, keepdims=False)
```

The number of non-zero elements, or of each row or column (NumPy's `count_nonzero`).

A causal matrix is counted by its set bits (popcounts), a structured class's implicit zeros in
O(1) a row; nan counts as non-zero.

## Parameters

* **a** (*vector, matrix or array-like*): The operand.
* **axis** (*int or None*): `None`: every element; `0` each column, `1` (or `-1`) each row.
* **keepdims** (*bool*): With an axis: the counts as a 1 x n (axis 0) or n x 1 (axis 1) matrix.

## Returns

* **int or DenseVector**: The count (along an axis an int64 vector).

## Examples

```python
import pycauset as pc

C = pc.causal_matrix(4, populate=False)  # empty
print(pc.count_nonzero(C))  # 0
print(pc.count_nonzero(pc.matrix([ [0, 1], [2, 0] ]), axis=0))  # [1 1]
```

## See also

* [[docs/functions/pycauset.sum.md|pycauset.sum]]: the sum of all elements, or along an axis
