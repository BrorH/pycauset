---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.mean

```python
pycauset.mean(a, axis=None, keepdims=False)
```

The mean of all elements, or of each row or column (NumPy's `mean`): the sum over the count.
Also the method `x.mean(axis)`.

## Parameters

* **a** (*vector, matrix or array-like*): The operand.
* **axis** (*int or None*): `None`: every element; `0` each column, `1` (or `-1`) each row.
* **keepdims** (*bool*): With an axis: the result as a 1 x n (axis 0) or n x 1 (axis 1) matrix.

## Returns

* **float, complex or DenseVector**: The mean (NumPy's dtype along an axis: float64 for integers and bool, else the input's).

## Examples

```python
import pycauset as pc

print(pc.mean(pc.matrix([ [1, 2], [3, 4] ]), axis=0))  # [2. 3.]
```

## See also

* [[docs/functions/pycauset.sum.md|pycauset.sum]]: the sum of all elements, or along an axis
* [[docs/functions/pycauset.nanmean.md|pycauset.nanmean]]: the mean of the values that are not nan
