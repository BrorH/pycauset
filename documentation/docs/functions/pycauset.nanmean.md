---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.nanmean

```python
pycauset.nanmean(a, axis=None, keepdims=False)
```

The mean of the elements that are not nan (NumPy's `nanmean`): of all elements, or of each
row or column. Where every element is nan: nan, with NumPy's RuntimeWarning ("Mean of empty
slice"). Integers have no nan: `mean`.

## Parameters

* **a** (*vector, matrix or array-like*): The operand.
* **axis** (*int or None*): `None`: every element; `0` each column, `1` (or `-1`) each row.
* **keepdims** (*bool*): With an axis: the result as a 1 x n (axis 0) or n x 1 (axis 1) matrix.

## Returns

* **float, complex or DenseVector**: As `mean`.

## Examples

```python
import pycauset as pc

print(pc.nanmean(pc.vector([1.0, float("nan"), 2.0])))  # 1.5
```

## See also

* [[docs/functions/pycauset.mean.md|pycauset.mean]]: the mean, nan included
* [[docs/functions/pycauset.nansum.md|pycauset.nansum]]: the sum with nan as 0
