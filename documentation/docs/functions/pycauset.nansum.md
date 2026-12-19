---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.nansum

```python
pycauset.nansum(a, axis=None, keepdims=False)
```

The sum with every nan counted as zero (NumPy's `nansum`): of all elements, or of each row
or column. All nan (or empty) sums to 0. Integers have no nan: `sum`.

## Parameters

* **a** (*vector, matrix or array-like*): The operand.
* **axis** (*int or None*): `None`: every element; `0` each column, `1` (or `-1`) each row.
* **keepdims** (*bool*): With an axis: the result as a 1 x n (axis 0) or n x 1 (axis 1) matrix.

## Returns

* **int, float, complex or DenseVector**: As `sum`.

## Examples

```python
import pycauset as pc

print(pc.nansum(pc.vector([1.0, float("nan"), 2.0])))  # 3.0
```

## See also

* [[docs/functions/pycauset.sum.md|pycauset.sum]]: the sum, nan included
* [[docs/functions/pycauset.nanmean.md|pycauset.nanmean]]: the mean of the values that are not nan
