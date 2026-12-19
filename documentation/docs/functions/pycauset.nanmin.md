---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.nanmin

```python
pycauset.nanmin(a, axis=None, keepdims=False)
```

The smallest element with nan passed over (NumPy's `nanmin`): of all elements, or of each
row or column. Where every element is nan: nan, with NumPy's RuntimeWarning ("All-NaN slice
encountered").

## Parameters

* **a** (*vector, matrix or array-like*): The operand.
* **axis** (*int or None*): `None`: every element; `0` each column, `1` (or `-1`) each row.
* **keepdims** (*bool*): With an axis: the result as a 1 x n (axis 0) or n x 1 (axis 1) matrix.

## Returns

* **int, bool, float, complex or DenseVector**: As `min`.

## Raises

* **ValueError**: Empty input.

## Examples

```python
import pycauset as pc

print(pc.nanmin(pc.vector([1.0, float("nan"), 2.0])))  # 1.0
```

## See also

* [[docs/functions/pycauset.min.md|pycauset.min]]: the smallest element, nan if any is
* [[docs/functions/pycauset.nanmax.md|pycauset.nanmax]]: the largest element with nan passed over
