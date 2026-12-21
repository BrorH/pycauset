---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.flip

```python
pycauset.flip(m, axis=None)
```

NumPy's `flip`: the elements in reverse order along `axis` (both axes with None), as a copy.

Every class, dtype and view (a gather through the row reader); a matrix gives a
`DenseMatrix`, a vector a `DenseVector`. NumPy returns a view; PyCauset a copy.

## Parameters

* **m** (*matrix, vector or array-like*): The values.
* **axis** (*int, tuple of ints or None*): The axes to reverse.

## Returns

* **DenseMatrix or DenseVector**: Of `m`'s dtype.

## Raises

* **numpy.exceptions.AxisError**: An axis beyond `m`'s dimensions.

## Examples

```python
import pycauset as pc

print(pc.flip(pc.vector([1, 2, 3])))  # [3 2 1]
```

## See also

* [[docs/functions/pycauset.flipud.md|pycauset.flipud]]: reverse the rows
* [[docs/functions/pycauset.fliplr.md|pycauset.fliplr]]: reverse the columns
