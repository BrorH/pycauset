---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.flipud

```python
pycauset.flipud(m)
```

NumPy's `flipud`: the rows in reverse order (a vector reversed), as a copy.

## Parameters

* **m** (*matrix, vector or array-like*): The values.

## Returns

* **DenseMatrix or DenseVector**: Of `m`'s dtype.

## Examples

```python
import pycauset as pc

print(pc.flipud(pc.matrix([ [1, 2], [3, 4] ])))
# [ [3 4]
#   [1 2] ]
```

## See also

* [[docs/functions/pycauset.fliplr.md|pycauset.fliplr]]: reverse the columns
* [[docs/functions/pycauset.flip.md|pycauset.flip]]: reverse along any axes
