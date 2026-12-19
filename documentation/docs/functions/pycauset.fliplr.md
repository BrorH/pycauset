---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.fliplr

```python
pycauset.fliplr(m)
```

NumPy's `fliplr`: the columns in reverse order, as a copy.

## Parameters

* **m** (*matrix or array-like*): 2-D.

## Returns

* **DenseMatrix**: Of `m`'s dtype.

## Raises

* **ValueError**: A 1-D input (NumPy's message).

## Examples

```python
import pycauset as pc

print(pc.fliplr(pc.matrix([ [1, 2], [3, 4] ])))
# [ [2 1]
#   [4 3] ]
```

## See also

* [[docs/functions/pycauset.flipud.md|pycauset.flipud]]: reverse the rows
* [[docs/functions/pycauset.flip.md|pycauset.flip]]: reverse along any axes
