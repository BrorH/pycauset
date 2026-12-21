---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.vstack

```python
pycauset.vstack(tup, *, dtype=None, casting='same_kind')
```

NumPy's `vstack`: join along the rows (a vector is one row), as a `BlockMatrix` grid.

## Parameters

* **tup** (*sequence of matrices, vectors or array-likes*): At least one.
* **dtype** (*str, type or None*): The result's dtype.
* **casting** (*str*): "same_kind" only.

## Returns

* **BlockMatrix**: A grid of one block column.

## Raises

* **ValueError**: As `concatenate`.

## Examples

```python
import pycauset as pc

print(pc.vstack([pc.vector([1, 2]), pc.vector([3, 4])]).shape)  # (2, 2)
```

## See also

* [[docs/functions/pycauset.concatenate.md|pycauset.concatenate]]: join along an axis
* [[docs/functions/pycauset.hstack.md|pycauset.hstack]]: join along the columns
