---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.hstack

```python
pycauset.hstack(tup, *, dtype=None, casting='same_kind')
```

NumPy's `hstack`: join along the columns (vectors end to end), as `concatenate`.

## Parameters

* **tup** (*sequence of matrices, vectors or array-likes*): At least one.
* **dtype** (*str, type or None*): The result's dtype.
* **casting** (*str*): "same_kind" only.

## Returns

* **BlockMatrix or DenseVector**: A grid of the matrices; a new vector for vectors.

## Raises

* **ValueError**: As `concatenate`.

## Examples

```python
import pycauset as pc

A = pc.matrix([ [1], [2] ])
print(pc.hstack([A, A]).shape)  # (2, 2)
```

## See also

* [[docs/functions/pycauset.concatenate.md|pycauset.concatenate]]: join along an axis
* [[docs/functions/pycauset.vstack.md|pycauset.vstack]]: join along the rows
