---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.concatenate

```python
pycauset.concatenate(arrays, axis=0, out=None, *, dtype=None, casting='same_kind')
```

NumPy's `concatenate`: join matrices along an axis, as a `BlockMatrix` grid (no copy).

Matrices give a grid of them (one block column for axis 0, one block row for axis 1): O(1),
each operand's storage shared (copy on write), its class and dtype kept; the grid's dtype is
the promotion of theirs, as NumPy's. `.copy()` assembles it into one matrix. Vectors (1-D)
give a new `DenseVector` (a vector is not a grid); `axis=None` joins the raveled operands.
NumPy's shape checks and messages.

## Parameters

* **arrays** (*sequence of matrices, vectors or array-likes*): At least one, all of one dimension.
* **axis** (*int or None*): The axis to join along.
* **out** (*None*): Not supported (a value raises).
* **dtype** (*str, type or None*): The result's dtype (one the operands promote into).
* **casting** (*str*): "same_kind" only.

## Returns

* **BlockMatrix or DenseVector**: By the operands' dimension.

## Raises

* **ValueError**: No operands, mixed dimensions, or sizes that differ off the axis.
* **numpy.exceptions.AxisError**: An axis beyond the operands' dimensions.

## Examples

```python
import pycauset as pc

A = pc.matrix([ [1.0, 2.0] ])
B = pc.matrix([ [3.0, 4.0] ])
G = pc.concatenate([A, B])
print(type(G).__name__, G.shape)  # BlockMatrix (2, 2)
print(pc.concatenate([pc.vector([1, 2]), pc.vector([3])]))  # [1 2 3]
```

## See also

* [[docs/functions/pycauset.hstack.md|pycauset.hstack]]: join along the columns
* [[docs/functions/pycauset.vstack.md|pycauset.vstack]]: join along the rows
* [[docs/functions/pycauset.block.md|pycauset.block]]: a grid of matrices from nested lists
