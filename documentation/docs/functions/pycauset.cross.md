---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.cross

```python
pycauset.cross(a, b)
```

The cross product of two vectors of length 3.

Integer results are exact (the dtype widens instead of wrapping).

## Parameters

* **a** (*vector*): Length 3.
* **b** (*vector*): Length 3.

## Returns

* **DenseVector**: Length 3, in NumPy's multiply dtype or a wider integer.

## Raises

* **ValueError**: A length other than 3.
* **TypeError**: Two bool vectors (NumPy's subtract rejects bool).

## Examples

```python
import pycauset as pc

c = pc.cross(pc.vector([1.0, 0.0, 0.0]), pc.vector([0.0, 1.0, 0.0]))
assert list(c) == [0.0, 0.0, 1.0]
```

## See also

* [[docs/functions/pycauset.vecdot.md|pycauset.vecdot]]: the conjugate dot product of two vectors
* [[docs/functions/pycauset.outer.md|pycauset.outer]]: the outer product of two vectors
* [[docs/functions/pycauset.dot.md|pycauset.dot]]: NumPy's dot
