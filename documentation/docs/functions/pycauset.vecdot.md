---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.vecdot

```python
pycauset.vecdot(a, b)
```

The conjugate dot product `sum(conj(a) * b)` (NumPy's `vecdot` of two vectors).

For real vectors this is `dot`. Computed as `a.conj().dot(b)` (the conjugate is an O(1) view).

## Parameters

* **a** (*vector*): Conjugated.
* **b** (*vector*): The other vector.

## Returns

* **int, float or complex**: An exact `int` for integer vectors, `float` for real, `complex` for complex.

## Examples

```python
import pycauset as pc

a = pc.vector([1 + 1j, 2 + 0j])
b = pc.vector([1 - 1j, 3 + 0j])
assert pc.vecdot(a, b) == (1 - 1j) * (1 - 1j) + 6
```

## See also

* [[docs/functions/pycauset.dot.md|pycauset.dot]]: NumPy's dot
* [[docs/functions/pycauset.norm.md|pycauset.norm]]: vector and matrix norms
* [[docs/functions/pycauset.outer.md|pycauset.outer]]: the outer product of two vectors
* [[docs/functions/pycauset.cross.md|pycauset.cross]]: the cross product of two 3-vectors
