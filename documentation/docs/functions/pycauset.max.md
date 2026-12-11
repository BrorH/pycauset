---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.max

```python
pycauset.max(a, axis=None, out=None, keepdims=<no value>, initial=<no value>, where=True)
```

NumPy's `max`: the largest element of a matrix or vector. Also the method `A.max()`.

Exact for every dtype: an `int` for integers (int64 / uint64 beyond 2**53 included), a `bool`
for bool, a `float` for real floats, a `complex` in NumPy's lexicographic order. As NumPy, nan if
any element is nan, a structured class's implicit zeros count, and empty input raises. Every
structure and view is read in place (a causal matrix from its bit count). The answer is kept
with the object until it changes, saved with it, and is what `A.value_bounds` reports.

## Parameters

* **a** (*matrix, vector or array-like*): The operand.
* **axis** (*None*): Only None (the whole array).
* **out** (*None*): Not supported.
* **keepdims** (*bool*): Only False.
* **initial** (*<no value>*): Not supported.
* **where** (*bool*): Only True.

## Returns

* **int, bool, float or complex**: The largest element.

## Raises

* **ValueError**: Empty input.
* **TypeError**: A keyword other than its default.

## Examples

```python
import pycauset as pc

A = pc.matrix([ [1, -7], [3, 2] ])
assert pc.max(A) == 3 and A.min() == -7
assert A.value_bounds == (-7, 3)
```

## See also

* [[docs/functions/pycauset.min.md|pycauset.min]]: the smallest element
* [[docs/functions/pycauset.sum.md|pycauset.sum]]: the sum of all elements, or along an axis
* [[docs/functions/pycauset.norm.md|pycauset.norm]]: vector and matrix norms
* [[guides/Value Bounds.md|Value Bounds]]
