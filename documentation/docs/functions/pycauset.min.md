---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.min

```python
pycauset.min(a, axis=None, out=None, keepdims=<no value>, initial=<no value>, where=True)
```

NumPy's `min`: the smallest element of a matrix or vector. Also the method `A.min()`.

Exact for every dtype: an `int` for integers (int64 / uint64 beyond 2**53 included), a `bool`
for bool, a `float` for real floats, a `complex` in NumPy's lexicographic order. As NumPy, nan if
any element is nan, a structured class's implicit zeros count, and empty input raises. Every
structure and view is read in place (a causal matrix from its bit count). The answer is kept
with the object until it changes, saved with it, and is what `A.value_bounds` reports.

## Parameters

* **a** (*matrix, vector or array-like*): The operand.
* **axis** (*int or None*): `None`: the whole array; `0` each column, `1` (or `-1`) each row (a vector in the dtype).
* **out** (*None*): Not supported.
* **keepdims** (*bool*): With an axis: the result as a 1 x n (axis 0) or n x 1 (axis 1) matrix.
* **initial** (*<no value>*): Not supported.
* **where** (*bool*): Only True.

## Returns

* **int, bool, float, complex or DenseVector**: The smallest element (along an axis: a vector of the operand's dtype).

## Raises

* **ValueError**: Empty input.
* **TypeError**: A keyword other than its default.

## Examples

```python
import pycauset as pc

C = pc.causal_matrix(4)
assert pc.min(C) == False   # the zeros below the diagonal
```

## See also

* [[docs/functions/pycauset.max.md|pycauset.max]]: the largest element
* [[docs/functions/pycauset.sum.md|pycauset.sum]]: the sum of all elements, or along an axis
* [[docs/functions/pycauset.norm.md|pycauset.norm]]: vector and matrix norms
* [[guides/Value Bounds.md|Value Bounds]]
