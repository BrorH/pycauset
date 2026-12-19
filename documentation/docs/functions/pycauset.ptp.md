---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.ptp

```python
pycauset.ptp(a, axis=None, keepdims=False)
```

The range, `max - min`, of all elements or of each row or column (NumPy's `ptp`). Also the
method `x.ptp(axis)`.

From the extremes (`pc.max` / `pc.min`, kept with the object). Integers are exact: the whole
range is a Python `int` (NumPy wraps it in the dtype: int8 `[-100, 100]` gives -56 there,
200 here); along an axis a range past the dtype raises `OverflowError`. bool raises TypeError,
as NumPy (no boolean subtraction).

## Parameters

* **a** (*vector, matrix or array-like*): The operand.
* **axis** (*int or None*): `None`: every element; `0` each column, `1` (or `-1`) each row.
* **keepdims** (*bool*): With an axis: the result as a 1 x n (axis 0) or n x 1 (axis 1) matrix.

## Returns

* **int, float, complex or DenseVector**: The range (along an axis: a vector of the operand's dtype).

## Raises

* **TypeError**: bool input.
* **ValueError**: Empty input.
* **OverflowError**: Along an axis, an integer range past the dtype.

## Examples

```python
import pycauset as pc

A = pc.matrix([ [1, 5], [3, 2] ])
print(pc.ptp(A))          # 4
print(pc.ptp(A, axis=1))  # [4 1]
```

## See also

* [[docs/functions/pycauset.max.md|pycauset.max]]: the largest element
* [[docs/functions/pycauset.min.md|pycauset.min]]: the smallest element
