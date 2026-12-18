---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.prod

```python
pycauset.prod(a, axis=None, keepdims=False)
```

The product of all elements, or of each row or column (NumPy's `prod`). Also the method
`x.prod(axis)`.

Every structure and view is read in place: a triangle's structural zeros make its product 0, a
repeated value (bits, a constant) is a power. Integers are exact and never wrap: past int64
(signed and bool input) or uint64 (unsigned input) it raises `OverflowError` where NumPy wraps.
Floats are multiplied in double precision, complex numbers in complex128 (NumPy's
`(ac - bd) + (ad + bc)i`), in an order fixed by the shape.

## Parameters

* **a** (*vector, matrix or array-like*): The operand.
* **axis** (*int or None*): `None`: every element; `0` each column, `1` (or `-1`) each row.
* **keepdims** (*bool*): With an axis: the result as a 1 x n (axis 0) or n x 1 (axis 1) matrix.

## Returns

* **int, float, complex or DenseVector**: With `axis=None` an exact `int` (integer and bool input), `float` or `complex`; along an axis a vector of NumPy's dtype (int64 / uint64 for integers and bool, else the input's).

## Raises

* **OverflowError**: An integer product past int64 (uint64 for unsigned input).

## Examples

```python
import pycauset as pc

A = pc.matrix([ [1, 2], [3, 4] ])
print(pc.prod(A))          # 24
print(pc.prod(A, axis=0))  # [3 8]
```

## See also

* [[docs/functions/pycauset.sum.md|pycauset.sum]]: the sum of all elements, or along an axis
