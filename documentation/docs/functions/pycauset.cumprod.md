---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.cumprod

```python
pycauset.cumprod(a, axis=None, dtype=None, out=None)
```

The running product along an axis, or of every element in C order (NumPy's `cumprod`). Also the method `x.cumprod(axis)`.

Element k of a line is the product of its elements 0 .. k. Every structure and view is read in place, in stored order (a causal matrix's
bits, a triangle's structural zeros, a transpose as stored). Integers are exact and never wrap:
past the result dtype (int64 for signed and bool input, uint64 for unsigned) it raises
`OverflowError` where NumPy wraps. Floats run in NumPy's order, every prefix rounded to the
result dtype (a float16 scan is rounded at each element, as NumPy's). Along the rows of an upper
triangle or a diagonal the result is upper triangular (along the columns of a lower one, lower).

## Parameters

* **a** (*vector, matrix or array-like*): The operand.
* **axis** (*int or None*): `None`: the elements in C order (a vector of `rows * cols` values); `0` down each column, `1` (or `-1`) along each row.
* **dtype** (*dtype, optional*): The result dtype: one the operand casts to safely (NumPy's `can_cast(..., "safe")`); the default is NumPy's.
* **out** (*matrix or vector, optional*): Written with the result (its class, dtype and shape exactly).

## Returns

* **DenseMatrix, TriangularMatrix or DenseVector**: The running values, the operand's shape (a vector for `axis=None`).

## Raises

* **OverflowError**: An integer running value past the result dtype.
* **TypeError**: A `dtype` the operand does not cast to safely, or bool.

## Examples

```python
import pycauset as pc

A = pc.matrix([ [1, 2], [3, 4] ])
print(pc.cumprod(A, axis=1))  # [ [ 1  2] [ 3 12] ]
print(pc.cumprod(A))          # [ 1  2  6 24]
```

## See also

* [[docs/functions/pycauset.prod.md|pycauset.prod]]: the product of all elements, or along an axis
* [[docs/functions/pycauset.nancumprod.md|pycauset.nancumprod]]: the same with nan as 1
