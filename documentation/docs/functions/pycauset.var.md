---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.var

```python
pycauset.var(a, axis=None, ddof=0, keepdims=False)
```

The variance of all elements, or of each row or column (NumPy's `var`). Also the method
`x.var(axis, ddof=...)`.

`sum(|x - mean|**2) / (n - ddof)` in double precision, in one pass over the values (each
span's mean and squared deviations about a value of the data, joined as Chan et al.; NumPy's
value to rounding, also far from zero; a
complex input gives a real result). With `n - ddof <= 0` it warns, as NumPy
("Degrees of freedom <= 0 for slice"), and gives inf (nan for no spread).

## Parameters

* **a** (*vector, matrix or array-like*): The operand.
* **axis** (*int or None*): `None`: every element; `0` each column, `1` (or `-1`) each row.
* **ddof** (*int or float*): Delta degrees of freedom: the divisor is `n - ddof`.
* **keepdims** (*bool*): With an axis: the result as a 1 x n (axis 0) or n x 1 (axis 1) matrix.

## Returns

* **float or DenseVector**: The variance (along an axis a vector: float16 / float32 for that precision of float or complex input, float64 otherwise).

## Examples

```python
import pycauset as pc

A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
print(pc.var(A))          # 1.25
print(pc.var(A, axis=0, ddof=1))  # [2. 2.]
```

## See also

* [[docs/functions/pycauset.std.md|pycauset.std]]: the standard deviation
