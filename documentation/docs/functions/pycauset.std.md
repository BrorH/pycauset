---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.std

```python
pycauset.std(a, axis=None, ddof=0, keepdims=False)
```

The standard deviation of all elements, or of each row or column (NumPy's `std`): the
square root of `var`. Also the method `x.std(axis, ddof=...)`, so `np.std(M)` runs here.

## Parameters

* **a** (*vector, matrix or array-like*): The operand.
* **axis** (*int or None*): `None`: every element; `0` each column, `1` (or `-1`) each row.
* **ddof** (*int or float*): Delta degrees of freedom: the variance's divisor is `n - ddof`.
* **keepdims** (*bool*): With an axis: the result as a 1 x n (axis 0) or n x 1 (axis 1) matrix.

## Returns

* **float or DenseVector**: The standard deviation (along an axis a vector, as `var`).

## Examples

```python
import pycauset as pc

print(pc.std(pc.vector([1.0, 3.0])))  # 1.0
```

## See also

* [[docs/functions/pycauset.var.md|pycauset.var]]: the variance
