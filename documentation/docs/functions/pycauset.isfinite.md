---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.isfinite

```python
pycauset.isfinite(x)
```

Element-wise whether x is neither inf nor nan (bool): `np.isfinite` on PyCauset objects.

`np.isfinite(M)` calls this too. Values, result dtype and nan / inf follow NumPy (an integer or
bool input gives NumPy's float dtype: float16 from bool, int8 and uint8, float32 from int16
and uint16, float64 from wider integers); exp, log, the trigonometric functions and their
relatives come from the platform's C library, within 4 units in the last place of NumPy's.
A triangle, a diagonal or an identity gives a dense result (f(0) is not 0); a symmetric matrix stays symmetric, and an antisymmetric or Hermitian one keeps or
changes its class by the function's symmetry (`sin` keeps antisymmetry, `cos` makes it
symmetric).

## Parameters

* **x** (*matrix, vector or array-like*): The input; its view (transpose, factor, conjugation, window) is applied.

## Returns

* **matrix or vector**: f of every element.

## Raises

* **TypeError**: For a dtype NumPy has no loop for (np.isfinite of complex for floor, ceil, trunc and cbrt; sign of bool).
