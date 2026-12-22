---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.log1p

```python
pycauset.log1p(x, out=None)
```

Element-wise log(1 + x), accurate near 0: `np.log1p` on PyCauset objects.

`np.log1p(M)` calls this too. Values, result dtype and nan / inf follow NumPy (an integer or
bool input gives NumPy's float dtype: float16 from bool, int8 and uint8, float32 from int16
and uint16, float64 from wider integers); exp, log, the trigonometric functions and their
relatives come from the platform's C library, within 4 units in the last place of NumPy's.
A triangle, a diagonal or an identity keeps its class (f(0) = 0); a symmetric matrix stays symmetric, and an antisymmetric or Hermitian one keeps or
changes its class by the function's symmetry (`sin` keeps antisymmetry, `cos` makes it
symmetric).

## Parameters

* **x** (*matrix, vector or array-like*): The input; its view (transpose, factor, conjugation, window) is applied.
* **out** (*matrix or vector, optional*): Where the result is written: a PyCauset object of exactly the result's class, dtype and shape (TypeError / ValueError otherwise; no casting). Returned.

## Returns

* **matrix or vector**: f of every element.
