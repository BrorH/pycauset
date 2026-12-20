---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.isfinite

```python
pycauset.isfinite(x, out=None)
```

Element-wise whether x is neither inf nor nan (bool): `np.isfinite` on PyCauset objects.

`np.isfinite(M)` calls this too. The result is bool for every dtype, as NumPy's (a bool
triangle or a dense bool result is stored as bits); a complex value is nan or infinite where
a part is.
A triangle, a diagonal or an identity gives a dense result (f(0) is not 0); a symmetric matrix stays symmetric, and an antisymmetric or Hermitian one keeps or
changes its class by the function's symmetry (`sin` keeps antisymmetry, `cos` makes it
symmetric).

## Parameters

* **x** (*matrix, vector or array-like*): The input; its view (transpose, factor, conjugation, window) is applied.
* **out** (*matrix or vector, optional*): Where the result is written: a PyCauset object of exactly the result's class, dtype and shape (TypeError / ValueError otherwise; no casting). Returned.

## Returns

* **matrix or vector**: f of every element.
