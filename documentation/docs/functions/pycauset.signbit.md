---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.signbit

```python
pycauset.signbit(x, out=None)
```

Element-wise whether the sign bit is set (bool; True for -0.0): `np.signbit` on PyCauset objects.

`np.signbit(M)` calls this too. The result is bool for every dtype, as NumPy's (a bool
triangle or a dense bool result is stored as bits); a complex value is nan or infinite where
a part is.
A triangle, a diagonal or an identity keeps its class (f(0) = 0); a symmetric matrix stays symmetric, and an antisymmetric or Hermitian one keeps or
changes its class by the function's symmetry (`sin` keeps antisymmetry, `cos` makes it
symmetric).

## Parameters

* **x** (*matrix, vector or array-like*): The input; its view (transpose, factor, conjugation, window) is applied.
* **out** (*matrix or vector, optional*): Where the result is written: a PyCauset object of exactly the result's class, dtype and shape (TypeError / ValueError otherwise; no casting). Returned.

## Returns

* **matrix or vector**: f of every element.

## Raises

* **TypeError**: For a complex input: NumPy has no loop for it.
