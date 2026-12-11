---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.identity

```python
pycauset.identity(x, dtype='float64')
```

An identity matrix (`IdentityMatrix`: no stored elements), square or rectangular.

## Parameters

* **x** (*int, sequence, matrix or vector*): `n` for n x n; `[rows, cols]` for a rectangle (ones on the diagonal up to min(rows, cols)); a matrix for its shape; a vector of length n for n x n.
* **dtype** (*str or type*): The element type (float64, as NumPy's `identity`).

## Returns

* **IdentityMatrix**: Of the dtype.

## Raises

* **TypeError**: Another `x`.

## Examples

```python
import pycauset as pc

I5 = pc.identity(5)                  # 5 x 5, nothing stored
print(type(I5).__name__, I5[2, 2], I5[2, 3])  # IdentityMatrix 1.0 0.0
print(pc.identity([2, 3]))           # rectangular
# [ [1. 0. 0.]
#   [0. 1. 0.]]
# the shape of a matrix
print(pc.identity(pc.zeros((2, 4))).shape)  # (2, 4)
```

## See also

* [[docs/functions/pycauset.I.md|pycauset.I]]: the identity class under a short name
* [[docs/functions/pycauset.diag.md|pycauset.diag]]: a diagonal matrix from a vector, or a matrix's diagonal
* [[docs/functions/pycauset.zeros.md|pycauset.zeros]]: a new matrix or vector of zeros
* [[docs/functions/pycauset.solve_triangular.md|pycauset.solve_triangular]]: one triangular solve
