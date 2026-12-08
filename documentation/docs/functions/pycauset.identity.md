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

I5 = pc.identity(5)
I35 = pc.identity([3, 5])
assert I35.shape == (3, 5) and I5[2, 2] == 1.0
```

## See also

* [[docs/functions/pycauset.diag.md|pycauset.diag]]: a diagonal matrix
