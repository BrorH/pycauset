---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.tri

```python
pycauset.tri(N, M=None, k=0, dtype='float64')
```

NumPy's `tri`: ones on and below the `k`-th diagonal, zeros elsewhere.

Square with `k = 0` or `k = -1`: a lower `TriangularMatrix` (a transposed upper one) of ones;
otherwise a `DenseMatrix`.

## Parameters

* **N** (*int*): Rows.
* **M** (*int or None*): Columns (default N).
* **k** (*int*): The diagonal: 0 the main one, > 0 above it, < 0 below it.
* **dtype** (*str or type*): The element type (float64, as NumPy's).

## Returns

* **TriangularMatrix or DenseMatrix**: Of the dtype.

## Raises

* **TypeError**: A size that is not an integer, or an unknown dtype.

## Examples

```python
import pycauset as pc

print(pc.tri(3, dtype="int8"))
# [ [1 0 0]
#   [1 1 0]
#   [1 1 1] ]
```

## See also

* [[docs/functions/pycauset.tril.md|pycauset.tril]]: the lower triangle of a matrix
* [[docs/functions/pycauset.eye.md|pycauset.eye]]: ones on one diagonal
