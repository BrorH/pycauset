---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.eye

```python
pycauset.eye(N, M=None, k=0, dtype='float64')
```

NumPy's `eye`: ones on the `k`-th diagonal, zeros elsewhere.

`k = 0` gives an `IdentityMatrix` (nothing stored; square or rectangular); another `k` a
`DenseMatrix`.

## Parameters

* **N** (*int*): Rows.
* **M** (*int or None*): Columns (default N).
* **k** (*int*): The diagonal: 0 the main one, > 0 above it, < 0 below it.
* **dtype** (*str or type*): The element type (float64, as NumPy's).

## Returns

* **IdentityMatrix or DenseMatrix**: Of the dtype.

## Raises

* **TypeError**: A size that is not an integer, or an unknown dtype.

## Examples

```python
import pycauset as pc

print(type(pc.eye(3)).__name__)  # IdentityMatrix
print(pc.eye(2, 3, k=1, dtype="int8"))
# [ [0 1 0]
#   [0 0 1] ]
```

## See also

* [[docs/functions/pycauset.identity.md|pycauset.identity]]: the identity matrix
* [[docs/functions/pycauset.tri.md|pycauset.tri]]: a triangle of ones
