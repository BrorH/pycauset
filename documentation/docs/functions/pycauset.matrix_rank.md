---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.matrix_rank

```python
pycauset.matrix_rank(a, tol=None)
```

The numerical rank: the number of singular values above `tol` (NumPy's `linalg.matrix_rank`).

`matrix_rank` and `rank` are two names for it. Every dtype, structure and view.

## Parameters

* **a** (*matrix, vector or array-like*): Any shape; a vector (1-D) has rank 1 unless every element is zero, as NumPy.
* **tol** (*float or None*): The threshold; `None` is NumPy's, `max(s) * max(m, n) * eps`.

## Returns

* **int**: The rank.

## Raises

* **numpy.linalg.LinAlgError**: An infinite or nan element ("SVD did not converge").

## Examples

```python
import pycauset as pc

assert pc.matrix_rank(pc.matrix([ [1.0, 0.0], [0.0, 0.0] ])) == 1
```

## See also

* [[docs/functions/pycauset.svdvals.md|pycauset.svdvals]]: the singular values
