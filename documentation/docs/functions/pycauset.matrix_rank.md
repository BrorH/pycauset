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

A = pc.matrix([ [1.0, 2.0], [2.0, 4.0] ])   # the second row is twice the first
print(pc.matrix_rank(A))  # 1
# rank is another name for it
print(pc.rank(pc.identity(5)))  # 5
```

## See also

* [[docs/functions/pycauset.svdvals.md|pycauset.svdvals]]: the singular values only
* [[docs/functions/pycauset.pinv.md|pycauset.pinv]]: the Moore-Penrose pseudoinverse
* [[docs/functions/pycauset.cond.md|pycauset.cond]]: the condition number
* [[docs/functions/pycauset.svd.md|pycauset.svd]]: the singular value decomposition
