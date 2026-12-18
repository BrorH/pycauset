---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.lu_factor

```python
pycauset.lu_factor(a)
```

The LU factorization of `a` in compact form, `(lu, piv)` (SciPy's `linalg.lu_factor`).

`lu` holds L strictly below the diagonal (its unit diagonal is implied) and U on and above
it; `piv` the row interchanges (0-based: row i was interchanged with row `piv[i]`). Pass the
pair to `lu_solve` to solve with the same matrix again at O(n²) a right-hand side instead
of O(n³). The factorization is remembered with `a`, so `solve`, `det`, `slogdet`, `inv` and
`lu` of the same matrix factor it only once (while it is in RAM and at most 64 MB).
A singular matrix still factors (U has a zero on its diagonal). Every dtype, structure and
view, in NumPy's LAPACK dtype: integers and bool in float64, float16 / float32 in float32,
complex_float16 / complex_float32 in complex64, complex128 as is.

## Parameters

* **a** (*matrix or array-like*): m x n.

## Returns

* **tuple**: `(lu, piv)`: `lu` an m x n matrix, `piv` an int32 vector of length min(m, n).

## Examples

```python
import pycauset as pc

A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
lu, piv = pc.lu_factor(A)
print(piv)                       # row 0 was interchanged with row 1
# [1 1]
print(pc.lu_solve((lu, piv), pc.vector([5.0, 6.0])))
# [-4.   4.5]
```

## See also

* [[docs/functions/pycauset.lu_solve.md|pycauset.lu_solve]]: solve with the factorization
* [[docs/functions/pycauset.lu.md|pycauset.lu]]: the factorization as P, L, U
* [[docs/functions/pycauset.solve.md|pycauset.solve]]: the solution of a @ x = b
* [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
