---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.determinant

```python
pycauset.determinant(a)
```

The determinant of a square matrix (NumPy's `linalg.det`; `det` and `determinant` are two names for it).

LU in the LAPACK dtype; structured classes use their structure (a triangular matrix multiplies
its diagonal). Every dtype, structure and view, in NumPy's LAPACK dtype: integers and bool in float64,
float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
in complex64, complex128 as is.

## Parameters

* **a** (*matrix or array-like*): Square.

## Returns

* **float or complex**: `complex` for complex matrices, `float` otherwise.

## Raises

* **numpy.linalg.LinAlgError**: Not square.

## Examples

```python
import pycauset as pc

A = pc.matrix([ [4.0, 1.0], [2.0, 3.0] ])
# det and determinant are one function
print(pc.det(A))  # 10.0
# a diagonal matrix: the product of the diagonal
print(pc.det(pc.diag([2.0, 3.0, 4.0])))  # 24.0
# integer input gives a float, as in NumPy
print(pc.det(pc.matrix([ [1, 2], [3, 4] ])))  # -2.0
```

## See also

* [[docs/functions/pycauset.slogdet.md|pycauset.slogdet]]: sign and log of the determinant (no overflow)
* [[docs/functions/pycauset.lu.md|pycauset.lu]]: the LU decomposition with pivoting
* [[docs/functions/pycauset.inv.md|pycauset.inv]]: the matrix inverse
* [[docs/functions/pycauset.trace.md|pycauset.trace]]: the sum of the diagonal
* [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
