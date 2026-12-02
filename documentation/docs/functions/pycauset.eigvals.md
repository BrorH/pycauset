<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.eigvals

```python
pycauset.eigvals(a)
```

The eigenvalues of a general square matrix (NumPy's `linalg.eigvals`).

Every dtype, structure and view, in NumPy's LAPACK dtype: integers and bool in float64,
float16 / float32 in float32, complex_float16 / complex_float32 in complex64, complex128 as
is. LAPACK `?geev`; a triangular, diagonal or identity matrix's eigenvalues are its diagonal
entries (exact, no solve). For symmetric or Hermitian input prefer `eigvalsh`.

## Parameters

* **a** (*matrix or array-like*): Square.

## Returns

* **DenseVector**: Complex (complex64 or complex128), in LAPACK's order (a triangular, diagonal or identity matrix: the diagonal's order; NumPy promises no order either).

## Raises

* **numpy.linalg.LinAlgError**: Not square, or an element is inf or nan.

## Examples

```python
import pycauset as pc

w = pc.eigvals(pc.matrix([ [2.0, 1.0], [0.0, 3.0] ]))
assert sorted(x.real for x in w) == [2.0, 3.0]
```

## See also

* [[docs/functions/pycauset.eig.md|pycauset.eig]]: with the eigenvectors
* [[docs/functions/pycauset.eigvalsh.md|pycauset.eigvalsh]]: symmetric / Hermitian
