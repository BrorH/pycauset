---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.eigh

```python
pycauset.eigh(a)
```

The eigenvalues and eigenvectors of a real symmetric or complex Hermitian matrix (NumPy's `linalg.eigh`).

Only the lower triangle is read (NumPy's default `UPLO='L'`). Every dtype, structure and
view, in NumPy's LAPACK dtype: integers and bool in float64,
float16 / float32 in float32, complex_float16 / complex_float32 in complex64, complex128 as is. LAPACK `?syevd` /
`?heevd`. The result is kept with the matrix (a derived value) until it changes.

## Parameters

* **a** (*matrix or array-like*): Square.

## Returns

* **tuple**: `(w, v)`: `w` the real eigenvalues, ascending (float32 or float64); `v` a matrix whose columns are the orthonormal eigenvectors, in the LAPACK dtype.

## Raises

* **numpy.linalg.LinAlgError**: Not square.

## Examples

```python
import pycauset as pc

w, v = pc.eigh(pc.matrix([ [2.0, 1.0], [1.0, 2.0] ]))
assert list(w) == [1.0, 3.0]
```

## See also

* [[docs/functions/pycauset.eigvalsh.md|pycauset.eigvalsh]]: the eigenvalues only
* [[docs/functions/pycauset.eig.md|pycauset.eig]]: general matrices
