---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.eigvalsh

```python
pycauset.eigvalsh(a)
```

The eigenvalues of a real symmetric or complex Hermitian matrix (NumPy's `linalg.eigvalsh`).

Only the lower triangle is read (NumPy's default `UPLO='L'`). Every dtype, structure and
view, in NumPy's LAPACK dtype: integers and bool in float64,
float16 / float32 in float32, complex_float16 / complex_float32 in complex64, complex128 as is. LAPACK `?syevd` /
`?heevd`. The result is kept with the matrix (a derived value) until it changes.

## Parameters

* **a** (*matrix or array-like*): Square.

## Returns

* **DenseVector**: Real, ascending (float32 or float64).

## Raises

* **numpy.linalg.LinAlgError**: Not square. (An inf or nan element does not raise, as in NumPy: the values are LAPACK's, nan for an inf, and a nan may give finite values.)

## Examples

```python
import pycauset as pc

assert list(pc.eigvalsh(pc.matrix([ [2.0, 1.0], [1.0, 2.0] ]))) == [1.0, 3.0]
```

## See also

* [[docs/functions/pycauset.eigh.md|pycauset.eigh]]: with the eigenvectors
* [[docs/functions/pycauset.eig.md|pycauset.eig]]: general matrices
