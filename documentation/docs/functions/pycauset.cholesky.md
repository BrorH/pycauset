# pycauset.cholesky

```python
pycauset.cholesky(a)
```

Cholesky factorisation of a symmetric / Hermitian positive-definite matrix, as
`numpy.linalg.cholesky`. Only the lower triangle is read.

## Returns

* **MatrixBase**: the lower-triangular factor $L$ with $L L^H = a$, dense, in the LAPACK dtype.

## Raises

* **numpy.linalg.LinAlgError** (a `ValueError`): the matrix is not positive definite, or not
  square ("Last 2 dimensions of the array must be square"), as NumPy.

## Notes

Every dtype, structure and view. Computed in NumPy's LAPACK dtype: integers and bool in float64, float16/float32 in float32, complex32/complex64 in complex64, complex128 as is. LAPACK `?potrf`.
