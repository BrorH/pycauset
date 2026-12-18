---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.logm

```python
pycauset.logm(a)
```

The principal matrix logarithm L, expm(L) = A (SciPy's `scipy.linalg.logm`). `log` is
element-wise.

SciPy's algorithm: a Schur form A = Z T Z^H (LAPACK `?gees`, made complex), the logarithm of T
by inverse scaling and squaring (Al-Mohy & Higham 2012: square roots of T until it is near I,
then a Pade approximant in partial fractions, the diagonal and superdiagonal formed directly),
then Z log(T) Z^H. Computed in double precision for every dtype, as SciPy: float64, or
complex128 for complex input and for a real matrix with an eigenvalue that is a negative real
number (the principal branch). A real matrix with no such eigenvalue has a real logarithm: the
imaginary rounding of the complex computation is dropped (SciPy drops it when it is below a
tolerance).
Structure is kept: a diagonal or identity matrix maps its diagonal (as `log`), a real symmetric
or Hermitian matrix is `V diag(log(w)) V^H` by `eigh` (its class, as for `sqrtm`), a triangular
matrix gives a `TriangularMatrix`.
Difference from SciPy: a singular matrix raises (SciPy replaces each zero of the triangular
factor's diagonal by 1e-20, warns, and returns a finite result).

## Parameters

* **a** (*matrix or array-like*): Square, finite, nonsingular.

## Returns

* **matrix**: The principal logarithm, float64 or complex128.

## Raises

* **numpy.linalg.LinAlgError**: Not square, singular (an eigenvalue exactly 0; every strictly triangular matrix, such as a causal matrix), or the Schur decomposition did not converge.
* **ValueError**: `a` holds inf or nan (as SciPy).
* **MemoryError**: The dense computation does not fit the free RAM.

## Examples

```python
import pycauset as pc

A = pc.matrix([ [1.0, 3.0], [1.0, 4.0] ])
L = pc.logm(A)
print(L)
# [ [-1.02571087  2.05142174]
#   [ 0.68380725  1.02571087]]
print(pc.norm(pc.expm(L) - A) < 1e-12)  # True
```

## See also

* [[docs/functions/pycauset.expm.md|pycauset.expm]]: the matrix exponential (its inverse)
* [[docs/functions/pycauset.sqrtm.md|pycauset.sqrtm]]: the principal square root
* [[docs/functions/pycauset.log.md|pycauset.log]]: the element-wise logarithm, not the matrix one
* [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
