# pycauset.eigvals_skew

~~~python
pycauset.eigvals_skew(a, k)
~~~

Compute the top-$k$ eigenvalues (by magnitude) of a real skew-symmetric matrix.

A real skew-symmetric matrix satisfies $A = -A^\top$. Its eigenvalues are purely
imaginary and come in $\pm i\lambda$ pairs, with one zero eigenvalue when the
dimension is odd.

## Parameters

* **a**: Input square matrix (real, skew-symmetric).
* **k**: Number of eigenvalues to return.

## Returns

* **VectorBase**: Complex eigenvalues sorted by descending magnitude, of length
  `min(k, n)`. Each entry has a negligible real part (machine precision) and an
  imaginary part of the form $\pm\lambda$.

## Raises

* `TypeError` for a complex matrix (real dtypes only: bool, integer, float).
* `ValueError` if `a` is not square, `k < 1`, or `a` is not exactly skew-symmetric (every
  `A[i, j] == -A[j, i]` and a zero diagonal, checked element by element; the message names the
  first pair that differs).

## Notes

* `iA` is Hermitian, so the eigenvalues come from LAPACK's Hermitian solver (`zheevd`) on
  `iA`: exact `+-` pairs, in real-arithmetic accuracy. Within a pair, `+i` comes first.
* Requesting `k > n` returns at most `n` eigenvalues; a 0 x 0 matrix gives an empty vector.
* The solve is dense whatever `k` is: O(n^3) time and the n x n complex matrix `iA` in memory
  (n = 12,000: about 3 minutes and 3.3 GB), also for a lazy `0.5 * (C - C.T)`, which otherwise
  keeps only `C`'s bits. For a few of the largest eigenvalues of a large matrix,
  [[docs/functions/pycauset.eigvals_arnoldi.md|pycauset.eigvals_arnoldi]] iterates with
  matrix-vector products instead (on `C - C.T` and its multiples they read the bits); its
  results are accurate to the requested tolerance, not exact `+-` pairs.

## Example

~~~python
import numpy as np
import pycauset as pc

rng = np.random.default_rng(0)
M = rng.random((8, 8))
A = M - M.T          # skew-symmetric

evals = pc.eigvals_skew(pc.matrix(A), 3)   # top-3 imaginary eigenvalues
for i in range(evals.size):
    print(evals.get(i))                     # e.g. 0+1.23j, 0-1.23j, 0+0.91j
~~~
