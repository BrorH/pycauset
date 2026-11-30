<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.eigvals_skew

```python
pycauset.eigvals_skew(a, k)
```

The `k` eigenvalues of largest magnitude of a real skew-symmetric matrix.

A real skew-symmetric matrix (A = -A.T) has purely imaginary eigenvalues in +-i lambda pairs
(and one zero for odd n). They come from LAPACK's Hermitian solver (`zheevd`) on the Hermitian
`iA`: exact pairs at real-arithmetic accuracy, `+i` first within a pair. The solve is dense
whatever `k` is: O(n^3) time and the n x n complex `iA` in memory (n = 12,000: about 3 minutes
and 3.3 GB), also for a lazy `0.5 * (C - C.T)`; for a few of the largest eigenvalues of a large
matrix, `eigvals_arnoldi` iterates with matrix-vector products instead.

## Parameters

* **a** (*matrix*): Square, real and exactly skew-symmetric.
* **k** (*int*): How many (k > n gives n).

## Returns

* **DenseVector**: Complex, by descending magnitude, length min(k, n) (real parts at machine precision).

## Raises

* **TypeError**: A complex matrix.
* **ValueError**: `a` not square, k < 1, or `a` not exactly skew-symmetric (every `A[i, j] == -A[j, i]` and a zero diagonal, checked element by element; the message names the first pair that differs).

## Examples

```python
import pycauset as pc

w = pc.eigvals_skew(pc.matrix([ [0.0, 2.0], [-2.0, 0.0] ]), 2)
assert sorted(round(x.imag) for x in w) == [-2, 2]
```

## See also

* [[docs/functions/pycauset.eig_skew.md|pycauset.eig_skew]]: with the eigenvectors
* [[docs/functions/pycauset.eigvals_arnoldi.md|pycauset.eigvals_arnoldi]]: the iterative solver
