---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.eig_skew

```python
pycauset.eig_skew(a, k)
```

The `k` eigenpairs of largest magnitude of a real skew-symmetric matrix.

A real skew-symmetric matrix (A = -A.T) has purely imaginary eigenvalues in +-i lambda pairs
(and one zero for odd n). They come from a real skew solver (a skew Householder tridiagonal
form, its bidiagonal SVD by LAPACK's `dbdsdc`, then back through the reflectors by `dormtr`), so
they are purely imaginary (real parts exactly 0) and the two members of a pair are exactly
opposite, `+i lambda` and `-i lambda` bit for bit, with exactly conjugate eigenvectors. Order:
descending magnitude, and eigenvalues of equal magnitude (to 1e-12 of the largest) +i first: a
simple pair is `+i lambda, -i lambda`, a twice repeated one `+i lambda, +i lambda, -i lambda, -i
lambda`. The solve is dense whatever `k` is: O(n^3) time and an n x n real copy in memory (n =
4,000 on 4 cores: about 4 s for the values, 7 s with the vectors), also for a lazy `0.5 * (C -
C.T)`; for a few of the largest eigenvalues of a large matrix, `eigvals_arnoldi` iterates with
matrix-vector products instead. The eigenvectors are orthonormal. This is the diagonalisation
that builds the Sorkin-Johnston vacuum W from the Pauli-Jordan matrix. For the Pauli-Jordan iD
(i times a real antisymmetric matrix, as `pauli_jordan` gives) the values are i times those of
the real matrix (imaginary parts 0), each pair `-lambda` first.

## Parameters

* **a** (*matrix*): Square, real and exactly skew-symmetric.
* **k** (*int*): How many (k > n gives n).

## Returns

* **tuple**: `(w, v)`: `w` the complex eigenvalues by descending magnitude (length min(k, n)); `v` the complex n x min(k, n) matrix of the matching eigenvectors, `A v_j = w_j v_j`.

## Raises

* **TypeError**: A complex matrix other than the Pauli-Jordan iD (i times a real antisymmetric one).
* **ValueError**: `a` not square, k < 1, or `a` not exactly skew-symmetric (every `A[i, j] == -A[j, i]` and a zero diagonal, checked element by element; the message names the first pair that differs), or a nan element (named as such).
* **numpy.linalg.LinAlgError**: An infinite element ("Eigenvalues did not converge", as NumPy's `eigvalsh`).

## Examples

```python
import numpy as np
import pycauset as pc

a = np.array([ [0.0, 2.0], [-2.0, 0.0] ])
w, v = pc.eig_skew(pc.matrix(a), 2)
np.testing.assert_allclose(a @ np.asarray(v), np.asarray(v) * np.asarray(w), atol=1e-12)
```

## See also

* [[docs/functions/pycauset.eigvals_skew.md|pycauset.eigvals_skew]]: the k largest eigenvalues of a skew-symmetric matrix
* [[docs/functions/pycauset.eigh.md|pycauset.eigh]]: eigenpairs of a symmetric or Hermitian matrix
* [[docs/functions/pycauset.pauli_jordan.md|pycauset.pauli_jordan]]: the Pauli-Jordan matrix of a causal set
* [[guides/Pauli-Jordan.md|Pauli-Jordan]]
