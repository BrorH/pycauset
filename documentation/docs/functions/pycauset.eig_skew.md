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
(and one zero for odd n), purely imaginary here (real parts exactly 0) and each pair exact
(`-w` is the conjugate of `w`, bit for bit). Order: descending magnitude, and eigenvalues of
equal magnitude (to 1e-12 of the largest) +i first: a simple pair is `+i lambda, -i lambda`,
a twice repeated one `+i lambda, +i lambda, -i lambda, -i lambda`. They come from the top-k
solver of `eig` with `k` (its block solver for antisymmetric input: matrix-vector products
only, so a file-backed matrix or a lazy `0.5 * (C - C.T)` is never copied), to a residual of
1e-10 of each `|w|` (the values to about 1e-14 of the largest; the vectors to about 1e-10
over the gap to the next value), or from LAPACK's Hermitian solver on `iA` where that is
faster (a small matrix, or `k` a fair share of n: the same rule as `eig`). n = 3,000, k = 4:
under 1 s, where the whole dense solve took 3.0 s. A single-precision matrix is read in
double precision. The eigenvectors are
orthonormal. This is the diagonalisation that builds the
Sorkin-Johnston vacuum W from the Pauli-Jordan matrix.
For the Pauli-Jordan iD (i times a real antisymmetric matrix, as `pauli_jordan` gives, or the
same values stored as a dense complex matrix) the values are i times those of the real matrix
(imaginary parts 0), each pair `-lambda` first; a complex matrix whose values are all real is
taken as that real matrix.

## Parameters

* **a** (*matrix*): Square, real and exactly skew-symmetric.
* **k** (*int*): How many (k > n gives n).

## Returns

* **tuple**: `(w, v)`: `w` the complex eigenvalues by descending magnitude (length min(k, n)); `v` the complex n x min(k, n) matrix of the matching eigenvectors, `A v_j = w_j v_j`.

## Raises

* **TypeError**: A complex matrix whose values are neither all real nor all imaginary (the Pauli-Jordan iD, i times a real antisymmetric matrix, is taken in any class, stored dense too).
* **ValueError**: `a` not square, k < 1, or `a` not exactly skew-symmetric (every `A[i, j] == -A[j, i]` and a zero diagonal, checked element by element; the message names the first pair that differs), or a nan element (named as such).
* **RuntimeError**: An infinite element ("the matrix has an inf or nan element", or a product that is not finite: as `eig` with `k`), or no convergence to the tolerance.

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
