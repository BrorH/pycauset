---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.eigvals_skew

```python
pycauset.eigvals_skew(a, k)
```

The `k` eigenvalues of largest magnitude of a real skew-symmetric matrix.

A real skew-symmetric matrix (A = -A.T) has purely imaginary eigenvalues in +-i lambda pairs
(and one zero for odd n). They come from LAPACK's Hermitian solver (`zheevd`) on the Hermitian
`iA`, so they are purely imaginary (real parts exactly 0), and the two members of a pair are
two eigenvalues of that solve: they agree to rounding (about 1e-14 of the largest), not bit
for bit. Order: descending magnitude, and eigenvalues of equal magnitude (to 1e-12 of the
largest) +i first: a simple pair is `+i lambda, -i lambda`, a twice repeated one
`+i lambda, +i lambda, -i lambda, -i lambda`. The solve is dense
whatever `k` is: O(n^3) time and the n x n complex `iA` in memory (n = 12,000: about 3 minutes
and 3.3 GB), also for a lazy `0.5 * (C - C.T)`; for a few of the largest eigenvalues of a large
matrix, `eigvals_arnoldi` iterates with matrix-vector products instead.
For the Pauli-Jordan iD (i times a real antisymmetric matrix, as `pauli_jordan` gives, or the
same values stored as a dense complex matrix) the values are i times those of the real matrix
(imaginary parts 0), each pair `-lambda` first; a complex matrix whose values are all real is
taken as that real matrix.

## Parameters

* **a** (*matrix*): Square, real and exactly skew-symmetric.
* **k** (*int*): How many (k > n gives n).

## Returns

* **DenseVector**: Complex, by descending magnitude (equal magnitudes +i first), length min(k, n).

## Raises

* **TypeError**: A complex matrix whose values are neither all real nor all imaginary (the Pauli-Jordan iD, i times a real antisymmetric matrix, is taken in any class, stored dense too).
* **ValueError**: `a` not square, k < 1, or `a` not exactly skew-symmetric (every `A[i, j] == -A[j, i]` and a zero diagonal, checked element by element; the message names the first pair that differs), or a nan element (named as such).
* **numpy.linalg.LinAlgError**: An infinite element ("Eigenvalues did not converge", as NumPy's `eigvalsh`).

## Examples

```python
import pycauset as pc

w = pc.eigvals_skew(pc.matrix([ [0.0, 2.0], [-2.0, 0.0] ]), 2)
assert sorted(round(x.imag) for x in w) == [-2, 2]
```

## See also

* [[docs/functions/pycauset.eig_skew.md|pycauset.eig_skew]]: the k largest eigenpairs of a skew-symmetric matrix
* [[docs/functions/pycauset.eigvalsh.md|pycauset.eigvalsh]]: eigenvalues of a symmetric or Hermitian matrix
* [[docs/functions/pycauset.eigvals_arnoldi.md|pycauset.eigvals_arnoldi]]: the k largest eigenvalues by a Krylov method
* [[docs/functions/pycauset.pauli_jordan.md|pycauset.pauli_jordan]]: the Pauli-Jordan matrix of a causal set
* [[guides/Pauli-Jordan.md|Pauli-Jordan]]
