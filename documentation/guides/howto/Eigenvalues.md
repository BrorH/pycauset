# Get the eigenvalues of a matrix

**Task:** the eigenvalues (and eigenvectors) of a matrix: all of them for a matrix that fits in
RAM, or only the few largest for a matrix of any size.

## All of them

```python
import numpy as np
import pycauset as pc

A = pc.symmetric(np.array([ [2.0, 1.0, 0.0],
                            [1.0, 2.0, 1.0],
                            [0.0, 1.0, 2.0] ]))
print(pc.eigvalsh(A))          # [0.58578644 2.         3.41421356]

w, V = pc.eigh(A)              # with the eigenvectors, as columns of V
residual = pc.to_numpy(A @ V) - pc.to_numpy(V) * pc.to_numpy(w)
print(np.abs(residual).max() < 1e-14)   # True
```

For a matrix that is not symmetric, use `eigvals` / `eig`. Their eigenvalues are always complex,
even when they happen to be real (NumPy returns a real array in that case):

```python
B = pc.matrix([ [0.0, 1.0], [-2.0, -3.0] ])
print(pc.eigvals(B))           # [-1.+0.j -2.+0.j]
w, V = pc.eig(B)
```

## Only the largest few

Pass `k`. The solver reads the matrix only through matrix-vector products, so the matrix is never
copied and may live in a file larger than RAM:

```python
print(pc.eigvalsh(A, k=1))     # [3.41421356]

c = pc.causet(n=2000, seed=1)
iD = pc.pauli_jordan(c)        # a lazy complex Hermitian view over the causal bits
w, V = pc.eigh(iD, k=4)
print(np.round(pc.to_numpy(w), 3))   # [ 421.504 -421.504  162.601 -162.601]
print(V.shape)                       # (2000, 4)
```

With `k` the values come back by descending magnitude, not ascending.

## Which function

| matrix | all eigenvalues | the k largest by magnitude |
|---|---|---|
| real symmetric, complex Hermitian, the Pauli-Jordan `iD` | `eigvalsh(A)`, `eigh(A)` | `eigvalsh(A, k=k)`, `eigh(A, k=k)` |
| general square | `eigvals(A)`, `eig(A)` | `eigvals(A, k=k)`, `eig(A, k=k)`, `eigvals_arnoldi(A, k)` |
| real antisymmetric (`C - C.T`) | `eigvals_skew(A, n)`, `eig_skew(A, n)` | `eigvals_arnoldi(A, k)` (out of core); `eigvals_skew(A, k)` is a dense solve that keeps k of n |
| singular values instead | `svdvals(A)`, `svd(A)` | |

## Why

Without `k`, PyCauset calls LAPACK (`?syevd`, `?heevd`, `?geev`) on a dense copy, exactly as NumPy
does: the matrix and LAPACK's workspace must fit in RAM. A call that cannot fit is refused before
it starts, with a `MemoryError` pointing to `k`. With `k`, a block Krylov solver needs only the
matrix's own storage plus a basis of a few dozen vectors of length n, which is what makes the top
eigenvalues of a 62.5 GB causal matrix possible (BENCHMARKS.md, "With the block eigensolver":
n = 10^6, 344 s). The result of the full solve is kept with the matrix as a derived value, so
asking again is free until the matrix changes.

![Top-k against the whole spectrum](../../docs/assets/figures/linalg_topk.png)

!!! warning "Repeated eigenvalues and top-k"
    A Krylov solver can return an eigenvalue that is repeated exactly only once, with the next
    distinct value in its place. Every pair it returns is a true eigenpair, but a copy can be
    missing. Lattices, product orders and other highly regular matrices do this; sprinkled
    causal sets in practice do not. For such matrices use the full solve (no `k`).

## See also

- [[docs/functions/pycauset.eigh.md|pycauset.eigh]],
  [[docs/functions/pycauset.eigvalsh.md|pycauset.eigvalsh]],
  [[docs/functions/pycauset.eig.md|pycauset.eig]],
  [[docs/functions/pycauset.eigvals.md|pycauset.eigvals]]
- [[docs/functions/pycauset.eigvals_arnoldi.md|pycauset.eigvals_arnoldi]],
  [[docs/functions/pycauset.eigvals_skew.md|pycauset.eigvals_skew]]
- [[guides/howto/Pauli-Jordan Spectrum|Compute the Pauli-Jordan spectrum of a large set]]
- [[guides/howto/Bigger than RAM|Work with a matrix bigger than RAM]]
- [[guides/Linear Algebra Operations|Linear Algebra Operations]]
