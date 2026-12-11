# Get the eigenvalues of a matrix

The eigenvalues of a matrix, with or without its eigenvectors: all of them when the matrix fits
in RAM, or the few largest of a matrix of any size.

## All of them

For a symmetric or Hermitian matrix, [`pc.eigvalsh`](../../docs/functions/pycauset.eigvalsh.md)
gives the eigenvalues in ascending order, and [`pc.eigh`](../../docs/functions/pycauset.eigh.md)
gives them with the eigenvectors, as the columns of a matrix:

```pycon
>>> import pycauset as pc
>>> A = pc.symmetric([ [2.0, 1.0, 0.0], [1.0, 2.0, 1.0], [0.0, 1.0, 2.0] ])
>>> pc.eigvalsh(A)
DenseVector([0.58578644, 2.        , 3.41421356], dtype=float64)
>>> w, V = pc.eigh(A)
>>> v = V[:, 2]
>>> A.dot(v)
DenseVector([1.70710678, 2.41421356, 1.70710678], dtype=float64)
>>> w[2] * v
DenseVector([1.70710678, 2.41421356, 1.70710678], dtype=float64)
```

Column 2 of `V` is the eigenvector of the largest eigenvalue, `w[2]`, so `A.dot(v)` equals
`w[2] * v`. (`A @ v` is the same product as `A.dot(v)`.)
[`pc.symmetric`](../../docs/functions/pycauset.symmetric.md) tells PyCauset the matrix is
symmetric; [[guides/howto/Build a Structured Matrix|Build a matrix with a structure]] has the
other structures.

For a matrix that is not symmetric, use [`pc.eigvals`](../../docs/functions/pycauset.eigvals.md)
and [`pc.eig`](../../docs/functions/pycauset.eig.md). Their eigenvalues are always complex numbers, so a
real eigenvalue is printed as `-1.+0.j`:

```pycon
>>> B = pc.matrix([ [0.0, 1.0], [-2.0, -3.0] ])
>>> pc.eigvals(B)
DenseVector([-1.+0.j, -2.+0.j], dtype=complex_float64)
>>> w, V = pc.eig(B)
>>> V
DenseMatrix([[ 0.70710678+0.j, -0.4472136 +0.j],
             [-0.70710678+0.j,  0.89442719+0.j]], dtype=complex_float64)
```

## Only the largest few

Pass `k`, and you get the `k` eigenvalues of largest magnitude, in descending order of
magnitude:

```pycon
>>> pc.eigvalsh(A, k=1)
DenseVector([3.41421356], dtype=float64)
```

With `k` the solver reads the matrix only through products with vectors, so the matrix is never
copied and may be larger than RAM. The figure below compares the time of the top few
eigenvalues with the time of the whole spectrum.

![Top-k against the whole spectrum](../../docs/assets/figures/linalg_topk.png)

A typical use is the Pauli-Jordan matrix of a causal set, an antisymmetric matrix that
physicists diagonalize to define the quantum field on the set
([[guides/Pauli-Jordan|Pauli-Jordan]]). It comes from
[`pc.causet`](../../docs/functions/pycauset.causet.md) and
[`c.pauli_jordan()`](../../docs/functions/pycauset.pauli_jordan.md):

```pycon
>>> c = pc.causet(2000, seed=1)
>>> P = c.pauli_jordan()
>>> w, V = pc.eigh(P, k=4)
>>> w
DenseVector([ 421.50414755, -421.50414755,  162.60099343, -162.60099343], dtype=float64)
>>> V.shape
(2000, 4)
```

[[guides/howto/Pauli-Jordan Spectrum|Compute the Pauli-Jordan spectrum of a large set]] does
this for sets of a million elements.

!!! warning "Repeated eigenvalues and `k`"
    With `k`, an eigenvalue that is repeated exactly can come back only once, with the next
    distinct value in its place. Every pair returned is a true eigenpair, but a copy can be
    missing. Matrices with exact symmetries, such as a regular lattice, have repeated
    eigenvalues. For such matrices, leave out `k`.

## Which function

| matrix | all eigenvalues | the k largest by magnitude |
|---|---|---|
| real symmetric or complex Hermitian | `eigvalsh(A)`, `eigh(A)` | `eigvalsh(A, k=k)`, `eigh(A, k=k)` |
| general square | `eigvals(A)`, `eig(A)` | `eigvals(A, k=k)`, `eig(A, k=k)` |
| singular values instead | `svdvals(A)`, `svd(A)` | |

The names link to the API pages above, except
[`pc.svdvals`](../../docs/functions/pycauset.svdvals.md) and
[`pc.svd`](../../docs/functions/pycauset.svd.md).

## Antisymmetric matrices

A real antisymmetric matrix (`A == -A.T`), such as `C - C.T` for a causal matrix `C`, has
eigenvalues that are purely imaginary and come in pairs `+i x` and `-i x`.
[`pc.eigvals_skew(A, k)`](../../docs/functions/pycauset.eigvals_skew.md) and
[`pc.eig_skew(A, k)`](../../docs/functions/pycauset.eig_skew.md) return the `k` of largest
magnitude, `k = n` for all of them. They solve the whole matrix whatever `k` is, so the matrix
must fit in RAM; for a few eigenvalues of a larger matrix use
[`pc.eigvals_arnoldi(A, k)`](../../docs/functions/pycauset.eigvals_arnoldi.md):

```pycon
>>> K = pc.antisymmetric([ [0.0, 2.0], [-2.0, 0.0] ])
>>> pc.eigvals_skew(K, 2)
DenseVector([0.+2.j, 0.-2.j], dtype=complex_float64)
```

## Why

Without `k` the whole matrix is copied to dense form and must fit in RAM; a call that cannot
fit is refused with a `MemoryError` that points to `k`. With `k` the matrix is only multiplied
by vectors, which is what makes the top eigenvalues of a matrix stored in a file possible.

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
