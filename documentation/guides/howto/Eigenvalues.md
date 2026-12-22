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
copied and may be larger than RAM, and it is much faster: for the 2000 x 2000 matrix below the
4 largest take a few hundredths of a second, the whole spectrum most of a second. The figure
compares the two as the matrix grows. Without `k` the matrix is copied whole into RAM, and a
call that would not fit is refused with a `MemoryError` that points to `k`.

![Top-k against the whole spectrum](../../docs/assets/figures/linalg_topk.png)

Here the matrix is a 2000 x 2000 Hermitian matrix that PyCauset builds from a causal set, the
Pauli-Jordan matrix ([[guides/Pauli-Jordan|Pauli-Jordan]]); any real symmetric matrix works the
same way, and so does a complex one whose values are all real or all imaginary (with `k`, a
general complex Hermitian matrix raises `TypeError`; leave `k` out for it):

```pycon
>>> P = pc.spacetime.MinkowskiDiamond(2).sprinkle(2000, seed=1).pauli_jordan()
>>> w, V = pc.eigh(P, k=4)
>>> w
DenseVector([ 425.53939006, -425.53939006,  160.31390785, -160.31390785], dtype=float64)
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
| real symmetric or complex Hermitian | `eigvalsh(A)`, `eigh(A)` | `eigvalsh(A, k=k)`, `eigh(A, k=k)` (complex: only when the values are all real or all imaginary, such as iΔ) |
| general square | `eigvals(A)`, `eig(A)` | `eigvals(A, k=k)`, `eig(A, k=k)` |
| singular values instead | `svdvals(A)`, `svd(A)` | |

The names link to the API pages above, except
[`pc.svdvals`](../../docs/functions/pycauset.svdvals.md) and
[`pc.svd`](../../docs/functions/pycauset.svd.md).

## Antisymmetric matrices

A real antisymmetric matrix (`A == -A.T`) has purely imaginary eigenvalues in pairs `+ix` and
`-ix`. The simplest route is to multiply it by `1j`: the result is Hermitian, with the real
eigenvalues `+x` and `-x`, so [`pc.eigvalsh`](../../docs/functions/pycauset.eigvalsh.md) works
on it, with `k` at any size:

```pycon
>>> K = pc.antisymmetric([ [0.0, 2.0], [-2.0, 0.0] ])
>>> pc.eigvalsh(1j * K, k=2)
DenseVector([ 2., -2.], dtype=float64)
```

For a matrix that fits in RAM,
[`pc.eigvals_skew(A, k)`](../../docs/functions/pycauset.eigvals_skew.md) and
[`pc.eig_skew(A, k)`](../../docs/functions/pycauset.eig_skew.md) return the imaginary
eigenvalues themselves, the `k` of largest magnitude:

```pycon
>>> pc.eigvals_skew(K, 2)
DenseVector([0.+2.j, 0.-2.j], dtype=complex_float64)
```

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
