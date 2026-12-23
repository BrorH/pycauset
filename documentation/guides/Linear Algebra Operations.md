# Linear Algebra Operations

This page covers the linear algebra in PyCauset: products, solving a system, inverses,
factorizations and eigenvalues. The functions have NumPy's names and give NumPy's answers, so if
you know `np.linalg.solve`, you know [`pc.solve`](../docs/functions/pycauset.solve.md). Two
things are added:

* **Results keep their structure where the mathematics allows it.** The inverse of a diagonal
  matrix is a diagonal matrix, stored as its n diagonal entries instead of n x n numbers, so it
  costs less memory and every later step on it is faster
  ([[guides/Matrix Guide.md|Matrix Guide]] lists these kinds of matrix).
* **You can ask for only the largest eigenvalues.** Given `k`, the eigenvalue functions find
  the `k` largest without copying the matrix, which is much faster and works on matrices larger
  than memory.

```pycon
>>> import numpy as np
>>> import pycauset as pc
>>> A = pc.matrix([ [4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0] ])
>>> b = pc.vector([1.0, 2.0, 3.0])
>>> x = pc.solve(A, b)
>>> x
DenseVector([0.22222222, 0.11111111, 1.44444444], dtype=float64)
>>> A.dot(x)
DenseVector([1., 2., 3.], dtype=float64)
>>> pc.det(A)
18.0
```

Coming from NumPy, [Where NumPy's functions are](#where-numpys-functions-are) at the end maps
each name.

## Products

`A.dot(B)` is the matrix product, with NumPy's shape rules: `(m, k)` times `(k, n)` is
`(m, n)`, a matrix times a vector is a vector, and two vectors give their dot product.
`A @ B` is the same operation.

```pycon
>>> M = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
>>> v = pc.vector([1.0, 1.0])
>>> M.dot(v)
DenseVector([3., 7.], dtype=float64)
>>> v.dot(M)
DenseVector([4., 6.], dtype=float64)
>>> v.dot(v)
2.0
```

As a NumPy 1-D array, a vector has no orientation (`v.T` is `v`): the outer product is
[`pc.outer`](../docs/functions/pycauset.outer.md).

```pycon
>>> pc.outer(v, v)
DenseMatrix([[1., 1.],
             [1., 1.]], dtype=float64)
```

[`pc.vecdot`](../docs/functions/pycauset.vecdot.md) conjugates its first argument, as NumPy's
does, and [`pc.matrix_power`](../docs/functions/pycauset.matrix_power.md) takes negative powers
too:

```pycon
>>> pc.vecdot(pc.vector([1j, 2]), pc.vector([1j, 2]))
(5+0j)
>>> pc.cross([1.0, 0, 0], [0, 1.0, 0])
DenseVector([0., 0., 1.], dtype=float64)
>>> pc.matrix_power(M, -1)
DenseMatrix([[-2. ,  1. ],
             [ 1.5, -0.5]], dtype=float64)
```

### What a product returns

A product of structured matrices keeps the structure when the result is sure to have it, so
the result is as small and as cheap to work with as its operands. The product of two diagonal
matrices is a [`DiagonalMatrix`](../docs/classes/matrix/pycauset.DiagonalMatrix.md), computed
from the two diagonals alone:

```pycon
>>> D = pc.diag([1.0, 2.0, 3.0])
>>> D.dot(D)
DiagonalMatrix([[1., 0., 0.],
                [0., 4., 0.],
                [0., 0., 9.]], dtype=float64)
```

A [`TriangularMatrix`](../docs/classes/matrix/pycauset.TriangularMatrix.md) keeps only the
half above its diagonal, and so does the product of two of them. Here the triangle is a matrix
of zeros and ones made by [`pc.causal_matrix`](../docs/functions/pycauset.causal_matrix.md),
the adjacency matrix of a graph whose edges all point forward; its square counts the two-step
paths between each pair of nodes, in a small integer type:

```pycon
>>> C = pc.causal_matrix([ [0, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 1], [0, 0, 0, 0] ])
>>> C.dot(C)
TriangularMatrix([[0, 0, 1, 2],
                  [0, 0, 0, 1],
                  [0, 0, 0, 0],
                  [0, 0, 0, 0]], dtype=int8)
```

The product of two symmetric matrices is not symmetric in general, so it is a dense matrix. A
symmetric matrix times itself is symmetric, and so is any matrix times its own transpose
(`A @ A.T`, `A.T @ A`; `A @ A.H` is Hermitian):

```pycon
>>> S = pc.symmetric([ [1.0, 2.0], [2.0, 5.0] ])
>>> T = pc.symmetric([ [0.0, 1.0], [1.0, 0.0] ])
>>> S.dot(T)
DenseMatrix([[2., 1.],
             [5., 2.]], dtype=float64)
>>> S.dot(S)
SymmetricMatrix([[ 5., 12.],
                 [12., 29.]], dtype=float64)
```

| Operands | Result |
|---|---|
| the identity times X, or X times the identity | X |
| diagonal times diagonal | diagonal |
| diagonal times triangular, triangular times diagonal | triangular |
| upper triangular times upper triangular | triangular |
| anything else, including two symmetric matrices | dense |

### Exact integer products

NumPy wraps an integer product that does not fit its dtype (two int8 values of 100 multiply to
a wrong small number). PyCauset widens the result's dtype instead, and raises `OverflowError`
only past 64 bits:

```pycon
>>> X = pc.matrix([ [100, 100], [100, 100] ], dtype="int8")
>>> X.dot(X)
DenseMatrix([[20000, 20000],
             [20000, 20000]], dtype=int16)
```

The rules are in [[guides/Value Bounds.md|Value Bounds]].

### Products are lazy

A large product is not computed when you write it, but the first time one of its values is
read. Some questions about it never need the product at all: the trace of `B.dot(B)` is read
from the two factors with $n^2$ multiplications instead of the $n^3$ of the product:

```pycon
>>> B = pc.ones((300, 300))
>>> P = B.dot(B)
>>> pc.trace(P)
90000.0
>>> P.is_lazy
True
```

`P.is_lazy` is still `True`: the product itself was never computed. A consequence: a timer around
`B.dot(B)` alone measures almost nothing, and the time shows up where the values are first
used. [[guides/Lazy Evaluation.md|Lazy Evaluation]] says what is deferred and how to time an
operation fairly.

## Element-wise arithmetic and comparisons

`+ - * /` follow NumPy's broadcasting, against matrices, vectors, NumPy arrays, nested lists and
scalars:

```pycon
>>> E = pc.matrix([ [0.0, 1.0, 2.0], [3.0, 4.0, 5.0] ])
>>> E + np.array([10.0, 20.0, 30.0])
DenseMatrix([[10., 21., 32.],
             [13., 24., 35.]], dtype=float64)
>>> 1 / pc.matrix([ [1.0, 4.0] ])
DenseMatrix([[1.  , 0.25]], dtype=float64)
```

The result keeps structure where the operation does: the sum of two symmetric matrices is
symmetric, and a triangular matrix minus its transpose is antisymmetric:

```pycon
>>> S + S
SymmetricMatrix([[ 2.,  4.],
                 [ 4., 10.]], dtype=float64)
>>> C - C.T
AntiSymmetricMatrix([[ 0,  1,  1,  1],
                     [-1,  0,  1,  1],
                     [-1, -1,  0,  1],
                     [-1, -1, -1,  0]], dtype=int8)
```

Dtypes follow NumPy's rules, with three deliberate differences described in
[[guides/Differences from NumPy.md|Differences from NumPy]]: integers widen instead of wrapping,
float32 combined with float64 stays float32 (so a large float32 matrix does not double in
size), and `bool + bool` counts in int8.

Element-wise functions work on matrices: `abs(A)`, `A ** 2`, `A // 2`, `A % 2`,
[`pc.sqrt`](../docs/functions/pycauset.sqrt.md), [`pc.exp`](../docs/functions/pycauset.exp.md)
and NumPy's ufuncs such as `np.sqrt(A)` return PyCauset matrices
([[guides/Element-wise Math.md|Element-wise Math]]). The matrix exponential is
[`pc.expm`](../docs/functions/pycauset.expm.md).

Comparisons give bool matrices, which print as 0 and 1. As in NumPy, a matrix has no truth
value; reduce it with `.all()` or `.any()`:

```pycon
>>> F = pc.matrix([ [4.0, -1.0], [2.0, 3.0] ])
>>> G = F > 0
>>> G
DenseMatrix([[1, 0],
             [1, 1]], dtype=bool)
>>> G.all(), G.any()
(False, True)
>>> pc.sum(G)
3
```

## Bitwise logic

For bool and integer matrices, `&`, `|`, `^` and `~` are element-wise AND, OR, XOR and NOT, as
in NumPy. The functions [`pc.bitwise_nand`](../docs/functions/pycauset.bitwise_nand.md),
[`pc.bitwise_nor`](../docs/functions/pycauset.bitwise_nor.md) and
[`pc.bitwise_xnor`](../docs/functions/pycauset.bitwise_xnor.md) are extra. Float and complex
matrices raise `TypeError`. Results keep structure the way arithmetic does: two triangles AND
to a triangle, and a matrix OR its transpose is symmetric. The negation `~` of a triangle is
dense, because the zeros below the diagonal become ones.

```pycon
>>> C1 = pc.causal_matrix([ [0, 1, 1], [0, 0, 1], [0, 0, 0] ])
>>> C2 = pc.causal_matrix([ [0, 0, 1], [0, 0, 0], [0, 0, 0] ])
>>> C1 & C2
TriangularMatrix([[0, 0, 1],
                  [0, 0, 0],
                  [0, 0, 0]], dtype=bool)
>>> C1 | C1.T
DenseMatrix([[0, 1, 1],
             [1, 0, 1],
             [1, 1, 0]], dtype=bool)
>>> ~C2
DenseMatrix([[1, 1, 0],
             [1, 1, 1],
             [1, 1, 1]], dtype=bool)
```

## Reductions

A reduction gives one number, or one number per row or column with `axis=`. It works on every
kind of matrix without expanding it: the sum of a causal matrix is its number of ones. The
functions are [`pc.sum`](../docs/functions/pycauset.sum.md),
[`pc.max`](../docs/functions/pycauset.max.md), [`pc.min`](../docs/functions/pycauset.min.md) and
[`pc.trace`](../docs/functions/pycauset.trace.md), and the methods `mean`, `all` and `any`.
Integer and bool results are exact Python integers.

```pycon
>>> H = pc.matrix([ [1, 2], [3, 4] ])
>>> pc.sum(H)
10
>>> pc.sum(H, axis=0)
DenseVector([4, 6], dtype=int64)
>>> pc.max(H), H.min(), H.mean()
(4, 1, 2.5)
>>> pc.diagonal(H)
DenseVector([1, 4], dtype=int32)
>>> pc.trace(H)
5
```

## Solving linear systems

[`pc.solve`](../docs/functions/pycauset.solve.md)`(A, b)` returns the `x` with `A x = b`. `b`
may be a vector or a matrix of right-hand sides, and the result is of `b`'s kind. It is faster
when `A` is triangular or diagonal:

```pycon
>>> Dg = pc.diag([1.0, 2.0, 4.0])
>>> pc.solve(Dg, b)
DenseVector([1.  , 1.  , 0.75], dtype=float64)
```

[`pc.solve_triangular`](../docs/functions/pycauset.solve_triangular.md) gives the same answer
for a triangular matrix and raises for one that is not.

A singular or non-square matrix raises `numpy.linalg.LinAlgError`, the same exception NumPy
raises:

```pycon
>>> pc.solve(pc.matrix([ [1.0, 2.0], [2.0, 4.0] ]), pc.vector([1.0, 2.0]))
Traceback (most recent call last):
  ...
numpy.linalg.LinAlgError: Singular matrix ...
```

Prefer [`pc.solve`](../docs/functions/pycauset.solve.md)`(A, b)` to
[`pc.inv`](../docs/functions/pycauset.inv.md)`(A).dot(b)`: it is faster and more accurate.

### The same matrix, many right-hand sides

A propagator applied to sources one at a time solves with the same matrix again and again.
The factorization is the O(n³) part; each solve after it is O(n²). `solve` remembers the
factorization with `A` (in RAM, up to 64 MB), so a second `solve`, `det` or `lu` of the same
matrix does not factor it again. For any size, keep the factorization yourself, with SciPy's
names: [`pc.lu_factor`](../docs/functions/pycauset.lu_factor.md) and
[`pc.lu_solve`](../docs/functions/pycauset.lu_solve.md), or for a positive-definite matrix
[`pc.cho_factor`](../docs/functions/pycauset.cho_factor.md) and
[`pc.cho_solve`](../docs/functions/pycauset.cho_solve.md):

```pycon
>>> f = pc.lu_factor(A)
>>> x1 = pc.lu_solve(f, b)
>>> x2 = pc.lu_solve(f, 2 * b)
```

### Least squares

For a system with more equations than unknowns (or fewer),
[`pc.lstsq`](../docs/functions/pycauset.lstsq.md) returns the `x` that minimizes
`||A x - b||`. Fitting a line `y = c0 + c1 t` through three points, where each row of the
matrix is `[1, t]`:

```pycon
>>> design = pc.matrix([ [1.0, 0.0], [1.0, 1.0], [1.0, 2.0] ])
>>> y = pc.vector([1.0, 2.0, 2.0])
>>> pc.lstsq(design, y)
DenseVector([1.16666667, 0.5       ], dtype=float64)
```

`lstsq` returns `x` only; NumPy's also returns the residuals, the rank and the singular values.

## Inverse and determinant

[`pc.inv`](../docs/functions/pycauset.inv.md) keeps structure where it is exact: the inverse of
a triangular matrix is triangular, and the inverse of a diagonal matrix is diagonal.

```pycon
>>> pc.inv(Dg)
DiagonalMatrix([[1.  , 0.  , 0.  ],
                [0.  , 0.5 , 0.  ],
                [0.  , 0.  , 0.25]], dtype=float64)
>>> pc.inv(2 * pc.identity(3))
IdentityMatrix([[0.5, 0. , 0. ],
                [0. , 0.5, 0. ],
                [0. , 0. , 0.5]], dtype=float64)
```

`2 * pc.identity(3)` is still an
[`IdentityMatrix`](../docs/classes/matrix/pycauset.IdentityMatrix.md), since the class stores a
scale factor, and so is its inverse.

The determinant of a triangular or diagonal matrix is the product of its diagonal. When the
determinant is too large for a float, [`pc.slogdet`](../docs/functions/pycauset.slogdet.md)
returns its sign and the natural logarithm of its absolute value:

```pycon
>>> pc.det(Dg)
8.0
>>> big = pc.diag([1e200, 1e200, 1e200])
>>> pc.det(big)
inf
>>> pc.slogdet(big)
(1.0, 1381.55...)
```

A triangle with zeros on its diagonal has no inverse, and `inv` raises `LinAlgError` for it.

## Decompositions

| Function | Gives | Of |
|---|---|---|
| [`lu(A)`](../docs/functions/pycauset.lu.md) | `(p, L, U)` with `A = L[p] U` (p: row indices) | any m x n matrix |
| [`qr(A, mode="reduced")`](../docs/functions/pycauset.qr.md) | `(Q, R)` with `A = Q R`; `mode="complete"`, or `"r"` for R only | any m x n matrix |
| [`cholesky(A)`](../docs/functions/pycauset.cholesky.md) | lower triangular `L` with `A = L L^H` | symmetric or Hermitian positive definite |
| [`svd(A, full_matrices=True)`](../docs/functions/pycauset.svd.md) | `(U, s, Vh)` with `A = U diag(s) Vh`, s descending | any m x n matrix |
| [`svdvals(A)`](../docs/functions/pycauset.svdvals.md) | the singular values only | any m x n matrix |

```pycon
>>> A2 = pc.matrix([ [4.0, 1.0], [2.0, 3.0] ])
>>> p, L, U = pc.lu(A2)
>>> L
TriangularMatrix([[1. , 0. ],
                  [0.5, 1. ]], dtype=float64)
>>> U
TriangularMatrix([[4. , 1. ],
                  [0. , 2.5]], dtype=float64)
>>> Q, R = pc.qr(A2)
>>> Q.dot(R)
DenseMatrix([[4., 1.],
             [2., 3.]], dtype=float64)
>>> pc.cholesky(pc.matrix([ [4.0, 2.0], [2.0, 3.0] ]))
TriangularMatrix([[2.        , 0.        ],
                  [1.        , 1.41421356]], dtype=float64)
>>> pc.svdvals(pc.matrix([ [0.0, 1.0, 2.0], [3.0, 4.0, 5.0] ]))
DenseVector([7.34846923, 1.        ], dtype=float64)
```

Signs follow NumPy's conventions, and `lu`, which NumPy lacks, follows SciPy's.

## Norms, rank, conditioning and the pseudoinverse

[`pc.norm`](../docs/functions/pycauset.norm.md) takes the same `ord` values as `np.linalg.norm`
and defaults to the Frobenius norm of a matrix and the 2-norm of a vector.

```pycon
>>> N = pc.matrix([ [1.0, -2.0], [3.0, 4.0] ])
>>> pc.norm(N)
5.4772...
>>> pc.norm(N, 1), pc.norm(N, np.inf)
(6.0, 7.0)
>>> pc.norm(b)
3.7416...
>>> pc.cond(A)
3.7320...
>>> W = pc.matrix([ [1.0, 2.0], [2.0, 4.0] ])
>>> pc.matrix_rank(W)
1
>>> pc.pinv(W)
DenseMatrix([[0.04, 0.08],
             [0.08, 0.16]], dtype=float64)
```

[`pc.pinv`](../docs/functions/pycauset.pinv.md) and
[`pc.matrix_rank`](../docs/functions/pycauset.matrix_rank.md) treat singular values below a
tolerance as zero; the function pages give the formula.

## Eigenvalues and eigenvectors

Pick the function by what you know about the matrix and what you need from it:

| Matrix | Eigenvalues | Eigenvalues and eigenvectors |
|---|---|---|
| real symmetric or complex Hermitian | [`eigvalsh(A)`](../docs/functions/pycauset.eigvalsh.md) | [`eigh(A)`](../docs/functions/pycauset.eigh.md) |
| general square | [`eigvals(A)`](../docs/functions/pycauset.eigvals.md) | [`eig(A)`](../docs/functions/pycauset.eig.md) |
| real antisymmetric (`A = -A.T`) | [`eigvals_skew(A)`](../docs/functions/pycauset.eigvals_skew.md) | [`eig_skew(A)`](../docs/functions/pycauset.eig_skew.md) |

[`pc.eigh`](../docs/functions/pycauset.eigh.md) assumes the matrix is Hermitian and returns real
eigenvalues in ascending order with orthonormal eigenvectors:

```pycon
>>> w, V = pc.eigh(pc.matrix([ [2.0, 1.0], [1.0, 2.0] ]))
>>> w
DenseVector([1., 3.], dtype=float64)
>>> V
DenseMatrix([[-0.70710678,  0.70710678],
             [ 0.70710678,  0.70710678]], dtype=float64)
```

A real matrix can have complex eigenvalues, so `eig` and `eigvals` always return a complex
dtype, also when every eigenvalue happens to be real; the dtype then does not depend on the
values. The eigenvalues of a triangular, diagonal or identity matrix are its diagonal.

```pycon
>>> pc.eigvals(pc.matrix([ [2.0, 1.0], [0.0, 3.0] ]))
DenseVector([2.+0.j, 3.+0.j], dtype=complex_float64)
>>> pc.eigvals(Dg)
DenseVector([1.+0.j, 2.+0.j, 4.+0.j], dtype=complex_float64)
```

### The whole spectrum, or the top k

Given `k`, `eigh`, `eigvalsh`, `eig` and `eigvals` return only the `k` eigenvalues of largest
magnitude (and their eigenvectors). The matrix is never copied, so it can be larger than RAM,
and it is much faster: for the 2000 x 2000 matrix below, the 10 largest take 0.03 seconds and
the whole spectrum 0.7 seconds on a 4-core machine, and the gap widens as n grows. Without `k` you
get all of them, which needs a copy of the whole matrix in memory; a call that would not fit
is refused with a `MemoryError` that points to `k`.

Here the matrix is a 2000 x 2000 Hermitian matrix that comes from a causal set
([[guides/Pauli-Jordan.md|Pauli-Jordan]] explains it); any real symmetric matrix works
the same way, and so does a complex one whose values are all real or all imaginary (a general
complex Hermitian matrix raises `TypeError` with `k`: leave `k` out for it). Its eigenvalues come in pairs of plus and minus:

```pycon
>>> c = pc.spacetime.MinkowskiDiamond(2).sprinkle(2000, seed=1)
>>> iD = pc.pauli_jordan(c)
>>> pc.eigvalsh(iD, k=4)
DenseVector([ 425.53..., -425.53...,  160.31..., -160.31...], dtype=float64)
>>> w, V = pc.eigh(iD, k=4)
>>> V.shape
(2000, 4)
```

`eigh` with `k` needs a matrix that is exactly symmetric, and says so otherwise.

![The spectrum of iD with the 10 eigenvalues of largest magnitude marked, and the time of the whole spectrum against the top 10 as n grows](../docs/assets/figures/linalg_topk.png)

The figure shows why `k` is worth having: on the left the eigenvalues of that matrix, `iD`,
a few large ones in pairs of plus and minus and many near zero; on the right the time for the
whole spectrum against the time for the top 10, as the matrix grows.

| Option | Meaning |
|---|---|
| `k` | how many eigenvalues to return, ordered by descending magnitude |
| `tol` | the accuracy asked for (default: `1e-6` for values alone and single precision, `1e-8` with vectors; see "Dtypes and precision"); a result that does not reach it raises `RuntimeError` |

The same call works for a matrix stored in a file; the timings are in the
[[guides/Performance Guide.md|Performance Guide]]. For a general (non-symmetric) matrix,
[`pc.eig`](../docs/functions/pycauset.eig.md) with `k`, or
[`pc.eigvals_arnoldi`](../docs/functions/pycauset.eigvals_arnoldi.md)`(A, k)` for the
eigenvalues alone, does the same.

### Repeated eigenvalues with `k`

With `k`, an eigenvalue that occurs several times among the largest comes back as often as it
occurs, for symmetric, Hermitian and antisymmetric matrices: the solver starts from 4 random
vectors, and when a value shows 4 copies it adds 4 more and looks again. A general matrix
(`eig` / `eigvals` with `k` on a non-symmetric one) starts from one vector and can return a
repeated eigenvalue once; ask for its whole spectrum if it has equal eigenvalues. The
[`pc.eigh`](../docs/functions/pycauset.eigh.md) page has a measured example.

### Skew-symmetric matrices

A real antisymmetric matrix has purely imaginary eigenvalues, in pairs $\pm i\lambda$.
[`pc.eigvals_skew`](../docs/functions/pycauset.eigvals_skew.md) and
[`pc.eig_skew`](../docs/functions/pycauset.eig_skew.md) use that structure. Unlike the
functions above, they always compute the whole spectrum, so their second argument, `k`, saves no
time: it only says how many of the largest to return:

```pycon
>>> pc.eigvals_skew(pc.antisymmetric([ [0.0, 2.0], [-2.0, 0.0] ]), 2)
DenseVector([0.+2.j, 0.-2.j], dtype=complex_float64)
```

## Matrix functions

[`pc.expm`](../docs/functions/pycauset.expm.md), [`pc.sqrtm`](../docs/functions/pycauset.sqrtm.md)
and [`pc.logm`](../docs/functions/pycauset.logm.md) are SciPy's `scipy.linalg` functions of the
same names: the matrix exponential e^A, the principal square root (X @ X = A) and the principal
logarithm (expm(L) = A), with SciPy's algorithms and values. They are not the element-wise
`exp`, `sqrt` and `log`. The class is kept where the mathematics allows it:

| Matrix | Result |
|---|---|
| diagonal | diagonal: the function of each diagonal entry |
| identity `s I` | `f(s) I` |
| real symmetric, complex Hermitian | `V f(w) V^H` from `eigh`, of the same class |
| triangular | triangular |
| strictly triangular, such as a causal matrix | `expm`: a unit triangle (the triangular route, its diagonal exactly 1); `sqrtm` and `logm` have no answer: `logm` raises `LinAlgError` (a nilpotent matrix has no logarithm), and `sqrtm`, as SciPy's, gives a `PyCausetLinAlgWarning` and non-finite values |
| anything else | dense |

```pycon
>>> import pycauset as pc
>>> C = pc.causal_matrix([[0, 1, 1], [0, 0, 1], [0, 0, 0]])
>>> E = pc.expm(C)
>>> type(E).__name__
'TriangularMatrix'
>>> pc.logm(pc.diag([1.0, -1.0])).dtype
'complex_float64'
```

`expm` and `sqrtm` compute in the LAPACK dtype (as `inv`), `logm` in double precision for every
input (as SciPy). A real matrix with an eigenvalue on the negative real axis has a complex
square root and logarithm; without one the result is real.

## Dtypes and precision

Solving, inverting, factorising and eigenvalues compute in floating point:

| input | computed in |
|---|---|
| bool and integers | float64 |
| float16, float32 | float32 |
| float64 | float64 |
| complex64, complex128 | the same |

[[guides/howto/Choose a dtype.md|Choose a dtype]] helps you pick one.

```pycon
>>> Z = pc.matrix([ [1, 2], [3, 4] ])
>>> Z.dtype
'int32'
>>> pc.inv(Z).dtype
'float64'
>>> pc.inv(Z.astype("float32")).dtype
'float32'
```

PyCauset never promotes for accuracy behind your back: float32 in means float32 work, as the
table says. Single precision holds about 7 digits. In practice the top-k eigenvalues come out
right to about 6 digits, and the eigenvectors and the small eigenvalues to about 3 (on a
Pauli-Jordan matrix, the smallest nonzero eigenvalue to 3 digits). When you want more, ask for it
in one of two ways:

- `A.astype("float64")`, which converts the matrix (lazily: nothing is done until it is read);
- `dtype="float64"` on the eigenvalue functions (`eigh`, `eigvalsh`, `eig`, `eigvals`,
  `eigvals_arnoldi`), which solves in that dtype and reads `A` as `astype` does.

Complex input is solved in a complex dtype (`complex64`, `complex128`): a real `dtype=` raises
TypeError there, since it would drop the imaginary parts (and `astype` to a real dtype warns with
NumPy's `ComplexWarning`).

The iterative eigenvalue functions (with `k`, and `eigvals_arnoldi`) say so once per call site
with a `PyCausetWarning` when they are given single-precision input and no `tol`, because
double precision costs them little (about 1.7x the time). The warning names the flag:

```text
PyCausetWarning: eigvalsh: a float32 matrix is solved in single precision (about 6 digits in the
eigenvalues, 3 in the eigenvectors); dtype="float64" works in double precision (more time: about
1.7x at n = 1,500)
```

A `tol` of your own, or the whole spectrum (no `k`), gives no warning.

Their default tolerance `tol` is one rule:

| call | default `tol` | why |
|---|---|---|
| values alone: `eigvalsh` and `eigvals` with `k`, `eigvals_arnoldi` | `1e-6` | a symmetric or Hermitian matrix's eigenvalues are then good to about `tol` squared (at most 4e-12 of the largest, measured); a general matrix's to about `tol` times their condition number (5e-8 of the largest on a random n = 2,000) |
| with vectors: `eigh` and `eig` with `k` | `1e-8` | an eigenvector's error is about its residual over the gap to the next eigenvalue |
| any of them on single-precision input | `1e-6` | 7 digits cannot reach `1e-8` |

Measured (float64, `benchmarks/eig_tolerance.py`; the largest error of the k eigenvectors, the
sine of its angle to the exact one):

| matrix | `tol=1e-6` | `1e-8` (the default) | `1e-10` |
|---|---|---|---|
| Pauli-Jordan, 4D sprinkle, n = 20,000, k = 200 (3 seeds) | 24-33 s, error up to 1.0e-6 | 1.05-1.2x the time, 8.7e-9 | 1.1-1.25x, 5.7e-11 |
| random symmetric, n = 20,000, k = 10 | 45.7 s, 2.2e-5 | 1.29x, 2.4e-7 | 1.49x, 2.2e-9 |
| random symmetric, n = 6,000, k = 10 | 2.6 s, 1.1e-5 | 1.30x, 9.0e-8 | 1.70x, 9.1e-10 |
| random general (`eig`, Arnoldi), n = 2,000, k = 10 | 0.64 s, 3.8e-6 | 1.5x, 3.1e-8 | 2.5x, 2.4e-10 |
| random general (`eig`, Arnoldi), n = 6,000, k = 10 / 50 | 12.6 / 25.1 s | 1.72x / 1.34x | 2.6x / 2.2x |

The bound tol |w| / gap is far more pessimistic (2e-3 at `1e-6` for the 4D sprinkle). From
about k = n / 115 (values) or n / 90 (vectors) below n = 8,192 the call takes the dense solve,
exact to rounding, where `tol` changes nothing. Pass `tol=` to choose for yourself.

`eig` and `eigvals` of float32 input are computed in single precision too
([[guides/Differences from NumPy.md|Differences from NumPy]] has the comparison).

## Size: what needs RAM

How matrices move between RAM and files is in [[guides/Storage and Memory.md|Storage and
Memory]]. For linear algebra:

| Operation | Memory it needs |
|---|---|
| products, element-wise arithmetic, comparisons, bitwise logic | works through a matrix stored in a file; a large result is stored in a file too |
| sums, maxima, minima, traces | one pass over the matrix |
| the eigenvalue functions with `k` | the n x k result and a working set a few times that size; the matrix stays where it is |
| `solve`, `inv`, `det`, `slogdet`, `lu`, `lu_factor`, `lu_solve`, `cholesky`, `cho_factor`, `cho_solve` | works on a matrix larger than RAM: one code path at every size, a matrix whose factor is over about 1 GiB factored a few column slabs at a time (about 1.6 GB of RAM), the factor stored in a file when it does not fit; the same values in RAM and in a file |
| `qr`, `lstsq`, singular values, norms 2 and nuclear, the eigenvalue functions without `k`, `expm`, `sqrtm`, `logm` | a copy of the whole matrix in RAM (the matrix functions: several) |

Diagonal and identity matrices are the exception to the last row: everything about them is
computed from the diagonal alone.

Where a matrix is stored does not change its results beyond rounding. Products, sums and
comparisons with exact values (integers, bools, causal matrices) give the same bits from a file as
from RAM. The LU and Cholesky routes cut a matrix into column slabs by its shape alone and make the
same BLAS calls wherever the factor lives, so they give the same bits in RAM and in a file too
(a matrix of more than one slab can differ from LAPACK's single call in the last digits, as
NumPy's results differ between LAPACK builds; each is backward stable). The iterative solvers (the eigenvalue functions with `k`) promise less:
their results agree within their tolerance `tol`, not to the last digit, because the route may
choose how many vectors it multiplies at a time by where the matrix is stored. Progress lines and thread counts are covered in
[[guides/howto/Progress and Ctrl-C.md|Progress and Ctrl-C]] and
[[guides/howto/Threads and Memory.md|Threads and Memory]].

## Errors

| Exception | When |
|---|---|
| `numpy.linalg.LinAlgError` | the matrix is not square, is singular (`solve`, `inv`, `logm`) or is not positive definite (`cholesky`) |
| `ValueError` | shapes do not match; `k` is out of range; `bool(A == B)` of a matrix (use `.all()`) |
| `OverflowError` | an integer result that does not fit 64 bits |
| `MemoryError` | a whole-spectrum eigenproblem, `qr`, `lstsq` or an SVD that does not fit in free RAM (use `k` for eigenvalues), a `k` whose working set does not fit, or a factorization past RAM with less than about 1.6 GB free |
| `RuntimeError` | a top-k solve that did not reach `tol` |
| `TypeError` | a NumPy ufunc that PyCauset does not implement (see [[guides/Numpy Integration.md|NumPy Integration]]); bitwise logic on floats; `k=` on a complex matrix whose values are neither all real nor all imaginary |

## Where NumPy's functions are

| You want | PyCauset | NumPy |
|---|---|---|
| a matrix product | `A.dot(B)`, [matmul](../docs/functions/pycauset.matmul.md), [dot](../docs/functions/pycauset.dot.md), [matrix_power](../docs/functions/pycauset.matrix_power.md) | `dot`, `matmul`, `linalg.matrix_power` |
| products of vectors | [vecdot](../docs/functions/pycauset.vecdot.md), [outer](../docs/functions/pycauset.outer.md), [cross](../docs/functions/pycauset.cross.md) | the same names |
| element-wise arithmetic | `+ - * /`, [add](../docs/functions/pycauset.add.md), [subtract](../docs/functions/pycauset.subtract.md), [multiply](../docs/functions/pycauset.multiply.md), [divide](../docs/functions/pycauset.divide.md) | the same |
| bitwise logic | `&`, `\|`, `^`, `~` | the same |
| a linear system | [solve](../docs/functions/pycauset.solve.md), [solve_triangular](../docs/functions/pycauset.solve_triangular.md), [lstsq](../docs/functions/pycauset.lstsq.md) | `linalg.solve`, `scipy.linalg.solve_triangular`, `linalg.lstsq` |
| a factorization kept for many solves | [lu_factor](../docs/functions/pycauset.lu_factor.md), [lu_solve](../docs/functions/pycauset.lu_solve.md), [cho_factor](../docs/functions/pycauset.cho_factor.md), [cho_solve](../docs/functions/pycauset.cho_solve.md) | `scipy.linalg.lu_factor`, `lu_solve`, `cho_factor`, `cho_solve` |
| inverse and determinant | [inv](../docs/functions/pycauset.inv.md), [pinv](../docs/functions/pycauset.pinv.md), [det](../docs/functions/pycauset.det.md), [slogdet](../docs/functions/pycauset.slogdet.md) | `linalg.inv`, `pinv`, `det`, `slogdet` |
| decompositions | [lu](../docs/functions/pycauset.lu.md), [qr](../docs/functions/pycauset.qr.md), [cholesky](../docs/functions/pycauset.cholesky.md), [svd](../docs/functions/pycauset.svd.md), [svdvals](../docs/functions/pycauset.svdvals.md) | `scipy.linalg.lu`, `linalg.qr`, `cholesky`, `svd`, `svdvals` |
| eigenvalues | [eigh](../docs/functions/pycauset.eigh.md), [eigvalsh](../docs/functions/pycauset.eigvalsh.md), [eig](../docs/functions/pycauset.eig.md), [eigvals](../docs/functions/pycauset.eigvals.md), with `k=` for the top k | the same, without `k` |
| matrix functions | [expm](../docs/functions/pycauset.expm.md), [sqrtm](../docs/functions/pycauset.sqrtm.md), [logm](../docs/functions/pycauset.logm.md) | `scipy.linalg.expm`, `sqrtm`, `logm` |
| norms, rank, conditioning | [norm](../docs/functions/pycauset.norm.md), [matrix_rank](../docs/functions/pycauset.matrix_rank.md), [cond](../docs/functions/pycauset.cond.md) | `linalg.norm`, `matrix_rank`, `cond` |

## See also

- [[docs/index|API Reference]]: every function by topic
- [[guides/Matrix Guide.md|Matrix Guide]]: the structure classes and views
- [[guides/Lazy Evaluation.md|Lazy Evaluation]]: lazy products and where time is spent
- [[guides/Numpy Integration.md|NumPy Integration]]: moving data in and out
- [[guides/Differences from NumPy.md|Differences from NumPy]]: the deliberate differences
- [[guides/Pauli-Jordan.md|Pauli-Jordan]]: the spectrum of a causal set
