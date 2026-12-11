# Linear Algebra Operations

PyCauset's linear algebra is NumPy's `numpy.linalg` with three things added: the result of an
operation keeps the structure of its operands where the mathematics allows it, the matrices can
live in files larger than RAM, and the eigenvalues of the largest matrices come from an
iterative solver that never holds the matrix in memory. This page walks through the whole
surface, from products to eigenproblems, and says for each operation what it returns, what it
costs and where it differs from NumPy.

Every result is checked against NumPy, cell by cell, over every dtype, structure and view (the
operation atlas). The names are NumPy's: if you know `np.linalg.solve`, you know `pc.solve`.

```python
import numpy as np
import pycauset as pc

pc.set_progress(False)          # no progress line in these examples

A = pc.matrix([[4.0, 1.0, 0.0],
               [1.0, 3.0, 1.0],
               [0.0, 1.0, 2.0]])
b = pc.vector([1.0, 2.0, 3.0])

x = pc.solve(A, b)
print(x)                                   # [0.22222222 0.11111111 1.44444444]
print(np.allclose(np.asarray(A @ x), np.asarray(b)))   # True
print(pc.det(A), pc.trace(A))              # 18.0 9.0
```

## The map

| You want | PyCauset | NumPy |
|---|---|---|
| a matrix product | `A @ B`, [matmul](../docs/functions/pycauset.matmul.md), [dot](../docs/functions/pycauset.dot.md), [matrix_power](../docs/functions/pycauset.matrix_power.md) | `@`, `matmul`, `dot`, `linalg.matrix_power` |
| products of vectors | [vecdot](../docs/functions/pycauset.vecdot.md), [outer](../docs/functions/pycauset.outer.md), [cross](../docs/functions/pycauset.cross.md) | the same names |
| element-wise arithmetic | `+ - * /`, [add](../docs/functions/pycauset.add.md), [subtract](../docs/functions/pycauset.subtract.md), [multiply](../docs/functions/pycauset.multiply.md), [divide](../docs/functions/pycauset.divide.md) | the same |
| comparisons | `== != < <= > >=` | the same |
| bitwise logic | the operators `&`, `^`, `~` and OR, [bitwise_and](../docs/functions/pycauset.bitwise_and.md) and the rest | the same; `nand`, `nor`, `xnor` are extra |
| reductions | [sum](../docs/functions/pycauset.sum.md), [max](../docs/functions/pycauset.max.md), [min](../docs/functions/pycauset.min.md), `A.mean()`, `A.all()`, `A.any()`, [trace](../docs/functions/pycauset.trace.md), [diagonal](../docs/functions/pycauset.diagonal.md) | the same |
| a linear system | [solve](../docs/functions/pycauset.solve.md), [solve_triangular](../docs/functions/pycauset.solve_triangular.md), [lstsq](../docs/functions/pycauset.lstsq.md) | `linalg.solve`, `scipy.linalg.solve_triangular`, `linalg.lstsq` |
| inverse and determinant | [inv](../docs/functions/pycauset.inv.md), [pinv](../docs/functions/pycauset.pinv.md), [det](../docs/functions/pycauset.determinant.md), [slogdet](../docs/functions/pycauset.slogdet.md) | `linalg.inv`, `pinv`, `det`, `slogdet` |
| decompositions | [lu](../docs/functions/pycauset.lu.md), [qr](../docs/functions/pycauset.qr.md), [cholesky](../docs/functions/pycauset.cholesky.md), [svd](../docs/functions/pycauset.svd.md), [svdvals](../docs/functions/pycauset.svdvals.md) | `scipy.linalg.lu`, `linalg.qr`, `cholesky`, `svd`, `svdvals` |
| eigenvalues | [eigh](../docs/functions/pycauset.eigh.md), [eigvalsh](../docs/functions/pycauset.eigvalsh.md), [eig](../docs/functions/pycauset.eig.md), [eigvals](../docs/functions/pycauset.eigvals.md), all with `k=` for the top k | the same, without `k` |
| skew-symmetric and iterative eigenvalues | [eigvals_skew](../docs/functions/pycauset.eigvals_skew.md), [eig_skew](../docs/functions/pycauset.eig_skew.md), [eigvals_arnoldi](../docs/functions/pycauset.eigvals_arnoldi.md) | `scipy.sparse.linalg.eigsh` / `eigs` |
| norms, rank, conditioning | [norm](../docs/functions/pycauset.norm.md), [matrix_rank](../docs/functions/pycauset.matrix_rank.md), [cond](../docs/functions/pycauset.cond.md) | `linalg.norm`, `matrix_rank`, `cond` |

`det` and `determinant` are one function, as are `matrix_rank` and `rank`. `invert` is NumPy's
`invert`, the element-wise NOT; the matrix inverse is `inv`. Not offered in this release:
`multi_dot`, `tensordot`, `tensorsolve`, `tensorinv`, `matrix_norm`, `vector_norm` (use
`norm`), `matrix_transpose` (use `.T`), `kron`, `einsum` and NumPy's element-wise math
functions (`abs`, `sqrt`, `exp`, `**`); for those, convert to NumPy
([[guides/Numpy Integration.md|NumPy Integration]]).

## Products

`A @ B` is the matrix product with NumPy's shape rules: `(m, k) @ (k, n)` is `(m, n)`, a matrix
times a vector is a vector, two vectors give their dot product. A vector has a transpose in
PyCauset (NumPy's 1-D arrays do not): `v.T` is a `(1, n)` row, so `v @ w.T` is the outer
product and `v.T @ w` the inner one.

```python
M = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
v = pc.vector([1.0, 1.0])

print(M @ v)                 # [3. 7.]
print(v @ M)                 # [4. 6.]
print(v @ v)                 # 2.0
print((v @ v.T).shape)       # (2, 2)

print(pc.vecdot(pc.vector([1j, 2]), pc.vector([1j, 2])))   # (5+0j): the first is conjugated
print(pc.cross([1.0, 0, 0], [0, 1.0, 0]))                  # [0. 0. 1.]
print(pc.matrix_power(M, -1))                              # the inverse, by repeated squaring
# [[-2.   1. ]
#  [ 1.5 -0.5]]
```

### What a product returns

A product returns the most specific class the result is guaranteed to have. Structure is the
class, so this is a property of the operands' types, never a guess from their values:

```python
n = 4
I = pc.identity(n)
D = pc.diag([1.0, 2.0, 3.0, 4.0])
U = pc.TriangularMatrix(n, dtype="float64", has_diagonal=True)   # upper triangular
S = pc.symmetric(np.ones((n, n)))
M = pc.matrix(np.ones((n, n)))
C = pc.causal_matrix(n, seed=1)                                  # strictly upper, bits

for name, r in [("I @ M", I @ M), ("3 * I", 3 * I), ("D @ D", D @ D), ("D @ U", D @ U),
                ("U @ U", U @ U), ("U.T @ U", U.T @ U), ("C @ C", C @ C), ("S @ S", S @ S)]:
    print(f"{name:9s}{type(r).__name__:18s}{r.dtype}")
# I @ M    DenseMatrix       float64
# 3 * I    IdentityMatrix    float64
# D @ D    DiagonalMatrix    float64
# D @ U    TriangularMatrix  float64
# U @ U    TriangularMatrix  float64
# U.T @ U  DenseMatrix       float64
# C @ C    TriangularMatrix  int8
# S @ S    DenseMatrix       float64
```

| Operands | Result |
|---|---|
| identity `@` X, X `@` identity | X, scaled (X's class) |
| diagonal `@` diagonal | `DiagonalMatrix` |
| diagonal `@` triangular, triangular `@` diagonal | `TriangularMatrix` |
| upper triangular `@` upper triangular | `TriangularMatrix` |
| causal `@` causal | `TriangularMatrix` of path counts: int8, int16 or int32 by n |
| anything else, including a lower triangle `U.T` and two symmetric matrices | `DenseMatrix` |

The product of two symmetric matrices is not symmetric in general, so it is dense. A
structured product also skips the structural zeros: `U @ U` does about a third of a dense
product's work and a causal `C @ C` adds packed bit rows, 20x to 37x faster than NumPy's best
float32 route at n = 2,000 to 20,000 (BENCHMARKS.md, "Causal-set workloads", the `C @ C` row).

### Exact integer products

NumPy wraps integer overflow silently. PyCauset widens the result dtype instead, judged from the
operands' value ranges, and raises `OverflowError` only past 64 bits:

```python
X = np.full((2, 2), 100, dtype=np.int8)
print((X @ X)[0, 0])                    # 32: NumPy's int8 wrapped 20000
P = pc.matrix(X) @ pc.matrix(X)
print(P.dtype, P[0, 0])                 # int16 20000
```

The rules (and how they keep `C @ C` of a causal matrix in int8 for small sets) are in
[[guides/Value Bounds.md|Value Bounds]].

### Products are lazy

A float or complex dense product of at least 65,536 elements (256 x 256, for square matrices), and the causal path
count `C @ C` of a few hundred elements and up, is not computed when you write it. It is a recipe, computed the first time a
value is read. Until then the engine can do better than computing it: `(A @ B) @ x` is two
matrix-vector products, and `trace(A @ B)` and `sum(A @ B)` are read from `A` and `B` in
O(n^2).

```python
rng = np.random.default_rng(0)
A = pc.matrix(rng.random((300, 300)))
B = pc.matrix(rng.random((300, 300)))
P = A @ B
print(P.is_lazy)                        # True: nothing computed yet
print(round(pc.trace(P), 6) == round(float(np.trace(np.asarray(A) @ np.asarray(B))), 6))  # True
print(P.is_lazy)                        # True: the trace came from A and B
P[0, 0]                                 # the first read computes the product
print(P.is_lazy)                        # False
```

This moves time around: the call that reads the product (a `save`, an `np.asarray`, a print)
is the one that pays for it. [[guides/Lazy Evaluation.md|Lazy Evaluation]] has the full story,
including how to time an operation fairly.

## Element-wise arithmetic and comparisons

`+ - * /` follow NumPy's broadcasting, against matrices, vectors, NumPy arrays, nested lists
and scalars. The result keeps structure where the operation does: the sum of two symmetric
matrices is symmetric, the sum of two triangles is a triangle, and `C - C.T` of a causal matrix
is antisymmetric (the Pauli-Jordan matrix is built from it).

```python
print(type(S + S).__name__, type(U * 2).__name__)          # SymmetricMatrix TriangularMatrix
print(type(C + C.T).__name__, type(C - C.T).__name__)      # SymmetricMatrix AntiSymmetricMatrix
print((C - C.T).dtype)                                     # int8: bool + and - count in int8

E = pc.matrix(np.arange(6.0).reshape(2, 3))
print(E + np.array([10.0, 20.0, 30.0]))                    # a row broadcast over both rows
# [[10. 21. 32.]
#  [13. 24. 35.]]
print(1 / pc.matrix([ [1.0, 4.0] ]))                         # [ [1.   0.25] ]
```

Dtype rules are NumPy's with three deliberate exceptions, each listed in
[[guides/Differences from NumPy.md|Differences from NumPy]]: integers widen instead of wrapping,
float32 combined with float64 stays float32 (with a `PyCausetDTypeWarning`, to keep large
matrices small), and `bool + bool` counts in int8 where NumPy keeps bool. Dividing two integer
matrices gives float32 for bool and 8 or 16-bit integers, float64 otherwise (NumPy: float64
always).

Comparisons give bool matrices (bit-packed, one bit per element). A matrix has no truth value,
as in NumPy; reduce it with `.all()` or `.any()`:

```python
F = pc.matrix([ [4.0, -1.0], [2.0, 3.0] ])
G = F > 0
print(type(G).__name__, G.dtype)        # DenseMatrix bool
print(G.all(), G.any())                 # False True
print(pc.sum(G))                        # 3: True counts as 1
```

## Bitwise logic on bit matrices

For bool and integer matrices, `&`, `|`, `^` and `~` are element-wise AND, OR, XOR and NOT
(NumPy's `bitwise_and` and friends), and `bitwise_nand`, `bitwise_nor` and `bitwise_xnor` are
there as functions. On bit-packed matrices they run 64 elements per machine word. The results
keep structure the same way arithmetic does: two strict upper triangles AND to a triangle, a
matrix OR its transpose is symmetric.

```python
C1 = pc.causal_matrix(5, seed=1)
C2 = pc.causal_matrix(5, seed=2)
print(type(C1 & C2).__name__)           # TriangularMatrix
print(type(C1 | C1.T).__name__)         # SymmetricMatrix: the comparability graph
print(type(~C1).__name__)               # DenseMatrix: the zeros below the diagonal become True
print(pc.sum(C1 & C2) <= min(pc.sum(C1), pc.sum(C2)))   # True
```

Float and complex operands raise `TypeError`, as in NumPy.

## Reductions

`sum`, `max`, `min`, `mean`, `all`, `any` and `trace` read every structure and view in place:
the sum of a causal matrix is its bit count, the sum of `C - C.T` is read from C's bits, and
nothing is expanded. Integer and bool results are exact Python `int`s, float sums are
deterministic (the same for any number of threads).

```python
H = pc.matrix([ [1, 2], [3, 4] ])
print(pc.sum(H), pc.sum(H, axis=0), pc.sum(H, axis=1))   # 10 [4 6] [3 7]
print(pc.max(H), H.min(), H.mean())                      # 4 1 2.5
print(H.value_bounds)                                    # (1, 4): kept with the matrix
print(pc.diagonal(H), pc.trace(H))                       # [1 4] 5
```

`max` and `min` are remembered with the matrix until it changes (`value_bounds`), and the
integer rules use them to pick the narrowest exact dtype for a later product.

## Solving linear systems

`pc.solve(A, b)` solves `A x = b` by LU with partial pivoting, NumPy's algorithm. `b` may be a
vector or a matrix of right-hand sides; the result is of `b`'s kind. When `A` is triangular,
diagonal or the identity, `solve` sees it from the class and does one triangular solve instead
of a factorization: O(n^2) per right-hand side rather than O(n^3).

```python
U = pc.TriangularMatrix(3, dtype="float64", has_diagonal=True)
U[0, 0], U[1, 1], U[2, 2], U[0, 2] = 1.0, 2.0, 4.0, 1.0
print(pc.solve(U, b))                    # [0.25 1.   0.75]
print(pc.solve_triangular(U, b))         # the same; raises for a matrix that is not triangular

try:
    pc.solve(pc.matrix([ [1.0, 2.0], [2.0, 4.0] ]), pc.vector([1.0, 2.0]))
except np.linalg.LinAlgError as e:
    print(e)                             # Singular matrix (zero pivot at 2)
```

Errors are NumPy's: a singular or non-square matrix raises `numpy.linalg.LinAlgError`, so code
written against NumPy catches the same exception.

Prefer `solve(A, b)` to `inv(A) @ b`: it is one factorization and two triangular solves, where
the inverse is a factorization and n triangular solves, and it is more accurate. On a 4-vCPU
Linux machine at n = 1024, `solve` of a positive definite matrix and a vector takes 10 ms
against NumPy's 15 ms, `inv` 25 ms against 39 (BENCHMARKS.md, "Current numbers").

### Least squares

For a system with more equations than unknowns (or fewer), `lstsq` returns the `x` that
minimizes `||A x - b||`, the minimum-norm one when `A` is rank deficient. It returns `x` only;
NumPy's `lstsq` also returns the residuals, the rank and the singular values.

```python
# Fit a line y = c0 + c1 t through three points.
T = pc.matrix([ [1.0, 0.0], [1.0, 1.0], [1.0, 2.0] ])
y = pc.vector([1.0, 2.0, 2.0])
print(pc.lstsq(T, y))                    # [1.16666667 0.5       ]
```

## Inverse and determinant

`inv` keeps structure where it is exact: an upper triangular matrix inverts to a
`TriangularMatrix`, a diagonal one to a `DiagonalMatrix`, a scaled identity to a scaled identity
in O(1). Integer and bool input is inverted in float64; float32 stays float32.

```python
print(type(pc.inv(U)).__name__)          # TriangularMatrix
print(pc.inv(U))
# [[ 1.    0.   -0.25]
#  [ 0.    0.5   0.  ]
#  [ 0.    0.    0.25]]
print(pc.inv(2 * pc.identity(3))[0, 0])  # 0.5, from the scale alone

print(pc.det(U), pc.det(pc.causal_matrix(4, seed=1)))   # 8.0 0.0: products of the diagonal
big = pc.diag([1e200, 1e200, 1e200])
print(pc.det(big))                       # inf: the determinant overflows
print(pc.slogdet(big))                   # (1.0, 1381.5510557964276): its sign and log do not
```

A strictly triangular matrix (every causal matrix) is singular: `inv` raises `LinAlgError` for
it. The causal-set kernel `K = C (aI + C)^-1` has its own function,
[[docs/functions/pycauset.compute_k.md|compute_k]], which never forms the inverse.

`inv`, `det`, the eigenvalues and the other expensive results are kept with the matrix that
produced them (the derived-value cache) while the matrix is unchanged, so asking twice costs
nothing the second time. Writing to the matrix drops them.

## Decompositions

| Function | Gives | Of |
|---|---|---|
| `lu(A)` | `(P, L, U)` with `A = P L U` | any m x n matrix |
| `qr(A, mode="reduced")` | `(Q, R)` with `A = Q R`; `mode="complete"`, or `"r"` for R only | any m x n matrix |
| `cholesky(A)` | lower triangular `L` with `A = L L^H` | symmetric or Hermitian positive definite |
| `svd(A, full_matrices=True)` | `(U, s, Vh)` with `A = U diag(s) Vh`, s descending | any m x n matrix |
| `svdvals(A)` | the singular values only | any m x n matrix |

```python
A = pc.matrix([ [4.0, 1.0], [2.0, 3.0] ])
P, L, Ul = pc.lu(A)
print(L)
# [[1.  0. ]
#  [0.5 1. ]]
print(Ul)
# [[4.  1. ]
#  [0.  2.5]]

Q, R = pc.qr(A)
print(np.allclose(np.asarray(Q) @ np.asarray(R), np.asarray(A)))   # True

L = pc.cholesky(pc.matrix([ [4.0, 2.0], [2.0, 3.0] ]))
print(L)
# [[2.         0.        ]
#  [1.         1.41421356]]

Us, s, Vh = pc.svd(pc.matrix(np.arange(6.0).reshape(2, 3)), full_matrices=False)
print(Us.shape, s, Vh.shape)             # (2, 2) [7.34846923 1.        ] (2, 3)
```

The factors are NumPy's, signs included (QR runs NumPy's LAPACK routines on NumPy's layout).
`lu` is SciPy's `scipy.linalg.lu`, as NumPy has none. For a diagonal or identity matrix, `lu`, `qr`
and `cholesky` work from its diagonal and return diagonal or identity factors.

## Norms, rank, conditioning and the pseudoinverse

`norm` takes NumPy's `ord` values: for matrices `None` or `'fro'`, `'nuc'`, `1`, `-1`, `2`,
`-2`, `inf`, `-inf`; for vectors any real `p`, `inf`, `-inf` and `0`. Sums run in double
precision; the 2-norms and the nuclear norm come from the singular values.

```python
A = pc.matrix([ [4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0] ])
print(pc.norm(A, 1), pc.norm(A, np.inf), pc.norm(A, "nuc"))   # 5.0 5.0 9.0
print(pc.norm(b), pc.norm(b, np.inf), pc.norm(b, 0))          # 3.7416573867739413 3.0 3.0
print(pc.cond(A))                                             # 3.732050807568878
print(pc.matrix_rank(pc.matrix([ [1.0, 2.0], [2.0, 4.0] ])))    # 1
print(pc.pinv(pc.matrix([ [1.0, 2.0], [2.0, 4.0] ])))
# [[0.04 0.08]
#  [0.08 0.16]]
```

`pinv` and `matrix_rank` count a singular value as zero at or below `max(m, n) * eps * max(s)`,
with eps of the precision computed in. For `pinv` that is NumPy's `rtol=None`, not its default
`rcond=1e-15`, which keeps round-off singular values of float32 input and can return entries
of 10^8 for a rank-deficient matrix.

## Eigenvalues and eigenvectors

Pick the function by what you know about the matrix and what you need from it:

| Matrix | Values | Values and vectors |
|---|---|---|
| real symmetric or complex Hermitian | `eigvalsh(A)` | `eigh(A)` |
| general square | `eigvals(A)` | `eig(A)` |
| real skew-symmetric (`A = -A.T`), exact +-i pairs | `eigvals_skew(A, k)` | `eig_skew(A, k)` |
| any of these, only the k largest in magnitude | `eigvalsh(A, k=10)`, `eigvals(A, k=10)` | `eigh(A, k=10)`, `eig(A, k=10)` |

`eigh` reads one triangle (the lower, as NumPy's default) and returns real eigenvalues in
ascending order with orthonormal eigenvectors. `eig` and `eigvals` always return complex
values, also when every eigenvalue is real (NumPy returns a real array then): the dtype of a
result does not depend on the values. The eigenvalues of a triangular, diagonal or identity
matrix are its diagonal, read exactly without a solve.

```python
Sym = pc.matrix([ [2.0, 1.0], [1.0, 2.0] ])
w, V = pc.eigh(Sym)
print(w)                                 # [1. 3.]
print(pc.eigvals(pc.matrix([ [2.0, 1.0], [0.0, 3.0] ])))   # [2.+0.j 3.+0.j]
print(pc.eigvals(U))                     # [1.+0.j 2.+0.j 4.+0.j]: U's diagonal
```

### The whole spectrum, or the top k

Without `k`, the eigen functions call LAPACK (`?syevd`, `?heevd`, `?geev`) on the whole matrix:
O(n^3) time, and the matrix plus LAPACK's workspace in RAM. A complex n = 40,000 matrix is
26 GB before the workspace, so a call that cannot fit in the free RAM is refused up front with a
`MemoryError` that points to `k`.

With `k`, they return only the k eigenpairs of largest magnitude, by a Krylov solver that
touches the matrix only through matrix-vector products. The matrix is never copied, so it can
be a file larger than RAM, or a lazy operator such as the Pauli-Jordan matrix
`pc.pauli_jordan(c)` read from the causal bits. The memory it adds is its Krylov basis
(2m vectors of length n, m about 2k and at least 30 or 64) and the n x k result: about 1 GB for
k = 10 at n = 10^6.

![The spectrum of iD with the 10 eigenvalues of largest magnitude marked, and the time of the whole spectrum against the top 10 as n grows](../docs/assets/figures/linalg_topk.png)

The figure shows why that matters. On the left, the spectrum of a Pauli-Jordan matrix: a few
large eigenvalues in +- pairs and a sea near zero. Physics usually needs the large ones. On the
right, the time to get them on a 10-core Windows PC: the whole spectrum grows as n^3 (about 4 s at
n = 3,000), the top 10 stay around 0.03 s.

```python
c = pc.causet(2000, seed=1)              # a 2-D sprinkle of 2000 elements
iD = pc.pauli_jordan(c)                  # a lazy view over the causal bits
print(type(iD).__name__, iD.dtype)       # AntiSymmetricMatrix complex_float64

w = pc.eigvalsh(iD, k=4)
print(w)                                 # [ 421.50414755 -421.50414755  162.60099343 -162.60099343]

w, V = pc.eigh(iD, k=4)                  # with the eigenvectors, n x k
print(V.shape, V.dtype)                  # (2000, 4) complex_float64
```

The top-k results come ordered by descending magnitude, ties positive first. Every returned
pair is checked with a fresh product: its residual `||A x - w x||` is below `tol * |w|`
(`tol=1e-6` by default; pass a smaller one for more digits). The solver raises
`RuntimeError` rather than return a value that did not converge.

At scale this is what the engine is for. On a 10-core Windows PC with an NVMe drive, the ten
largest eigenvalues of the Pauli-Jordan matrix of a 4-D sprinkle of n = 1,000,000 elements,
whose causal matrix is a 62.5 GB file (about twice the RAM), took 344 s and 15 passes over the
file (BENCHMARKS.md, "With the block eigensolver"). The full spectrum of that matrix would
need 16 TB.

### Which solver runs

```mermaid
flowchart TD
    Q{"k given?"} -->|no| D["LAPACK on the whole matrix<br/>(?syevd / ?heevd for eigh, ?geev for eig)<br/>needs it in RAM"]
    Q -->|yes| T{"triangular, diagonal<br/>or identity?"}
    T -->|yes| Diag["the diagonal, exactly"]
    T -->|no| Big{"k large for n?<br/>(n <= 8192)"}
    Big -->|yes| D2["dense LAPACK, then the k largest"]
    Big -->|no| Sym{"symmetric or antisymmetric?<br/>(the class, else every element)"}
    Sym -->|yes| BK["block Krylov-Schur<br/>4 vectors a pass over causal bits from n = 32,768"]
    Sym -->|no| AR["restarted Arnoldi (Spectra)"]
```

The choice is made from the class (or an exact check of every element) and a fixed rule on n
and k, never from timing on your machine, so the same call takes the same route everywhere. Where k is large for a small n (for
a stored matrix from about k = max(20, n / 90)) the dense solve is faster and is taken.
Symmetric and antisymmetric input, and the Pauli-Jordan `iD` (i times a real antisymmetric
matrix), go to a block Krylov-Schur solver; for the lazy closures `C + C.T` and `C - C.T` of
32,768 elements or more it multiplies four vectors in one pass over the bits, which costs about
as much as one. Any other real matrix goes to implicitly restarted Arnoldi.

`eigh` with `k` needs a matrix that is exactly symmetric, since the iterative solver reads both
triangles; it says so and points to `eig` otherwise. You can see the products it ran with the
I/O trace, here on a symmetric matrix read from a file:

```python
import os
import tempfile

rng = np.random.default_rng(0)
a = rng.standard_normal((600, 600))
with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "sym.pycauset")
    pc.save(pc.symmetric(a + a.T), path)
    F = pc.load(path)                    # file-backed: nothing read into RAM yet
    before = pc.set_io_trace(True)
    w = pc.eigvalsh(F, k=3)
    t = pc.last_io_trace("eigvalsh")
    pc.set_io_trace(before)
    print(t["operands"][0]["storage"])   # file
    print(set(t["kernels"]))             # {'cpu.matvec.packed_f64'}: products, no copy
    print(w)                             # [-68.91113661  68.41334599 -67.80029824]
    F.close()
```

### Repeated eigenvalues: a real limit of `k`

A Krylov solver sees as many copies of an eigenvalue as vectors it multiplies per pass. An
eigenvalue repeated exactly among the k largest can come back once, with the next distinct
value in its place, and nothing in the returned pairs reveals it: each one is a true eigenpair.
Sprinkled causal sets do not have such exact repeats in practice; lattices, grids, product
orders and other highly symmetric matrices do. For those, use the whole spectrum (no `k`). The
[[docs/functions/pycauset.eigh.md|eigh]] page has a measured example.

### Skew-symmetric matrices and the iterative solver

`eigvals_skew` and `eig_skew` diagonalise a real skew-symmetric matrix through one Hermitian
solve of `iA`, so the eigenvalues come out purely imaginary, in exact `+i l, -i l` pairs. They
are dense whatever k is (O(n^3), the n x n complex matrix in memory). `eig_skew` is the
diagonalisation behind the Sorkin-Johnston vacuum.

`eigvals_arnoldi(A, k, m, tol)` is the iterative solver itself with its knobs exposed: the
subspace size `m` and the tolerance. The `k=` forms of the four eigen functions call the same
engine path.

```python
K = 0.5 * (c.C - c.C.T)                  # real antisymmetric, lazy over the bits
print(type(K).__name__, K.is_lazy)       # AntiSymmetricMatrix True
print(pc.eigvals_skew(K, 2))             # [0.+421.50414755j 0.-421.50414755j]: dense
print(pc.eigvals_arnoldi(K, 2))          # [0.+421.50414755j 0.-421.50414755j]: iterative
```

The eigenvalues of `iD` are real (it is Hermitian); those of `K = D` are `i` times them. The
[[guides/Pauli-Jordan.md|Pauli-Jordan]] guide works through the physics.

## Dtypes and precision

LAPACK computes in four types, and every linear-algebra function picks NumPy's:

| Input dtype | Computed and returned in |
|---|---|
| bool, int8 to int64, uint8 to uint64 | float64 |
| float16, float32 | float32 |
| float64 | float64 |
| complex_float16, complex_float32 | complex64 |
| complex_float64 | complex128 |

Single precision stays single: `eigh` of a float32 matrix runs `ssyevd`, as NumPy's does.
float16 is accepted (NumPy's `linalg` refuses it) and computed in float32. One difference:
`eig` and `eigvals` of float32 input are solved in single precision here, where NumPy solves in
double and rounds, so NumPy's float32 eigenvalues are about 100x closer to the exact ones (n =
300: relative error 5e-8 there, 4e-6 here). For those digits, convert first:
`pc.eig(A.astype("float64"))`.

```python
Z = pc.matrix([ [1, 2], [3, 4] ])          # int32
print(pc.inv(Z).dtype, pc.inv(Z.astype("float32")).dtype)   # float64 float32
```

## Size: what needs RAM and what streams

| Operation | Memory it needs |
|---|---|
| products, element-wise arithmetic, comparisons, bitwise logic | streams through file-backed operands; the result is file-backed when large |
| `sum`, `max`, `min`, `trace`, norms 1, inf and Frobenius | one pass over the operand |
| the eigen functions with `k=` | the Krylov basis (about 2m n values) and the n x k result; the matrix stays where it is |
| `solve`, `inv`, `det`, `slogdet`, `lu`, `qr`, `cholesky`, `svd`, `pinv`, `lstsq`, `matrix_rank`, `cond`, 2-norms, eigen functions without `k` | a dense copy of the matrix in a LAPACK work buffer, in RAM, also when the matrix is a file |

A diagonal or identity matrix is the exception to the last row: everything is answered from its
diagonal in O(n). Past RAM, the route to a spectrum is `k`. How matrices move between RAM and
files is in [[guides/Storage and Memory.md|Storage and Memory]].

A long call (a large factorization, a top-k solve over a file) shows a progress line after 5
seconds and stops on Ctrl-C: between panels for products and LU, at the end of the current
routine for a single LAPACK call. [[docs/functions/pycauset.set_progress.md|set_progress]] turns
the line off, and [[docs/functions/pycauset.set_num_threads.md|set_num_threads]] sets the
number of threads.

## Errors

| Exception | When |
|---|---|
| `numpy.linalg.LinAlgError` | not square; singular (`solve`, `inv`); not positive definite (`cholesky`); an inf or nan in an SVD-based function ("SVD did not converge") |
| `ValueError` | shapes that do not match or broadcast; `k` out of range; `eigh(A, k=...)` of a matrix that is not exactly symmetric; `bool(A == B)` for a matrix (use `.all()`) |
| `OverflowError` | an integer result that does not fit 64 bits |
| `MemoryError` | a whole-spectrum eigenproblem that cannot fit in free RAM (use `k`) |
| `RuntimeError` | a top-k solve that did not converge to `tol` (the message names the remedy) |
| `TypeError` | a NumPy ufunc on a PyCauset object; `abs`, `**`, `//`, `%` on a matrix; bitwise logic on floats |

## See also

- [[docs/index|API Reference]]: every function by topic
- [[guides/Matrix Guide.md|Matrix Guide]]: the structure classes and views
- [[guides/Lazy Evaluation.md|Lazy Evaluation]]: lazy products and where time is spent
- [[guides/Numpy Integration.md|NumPy Integration]]: moving data in and out, mixed operands
- [[guides/Differences from NumPy.md|Differences from NumPy]]: the deliberate differences
- [[guides/Value Bounds.md|Value Bounds]]: exact integer products
- [[guides/Pauli-Jordan.md|Pauli-Jordan]]: the spectrum of a causal set
- [[internals/Algorithms.md|Algorithms]]: the kernels behind each operation
