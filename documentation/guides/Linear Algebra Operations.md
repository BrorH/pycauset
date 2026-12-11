# Linear Algebra Operations

This guide shows how to use PyCauset’s linear algebra surface end-to-end: matrix math, solves/factorizations, spectral/SVD tools and stability utilities.

## Shapes, dtypes, and storage

- Matrices are 2D only; vectors are 1-D, as NumPy's (`A @ v` is a vector of shape `(n,)`), and `v.T` is a `(1, n)` row.
- Choose dtype at creation (`float64/32/16`, `int*`, `uint*`, `complex_float*`, `bit/bool`). No implicit promotion beyond the documented promotion rules.
- Large data may be memory-mapped to disk automatically; see [[guides/Storage and Memory|Storage and Memory]].

## Matrix construction (recap)

```python
import pycauset as pc
import numpy as np

A = pc.matrix([ [1., 2.], [3., 4.] ], dtype="float64")
B = pc.zeros((2, 2), dtype="float32")
C = pc.matrix(np.random.rand(2, 3))      # dtype inferred (float64)

```

See [[docs/functions/pycauset.matrix.md|pycauset.matrix]], [[docs/functions/pycauset.zeros.md|pycauset.zeros]], [[docs/functions/pycauset.ones.md|pycauset.ones]].

## Multiplication and elementwise ops

```python
M = pc.matrix([ [1, 2], [3, 4] ], dtype="float64")
N = pc.matrix([ [5, 6], [7, 8] ], dtype="float64")

P = M @ N                  # matmul
Q = pc.matmul(M, N)         # same as @
E = M * N                   # elementwise multiply
S = M + N                   # elementwise add
```
- Matmul shape rule: `M.shape[1] == N.shape[0]`; result `(M.shape[0], N.shape[1])`.
- Elementwise ops follow NumPy 2D broadcasting.
- See [[docs/functions/pycauset.matmul.md|pycauset.matmul]], [[docs/functions/pycauset.sum.md|pycauset.sum]], [[docs/functions/pycauset.divide.md|pycauset.divide]].

### Mixed Operations (Interop)

You can use NumPy arrays directly in operations with PyCauset matrices. PyCauset automatically handles the conversion.

```python
N_np = np.eye(2)
M = pc.matrix([ [1, 2], [3, 4] ], dtype="float64")

# Mix NumPy and PyCauset (returns PyCauset matrix)
Res = M @ N_np
Diff = M - N_np
```

## Solves and least squares

```python
A = pc.matrix([ [3., 1.], [1., 2.] ], dtype="float64")
b = pc.matrix([ [9.], [8.] ], dtype="float64")   # column vector (2×1)
x = pc.solve(A, b)

# Least squares
A_ls = pc.matrix([ [1., 1.], [1., 2.], [1., 3.] ], dtype="float64")
b_ls = pc.matrix([ [1.], [2.], [2.5] ], dtype="float64")
x_ls = pc.lstsq(A_ls, b_ls)
```
- `solve` requires square `A`; raises if singular/shape mismatch.
- `lstsq` works for over/underdetermined systems and returns the least-squares solution `x` only (NumPy's `lstsq(a, b)[0]`; NumPy also returns the residuals, rank and singular values).
- Triangular systems: `solve` recognises a triangular, diagonal or identity `A` by its class and does one triangular solve. [[docs/functions/pycauset.solve_triangular.md|pycauset.solve_triangular]] gives the same answer and raises for any other class of `A`.
- See [[docs/functions/pycauset.solve.md|pycauset.solve]], [[docs/functions/pycauset.lstsq.md|pycauset.lstsq]].

## Factorizations

```python
A = pc.matrix([ [4., 12., -16.], [12., 37., -43.], [-16., -43., 98.] ], dtype="float64")
L = pc.cholesky(A)     # lower-triangular

M = pc.matrix([ [1., 2.], [3., 4.] ], dtype="float64")
P, L, U = pc.lu(M)   # returns (P, L, U)
```
- `cholesky` expects Hermitian positive-definite; raises otherwise.
- `lu` factors any `m x n` matrix; returns `(P, L, U)`.
- See [[docs/functions/pycauset.cholesky.md|pycauset.cholesky]], [[docs/functions/pycauset.lu.md|pycauset.lu]].

## Spectral (eigen) and SVD

```python
A = pc.matrix([ [0., -1.], [1., 0.] ], dtype="float64")
vals, vecs = pc.eig(A)

sym = pc.matrix([ [2., 1.], [1., 2.] ], dtype="float64")
vals_sym, vecs_sym = pc.eigh(sym)   # symmetric/Hermitian

U, s, Vh = pc.svd(sym)
pinv = pc.pinv(sym)
```
- Use `eig/eigvals` for general matrices; `eigh/eigvalsh` for symmetric/Hermitian (faster/stable).
- `svd` returns `(U, s, Vh)`; `pinv` uses SVD internally.
- See [[docs/functions/pycauset.eig.md|pycauset.eig]], [[docs/functions/pycauset.eigh.md|pycauset.eigh]], [[docs/functions/pycauset.eigvals.md|pycauset.eigvals]], [[docs/functions/pycauset.eigvalsh.md|pycauset.eigvalsh]], [[docs/functions/pycauset.svd.md|pycauset.svd]], [[docs/functions/pycauset.pinv.md|pycauset.pinv]].

## Inversion and stability utilities

```python
A = pc.matrix([ [4., 7.], [2., 6.] ], dtype="float64")
A_inv = pc.inv(A)

val, logabsdet = pc.slogdet(A)
κ = pc.cond(A)
```
- `inv` takes a square matrix of any dtype, structure and view (integers give float64); a singular matrix raises `numpy.linalg.LinAlgError`.
- `slogdet` returns `(sign, logabsdet)`; `cond` returns condition number.
- See [[docs/functions/pycauset.inv.md|pycauset.inv]], [[docs/functions/pycauset.slogdet.md|pycauset.slogdet]], [[docs/functions/pycauset.cond.md|pycauset.cond]].

## Dtype and precision

- Respect user dtype; no silent promotion except documented mixes (float32 with float64 →
  float32 with a `PyCausetDTypeWarning`, integer with float → a float wide enough for the
  integer, bool `+` / `-` → int8 counts, a causal matrix's `C @ C` → path counts in int8,
  int16 or int32 by its size, other bool products → int32). Cast inputs to float64 to compute in float64.

## Indexing/slicing recap

Dense matrices support NumPy-style indexing: basic slices are views; advanced (int/bool arrays) are copies; assignments broadcast and warn on dtype/overflow casts. A principal window of a structured matrix (the same rows and columns) keeps its class; other slices of structured types are dense copies. See [[guides/Matrix Guide.md|Matrix Guide]] and [[docs/classes/matrix/pycauset.MatrixBase.md|pycauset.MatrixBase]].

## Persistence

- Large matrices are file-backed automatically; views share storage until written (copy-on-write).
- Save/load with [[docs/functions/pycauset.save.md|pycauset.save]] and [[docs/functions/pycauset.load.md|pycauset.load]]; saving a window stores just the window.

## Size limits

Factorizations and eigen problems (`solve`, `inv`, `det`, `cholesky`, `qr`, `lu`, `svd`,
`eigh`, `eig`, `lstsq`, `pinv`, `matrix_rank`, `cond`) copy the matrix into a LAPACK work
buffer, so they need it to fit in RAM, also when it is file-backed (a `DiagonalMatrix` or
`IdentityMatrix` is answered from its diagonal: no work buffer, LAPACK's values on that
diagonal; `cholesky`, `lu`, `qr` and `eig`'s eigenvectors come back as diagonal or identity
matrices, and `svd` gives exact zeros where LAPACK's dense route leaves ~1e-16). Matrix products and
element-wise operations stream through larger-than-RAM matrices, and the eigen functions with
`k` (`pc.eigh(M, k=10)`, `pc.eig`, `pc.eigvalsh`, `pc.eigvals`) find the `k` eigenpairs of
largest magnitude of a file-backed matrix through matrix-vector products only: the matrix is
never copied; the solver keeps its Krylov basis (2m vectors of length n, m about 2k and at least
30-64) and the n x k result. Every eigenpair (no `k`) needs the
dense matrix in RAM; past it, use `k`. One limit of `k`: an eigenvalue repeated exactly among
the k largest (a lattice or another highly symmetric order) can come back fewer times than it
occurs, with no error (every returned pair is a true eigenpair); for such matrices use the full
decomposition.

## Troubleshooting & warnings

- Dtype cast warnings: `PyCausetDTypeWarning` when casting RHS arrays to a narrower/different dtype.
- Overflow risk warnings: `PyCausetOverflowRiskWarning` for float→int or narrowing casts in assignment. Integer products widen to hold their values instead (value bounds; DType System §5.1).

## See also

- [[docs/index|API Reference]]
- [[guides/Numpy Integration.md|NumPy Integration]]
- [[guides/Matrix Guide.md|Matrix Guide]]
- [[guides/Storage and Memory.md|Storage and Memory]]
- [[project/protocols/NumPy Alignment Protocol.md|NumPy Alignment Protocol]]
- [[internals/Compute Architecture.md|Compute Architecture]]
