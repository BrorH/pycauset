# Build a matrix with a structure

**Task:** make a symmetric, antisymmetric, Hermitian, triangular, diagonal or identity matrix, so
that PyCauset stores only what the structure needs and picks the right algorithms for it.

In PyCauset the structure is the class. `pc.matrix(data)` always gives a `DenseMatrix`, even for
data that happens to be symmetric: PyCauset never guesses a structure from the values. You say
which one you mean, and it is checked once when the matrix is built.

## The constructors

```python
import numpy as np
import pycauset as pc

S = pc.symmetric(np.array([ [2.0, 1.0], [1.0, 3.0] ]))       # stores one triangle
A = pc.antisymmetric(np.array([ [0.0, 1.0], [-1.0, 0.0] ]))  # one triangle, zero diagonal
H = pc.hermitian(np.array([ [2.0, 1j], [-1j, 3.0] ]))         # complex, H = H.conj().T
D = pc.diag([1.0, 2.0, 3.0])                                   # n values
I = pc.identity(3)                                             # nothing but a size and a scale
C = pc.causal_matrix(np.triu(np.ones((4, 4)), 1))             # bits of the strict upper triangle

for M in (S, A, H, D, I, C):
    print(type(M).__name__, M.dtype, M.shape)
# SymmetricMatrix float64 (2, 2)
# AntiSymmetricMatrix float64 (2, 2)
# HermitianMatrix complex_float64 (2, 2)
# DiagonalMatrix float64 (3, 3)
# IdentityMatrix float64 (3, 3)
# TriangularMatrix bool (4, 4)
```

Data that does not have the structure is refused (floats are compared with NumPy's `isclose`, so
rounding noise passes; `rtol=` and `atol=` set the tolerance):

```python
try:
    pc.symmetric(np.array([ [1.0, 2.0], [2.1, 1.0] ]))
except ValueError as e:
    print(e)   # symmetric() input is not symmetric: A != A.T (within tolerance)
```

## A triangular matrix

A `TriangularMatrix` stores the upper triangle, with or without its diagonal. Allocate it, then
fill it from an array or element by element; a non-zero below the diagonal is refused:

```python
T = pc.TriangularMatrix(3, dtype="float64", has_diagonal=True)
T[:, :] = np.array([ [1.0, 2.0, 3.0],
                     [0.0, 4.0, 5.0],
                     [0.0, 0.0, 6.0] ])
try:
    T[2, 0] = 1.0
except ValueError as e:
    print("refused:", e)    # refused: Upper triangular
print(type(T.T).__name__, T.T.is_transposed())   # TriangularMatrix True
```

A lower triangle is the transpose of an upper one (`T.T`), a view with no copy.

## What operations keep

Structure travels through operations whenever the result is guaranteed to have it:

```python
M = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
print(type(S + S).__name__, type(2 * S).__name__, type(S @ S).__name__)
# SymmetricMatrix SymmetricMatrix DenseMatrix
print(type(M + M.T).__name__)               # SymmetricMatrix
print(type(T @ T).__name__, type(T + pc.diag([1.0, 2.0, 3.0])).__name__)
# TriangularMatrix TriangularMatrix
print(type(D * pc.matrix(np.ones((3, 3)))).__name__)   # DiagonalMatrix
print(type(C @ C).__name__, (C @ C).dtype)  # TriangularMatrix int8
print(type(C + C.T).__name__)               # SymmetricMatrix
```

`S @ S` is dense because the product of two symmetric matrices is not symmetric in general. `M + M.T`
of any square matrix is symmetric by construction, so PyCauset stores it packed. `C @ C` of a
causal matrix counts paths of length two; it stays upper triangular and gets the smallest integer
type that holds the largest possible count.

## Why

A structure class saves memory and time at once. A symmetric matrix stores n(n+1)/2 values, a
diagonal one n, an identity none, a causal matrix one bit per pair above the diagonal (n^2/16
bytes in all, against NumPy's n^2 bytes for a bool array or 8n^2 for float64). The algorithms
follow the class: `solve` of a triangular matrix is a single triangular solve, `inv` of a
diagonal is n divisions, `eigvals` of a triangular matrix reads its diagonal. The table of result
classes for every pair of operands is in the [[guides/Matrix Guide|Matrix Guide]].

![Bytes per structure class at n = 2048](../../docs/assets/figures/structure_memory.png)

## See also

- [[docs/functions/pycauset.symmetric.md|pycauset.symmetric]],
  [[docs/functions/pycauset.antisymmetric.md|pycauset.antisymmetric]],
  [[docs/functions/pycauset.hermitian.md|pycauset.hermitian]]
- [[docs/functions/pycauset.diag.md|pycauset.diag]],
  [[docs/functions/pycauset.identity.md|pycauset.identity]],
  [[docs/functions/pycauset.causal_matrix.md|pycauset.causal_matrix]]
- [[docs/classes/matrix/pycauset.TriangularMatrix.md|pycauset.TriangularMatrix]],
  [[docs/classes/matrix/pycauset.SymmetricMatrix.md|pycauset.SymmetricMatrix]]
- [[guides/howto/Choose a dtype|Choose a dtype]]
- [[guides/Matrix Guide|Matrix Guide]]
