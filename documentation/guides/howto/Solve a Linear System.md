# Solve a linear system

**Task:** find x with `A @ x = b`, for one right-hand side or many, and the least-squares x when
the system has more equations than unknowns.

## A square system

```python
import numpy as np
import pycauset as pc

A = pc.matrix([ [4.0, 1.0, 0.0],
                [1.0, 3.0, 1.0],
                [0.0, 1.0, 2.0] ])
b = pc.vector([1.0, 2.0, 3.0])

x = pc.solve(A, b)
print(x)          # [0.22222222 0.11111111 1.44444444]
print(A @ x)      # [1. 2. 3.]
```

Several right-hand sides are the columns of a matrix, and the answer is a matrix of the same
shape:

```python
B = pc.matrix([ [1.0, 0.0], [0.0, 1.0], [1.0, 1.0] ])
X = pc.solve(A, B)
print(type(X).__name__, X.shape)   # DenseMatrix (3, 2)
```

## A triangular or diagonal system

`solve` looks at the class of `A`. A `TriangularMatrix` or `DiagonalMatrix` is solved by one
triangular solve, O(n^2) instead of the O(n^3) of an LU factorization, with no flag to set:

```python
T = pc.TriangularMatrix(3, dtype="float64", has_diagonal=True)
T[:, :] = np.array([ [2.0, 1.0, 1.0],
                     [0.0, 4.0, 1.0],
                     [0.0, 0.0, 8.0] ])
print(pc.solve(T, b))                       # [0.109375 0.40625  0.375   ]
print(pc.solve(pc.diag([2.0, 4.0, 8.0]), b))  # [0.5   0.5   0.375]
```

`pc.solve_triangular(T, b)` gives the same answer and refuses anything that is not triangular,
which is useful as an assertion.

A causal-set example: `I - C` of a causal matrix is a lazy triangular view over the bits, and
`(I - C)^-1 = I + C + C^2 + ...` sums chains of every length. Solving against a vector of ones
counts the chains that start at each element (the element alone included):

```python
c = pc.causet(n=6, seed=3)
M = pc.identity(6) - c.C
print(type(M).__name__, M.is_lazy)   # TriangularMatrix True
print(pc.solve(M, pc.ones(6)))      # [5. 4. 1. 1. 2. 1.]
```

## More equations than unknowns

```python
M = pc.matrix([ [1.0, 0.0], [1.0, 1.0], [1.0, 2.0] ])
y = pc.vector([1.0, 2.0, 2.0])
print(pc.lstsq(M, y))     # [1.16666667 0.5       ]
```

`lstsq` returns only x. NumPy's `lstsq` returns a tuple (x, residuals, rank, singular values);
the rank is `pc.matrix_rank(M)` and the singular values `pc.svdvals(M)`.

## Why

`solve` runs NumPy's algorithm, LU with partial pivoting (the factorization LAPACK's `?getrf` gives, then triangular solves), in
NumPy's LAPACK dtype: integer and bool input is solved in float64, float32 stays float32. A
singular matrix raises `numpy.linalg.LinAlgError`, the same exception NumPy raises, so existing
`except` clauses keep working. Prefer `solve(A, b)` to `inv(A) @ b`: it is cheaper and more
accurate. The LU recursion and the triangular solves check for Ctrl-C between blocks, so a large solve
can be stopped.

## See also

- [[docs/functions/pycauset.solve.md|pycauset.solve]],
  [[docs/functions/pycauset.solve_triangular.md|pycauset.solve_triangular]],
  [[docs/functions/pycauset.lstsq.md|pycauset.lstsq]]
- [[docs/functions/pycauset.inv.md|pycauset.inv]],
  [[docs/functions/pycauset.pinv.md|pycauset.pinv]]
- [[guides/howto/Invert or Factor a Matrix|Invert or factor a matrix]]
- [[guides/howto/Build a Structured Matrix|Build a matrix with a structure]]
- [[guides/Linear Algebra Operations|Linear Algebra Operations]]
