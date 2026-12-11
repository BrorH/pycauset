# Compute norms, rank and reductions

**Task:** summarise a matrix by a number or a vector: a norm, the rank, the condition number,
sums, extremes, the trace.

## Norms

```python
import numpy as np
import pycauset as pc

A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
print(pc.norm(A))            # 5.477225575051661   Frobenius, the default
print(pc.norm(A, 2))         # 5.464985704219042   largest singular value
print(pc.norm(A, 1))         # 6.0                 largest column sum
print(pc.norm(A, np.inf))    # 7.0                 largest row sum
print(pc.norm(A, "nuc"))     # 5.830951894845299   sum of singular values

v = pc.vector([3.0, 4.0])
print(pc.norm(v), pc.norm(v, 1), pc.norm(v, np.inf))   # 5.0 7.0 4.0
```

The `ord` argument means what it means in `np.linalg.norm`.

## Rank and condition number

```python
print(pc.matrix_rank(A))     # 2
print(pc.cond(A))            # 14.933034373659265
print(pc.matrix_rank(pc.matrix([ [1.0, 2.0], [2.0, 4.0] ])))   # 1
```

Both come from the singular values (`?gesdd`), so they need the matrix in RAM. `pc.rank` is
another name for `matrix_rank`.

## Sums, extremes and the trace

```python
print(pc.sum(A), pc.trace(A))      # 10.0 5.0
print(pc.max(A), pc.min(A))        # 4.0 1.0
print(pc.sum(A, axis=0))           # [4. 6.]
print(A.mean())                    # 2.5
```

On a causal matrix the same calls count: `pc.sum(C)` is the number of relations, `C.sum(axis=1)`
the size of each element's future, and the squared Frobenius norm of a 0/1 matrix is its number
of ones:

```python
c = pc.causet(n=500, seed=1)
print(pc.sum(c.C))                          # 64054
print(round(pc.norm(c.C, "fro") ** 2))      # 64054
print(c.C.sum(axis=1)[:3])                  # [488 453 450], the sizes of three futures
```

## Why

Reductions run in PyCauset's own kernels and give the same bits whatever the thread count; norms
of single-precision input are summed in double precision (one of the deliberate differences from
NumPy). A sum or trace of a lazy product does not form the product: `pc.sum(A @ B)` is `A`'s
column sums against `B`'s row sums, O(n^2) instead of O(n^3), and `pc.sum(C @ C)`, the number of
3-element chains of a causal set, is exact. `pc.max` and `pc.min` measure a matrix once and keep
the answer with it (a derived value) until it changes.

## See also

- [[docs/functions/pycauset.norm.md|pycauset.norm]],
  [[docs/functions/pycauset.matrix_rank.md|pycauset.matrix_rank]],
  [[docs/functions/pycauset.cond.md|pycauset.cond]]
- [[docs/functions/pycauset.sum.md|pycauset.sum]],
  [[docs/functions/pycauset.trace.md|pycauset.trace]],
  [[docs/functions/pycauset.max.md|pycauset.max]],
  [[docs/functions/pycauset.min.md|pycauset.min]]
- [[guides/howto/Invert or Factor a Matrix|Invert or factor a matrix]]
- [[guides/Linear Algebra Operations|Linear Algebra Operations]]
