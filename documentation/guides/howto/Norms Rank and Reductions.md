# Compute norms, rank and reductions

Summarize a matrix by a number or a vector: a norm, the rank, the condition number, a sum, the
largest or smallest element, the trace.

## Norms

[`pc.norm`](../../docs/functions/pycauset.norm.md) measures the size of a matrix or vector.
Its `ord` argument chooses which norm, with the same meanings as in `np.linalg.norm`:

| `ord` | norm of a matrix | norm of a vector |
|---|---|---|
| `None` (the default), `"fro"` | Frobenius: the square root of the sum of squares | Euclidean |
| `2` | the largest singular value | Euclidean |
| `1` | the largest column sum of absolute values | the sum of absolute values |
| `np.inf` | the largest row sum of absolute values | the largest absolute value |
| `"nuc"` | the sum of the singular values | |

```pycon
>>> import numpy as np
>>> import pycauset as pc
>>> A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
>>> pc.norm(A)
5.477225575051661
>>> pc.norm(A, 2)
5.464985704219043
>>> pc.norm(A, np.inf)
7.0
>>> v = pc.vector([3.0, 4.0])
>>> pc.norm(v), pc.norm(v, 1), pc.norm(v, np.inf)
(5.0, 7.0, 4.0)
```

## Rank and condition number

[`pc.matrix_rank`](../../docs/functions/pycauset.matrix_rank.md) (also called
[`pc.rank`](../../docs/functions/pycauset.rank.md)) and
[`pc.cond`](../../docs/functions/pycauset.cond.md) come from the singular values:

```pycon
>>> pc.matrix_rank(A)
2
>>> pc.cond(A)
14.9330343736592...
>>> pc.matrix_rank(pc.matrix([ [1.0, 2.0], [2.0, 4.0] ]))
1
```

The singular values are computed from a dense copy, so the matrix must fit in RAM.

## Sums, extremes and the trace

[`pc.sum`](../../docs/functions/pycauset.sum.md),
[`pc.mean`](../../docs/functions/pycauset.mean.md),
[`pc.trace`](../../docs/functions/pycauset.trace.md),
[`pc.max`](../../docs/functions/pycauset.max.md) and
[`pc.min`](../../docs/functions/pycauset.min.md) are also methods of the matrix, as in NumPy.
`axis=` gives one value per column (`axis=0`) or per row
(`axis=1`):

```pycon
>>> A.sum()
10.0
>>> A.trace()
5.0
>>> A.max(), A.min()
(4.0, 1.0)
>>> A.sum(axis=0)
DenseVector([4., 6.], dtype=float64)
>>> A.mean()
2.5
```

On a causal matrix the same calls count. The causal matrix of a causal set has a 1 at `(i, j)`
when element `i` precedes element `j`; a causal set
([`CausalSet`](../../docs/classes/spacetime/pycauset.CausalSet.md)) gives it as `c.C`. Its sum is the number of
related pairs, and its row sums are the sizes of the elements' futures:

```pycon
>>> c = pc.spacetime.MinkowskiDiamond(2).sprinkle(5, seed=3)
>>> C = c.C
>>> C
TriangularMatrix([[0, 0, 1, 1, 1],
                  [0, 0, 1, 0, 1],
                  [0, 0, 0, 0, 1],
                  [0, 0, 0, 0, 1],
                  [0, 0, 0, 0, 0]], dtype=bool)
>>> C.sum()
7
>>> C.sum(axis=1)
DenseVector([3, 2, 1, 1, 0], dtype=int64)
```

## Why

Norms of single-precision input are summed in double precision, one of the
[[guides/Differences from NumPy|deliberate differences from NumPy]].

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
