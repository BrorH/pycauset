# pycauset.AntiSymmetricMatrix

```python
class pycauset.AntiSymmetricMatrix(n, dtype="float64")
```

An `n × n` antisymmetric matrix (`A == -A.T`, zero diagonal) that stores only the upper
triangle (`n(n+1)/2` elements, the diagonal as zeros); writing `A[i, j]` also sets `A[j, i] = -value`. Supports the signed dtypes (integers, floats, complex); unsigned and `bool` storage cannot hold `-value`.
The Pauli–Jordan operator is antisymmetric; its spectrum is computed by
[[docs/functions/pycauset.eigvals_skew.md|pycauset.eigvals_skew]]. See also
[[docs/functions/pycauset.antisymmetric.md|pycauset.antisymmetric]].

## Difference from NumPy

The diagonal always reads `+0.0`, also for `-A` and `A * -1.0`, where NumPy's `-a` gives
`-0.0`. `A.T` is stored as `A` with a factor of -1, the same representation as `-A`, so the two
cannot be told apart; `+0.0` is the value of `A.T`'s diagonal. Only the sign of zero differs
(visible through `1 / x`, `np.signbit` or `copysign`); every other value is NumPy's.

## Methods

Everything in [[docs/classes/matrix/pycauset.MatrixBase.md|MatrixBase]], plus
`AntiSymmetricMatrix.from_triangular(T)` (`T` an upper `TriangularMatrix` of a signed dtype: a
`bool` triangle raises `TypeError`, a lower one, `T.T`, `ValueError`).

## Example

```python
import pycauset as pc

A = pc.AntiSymmetricMatrix(3)
A[0, 1] = 2.0
assert A[1, 0] == -2.0 and A[1, 1] == 0.0
```
