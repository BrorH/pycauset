# pycauset.AntiSymmetricMatrix

```python
class pycauset.AntiSymmetricMatrix(n, dtype="float64")
```

An `n × n` antisymmetric matrix (`A == -A.T`, zero diagonal) that stores only the strict
upper triangle; writing `A[i, j]` also sets `A[j, i] = -value`. Supports the signed dtypes (integers, floats, complex); unsigned and `bool` storage cannot hold `-value`.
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
`AntiSymmetricMatrix.from_triangular(T)`.

## Example

```python
import pycauset as pc

A = pc.AntiSymmetricMatrix(3)
A[0, 1] = 2.0
assert A[1, 0] == -2.0 and A[1, 1] == 0.0
```
