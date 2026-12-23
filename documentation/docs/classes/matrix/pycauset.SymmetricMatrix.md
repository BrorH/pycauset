# pycauset.SymmetricMatrix

```python
class pycauset.SymmetricMatrix(n, dtype="float64")
```

An `n × n` symmetric matrix (`A == A.T`) that stores only the upper triangle; writing
`A[i, j]` also sets `A[j, i]` (a block that sets both of a pair must give them the same value,
else `ValueError`: [[guides/Matrix Guide|Matrix Guide]], assignment). Supports every dtype; a complex symmetric matrix satisfies `A == A.T` (for `A == A.conj().T` use [[docs/classes/matrix/pycauset.HermitianMatrix.md|HermitianMatrix]]). See also
[[docs/functions/pycauset.symmetric.md|pycauset.symmetric]].

## Methods

Everything in [[docs/classes/matrix/pycauset.MatrixBase.md|MatrixBase]], plus
`SymmetricMatrix.from_triangular(T)`: the symmetric matrix whose upper triangle is that of
the `TriangularMatrix` `T` (upper, and not `bool`: a causal matrix raises `TypeError`, a lower
triangle, `T.T`, `ValueError`; `C + C.T` is the symmetric matrix of a causal matrix `C`).

Element-wise results: `S + S`, `S - S` and `S * S` are symmetric, and so is `S / S` of two
symmetric (or diagonal and symmetric) real matrices, `nan` where both are zero included (the
quotient is the same below the diagonal). An antisymmetric by an antisymmetric division is
dense: `(-a) / 0` is `-(a / 0)` where the zero has no sign.

## Example

```python
import pycauset as pc

S = pc.SymmetricMatrix(3)
S[0, 2] = 4.0
assert S[2, 0] == 4.0
```

## See also

* [[docs/functions/pycauset.symmetric.md|pycauset.symmetric]]: build one from data
* [[docs/classes/matrix/pycauset.AntiSymmetricMatrix.md|AntiSymmetricMatrix]], [[docs/classes/matrix/pycauset.HermitianMatrix.md|HermitianMatrix]]
* [[docs/functions/pycauset.eigh.md|pycauset.eigh]], [[docs/functions/pycauset.eigvalsh.md|eigvalsh]], [[docs/functions/pycauset.cholesky.md|cholesky]]: the routines for symmetric input
