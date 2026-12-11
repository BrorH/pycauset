# pycauset.AntiSymmetricMatrix

```python
class pycauset.AntiSymmetricMatrix(n, dtype="float64")
```

An `n × n` antisymmetric matrix (`A == -A.T`, zero diagonal) that stores only the upper
triangle (`n(n+1)/2` elements, the diagonal as zeros); writing `A[i, j]` also sets `A[j, i] = -value`. Supports the signed dtypes (integers, floats, complex); unsigned and `bool` storage cannot hold `-value`.
For the same reason an integer matrix refuses its dtype's most negative value (-128 in int8, whose
negative is not an int8): writing it, or building from data holding it with
[[docs/functions/pycauset.antisymmetric.md|pycauset.antisymmetric]], raises `OverflowError`.
A cast into an integer dtype (`A.astype("int8")`) that reaches that value is a `DenseMatrix` with
NumPy's values (`astype` wraps 128 to -128 on both sides); every other integer cast keeps the
class.
The Pauli-Jordan matrix iΔ of a causal set
([[docs/functions/pycauset.pauli_jordan.md|pycauset.pauli_jordan]]) is a complex
`AntiSymmetricMatrix`, and Hermitian: [[docs/functions/pycauset.eigvalsh.md|pycauset.eigvalsh]] and
[[docs/functions/pycauset.eigh.md|pycauset.eigh]] (with `k` for the largest few) give its spectrum.
[[docs/functions/pycauset.eigvals_skew.md|pycauset.eigvals_skew]] is for a real antisymmetric
matrix such as Δ. See also
[[docs/functions/pycauset.antisymmetric.md|pycauset.antisymmetric]].

## Difference from NumPy

The diagonal always reads `+0.0`, also for `-A` and `A * -1.0`, where NumPy's `-a` gives
`-0.0`. `A.T` is stored as `A` with a factor of -1, the same representation as `-A`, so the two
cannot be told apart; `+0.0` is the value of `A.T`'s diagonal (the sign of zero is visible
through `1 / x`, `np.signbit` or `copysign`).

The diagonal is a structural zero (an element the class does not store), and a structural zero
times anything is 0: `A * np.inf`, and `A * S` with a `SymmetricMatrix` `S` whose diagonal holds
`inf` or `nan` (an antisymmetric result, whatever the two dtypes), have a `0` diagonal where
NumPy gives `nan` (`0 * inf`). Every other value is NumPy's.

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

## See also

* [[docs/functions/pycauset.antisymmetric.md|pycauset.antisymmetric]]: build one from data
* [[docs/classes/matrix/pycauset.SymmetricMatrix.md|SymmetricMatrix]]: `A == A.T`
* [[docs/classes/matrix/pycauset.SkewHermitianMatrix.md|SkewHermitianMatrix]]: the complex case
* [[docs/functions/pycauset.eigvals_skew.md|pycauset.eigvals_skew]], [[docs/functions/pycauset.eig_skew.md|eig_skew]]: its imaginary spectrum
* [[docs/functions/pycauset.pauli_jordan.md|pycauset.pauli_jordan]]: `i` times an antisymmetric matrix
