# pycauset.HermitianMatrix

```python
class pycauset.HermitianMatrix(n, dtype="complex_float64")
```

An `n × n` Hermitian matrix (`A == A.conj().T`, real diagonal) that stores only the upper
triangle; writing `A[i, j]` also sets `A[j, i] = conj(value)`. Complex dtypes
only (`complex_float16`, `complex_float32`, `complex_float64`; a real dtype raises `ValueError`);
a real Hermitian matrix is a [[docs/classes/matrix/pycauset.SymmetricMatrix.md|SymmetricMatrix]].

A complex `SymmetricMatrix` (`A == A.T`) is a different structure. In causal set theory,
`i` times the Pauli-Jordan operator is Hermitian.

Writing a diagonal element with a non-zero imaginary part raises `ValueError`. `A.T` is
`A.conj()` and `A.H` is `A` (both O(1) views). The diagonal stays real under every real factor:
with `H[0, 0] = inf`, `(-2.0 * H)[0, 0]` reads `-inf + 0j` where NumPy's complex product gives
`-inf + nan j` ([[guides/Differences from NumPy|Differences from NumPy]]).

## Results that stay Hermitian

`H1 + H2`, `H1 - H2` and the element-wise product `H1 * H2` of two Hermitian matrices of one
dtype are `HermitianMatrix` (computed over the stored triangle), also when an operand is a view
that is still Hermitian (`H.T`, `H.conj()`, `2.5 * H`: a real, finite factor); so is the
element-wise product `S1 * S2` of two `SkewHermitianMatrix`, while `S1 ± S2` and `H * S` are
`SkewHermitianMatrix`. Principal windows (`H[1:4, 1:4]`) keep the class too, and the
element-wise product with a `DiagonalMatrix` is a `DiagonalMatrix`. Mixed dtypes and other
operands give a `DenseMatrix` with the same values.

`H.astype(dtype)` to a complex dtype, `.copy()` and `pc.materialize` keep the class, of a view
too (`H.conj()`, `2 * H`, `-H`, `S.T` of a skew-Hermitian `S`). An imaginary factor (`1j * H`,
`H / 2j`) gives a [[docs/classes/matrix/pycauset.SkewHermitianMatrix.md|SkewHermitianMatrix]];
any other non-real factor a `DenseMatrix` with the same values. `A + A.H` of one complex matrix,
`A.dot(A.H)`, `H.dot(H)` and `pc.inv(H)` are `HermitianMatrix` too. `H.astype` to a real dtype (NumPy's values: the
real part, or `x != 0` for `bool`) is a [[docs/classes/matrix/pycauset.SymmetricMatrix.md|SymmetricMatrix]].

## Methods

Everything in [[docs/classes/matrix/pycauset.MatrixBase.md|MatrixBase]], plus
`HermitianMatrix.from_triangular(T)` (the upper triangle of a complex `TriangularMatrix`;
its diagonal must be real).

## Example

```python
import pycauset as pc

H = pc.HermitianMatrix(2, dtype="complex_float64")
H[0, 0], H[1, 1] = 2, 3
H[0, 1] = 1 + 2j                 # also sets H[1, 0] to the conjugate
print(H)
# [ [2.+0.j 1.+2.j]
#   [1.-2.j 3.+0.j]]
print(H[1, 0])                   # (1-2j)
print(pc.eigvalsh(H))            # real: [0.20871215 4.79128785]
print(type(H + H).__name__, type(1j * H).__name__)   # HermitianMatrix SkewHermitianMatrix
```

## See also

* [[docs/functions/pycauset.hermitian.md|pycauset.hermitian]]: build one from data
* [[docs/classes/matrix/pycauset.SkewHermitianMatrix.md|SkewHermitianMatrix]]: `A == -A.conj().T`
* [[docs/classes/matrix/pycauset.SymmetricMatrix.md|SymmetricMatrix]]: `A == A.T`, the real case
* [[docs/functions/pycauset.eigh.md|pycauset.eigh]], [[docs/functions/pycauset.eigvalsh.md|eigvalsh]]: its real spectrum
* [[docs/functions/pycauset.pauli_jordan.md|pycauset.pauli_jordan]]: the Hermitian matrix of a causal set
