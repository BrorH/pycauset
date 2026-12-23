# pycauset.SkewHermitianMatrix

```python
class pycauset.SkewHermitianMatrix(n, dtype="complex_float64")
```

An `n × n` skew-Hermitian matrix (`A == -A.conj().T`, imaginary diagonal) that stores only
the upper triangle; writing `A[i, j]` also sets `A[j, i] = -conj(value)`. Complex dtypes
only (`complex_float16`, `complex_float32`, `complex_float64`; a real dtype raises `ValueError`);
a real skew-Hermitian matrix is an
[[docs/classes/matrix/pycauset.AntiSymmetricMatrix.md|AntiSymmetricMatrix]].

Writing a diagonal element with a non-zero real part raises `ValueError`. `A.T` is
`-A.conj()` and `A.H` is `-A` (both O(1) views). The diagonal stays imaginary under every real
factor: with `A[0, 0] = 1j`, `(A * np.inf)[0, 0]` reads `0 + inf j` where NumPy's complex product
gives `nan + inf j` ([[guides/Differences from NumPy|Differences from NumPy]]).

## Results that keep a structure

For two matrices of one dtype (views of a real, finite factor or a conjugation included), `S1 ± S2`
is a `SkewHermitianMatrix`, the element-wise product `S1 * S2` a
[[docs/classes/matrix/pycauset.HermitianMatrix.md|HermitianMatrix]] (`(-conj x)(-conj y) =
conj(xy)`) and `H * S` with a Hermitian `H` a `SkewHermitianMatrix`; each is computed over the
stored triangle. `A - A.H` of one complex matrix, `1j * H` of a Hermitian `H` and `pc.inv(S)`
are `SkewHermitianMatrix` too (`1j * S` is Hermitian). Other combinations give a `DenseMatrix`
with the same values.

## Methods

Everything in [[docs/classes/matrix/pycauset.MatrixBase.md|MatrixBase]], plus
`SkewHermitianMatrix.from_triangular(T)`.

## Example

```python
import pycauset as pc

K = pc.SkewHermitianMatrix(2, dtype="complex_float64")
K[0, 1] = 2 + 1j                 # also sets K[1, 0] = -conj(2 + 1j)
K[0, 0] = 1j                     # the diagonal is imaginary
print(K)
# [ [ 0.+1.j  2.+1.j]
#   [-2.+1.j  0.+0.j]]
print(type(K * K).__name__)      # HermitianMatrix (element-wise product)
```

## See also

* [[docs/classes/matrix/pycauset.HermitianMatrix.md|HermitianMatrix]]: `A == A.conj().T`
* [[docs/classes/matrix/pycauset.AntiSymmetricMatrix.md|AntiSymmetricMatrix]]: the real case
* [[docs/functions/pycauset.eig.md|pycauset.eig]]: its (imaginary) spectrum
* [[docs/classes/matrix/pycauset.MatrixBase.md|MatrixBase]]
