# pycauset.SkewHermitianMatrix

```python
class pycauset.SkewHermitianMatrix(n, dtype="complex_float64")
```

An `n × n` skew-Hermitian matrix (`A == -A.conj().T`, imaginary diagonal) that stores only
the upper triangle; writing `A[i, j]` also sets `A[j, i] = -conj(value)`. Complex dtypes
(`complex_float16`, `complex_float32`, `complex_float64`); for real dtypes a skew-Hermitian matrix is an
[[docs/classes/matrix/pycauset.AntiSymmetricMatrix.md|AntiSymmetricMatrix]].

Writing a diagonal element with a non-zero real part raises `ValueError`. `A.T` is
`-A.conj()` and `A.H` is `-A` (both O(1) views). A write into a scaled view (`V = A * 2.0`)
first stores the view's values; where one of them is not skew-Hermitian (`1j` on the diagonal
times an `inf` factor is NumPy's complex product, `nan + inf j`), the write raises `ValueError`
and the view is left unchanged.

## Results that keep a structure

For two matrices of one dtype (views of a real, finite factor or a conjugation included), `S1 ± S2`
is a `SkewHermitianMatrix`, the element-wise product `S1 * S2` a
[[docs/classes/matrix/pycauset.HermitianMatrix.md|HermitianMatrix]] (`(-conj x)(-conj y) =
conj(xy)`) and `H * S` with a Hermitian `H` a `SkewHermitianMatrix`; each is computed over the
stored triangle. Other combinations give a `DenseMatrix` with the same values.

## Methods

Everything in [[docs/classes/matrix/pycauset.MatrixBase.md|MatrixBase]], plus
`SkewHermitianMatrix.from_triangular(T)`.

## Example

```python
import pycauset as pc

K = pc.SkewHermitianMatrix(2, dtype="complex_float64")
K[0, 1] = 2 + 1j
assert K[1, 0] == -2 + 1j
```
