# pycauset.DiagonalMatrix

```python
class pycauset.DiagonalMatrix(n, dtype="float64")
```

An `n × n` diagonal matrix that stores only its `n` diagonal elements. Supported dtypes:
every dtype. See also
[[docs/functions/pycauset.diagonal.md|pycauset.diagonal]].

## Methods

Everything in [[docs/classes/matrix/pycauset.MatrixBase.md|MatrixBase]]; a diagonal element is
`D[i, i]` (read and write). `A.T` equals `A` (a transposed view of the same
values).

`D * X` (element-wise, `X` of `D`'s shape) is a `DiagonalMatrix`: the off-diagonal zeros stay 0 even where `X`
holds `inf` or `nan` (NumPy gives `nan` for `0 * inf`), as for structured matmul. The same
holds for a view: `D * np.inf` keeps its off-diagonal zeros 0 however it is read (export,
`M[i, j]`, rows, columns, slices, iteration, comparisons, sums, every result).

## Example

```python
import pycauset as pc

D = pc.DiagonalMatrix(3, dtype="int32")
D[1, 1] = 7
assert D[1, 1] == 7 and D[0, 1] == 0
```

## See also

* [[docs/functions/pycauset.diag.md|pycauset.diag]]: build one from a vector
* [[docs/functions/pycauset.diagonal.md|pycauset.diagonal]]: the diagonal of any matrix
* [[docs/classes/matrix/pycauset.IdentityMatrix.md|IdentityMatrix]]: the diagonal of ones, nothing stored
* [[docs/functions/pycauset.inv.md|pycauset.inv]]: stays diagonal
