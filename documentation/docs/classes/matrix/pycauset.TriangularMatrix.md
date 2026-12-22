# pycauset.TriangularMatrix

```python
class pycauset.TriangularMatrix(n, dtype="float64", has_diagonal=False)
```

An `n × n` upper-triangular matrix that stores only the upper triangle: strictly above the
diagonal, or including it with `has_diagonal=True`. Reading below the stored part gives 0;
writing a non-zero value there raises `ValueError`. `A.T` reads as lower triangular.

A **causal matrix** is a `TriangularMatrix` of dtype `"bool"` (1 bit per element); build it
with [[docs/functions/pycauset.causal_matrix.md|pycauset.causal_matrix]].

## Parameters

* **n** (*int*): dimension.
* **dtype** (*str*): any dtype (`bool`, integers, floats, complex). A causal matrix is
  strict (`has_diagonal=False`); bit triangles with a diagonal exist too.
* **has_diagonal** (*bool*): also store the diagonal.

## Methods

Everything in [[docs/classes/matrix/pycauset.MatrixBase.md|MatrixBase]], plus:

* **has_diagonal** (*bool*, read-only).
* `TriangularMatrix.random(n, p=0.5, seed=None)`: random causal (`bool`) matrix.

## Results of element-wise operations

Element-wise `+ - *` keep the class when the result's zero pattern allows it (`/` gives a
dense result: 0/0 is NaN):

| Operands (`U` upper triangular, as stored) | Result |
|---|---|
| `U + U`, `U - U` | `TriangularMatrix`, with a diagonal if either operand has one |
| `U ± DiagonalMatrix / IdentityMatrix` | `TriangularMatrix` with a diagonal |
| `U * X` (`X` anything but a lower triangle) | `TriangularMatrix`, with a diagonal only if both can be non-zero there (`DiagonalMatrix` when `X` is a `DiagonalMatrix` or `IdentityMatrix`) |
| `L` lower (`U.T`, `C.T * 2`) in any of the rows above, with no upper operand (`L + L`, `L ± DiagonalMatrix`, `L * X`) | `TriangularMatrix` viewed transposed (lower), by the same rules |
| `U + U.T` (upper + lower) | dense (`SymmetricMatrix` when it is `A + A.T` of one matrix, except for unsigned integers, float16 and complex_float16) |

Values and result dtypes are those of the same operation on dense matrices (NumPy's, except for
the deliberate differences in [[guides/Differences from NumPy|Differences from NumPy]]: a uint8
`U - U` that can go negative is int16, as for dense matrices, where NumPy wraps); only the
storage is smaller. One
exception, as for structured matmul: a product with a structural zero is 0 even where the
other operand holds `inf` or `nan` (NumPy gives `nan` for `0 * inf`), and a structural zero of a
computed structured result is `+0.0` (NumPy's `0 * -1.5` is `-0.0`, which only a later division
by it, or `copysign`, can tell apart). The same holds for views: a structural zero (a diagonal
matrix's off-diagonal, a triangle's empty part, an identity's zeros) is `+0.0` under every
view: under an `inf` or `nan` factor it is 0, not NumPy's `nan`, and under a negative factor
`+0.0`, not NumPy's `-0.0`, whichever way it is read (export, `M[i, j]`, rows, columns,
slices, iteration, comparisons, sums and every result): `(pc.identity(3) * np.inf)[0, 1]` is
`0.0`. 0 times anything is 0 for an element that is not stored; this keeps the classes and
their dtypes small.

## Example

```python
import pycauset as pc

C = pc.causal_matrix(5, seed=1)
assert type(C) is pc.TriangularMatrix and C.dtype == "bool"
paths = C @ C                     # counts of length-2 chains
assert paths.dtype == "int8"      # at most n - 2: the smallest integer type (value bounds)
```

## See also

* [[docs/functions/pycauset.causal_matrix.md|pycauset.causal_matrix]]: the bool triangle of a causal set
* [[docs/functions/pycauset.solve_triangular.md|pycauset.solve_triangular]]: one triangular solve
* [[docs/classes/matrix/pycauset.SymmetricMatrix.md|SymmetricMatrix]]: `T + T.T` of one matrix
* [[docs/classes/spacetime/pycauset.CausalSet.md|CausalSet]]: its `C` and `L` are triangular
* [[docs/classes/matrix/pycauset.MatrixBase.md|MatrixBase]]
