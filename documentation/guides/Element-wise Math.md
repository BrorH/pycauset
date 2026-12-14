# Element-wise Math

`np.exp(M)`, `np.sqrt(M)`, `abs(M)` and NumPy's other element-wise math functions work on
PyCauset matrices and vectors. They compute in PyCauset, so nothing is copied into RAM through
NumPy, and they return PyCauset objects. Each is also a function of the package: `pc.exp`,
`pc.sqrt`, `pc.abs`, ...

```pycon
>>> import pycauset as pc
>>> import numpy as np
>>> M = pc.matrix([ [1.0, 4.0], [9.0, 16.0] ])
>>> np.sqrt(M)
DenseMatrix([[1., 2.],
             [3., 4.]], dtype=float64)
>>> pc.log(M)
DenseMatrix([[0.        , 1.38629436],
             [2.19722458, 2.77258872]], dtype=float64)
```

## The functions

| kind | functions |
|---|---|
| sign and size | `absolute` (`abs`), `sign`, `square`, `sqrt`, `cbrt` |
| exponentials and logarithms | `exp`, `exp2`, `expm1`, `log`, `log2`, `log10`, `log1p` |
| trigonometric | `sin`, `cos`, `tan`, `arcsin`, `arccos`, `arctan` |
| hyperbolic | `sinh`, `cosh`, `tanh`, `arcsinh`, `arccosh`, `arctanh` |
| rounding | `floor`, `ceil`, `trunc`, `rint` |
| tests (bool results) | `isnan`, `isinf`, `isfinite` |

## Values and dtypes

Results have NumPy's dtype. An integer or bool input gives a float: float16 from bool, int8 and
uint8, float32 from int16 and uint16, float64 from wider integers. `abs` of a complex matrix is
real. `abs`, `sign`, `floor`, `ceil` and `trunc` keep an integer dtype. `square` and `abs` of an
integer matrix widen the dtype when a value would not fit, as `*` and `-` do, instead of wrapping
([[guides/Value Bounds.md|Value Bounds]]).

`abs`, `sqrt`, `square`, the rounding functions and the tests give NumPy's values exactly. `exp`,
`log`, the trigonometric functions and their relatives use the platform's C library. They agree
with NumPy to within 4 units in the last place; NumPy's own results differ by about as much
between machines.

## Structure

The function is applied to every element. A triangle or a diagonal keeps its class when the
function keeps 0 at 0 (`sqrt`, `sin`, `abs`, `tanh`, ...). Otherwise the result is dense
(`exp`, `cos`, `log`): `np.exp` of a causal matrix of a million elements is a dense matrix of
8 TB.

```pycon
>>> C = pc.causet(n=4, spacetime=pc.spacetime.MinkowskiDiamond(2), seed=3).C
>>> type(np.sin(C)).__name__, type(np.cos(C)).__name__
('TriangularMatrix', 'DenseMatrix')
```

A symmetric matrix stays symmetric. An antisymmetric one stays antisymmetric under an odd
function (`sin`, `tanh`) and becomes symmetric under an even one (`cos`, `abs`). A Hermitian
matrix stays Hermitian under a function that maps real numbers to real numbers and has no
branch cut (`exp`, `cos`, `tanh`).
