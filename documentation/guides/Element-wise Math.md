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

## Powers

`M ** k` raises every element to the power `k`, and `k ** M` raises `k` to the power of every
element, as NumPy's `**` and `np.power` do with a scalar. The matrix power (`M @ M @ ...`) is
[`pc.matrix_power`](../docs/functions/pycauset.matrix_power.md).

```pycon
>>> M = pc.matrix([ [1.0, 4.0], [9.0, 16.0] ])
>>> M ** 0.5
DenseMatrix([[1., 2.],
             [3., 4.]], dtype=float64)
>>> 2 ** M
DenseMatrix([[2.0000e+00, 1.6000e+01],
             [5.1200e+02, 6.5536e+04]], dtype=float64)
```

The result dtype is the one `M * k` would have, with one exception: a bool matrix and a Python
`int` give int8, as in NumPy. An integer result is exact. Where a value needs more bits than the
dtype has, the dtype widens instead of wrapping (`int8` values up to 4, to the power 5, give
int16). A result past 64 bits raises `OverflowError`. A negative integer exponent of an integer
matrix raises `ValueError`, as in NumPy. Float powers use the platform's C library and agree with
NumPy to within 4 units in the last place. A complex64 power with a non-integer exponent is
computed in complex128 and rounded once, so it can be closer to the exact value than NumPy's,
whose single-precision `cpow` differs between platforms.

`M ** 2` of a triangle or a diagonal keeps its class, and so does any positive exponent.
`M ** 0` and `k ** M` are dense. An antisymmetric matrix becomes symmetric under an even integer
exponent and stays antisymmetric under an odd one. Two matrices (`M ** N`) are not offered yet
and raise `TypeError`.
