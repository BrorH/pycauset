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
| rounding | `floor`, `ceil`, `trunc`, `rint`, `round` (`around`, `decimals=`) |
| more | `reciprocal`, `fabs`, `deg2rad` (`radians`), `rad2deg` (`degrees`), `clip`, `nan_to_num` |
| complex parts | `real`, `imag`, `angle`, `conjugate` (`conj`) |
| tests (bool results) | `isnan`, `isinf`, `isfinite`, `signbit`, `isposinf`, `isneginf`, `isreal`, `iscomplex`, `logical_not` |

`np.round(M, 2)`, `M.round(2)`, `round(M)`, `np.clip(M, 0, 1)`, `M.clip(0, 1)`, `np.real(M)`
and `M.real`, `M.imag` reach the engine too.

```pycon
>>> X = pc.matrix([ [1.256, -7.5], [np.nan, 2.5] ])
>>> X.round(1)
DenseMatrix([[ 1.3, -7.5],
             [ nan,  2.5]], dtype=float64)
>>> np.clip(X, 0, 2)
DenseMatrix([[1.256, 0.   ],
             [  nan, 2.   ]], dtype=float64)
```

`round` rounds halves to even and computes as NumPy does (`x * 10**d`, rounded, `/ 10**d`), so
its values are NumPy's bit for bit; an integer matrix rounded to tens widens where a value needs
it (`round(127, -1)` of int8 is 130 in int16, where NumPy wraps). `clip` takes scalar or matrix
bounds (None leaves a side open), and a NaN in the input or a bound gives NaN, as NumPy's.
`real` of a real matrix is the matrix itself; `imag` of one is zeros of its dtype.

## Choosing values: `where`

[`pc.where(c, x, y)`](../docs/functions/pycauset.where.md) takes `x` where `c` is true and `y`
elsewhere, as `np.where(c, x, y)`: the three broadcast (a scalar, a row, a column, a matrix), and
one pass of the engine reads them, out of core too. `c` counts by its truth value (nonzero, NaN
true). The dtype is that of `x` and `y` together (a Python scalar takes the other operand's
kind). A causal matrix choosing between two numbers picks one of two values per bit, and keeps
its triangle where the second number is 0:

```pycon
>>> C = pc.causal_matrix(np.triu(np.ones((3, 3), bool), 1))
>>> pc.where(C, 0.5, 0.0)
TriangularMatrix([[0. , 0.5, 0.5],
                  [0. , 0. , 0.5],
                  [0. , 0. , 0. ]], dtype=float64)
```

A triangle or diagonal shared by `x` and `y` stays one (`where(c, T, 0)`), and symmetric `x` and
`y` under a symmetric `c` give a symmetric result. `clip` with matrix bounds is the same kind of
pass over three operands. The one-argument form `pc.where(c)` is `pc.nonzero(c)`, the indices of
the nonzero elements.

## Values and dtypes

Results have NumPy's dtype. An integer or bool input gives a float: float16 from bool, int8 and
uint8, float32 from int16 and uint16, float64 from wider integers. `abs` of a complex matrix is
real. `abs`, `sign`, `floor`, `ceil` and `trunc` keep an integer dtype. `square` and `abs` of an
integer matrix widen the dtype when a value would not fit, as `*` and `-` do, instead of wrapping
([[guides/Value Bounds.md|Value Bounds]]).

For real input, `abs`, `sqrt`, `square`, the rounding functions and the tests give NumPy's values
exactly. For complex input `sqrt` is NumPy's bit for bit, but `abs`, `square` and `sign` can
differ in the last bit (PyCauset's `abs` is correctly rounded, NumPy's is within 2 units). `exp`,
`log`, the trigonometric functions and their relatives use the platform's C library. They agree
with NumPy to within 4 units in the last place; NumPy's own results differ by about as much
between machines.

## Structure

The function is applied to every element. A triangle or a diagonal keeps its class when the
function keeps 0 at 0 (`sqrt`, `sin`, `abs`, `tanh`, ...). Otherwise the result is dense
(`exp`, `cos`, `log`): `np.exp` of the causal matrix of a million events is a dense `float16` matrix
(NumPy's type for a bool input) of 2 TB.

```pycon
>>> C = pc.spacetime.MinkowskiDiamond(2).sprinkle(4, seed=3).C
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

The result dtype is the one `M * k` would have. An integer result is exact. Where a value needs more bits than the
dtype has, the dtype widens instead of wrapping (`int8` values up to 4, to the power 5, give
int16). A result past 64 bits raises `OverflowError`. A negative integer exponent of an integer
matrix raises `ValueError`, as in NumPy. Float powers use the platform's C library and agree with
NumPy to within 4 units in the last place. A `complex_float32` power with a non-integer exponent
is computed in `complex_float64` and rounded once, so it can be closer to the exact value than NumPy's,
whose single-precision `cpow` differs between platforms.

`M ** 2` of a triangle or a diagonal keeps its class, and so does any positive exponent.
`M ** 0` and `k ** M` are dense. An antisymmetric matrix becomes symmetric under an even integer
exponent and stays antisymmetric under an odd one. `M ** N` of two matrices (or a matrix and an
array) raises element by element, with the same dtype and overflow rules.

## Division, remainder and shifts

`M // N`, `M % N`, `divmod(M, N)`, `M << N`, `M >> N` and `M ** N` work between two matrices or
vectors (broadcast as NumPy's) and between a matrix and a scalar on either side, and so do their
functions `pc.floor_divide`, `pc.remainder` (`pc.mod`), `pc.fmod`, `pc.left_shift`,
`pc.right_shift`, `pc.power` and `pc.divmod`, and NumPy's (`np.floor_divide(M, N)`, ...).

```pycon
>>> A = pc.matrix(np.array([ [7, -7], [5, -128] ], dtype=np.int8))
>>> B = pc.matrix(np.array([ [2, 2], [0, -1] ], dtype=np.int8))
>>> A // B
DenseMatrix([[  3,  -4],
             [  0, 128]], dtype=int16)
>>> A % 3
DenseMatrix([[1, 2],
             [2, 1]], dtype=int8)
```

Values follow NumPy: `//` rounds down and `%` takes the divisor's sign (`fmod` the dividend's),
an integer divided by zero gives 0, a float divided by zero gives inf or nan, and a shift by 64
or more gives 0 (or -1 for a negative value shifted right), whatever the dtype. An integer result
never wraps: `-128 // -1` is 128 in int16 above, and a smaller shift widens the dtype where a
value needs it (`int8` 1 << 8 is 256 in int16, where NumPy gives 0) and raises `OverflowError`
past 64 bits (`int8` 1 << 63; `uint64` 1 << 63 is 2**63) ([[guides/Value Bounds.md|Value Bounds]]). The divisions refuse complex input and the
shifts refuse floats, as NumPy's do. A triangle, a diagonal or a symmetric operand keeps its
class where the function keeps zeros (`T // T`, `T << k`); a float division of two triangles is
dense, because 0 / 0 is nan.

## Other functions of two operands

| kind | functions |
|---|---|
| larger and smaller | `maximum`, `minimum` (a NaN wins), `fmax`, `fmin` (a NaN loses) |
| integers | `gcd`, `lcm` |
| logic (bool results) | `logical_and`, `logical_or`, `logical_xor` |
| floats | `hypot`, `arctan2`, `copysign`, `logaddexp`, `logaddexp2`, `heaviside`, `nextafter`, `ldexp`, `float_power` |

Each is `pc.<name>(x, y)` and NumPy's `np.<name>(x, y)` on PyCauset objects, between two
matrices or vectors (broadcast as NumPy's) or a matrix and a scalar on either side.

```pycon
>>> X = pc.matrix([ [3.0, -1.0], [np.nan, 0.5] ])
>>> np.maximum(X, 0)
DenseMatrix([[3. , 0. ],
             [nan, 0.5]], dtype=float64)
>>> pc.hypot(X, 4)
DenseMatrix([[5.        , 4.12310563],
             [       nan, 4.03112887]], dtype=float64)
```

Dtypes are NumPy's: the float functions give a float for integer input (float16 for int8 and
uint8, as `np.hypot` does; a bool matrix with a Python int gives float64, as NumPy's) and refuse
complex input; `float_power` is float64 (`complex_float64` for complex input); `gcd` and `lcm`
take integers only; `ldexp(x, k)` needs an integer `k`; the
logical functions give bool for any input, `maximum` and `minimum` keep the operands' promoted
dtype. `gcd` and `lcm` never wrap: `gcd(-128, 0)` of two int8 matrices is 128 in int16, where
NumPy's is -128 ([[guides/Value Bounds.md|Value Bounds]]). A triangle or diagonal keeps its class
where f(0, 0) is 0 (`maximum`, `gcd`, `hypot`, `logical_and`, ...).
