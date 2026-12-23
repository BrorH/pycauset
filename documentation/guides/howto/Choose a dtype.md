# Choose a dtype

Pick the element type of a matrix: small enough to save memory and time, wide enough for the
values and the accuracy you need.

## Naming a dtype

`pc.matrix`, `pc.vector`, `pc.array`, `pc.asarray`, `pc.zeros`, `pc.ones`, `pc.full`, `pc.empty`,
`pc.identity` and the class constructors take `dtype=`, and anything NumPy accepts there works,
as do PyCauset's own names. The structure constructors (`pc.symmetric`, `pc.diag`, `pc.triu`,
...) keep the dtype of their data: give them a NumPy array or a PyCauset matrix of the dtype you
want (`pc.symmetric(pc.matrix(data, dtype="float32"))`):

```pycon
>>> import numpy as np
>>> import pycauset as pc
>>> pc.zeros((2, 2), dtype="float32")
DenseMatrix([[0., 0.],
             [0., 0.]], dtype=float32)
>>> pc.zeros((2, 2), dtype=np.int16).dtype
'int16'
>>> pc.zeros((2, 2), dtype="complex64").dtype
'complex_float32'
>>> pc.zeros((2, 2), dtype=pc.complex_float64).dtype
'complex_float64'
```

Python's `int` (and the strings `"int"` and `"uint"`) give 32-bit types here, where NumPy gives
64-bit ones; `float` gives `float64`.

## The choices

| dtype | bytes per element | use it for |
|---|---|---|
| `bool` | 1/8 (bit-packed) in dense and triangular matrices and vectors; 1 in a symmetric or diagonal matrix | relations, masks, causal matrices |
| `int8`, `int16`, `int32`, `int64` | 1, 2, 4, 8 | counts (paths, intervals, chains) |
| `float32` | 4 | large matrices where 7 digits are enough |
| `float64` | 8 | numerical work (the default) |
| `complex_float32`, `complex_float64` | 8, 16 | complex matrices, such as the [[guides/Pauli-Jordan|Pauli-Jordan]] matrix |
| `uint8` to `uint64`, `float16`, `complex_float16` | 1 to 8, 2, 4 | storing data compactly |

The last row is for data at rest: an operation on these first converts to a wider type and
converts back, so it is slower.

## Integers never wrap

NumPy keeps the type of its operands and wraps around when a result does not fit: in `int8`,
100 + 100 is -56. PyCauset knows the smallest and largest value of every integer matrix (its
[`value_bounds`](../../docs/classes/matrix/pycauset.MatrixBase.md#attributes)) and gives a
result a wider type when its values could need it:

```pycon
>>> a = pc.vector([100, 2], dtype="int8")
>>> a.value_bounds
(2, 100)
>>> a + a
DenseVector([200,   4], dtype=int16)
```

So you can start with the smallest integer type that holds your data and let results grow as
they need to. The widening is worked out from the operands' bounds, not from the result, so it
can be wider than the values need, never too narrow ([[guides/Value Bounds|Value Bounds]]).

## Single precision stays single

Adding a `float32` matrix to a `float64` one gives `float32`, where NumPy gives `float64`, so
that a large `float32` matrix does not double in size. The same holds for complex:
`complex_float32` with `float64` or `complex_float64` gives `complex_float32`. PyCauset warns with a
[`PyCausetDTypeWarning`](../../docs/classes/core/pycauset.PyCausetWarning.md) saying
that NumPy would widen:

```pycon
>>> x = pc.ones((2, 2), dtype="float32")
>>> y = pc.ones((2, 2))
>>> import warnings
>>> with warnings.catch_warnings(record=True) as caught:
...     warnings.simplefilter("always")
...     z = x + y
>>> z.dtype
'float32'
>>> caught[0].category.__name__
'PyCausetDTypeWarning'
```

To compute in double precision, convert on purpose with
[`astype`](../../docs/classes/matrix/pycauset.MatrixBase.md#element-access):

```pycon
>>> (x.astype("float64") + y).dtype
'float64'
```

## Linear algebra

Solvers and factorizations compute integers and `bool` in `float64`, `float16` and `float32`
in `float32`, `complex_float16` and `complex_float32` in `complex_float32`, and `complex_float64`
in `complex_float64`. An integer matrix can be handed to
[`pc.solve`](../../docs/functions/pycauset.solve.md) as it is, and the answer is `float64`:

```pycon
>>> A = pc.matrix([ [2, 0], [0, 4] ], dtype="int8")
>>> pc.solve(A, pc.vector([1, 1])).dtype
'float64'
```

## See also

- [[guides/Value Bounds|Value Bounds]]
- [[guides/Differences from NumPy|Differences from NumPy]]
- [[guides/Matrix Guide|Matrix Guide]]
- [[guides/howto/Build a Structured Matrix|Build a matrix with a structure]]
- [[internals/DType System|DType System (internals)]]
