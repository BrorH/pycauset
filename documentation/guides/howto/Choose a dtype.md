# Choose a dtype

**Task:** pick the element type of a matrix: small enough to save memory and time, wide enough for
the values and the accuracy you need.

## Naming a dtype

Anything NumPy would accept works, and so do PyCauset's own names:

```python
import warnings

import numpy as np
import pycauset as pc

print(pc.zeros((2, 2), dtype="float32").dtype)    # float32
print(pc.zeros((2, 2), dtype=np.int16).dtype)     # int16
print(pc.zeros((2, 2), dtype=pc.complex_float64).dtype)   # complex_float64
print(pc.zeros((2, 2), dtype=int).dtype)          # int32 (NumPy: int64)
print(pc.zeros((2, 2), dtype=float).dtype)        # float64
```

## The choices

| dtype | bytes per element | use it for | tier |
|---|---|---|---|
| `bool` | 1/8 (bit-packed) | relations, masks, causal matrices | fast |
| `int8`, `int16`, `int32`, `int64` | 1, 2, 4, 8 | counts (paths, intervals, chains) | fast |
| `float32` | 4 | large matrices where 7 digits are enough | fast |
| `float64` | 8 | the default for numerical work | fast |
| `complex_float32`, `complex_float64` | 8, 16 | complex operators (iΔ is `complex_float64`) | fast |
| `uint8` to `uint64`, `float16`, `complex_float16` | 1 to 8, 2, 4 | storing data compactly | storage |

Fast-tier dtypes have kernels of their own, held to NumPy's speed. Storage-tier dtypes are stored,
saved and exported like any other, and every operation accepts them, but an operation first
converts them to the nearest fast dtype (`float16` to `float32`, `uint8` to `int16`, ...),
computes there and converts back: the same results, an extra pass or two. Keep them for data at
rest.

## Integers never wrap

PyCauset tracks the exact range of every integer matrix (its value bounds) and widens a result
whose values would not fit. NumPy keeps the operands' type and wraps:

```python
a = pc.matrix(np.array([ [100, 2] ], dtype=np.int8))
print(a.value_bounds)                 # (2, 100)
print((a + a).dtype, (a + a)[0, 0])   # int16 200   (NumPy: int8, -56)

C = pc.causal_matrix(100, seed=1)
print((C @ C).dtype)                  # int8: at most 98 paths of length two fit
print((pc.causal_matrix(1000, seed=1) @ pc.causal_matrix(1000, seed=1)).dtype)   # int16
```

So you can start with the smallest integer type that holds your data and let results grow as
they need to.

## Single precision stays single

Mixing `float32` with `float64` gives `float32`, with a warning; NumPy would widen to `float64`.
A large float32 matrix should not double in size because a float64 scalar or small matrix
touched it. To compute in double precision, convert on purpose:

```python
x = pc.matrix(np.ones((2, 2), dtype=np.float32))
y = pc.matrix(np.ones((2, 2)))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    print((x + y).dtype)                    # float32, with a PyCausetDTypeWarning
print((x.astype("float64") + y).dtype)      # float64
```

## Linear algebra dtypes

The decompositions and solvers compute in NumPy's LAPACK dtype: integers and `bool` in `float64`,
`float16` and `float32` in `float32`, complex in its own precision. So an `int8` matrix can be
handed to `solve` or `eigh` as it is:

```python
A = pc.matrix([ [2, 0], [0, 4] ], dtype="int8")
print(pc.solve(A, pc.vector([1, 1])).dtype)   # float64
```

## Why

Memory is the first limit for causal sets, so PyCauset keeps dtypes as small as the values
allow. An integer result widens only when the range worked out from its operands' bounds needs
it (that range can be wider than the actual values, never too narrow), and single precision is
not widened behind your back. Both departures from NumPy protect the data or the memory budget,
and both are listed in [[guides/Differences from NumPy|Differences from NumPy]].

## See also

- [[guides/Value Bounds|Value Bounds]]
- [[guides/Differences from NumPy|Differences from NumPy]]
- [[guides/Matrix Guide|Matrix Guide]]
- [[guides/howto/Build a Structured Matrix|Build a matrix with a structure]]
- [[internals/DType System|DType System (internals)]]
