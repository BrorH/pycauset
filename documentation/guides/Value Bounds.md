# Value Bounds: integer results that never wrap

NumPy keeps the integer type of its operands and wraps on overflow: two `int8` arrays holding 100
add to `-56`. PyCauset never wraps. It knows the exact smallest and largest element of every
matrix and vector (its **value bounds**), works out the range a result can have, and stores the
result in an integer type that holds that range.

```python
import numpy as np
import pycauset as pc

a = pc.matrix(np.array([ [100, 2] ], dtype=np.int8))
print(a.value_bounds)          # (2, 100)
print((a + a).dtype)           # int16: 200 does not fit int8 (NumPy: int8, -56)
print((a * 1).dtype)           # int8: NumPy's type, when the values fit
small = pc.matrix(np.array([ [1, 2] ], dtype=np.int8))
print((small + small).dtype)   # int8
```

## The rule

* The **range of a result** comes from the operands' bounds by interval arithmetic: for `A + B` it
  is `[min A + min B, max A + max B]`, for `A * B` the extreme products of the bounds, for a
  matrix product `A @ B` the inner dimension times those products, for `A + k` the bounds shifted
  by `k`.
* The **dtype** is NumPy's result dtype when that holds the range (the usual case), otherwise the
  smallest wider integer dtype that does. A result that needs a sign gets a signed type that also
  holds the unsigned operand's whole range (`uint8 - uint8` that can go negative is `int16`).
* **Past 64 bits** the result is computed exactly in `int64` or `uint64`, and an element that does
  not fit raises `OverflowError`: `int64` when the range needs a sign, `uint64` when it is
  non-negative past `int64` (`int64 [5, 7] + 2**63` is `uint64`), otherwise NumPy's type's family.
  In an element-wise or scalar operation, a range that needs a sign *and* passes `int64` fits
  neither: the elements decide, `int64` when they fit it, `uint64` when they are all
  non-negative (`uint64 [2**63 + 1, 0] - [1, 0]` is `uint64 [2**63, 0]`). A matrix product keeps the range rule (its sums are not checked
  first). A
  matrix product of two negative operands stays `int64` (converting them would wrap). A range that only *might* pass 64 bits does not refuse the
  computation: only an actual element does.
* PyCauset never makes your data narrower: a result is never a smaller type than NumPy would give.

The bounds are exact for the operands, but a result's range is an estimate from them, so a result
can be wider than its values need (`A + B` where the largest elements sit in different places).
It is never too narrow.

## Where the bounds come from

`A.value_bounds` is the exact `(lo, hi)` of the elements, a structured class's implicit zeros
included. It is computed once, by one pass over the data (the same reduction as `pc.max` and
`pc.min`), kept with the object until it is written to, and saved with it by `pc.save`. A write of
any kind drops it, so it is never stale. `None` for complex dtypes, for an empty object and when
an element is nan.

**What it costs.** The pass reads every element once: about the work of one element-wise
operation on the object, and far less than a matrix product or a decomposition of it. The first
integer operation on an object pays it; later ones read the kept bounds, and an element-wise
result carries bounds measured while it was written, so a chain of operations does not scan
again. For `A + B` of two new 1024 x 1024 integer matrices the first call takes two to four
times as long as later ones (int8: 0.09 ms, then 0.05; int32: 0.30 ms, then 0.08). The speed
tables ([TIMING.md](https://github.com/BrorH/pycauset/blob/main/review/atlas/TIMING.md) in the
repository) time operations with the bounds kept, as they are by
default, so they show the later calls. `pc.max` and `pc.min` are timed as the pass itself.

## Differences from NumPy

* The result dtype depends on the **values**, not only on the operand types: the same code can
  give `int8` for small data and `int16` for large data.
* A Python int outside the matrix's dtype widens the result (`int8 A + 300` is `int16`); NumPy
  raises `OverflowError`.
* `-A` of an unsigned matrix with a non-zero element is signed; NumPy wraps.
* `uint64` combined with a signed integer is computed exactly in `int64` or `uint64`; NumPy gives
  `float64`, which rounds above 2^53. In a product (`@`, `dot`), uint64 values of 2^63 or more
  with a signed operand that holds a negative value raise `OverflowError`, since no integer type
  holds both (convert one operand first, e.g. to `float64`), and so does a product whose bound
  passes int64 with a signed operand that holds a negative value; a signed operand with no
  negative value is multiplied in `uint64`,
  except with a square identity of an integer factor, whose product is `*` by that factor
  (`(-1 * identity(2, int8)) @ uint64 [2**63, 1]` is int64 `[-2**63, -1]`).
* `C @ C` of a causal matrix counts paths, at most n - 2, so it is `int8` for n <= 129, `int16` up
  to 32,769 and `int32` beyond (half the memory of int32 for typical sizes). Other `bool @ bool`
  products count into `int32`. `bool + bool` and `bool - bool` are `int8` (values in [-1, 2]), and
  a Python integer with a bool matrix takes the smallest dtype its value needs (`2 * C` int8,
  `300 * C` int16).
* If you need NumPy's wrapping, compute in NumPy, or reduce the values first.

The precise rules are in [[internals/DType System|DType System]] §5.1.
