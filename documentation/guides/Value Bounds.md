# Value Bounds: integer results that never wrap

NumPy keeps the integer type of its operands and wraps on overflow: two `int8` arrays holding 100
add to -56. PyCauset never wraps. It knows the exact smallest and largest element of every
integer matrix and vector (its **value bounds**), works out the range a result can have, and
stores the result in an integer type that holds that range.

This matters most for counting. `C @ C` of a causal matrix counts the elements between each
pair; `C @ C @ C` counts chains. Those counts must be exact, and they should be stored as small
as they can be: a count that fits in `int8` takes a quarter of the memory of `int32`.

```python
import pycauset as pc
import numpy as np

a = pc.matrix(np.array([ [100, 2] ], dtype=np.int8))
print(a.value_bounds)          # (2, 100)
print((a + a).dtype)           # int16: 200 does not fit int8 (NumPy: int8, -56)
print((a * 1).dtype)           # int8: NumPy's type, when the values fit

small = pc.matrix(np.array([ [1, 2] ], dtype=np.int8))
print((small + small).dtype)   # int8
```

## The rule

* The **range of a result** comes from the operands' bounds by interval arithmetic. For `A + B`
  it is `[min A + min B, max A + max B]`, for `A * B` the extreme products of the bounds, for a
  matrix product `A @ B` the inner dimension times those products, for `A + k` the bounds
  shifted by `k`.
* The **dtype** is NumPy's result dtype when that holds the range (the usual case), otherwise
  the smallest wider integer dtype that does. A result that needs a sign gets a signed type that
  also holds the unsigned operand's whole range (`uint8 - uint8` that can go negative is
  `int16`).
* **Past 64 bits** the result is computed exactly in `int64` or `uint64`, and an element that
  does not fit raises `OverflowError`. A range that only *might* pass 64 bits does not refuse
  the computation; only an actual element does.
* PyCauset never makes your data narrower: a result is never a smaller type than NumPy would
  give.

```python
x = pc.matrix(np.full((200, 200), 100, dtype=np.int8))
print((x @ x).dtype)           # int32: 200 terms of up to 100 * 100 is 2,000,000

u = pc.vector(np.array([3, 5], dtype=np.uint8))
print((u - u).dtype)           # int16: the range [-2, 2] needs a sign

big = pc.vector(np.array([2**62, 1], dtype=np.int64))
try:
    big * 4
except OverflowError as e:
    print(e)    # integer result does not fit int64 / uint64 (PyCauset does not wrap)
```

The bounds are exact for the operands, but a result's range is an estimate from them, so a
result can be wider than its values need. It is never too narrow:

```python
p = pc.vector(np.array([100, 1], dtype=np.int8))
q = pc.vector(np.array([1, 100], dtype=np.int8))
r = p + q
print(r.dtype, r.value_bounds)  # int16 (101, 101): the bounds allowed 200, the values are 101
```

### Past 64 bits, in detail

* When the range is non-negative past `int64`, the result is `uint64` (`int64 [5, 7] + 2**63` is
  `uint64`); when it needs a sign, `int64`.
* In an element-wise or scalar operation, a range that needs a sign *and* passes `int64` fits
  neither type; then the elements decide: `int64` when they fit it, `uint64` when they are all
  non-negative (`uint64 [2**63 + 1, 0] - [1, 0]` is `uint64 [2**63, 0]`).
* A matrix product keeps the range rule (its sums are not checked first). A product of two
  negative operands stays `int64`. `uint64` values of 2^63 or more against a signed operand that
  holds a negative value raise `OverflowError`, since no integer type holds both (convert one
  operand first, for example to `float64`); a signed operand with no negative value is
  multiplied in `uint64`. A square identity with an integer factor multiplies as `*` by that
  factor: `(-1 * identity(2, int8)) @ uint64 [2**63, 1]` is `int64 [-2**63, -1]`.

## Where the bounds come from

`A.value_bounds` is the exact `(lo, hi)` of the elements, a structured class's implicit zeros
included (`(False, True)` for a causal matrix with a relation). It is computed once, by one pass
over the data (the same reduction as `pc.max` and `pc.min`), kept with the object until it is
written to, and saved with it by `pc.save`. Any write drops it, so it is never stale. It is
`None` for complex dtypes, for an empty object and when an element is `nan`.

```python
B = pc.matrix(np.array([ [1, 2] ], dtype=np.int8))
print(B.value_bounds)          # (1, 2)
B[0, 0] = 5
print(B.value_bounds)          # (2, 5): measured again after the write
print(pc.matrix([ [1.0, np.nan] ]).value_bounds)   # None
```

**What it costs.** The pass reads every element once: about the work of one element-wise
operation, and far less than a matrix product or a decomposition. The first integer operation on
an object pays it; later ones read the kept bounds, and an element-wise result carries bounds
measured while it was written, so a chain of operations does not scan again. On a 10-core
Windows PC, `A + B` of two new 1024 x 1024 integer matrices took up to about twice as long the
first time as the second (int32: about 1.4 to 2.0 ms the first time and 0.9 to 1.0 ms after; int8
was within the run-to-run noise of 0.3 to 0.5 ms; medians of seven runs). The speed tables of the
repository's
[TIMING.md](https://github.com/BrorH/pycauset/blob/main/review/atlas/TIMING.md) time operations
with the bounds kept, as they are by default, so they show the later calls.

## Differences from NumPy

* The result dtype depends on the **values**, not only on the operand types: the same code can
  give `int8` for small data and `int16` for large data.
* A Python int outside the matrix's dtype widens the result (`int8 A + 300` is `int16`); NumPy
  raises `OverflowError`.
* `-A` of an unsigned matrix with a non-zero element is signed; NumPy wraps.
* `uint64` combined with a signed integer is computed exactly in `int64` or `uint64`; NumPy gives
  `float64`, which rounds above 2^53.
* `C @ C` of a causal matrix counts paths, at most n - 2, so it is `int8` for n <= 129, `int16`
  up to 32,769 and `int32` beyond. Other `bool @ bool` products count into `int32`. `bool + bool`
  and `bool - bool` are `int8` (values in [-1, 2]), and a Python integer with a bool matrix takes
  the smallest dtype its value needs (`2 * C` is `int8`, `300 * C` is `int16`).

```python
print((a + 300).dtype)                          # int16 (NumPy raises OverflowError)
print((pc.causal_matrix(129) @ pc.causal_matrix(129)).dtype)   # int8
print((pc.causal_matrix(130) @ pc.causal_matrix(130)).dtype)   # int16
C = pc.causal_matrix(5, seed=1)
print((2 * C).dtype, (300 * C).dtype)           # int8 int16
```

If you need NumPy's wrapping, compute in NumPy, or reduce the values first.

## See also

- [[guides/Differences from NumPy|Differences from NumPy]]
- [[guides/Matrix Guide|Matrix Guide]]
- [[guides/Vector Guide|Vector Guide]]
- [[docs/functions/pycauset.max.md|pycauset.max]]
- [[internals/DType System|DType System]] (section 5.1, the precise rules)
