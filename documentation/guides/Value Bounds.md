# Integer overflow

NumPy keeps the integer type of its operands and wraps around when a result does not fit: two
`int8` arrays holding 100 add to -56. PyCauset widens the result instead, so an integer result
is always right:

```pycon
>>> import pycauset as pc
>>> a = pc.vector([100, 2], dtype="int8")
>>> a + a
DenseVector([200,   4], dtype=int16)
```

When the values fit, the result keeps the operands' type, as in NumPy:

```pycon
>>> b = pc.vector([1, 2], dtype="int8")
>>> b + b
DenseVector([2, 4], dtype=int8)
```

This matters most for counting. For a causal set `c`, the product of its causal matrix `C` with
itself counts the events between each pair of events ([[guides/Causal Sets|Causal Sets]]).
Those counts have to be exact, and a count that fits in `int8` takes a quarter of the memory of
`int32`, so PyCauset picks the smallest type that holds them:

```pycon
>>> c = pc.causet(100, seed=1)
>>> C = c.C
>>> paths = C.dot(C)
>>> paths.dtype
'int8'
```

`C @ C` is the same product as `C.dot(C)`.

## How the type is chosen

Every integer matrix and vector knows its smallest and largest element, its `value_bounds`,
which is found by one pass over its data the first time it is needed:

```pycon
>>> a.value_bounds
(2, 100)
```

Before an operation, PyCauset works out the range its result can have from the operands'
bounds. For `a + a` the largest possible element is 100 + 100 = 200, which does not fit in
`int8` (at most 127), so the result is `int16`. For a product, the range is the inner dimension
times the largest product of two elements. The result gets NumPy's type if that holds the
range, and otherwise the smallest wider integer type that does.

The range is worked out from the bounds, not from the result's values, so a result can be
wider than its values need. It is never too narrow:

```pycon
>>> p = pc.vector([100, 1], dtype="int8")
>>> q = pc.vector([1, 100], dtype="int8")
>>> r = p + q
>>> r
DenseVector([101, 101], dtype=int16)
>>> r.value_bounds
(101, 101)
```

Both sums are 101, but the bounds of `p` and `q` allow 100 + 100 = 200, so the result is `int16`.

A product of two 200 x 200 matrices of 100s sums 200 terms of 100 x 100, up to
200 x 10,000 = 2,000,000, which needs `int32`:

```pycon
>>> x = pc.ones((200, 200), dtype="int8") * 100
>>> x.dot(x).dtype
'int32'
```

A difference of two `uint8` vectors can go negative, so the result is signed:

```pycon
>>> u = pc.vector([3, 5], dtype="uint8")
>>> u - u
DenseVector([0, 0], dtype=int16)
>>> -u
DenseVector([-3, -5], dtype=int16)
```

A Python integer that does not fit the matrix's type widens the result too (NumPy raises
`OverflowError`):

```pycon
>>> a + 300
DenseVector([400, 302], dtype=int16)
```

The bounds are kept with the object until it is written to, so they are never stale, and
[`pc.save`](../docs/functions/pycauset.save.md) stores them. They are also defined for float
matrices; they are `None` for complex ones, for an empty one and when an element is `nan`:

```pycon
>>> v = pc.vector([1, 2], dtype="int8")
>>> v[0] = 5
>>> v.value_bounds
(2, 5)
>>> pc.vector([1.0, float("nan")]).value_bounds is None
True
```

The first integer operation on a matrix scans it once. After that the bounds are known, and the
result of an element-wise operation carries its own.

## Counting with a causal matrix

The product of a causal matrix with itself counts paths, at most n - 2 of them for n elements.
That fits in `int8` up to n = 129, in `int16` up to n = 32,769 and in `int32` beyond. The type
depends on n only:

```pycon
>>> C = pc.causal_matrix(129, seed=1)
>>> C.dot(C).dtype
'int8'
>>> C = pc.causal_matrix(130, seed=1)
>>> C.dot(C).dtype
'int16'
```

[`pc.causal_matrix`](../docs/functions/pycauset.causal_matrix.md) fills a matrix of `n`
elements at random, enough to show the type. A product of other boolean matrices counts into
`int32`, and `bool + bool` is `int8`
([[guides/Differences from NumPy|Differences from NumPy]]).

## Past 64 bits

Results are computed exactly in `int64` or `uint64`. A result element that does not fit either
raises `OverflowError`, and only an actual element does: a range that merely might pass 64 bits
is accepted.

```pycon
>>> big = pc.vector([2**62, 1], dtype="int64")
>>> big * 4
Traceback (most recent call last):
    ...
OverflowError: integer result does not fit int64 / uint64 (PyCauset does not wrap)
```

In a product, `uint64` values of 2^63 or more against a negative signed value raise as well,
since no integer type holds both; convert one operand to `float64` first. NumPy gives `float64`
for `uint64` with a signed integer, which rounds above 2^53. The precise rules are in
[[internals/DType System|DType System]] (section 5.1).

If you need NumPy's wrapping, compute in NumPy, or reduce the values first.

## See also

- [[guides/Differences from NumPy|Differences from NumPy]]
- [[guides/Matrix Guide|Matrix Guide]]
- [[guides/Vector Guide|Vector Guide]]
