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

So you can keep integer data in small types, which take a fraction of the memory, without
checking every operation for overflow.

## How the type is chosen

Every integer matrix and vector knows its smallest and largest element, its `value_bounds`:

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

### Examples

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

The bounds follow every write, so they always describe the current values. Finding them takes
one pass over a matrix, the first time an integer operation needs them.

## Counting with a causal matrix

A causal matrix, the order of a causal set ([[guides/Causal Sets|Causal Sets]]), holds 0 and 1
above the diagonal, and its square counts the events between each pair, at most n - 2 for n
events. Since the bounds of a causal matrix are always 0 and 1, the type of the counts depends
on n alone: `int8` up to n = 129, `int16` up to n = 32,769 and `int32` beyond.

```pycon
>>> C = pc.causal_matrix(129, seed=1)
>>> C.dot(C).dtype
'int8'
>>> C = pc.causal_matrix(130, seed=1)
>>> C.dot(C).dtype
'int16'
```

Given a size and a seed, [`pc.causal_matrix`](../docs/functions/pycauset.causal_matrix.md)
makes a random causal matrix. The counts are exact and as small as they can be: a 10,000-event
set's counts take 2 bytes each, where NumPy's default `int64` would take 8.

## When 64 bits are not enough

There is no integer type wider than 64 bits, so a result element that does not fit `int64` or
`uint64` raises `OverflowError`. Only an actual element does: a range that merely might pass
64 bits is computed, and checked as it goes.

```pycon
>>> big = pc.vector([2**62, 1], dtype="int64")
>>> big * 4
Traceback (most recent call last):
    ...
OverflowError: integer result does not fit int64 / uint64 (PyCauset does not wrap)
```

Mixing `uint64` values of 2^63 or more with negative signed values raises too, since no
integer type holds both; convert one operand to `float64` first. If you want NumPy's
wrap-around, compute in NumPy.

## See also

- [[guides/Differences from NumPy|Differences from NumPy]]
- [[guides/Matrix Guide|Matrix Guide]]
- [[guides/Vector Guide|Vector Guide]]
