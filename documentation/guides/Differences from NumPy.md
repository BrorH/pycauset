# Differences from NumPy

PyCauset aims to match NumPy: the same names, shapes, operators, broadcasting and
linear-algebra conventions, with results that agree value for value. This page lists where it
differs on purpose, and then what NumPy has that PyCauset does not. The last section holds
edge cases, listed for completeness.

## Integers do not wrap

NumPy wraps around when an integer result does not fit; PyCauset widens the result:

```pycon
>>> import pycauset as pc
>>> import numpy as np
>>> pc.vector([100, 1], dtype="int8") * 2
DenseVector([200,   2], dtype=int16)
```

NumPy gives -56 for the first element. The dtype of a result can therefore depend on the
values, not only on the operand types; past 64 bits PyCauset raises `OverflowError`.
[[guides/Value Bounds|Integer overflow]] has the rules.

## Small dtypes stay small

A list of Python integers makes an `int32` vector, where NumPy makes `int64`. A NumPy array
keeps its own dtype:

```pycon
>>> pc.vector([1, 2])
DenseVector([1, 2], dtype=int32)
>>> pc.vector(np.array([1, 2]))
DenseVector([1, 2], dtype=int64)
```

A list given as an operand, as in [`pc.add(v, [1, 2])`](../docs/functions/pycauset.add.md), is
imported the way NumPy imports it, so there its integers are `int64`.

Where NumPy widens to `float64`, PyCauset stays in the smaller type and warns. A `float32` with
a `float64` gives `float32`, and the division of two integers of 8 or 16 bits gives `float32`,
which holds both operands exactly (32 and 64-bit integers give `float64`, as in NumPy). The
warning is a `PyCausetDTypeWarning` ([`PyCausetWarning`](../docs/classes/core/pycauset.PyCausetWarning.md)):

```pycon
>>> import warnings
>>> with warnings.catch_warnings(record=True) as caught:
...     warnings.simplefilter("always")
...     s = pc.ones(2, dtype="float32") + pc.ones(2)
>>> s
DenseVector([2., 2.], dtype=float32)
>>> print(caught[0].message)
pycauset add: float32 with float64 gives float32 (computed and stored in it; NumPy would widen). Cast the narrower operand first to compute in the wider dtype.
```

Booleans print as 1 and 0, and `+` and `-` of booleans count, in `int8`: `True + True` is 2,
and NumPy's `bool - bool` raises. The matrix product of boolean matrices counts paths:

```pycon
>>> pc.vector([True, True]) + pc.vector([True, False])
DenseVector([2, 1], dtype=int8)
>>> B = pc.matrix([ [True, True], [False, True] ])
>>> B.dot(B)
DenseMatrix([[1, 2],
             [0, 1]], dtype=int32)
```

`B @ B` is the same product as `B.dot(B)`.

## Results do not share writes with their operands

In NumPy `A.T` and a diagonal are views of the same memory, so writing into `A` shows through.
In PyCauset a result keeps the values it had, and writing into `A` afterwards changes nothing
that was made from it:

```pycon
>>> A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
>>> At = A.T
>>> d = pc.diagonal(A)
>>> A[0, 0] = 9.0
>>> At
DenseMatrix([[1., 3.],
             [2., 4.]], dtype=float64)
>>> d
DenseVector([1., 4.], dtype=float64)
```

## Operators do not take lists

`+`, `-`, `*` and `/` take PyCauset objects, NumPy arrays and scalars, and raise `TypeError` for
a list, as do the comparisons. A function such as [`pc.add`](../docs/functions/pycauset.add.md)
takes the list:

```pycon
>>> A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
>>> A + [1.0, 2.0]
Traceback (most recent call last):
    ...
TypeError: unsupported operand type(s) for +: 'pycauset._pycauset.DenseMatrix' and 'list'
>>> pc.add(A, [1.0, 2.0])
DenseMatrix([[2., 4.],
             [4., 6.]], dtype=float64)
```

## No floating-point warnings

Division by zero, overflow and invalid operations give NumPy's values (`inf`, `nan`) without
NumPy's `RuntimeWarning`, and `np.errstate` and `np.seterr` do not apply. NumPy's functions
need an array, so check results with `np.isfinite(np.asarray(M))`:

```pycon
>>> M = A / 0.0
>>> bool(np.isfinite(np.asarray(M)).all())
False
```

## Linear algebra

* **Single-precision input is solved in single precision**
  ([`pc.solve`](../docs/functions/pycauset.solve.md),
  [`pc.inv`](../docs/functions/pycauset.inv.md),
  [`pc.eigh`](../docs/functions/pycauset.eigh.md),
  [`pc.svd`](../docs/functions/pycauset.svd.md) and the others): `float16` and `float32` in
  `float32`, `complex64` in `complex64`. NumPy computes in double and rounds the result, so its
  `float32` results are closer to the exact ones. Convert first, `A.astype("float64")`, for
  NumPy's digits.
* **`eig` and `eigvals` always return complex values and vectors**, where NumPy returns
  `float64` when every eigenvalue is real. Take `np.asarray(w).real` when you know they are;
  [`pc.eigh`](../docs/functions/pycauset.eigh.md) and
  [`pc.eigvalsh`](../docs/functions/pycauset.eigvalsh.md) give real eigenvalues.
* **[`pc.lstsq`](../docs/functions/pycauset.lstsq.md) returns the solution only**, NumPy's
  `lstsq(a, b)[0]`, without the residuals, rank and singular values.
* **[`pc.qr`](../docs/functions/pycauset.qr.md) of a complex matrix** can give a row of R (and
  the matching column of Q) of the opposite sign to NumPy's; `Q.dot(R)` is the same.

```pycon
>>> w = pc.eigvals(pc.matrix([ [2.0, 1.0], [0.0, 3.0] ]))
>>> w
DenseVector([2.+0.j, 3.+0.j], dtype=complex_float64)
>>> np.asarray(w).real
array([2., 3.])
```

## Matrices and vectors

* **Matrices and vectors only**: no arrays beyond 2-D and no `reshape`.
  [`pc.matrix`](../docs/functions/pycauset.matrix.md) takes 2-D data,
  [`pc.vector`](../docs/functions/pycauset.vector.md) 1-D data and
  [`pc.array`](../docs/functions/pycauset.array.md) either.
* **A vector is not a 1 x n matrix.** The product of a vector with a transposed vector is their
  outer product.
* **NumPy's ufuncs do not apply**: `np.sin(M)` and `np.abs(M)` raise `TypeError`. Convert with
  `np.asarray(M)` first.
* **`M.dtype` is PyCauset's dtype name**, a string, not a `numpy.dtype`. NumPy's dtype of the
  values is `np.asarray(M).dtype`.
* **`pc.zeros`, `pc.ones` and `pc.empty` take `dtype` as a keyword only**:
  `pc.zeros(3, dtype="int32")` works and `pc.zeros(3, "int32")` raises `TypeError`.
* **[`pc.save`](../docs/functions/pycauset.save.md) creates missing directories**, where
  `np.save` raises `FileNotFoundError`.
* A size written as a whole-number float, `pc.zeros(2.0)` or `pc.causet(1e3)`, is accepted.

```pycon
>>> v = pc.vector([1.0, 2.0])
>>> w = pc.vector([3.0, 4.0])
>>> v.dot(w)
11.0
>>> v.dot(w.T)
DenseMatrix([[3., 4.],
             [6., 8.]], dtype=float64)
>>> M.dtype
'float64'
```

## Structure is stored, not computed

A diagonal or triangular matrix does not store the entries outside its structure; they are
**structural zeros**. They stay 0 under any factor, and in a product they never meet `inf` or
`nan`. NumPy computes them like any other entry:

```pycon
>>> pc.diag([1.0, 2.0]) * np.inf
DiagonalMatrix([[inf,  0.],
                [ 0., inf]], dtype=float64)
>>> D = pc.diag([1.0, 2.0])
>>> X = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
>>> X[0, 1] = np.inf
>>> D.dot(X)
DenseMatrix([[ 1., inf],
             [ 6.,  8.]], dtype=float64)
```

In NumPy `np.diag([1.0, 2.0]) * np.inf` has `nan` off the diagonal, and the product has `nan`
at the bottom right (`2 * 4 + 0 * inf`). A zero that is stored, such as a `False` in a causal
matrix, follows NumPy. Some products with complex operands follow NumPy as well.

## What PyCauset does not have

Each of these is missing or raises; nothing is substituted silently. The right column is the
way round it.

| NumPy | PyCauset | instead |
|---|---|---|
| `abs(M)`, `np.abs(M)` | `TypeError` | [`pc.matrix(np.abs(np.asarray(M)))`](../docs/functions/pycauset.matrix.md) |
| `M ** 2` | `TypeError` | `M * M` (element-wise), [`pc.matrix_power(M, 2)`](../docs/functions/pycauset.matrix_power.md) (the matrix power) |
| `M // k`, `M % k` | `TypeError` | through NumPy: `np.asarray(M) // k` |
| `M << k`, `M >> k` | `TypeError` | through NumPy: `np.asarray(M) << k` |
| `M.max(axis=0)`, `M.min(axis=1)`, [`pc.max(M, axis=0)`](../docs/functions/pycauset.max.md) | `TypeError` | `M.max()` (the whole matrix); `sum` and `mean` take `axis` |
| `M.std()`, `var`, `cumsum`, `prod`, `argmax`, `sort`, `clip`, `round` | `AttributeError` | NumPy on `np.asarray(M)` |
| `M.flatten()`, `ravel`, `reshape` | `AttributeError` | `np.asarray(M).ravel()` |
| `float(M)`, `M.item()` of a 1 x 1 matrix | `TypeError`, `AttributeError` | `M[0, 0]` |
| `np.eye(n)` | no `eye` | [`pc.identity(n)`](../docs/functions/pycauset.identity.md) (`dtype=` as usual) |
| `np.arange(n)` | no `arange` | `pc.vector(np.arange(n))` |
| `np.random` (random matrices) | no `random` module | `pc.matrix(np.random.random((3, 3)))` |
| `np.where`, `np.concatenate`, `np.hstack`, `np.kron`, `np.sqrt`, `np.exp`, ... | absent | NumPy, then `pc.matrix(...)` |

```pycon
>>> M = pc.matrix([ [1.0, -2.0], [3.0, 4.0] ])
>>> pc.matrix(np.abs(np.asarray(M)))
DenseMatrix([[1., 2.],
             [3., 4.]], dtype=float64)
>>> M.max()
4.0
>>> M.sum(axis=0)
DenseVector([4., 2.], dtype=float64)
>>> pc.vector(np.arange(3))
DenseVector([0, 1, 2], dtype=int64)
```

`longdouble` (`float128`) input, where it is wider than `float64`, raises `TypeError`; cast it
with `astype(np.float64)` first. Block matrices support fewer operations than dense ones; the
[[guides/Matrix Guide|Matrix Guide]] lists them.

## Edge cases

These matter only when the last digit, the sign of a zero or an `inf` does.

* **Signs of zero** can differ from NumPy's (an antisymmetric matrix reads `-0.0` below a
  stored `0.0`, and a copy of a structured matrix has `+0.0` in its empty part). The values
  compare equal; only `np.signbit` and `1 / x` tell.
* **Float sums** ([`pc.sum`](../docs/functions/pycauset.sum.md), `mean`, `trace`) add in another
  order than NumPy's, so they can differ in the last digits, as NumPy's own pairwise sum differs
  from the exact one.
* **Single-precision products past the float32 range** can give `-inf` where NumPy gives `nan`.
  [`pc.norm`](../docs/functions/pycauset.norm.md) of single-precision input sums in double, so
  `norm([3e19, 4e19])` is 5e19 where NumPy gives `inf`.
* **Casting `nan`, `inf` or an out-of-range float to an integer dtype** is platform dependent
  in NumPy; PyCauset matches NumPy on x86. Storing `inf` or `nan` into an integer element
  raises (`OverflowError` for `inf`, `ValueError` for `nan`).

## See also

- [[guides/Value Bounds|Integer overflow]]
- [[guides/Matrix Guide|Matrix Guide]]
- [[guides/Numpy Integration|NumPy Integration]]
- [[guides/Linear Algebra Operations|Linear Algebra Operations]]
- [[internals/DType System|DType System]]
