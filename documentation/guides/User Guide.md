# User Guide

PyCauset works like NumPy, and most code you would write with NumPy arrays works on its
matrices. This page is about the few ideas that make it behave differently. A matrix knows its structure.
A matrix too large for memory lives in a file and works the same. Integer results never
overflow. A transpose behaves as a copy. And some results are computed only when you read them.
Most of these exist so that the same code runs on a 3 x 3 matrix and on one with a million
rows. Each section ends with a link to the guide that goes further. The [[guides/Quickstart|Quickstart]] is a shorter first tour.

## Matrices, vectors and causal sets

[`pc.matrix`](../docs/functions/pycauset.matrix.md) and
[`pc.vector`](../docs/functions/pycauset.vector.md) make a matrix or a vector from lists, and
[`pc.zeros`](../docs/functions/pycauset.zeros.md) and
[`pc.ones`](../docs/functions/pycauset.ones.md) make one of a given shape:

```pycon
>>> import pycauset as pc
>>> A = pc.matrix([ [4.0, 1.0], [2.0, 3.0] ])
>>> A
DenseMatrix([[4., 1.],
             [2., 3.]], dtype=float64)
>>> pc.zeros((2, 3))
DenseMatrix([[0., 0., 0.],
             [0., 0., 0.]], dtype=float64)
>>> pc.vector([1.0, 2.0])
DenseVector([1., 2.], dtype=float64)
```

The third kind of object is a causal set: a collection of events, each pair either unrelated
or ordered, one before the other, the way events in spacetime are ordered by whether a signal
could travel from one to the other. The `sprinkle` method of a region of
[`pc.spacetime`](../docs/classes/spacetime/pycauset.spacetime.md) makes one by placing events
at random in the region. Everything about the order is in
its causal matrix `C`, where `C[i, j]` is 1 when event `i` comes before event `j`:

```pycon
>>> c = pc.spacetime.MinkowskiDiamond(2).sprinkle(4, seed=1)
>>> c.C
TriangularMatrix([[0, 0, 1, 0],
                  [0, 0, 1, 1],
                  [0, 0, 0, 0],
                  [0, 0, 0, 0]], dtype=bool)
```

Event 0 comes before event 2, and event 1 before events 2 and 3.
[[guides/Causal Sets|Causal Sets]] explains where the events come from and what else a set can
tell you.

## Structure is the class

Many matrices have a pattern: a diagonal matrix is zero off its diagonal, a symmetric one
repeats itself across the diagonal, a causal matrix is zero below it. PyCauset stores only the
part that carries information, so a diagonal matrix of a million entries takes a million
numbers, not a million squared.

You choose the pattern when you make the matrix, and the matrix's class says what it is.
[`pc.diag`](../docs/functions/pycauset.diag.md) makes a
[`DiagonalMatrix`](../docs/classes/matrix/pycauset.DiagonalMatrix.md) and
[`pc.symmetric`](../docs/functions/pycauset.symmetric.md) a
[`SymmetricMatrix`](../docs/classes/matrix/pycauset.SymmetricMatrix.md). The values are not
inspected: a triangular array given to [`pc.matrix`](../docs/functions/pycauset.matrix.md) is still an ordinary
[`DenseMatrix`](../docs/classes/matrix/pycauset.DenseMatrix.md).

An operation returns the structure its result has. A product of diagonal matrices is diagonal
and a sum of symmetric matrices is symmetric, while a product of two different symmetric
matrices, which in general is not symmetric, comes back dense. A matrix times itself (`S.dot(S)`)
or times its transpose (`A.dot(A.T)`) is symmetric, and stays so. The numbers are the ones NumPy would give.
Products are written [`D.dot(D)`](../docs/functions/pycauset.dot.md), and `D @ D` is the same
product:

```pycon
>>> D = pc.diag([1.0, 2.0, 3.0])
>>> D.dot(D)
DiagonalMatrix([[1., 0., 0.],
                [0., 4., 0.],
                [0., 0., 9.]], dtype=float64)
>>> S = pc.symmetric([ [2.0, 1.0], [1.0, 2.0] ])
>>> S + S
SymmetricMatrix([[4., 2.],
                 [2., 4.]], dtype=float64)
>>> S.dot(S)
SymmetricMatrix([[5., 4.],
                 [4., 5.]], dtype=float64)
```

The [[guides/Matrix Guide|Matrix Guide]] lists every class and what each operation returns.

## Dtypes

Every matrix and vector holds one type of number, its dtype, as in NumPy: `bool`, signed and
unsigned integers, floats from `float16` to `float64`, and complex numbers. The dtype of a
result follows NumPy's rules, with three differences:

- An integer result that does not fit in its dtype moves to a wider one instead of wrapping
  around, so a sum is never silently wrong. NumPy would give `-56` for `100 + 100` in `int8`.
- A list of Python integers becomes `int32` when its values fit in it (else `int64`, or `uint64`
  for values from 2^63), where NumPy picks `int64`.
- `float32` (or `complex_float32`) combined with a double-precision type stays single precision,
  where NumPy gives double, so that a large `float32` matrix does not double in size by accident. PyCauset warns when it does
  this.

```pycon
>>> k = pc.vector([100, 1], dtype="int8")
>>> k + k
DenseVector([200,   2], dtype=int16)
>>> pc.vector([1, 2, 3])
DenseVector([1, 2, 3], dtype=int32)
```

[[guides/Value Bounds|Value Bounds]] explains how an integer result's dtype is chosen, and
[[guides/Differences from NumPy|Differences from NumPy]] lists every difference.

## Transposes and slices behave as copies

In NumPy, `A.T` and a slice `A[0:1, :]` are views: they share memory with `A`, and a later
change to `A` shows through them. PyCauset's transposes and slices also share memory, so a transpose of a huge matrix is instant.
The difference is that a write never shows through. The first write to either side gives it
its own copy of the data, and the other keeps the values it had:

```pycon
>>> M = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
>>> Mt = M.T
>>> M[0, 1] = 9.0
>>> Mt
DenseMatrix([[1., 3.],
             [2., 4.]], dtype=float64)
```

The same holds for `A.H` and for a scaled matrix such as `2 * A`. You never have to call
`.copy()` to protect a result from later edits; the copy is made for you, once, when it is
needed. Assigning to a slice of `A` itself, `A[0:1, :] = x`, writes into `A` as in NumPy; what
does not work is writing into a slice you kept in a variable and expecting `A` to change.
The copy is of the whole matrix written to, even when the view kept is a small slice: drop views
you no longer need (`del S`) before writing into a large matrix.

## Some results are computed when you read them

A product of two large matrices returns at once, and the multiplication runs when you first
read a value of the result. If you time PyCauset code, this is the first thing to know: a
timer around the product line alone measures almost nothing.

```pycon
>>> B = pc.ones((500, 500))
>>> P = B.dot(B)
>>> P.is_lazy
True
>>> P[0, 0]
500.0
>>> P.is_lazy
False
```

This lets PyCauset skip work you never need. `P.dot(x)` for a vector `x` is computed as
`B.dot(B.dot(x))`, two cheap products in place of one expensive one, and a result you never
read is never computed.

The time is spent where the values are first used: in a script that builds a large product and
saves it, the product is computed inside [`pc.save`](../docs/functions/pycauset.save.md).
[`pc.materialize`](../docs/functions/pycauset.materialize.md) computes a result on the spot, so that its time is spent on the line you choose.
[[guides/Lazy Evaluation|Lazy Evaluation]] lists what is deferred.

## Saving, and matrices larger than memory

[`pc.save`](../docs/functions/pycauset.save.md) writes a matrix, vector or causal set to a
file, and [`pc.load`](../docs/functions/pycauset.load.md) reads it back as the same class:

```pycon
>>> pc.save(A, "A.pycauset")
>>> pc.load("A.pycauset")
DenseMatrix([[4., 1.],
             [2., 3.]], dtype=float64)
```

A matrix that does not fit in the free RAM (less a reserve left for the rest of the machine, or
past a memory limit if you set one) is kept in a temporary file on disk instead of in RAM, and works the same way, limited by the disk's speed. You do not have
to ask for this, and the file is deleted when the matrix is gone.

Operations that read a matrix in passes, such as products with vectors, sums and the largest
eigenvalues, work on files far larger than RAM. Operations that need the whole matrix at once, such as a full spectrum or an SVD, need it to fit in RAM. [[guides/Storage and Memory|Storage and Memory]] describes
the limit and where the files go, and
[[guides/Saving and Loading Data|Saving and Loading Data]] covers NumPy's `.npy` and `.npz`
files too.

## NumPy in and out

A NumPy array can stand on either side of an operation, and `np.asarray` (or
[`pc.to_numpy`](../docs/functions/pycauset.to_numpy.md)) copies a result into NumPy:

```pycon
>>> import numpy as np
>>> A + np.eye(2)
DenseMatrix([[5., 1.],
             [2., 4.]], dtype=float64)
>>> np.asarray(A)
array([[4., 1.],
       [2., 3.]])
```

[[guides/Numpy Integration|NumPy Integration]] covers conversion in detail.

## Where next

- For matrix work: the [[guides/Matrix Guide|Matrix Guide]], then
  [[guides/Linear Algebra Operations|Linear Algebra Operations]] for solving, factorising and
  eigenvalues.
- For causal sets: [[guides/Causal Sets|Causal Sets]], then
  [[guides/Analyzing a Causal Set|Analyzing a Causal Set]].
- For a specific task: the [[guides/howto/index|How-to recipes]].
- For large problems: the [[guides/Performance Guide|Performance Guide]].
