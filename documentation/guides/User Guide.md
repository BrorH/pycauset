# User Guide

PyCauset has matrices, vectors and causal sets. This page shows what you get back from an
operation, what type its numbers have, and when the work is done. Each section links to the
guide that goes further. If you have not used PyCauset yet, the
[[guides/Quickstart|Quickstart]] is the place to start.

## Matrices, vectors and causal sets

A matrix is a grid of numbers, and a vector is a row of them.
[`pc.matrix`](../docs/functions/pycauset.matrix.md) and
[`pc.vector`](../docs/functions/pycauset.vector.md) make them from lists, and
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

A causal set is a set of events ordered by which can influence which.
[`pc.causet`](../docs/functions/pycauset.causet.md) makes one by scattering events at random
into a region of spacetime. The set keeps its causal matrix `C`, where `C[i, j] = 1` when
event `i` precedes event `j` ([[guides/Causal Sets|Causal Sets]]):

```pycon
>>> c = pc.causet(4, spacetime=pc.spacetime.MinkowskiDiamond(2), seed=1)
>>> c.C
TriangularMatrix([[0, 0, 1, 1],
                  [0, 0, 0, 1],
                  [0, 0, 0, 0],
                  [0, 0, 0, 0]], dtype=bool)
```

## Structure is the class

A matrix whose values have a pattern can store and compute less than a dense one. You choose
the pattern when you make the matrix, with the function for it, and the matrix's class records
it. PyCauset never looks at the values to guess one: a triangular array given to
[`pc.matrix`](../docs/functions/pycauset.matrix.md) is still a [`DenseMatrix`](../docs/classes/matrix/pycauset.DenseMatrix.md).

[`pc.diag`](../docs/functions/pycauset.diag.md) makes a
[`DiagonalMatrix`](../docs/classes/matrix/pycauset.DiagonalMatrix.md), which stores only its
diagonal, and [`pc.symmetric`](../docs/functions/pycauset.symmetric.md) makes a
[`SymmetricMatrix`](../docs/classes/matrix/pycauset.SymmetricMatrix.md), which stores one
triangle. The causal matrix above is a
[`TriangularMatrix`](../docs/classes/matrix/pycauset.TriangularMatrix.md) of bits.

An operation returns the structure its result has. A product of diagonal matrices is
diagonal, a sum of symmetric matrices is symmetric, and a product of symmetric matrices,
which in general is not symmetric, is dense. The values and dtypes are NumPy's either way.
The product is written [`D.dot(D)`](../docs/functions/pycauset.dot.md), and `D @ D` is the
same product:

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
DenseMatrix([[5., 4.],
             [4., 5.]], dtype=float64)
```

The product of a causal matrix with itself counts the events between each pair:

```pycon
>>> C = pc.causal_matrix([ [0, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 1], [0, 0, 0, 0] ])
>>> C.dot(C)
TriangularMatrix([[0, 0, 1, 2],
                  [0, 0, 0, 1],
                  [0, 0, 0, 0],
                  [0, 0, 0, 0]], dtype=int8)
```

The causal matrix is stored compactly, so large causal sets fit in memory
([[guides/Storage and Memory|Storage and Memory]]). The [[guides/Matrix Guide|Matrix Guide]]
lists every class and what each operation returns for it.

## Dtypes

Every matrix and vector holds one type of number, its dtype: `bool`, signed and unsigned
integers, `float16` to `float64`, and complex numbers. Any NumPy dtype works. Some are slower
than others; the [[guides/Matrix Guide|Matrix Guide]] lists them.

The dtype of a result follows NumPy, with three exceptions:

- an integer result that does not fit in its dtype moves to a wider one instead of wrapping
  around, so a sum is never silently wrong;
- Python integers become `int32`, which keeps integer data small;
- `float32` with `float64` gives `float32`, which keeps a large `float32` matrix from doubling
  in size. PyCauset warns when it does this.

```pycon
>>> k = pc.vector([100, 1], dtype="int8")
>>> k + k
DenseVector([200,   2], dtype=int16)
>>> pc.vector([1, 2, 3])
DenseVector([1, 2, 3], dtype=int32)
```

[[guides/Value Bounds|Value Bounds]] explains how an integer result's dtype is chosen, and
[[guides/Differences from NumPy|Differences from NumPy]] lists every difference.

## Views

A transpose `A.T`, a conjugate transpose `A.H`, a scaling `2 * A` and a slice
`A[0:1, 0:2]` are views: they show the data of `A` in another way without copying it. You can
take a transpose of a very large matrix at no cost.

A change to a matrix never reaches a view taken earlier. This differs from NumPy, where a
view and its source share their values:

```pycon
>>> M = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
>>> Mt = M.T
>>> M[0, 1] = 9.0
>>> Mt
DenseMatrix([[1., 3.],
             [2., 4.]], dtype=float64)
```

## Results are computed when you read them

A product of two large matrices returns at once, and the multiplication runs when you first
read a value of the result. Until then the result is lazy, and its `is_lazy` attribute is
`True`. [`pc.materialize`](../docs/functions/pycauset.materialize.md) computes a lazy result
immediately:

```pycon
>>> B = pc.ones((500, 500))
>>> P = B.dot(B)
>>> P.is_lazy
True
>>> Q = pc.materialize(P)
>>> Q.is_lazy
False
```

Laziness moves time around. A script that builds a large product and then saves it spends
that time in [`pc.save`](../docs/functions/pycauset.save.md), where the values are first
needed. Timings of an operation include the computation when the result is first used.
[[guides/Lazy Evaluation|Lazy Evaluation]] lists what is lazy and what is not.

## Saving and where data lives

A matrix or vector too large for RAM lives in a file on disk and works the same way, only
slower. [[guides/Storage and Memory|Storage and Memory]] describes the settings.

[`pc.save`](../docs/functions/pycauset.save.md) writes a matrix, vector or causal set to a
file, and [`pc.load`](../docs/functions/pycauset.load.md) reads it back as the same class:

```pycon
>>> pc.save(2 * A, "A.pycauset")
>>> pc.load("A.pycauset")
DenseMatrix([[8., 2.],
             [4., 6.]], dtype=float64)
```

What the file holds is in [[guides/The PyCauset File Format|The PyCauset File Format]], and
NumPy's `.npy` and `.npz` files are in
[[guides/Saving and Loading Data|Saving and Loading Data]].

## NumPy in and out

A NumPy array is an operand on either side of an operation, and `np.asarray` (or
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

## See also

- [[guides/Quickstart|Quickstart]]: the same ideas as a ten-minute tour.
- [[guides/Matrix Guide|Matrix Guide]] and [[guides/Vector Guide|Vector Guide]].
- [[guides/Linear Algebra Operations|Linear Algebra Operations]].
- [[guides/Causal Sets|Causal Sets]]: sprinkling and the order methods.
- [[guides/Performance Guide|Performance Guide]] and [[guides/Advanced Usage|Advanced Usage]]:
  threads, progress output and tuning.
- [[guides/howto/index|How-to recipes]].
- [[docs/index|API Reference]].
