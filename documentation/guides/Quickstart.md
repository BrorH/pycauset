# Quickstart

A first tour: some matrices, a causal set, a few questions asked of it, its spectrum, and how the
same code runs on matrices far larger than memory. If PyCauset is not installed yet, `pip install pycauset` ([[guides/Installation|Installation]]).

## Matrices

PyCauset's matrices and vectors behave like NumPy's arrays, with the same names for the same
operations:

```pycon
>>> import pycauset as pc
>>> A = pc.matrix([ [4.0, 1.0], [2.0, 3.0] ])
>>> v = pc.vector([1.0, 2.0])
>>> A.dot(v)
DenseVector([6., 8.], dtype=float64)
>>> pc.solve(A, v)
DenseVector([0.1, 0.6], dtype=float64)
>>> pc.det(A)
10.0
>>> A.T
DenseMatrix([[4., 2.],
             [1., 3.]], dtype=float64)
```

`A @ v` is the same product as `A.dot(v)`. NumPy arrays go in wherever a matrix can, and
`np.asarray` (or [`pc.to_numpy`](../docs/functions/pycauset.to_numpy.md)) brings a result back:

```pycon
>>> import numpy as np
>>> np.asarray(A)
array([[4., 1.],
       [2., 3.]])
```

Results follow NumPy's, value for value. Where PyCauset differs on purpose it says so: integer
arithmetic, for one, never wraps around. A sum that does not fit in `int8` comes back in a
wider type:

```pycon
>>> k = pc.vector(np.array([100, 1], dtype=np.int8))
>>> k + k
DenseVector([200,   2], dtype=int16)
```

[[guides/Differences from NumPy|Differences from NumPy]] lists the others.

## A causal set

A causal set is a set of events in which some pairs are ordered, one before the other, the way
events in spacetime are ordered by which can influence which. Causal set theory uses them as a
discrete model of spacetime. [`pc.causet`](../docs/functions/pycauset.causet.md) makes one by
scattering ("sprinkling") events at random through a region of spacetime, here a
four-dimensional Minkowski diamond, and ordering them by causality:

```pycon
>>> c = pc.causet(1000, spacetime=pc.spacetime.MinkowskiDiamond(4), seed=1)
>>> c
<CausalSet n=1000 spacetime=MinkowskiDiamond(dimension=4) seed=1>
```

Its causal matrix `C` has `C[i, j] = 1` when event `i` precedes event `j`. Questions about the
order are questions about this matrix, or methods of the set:

```pycon
>>> C = c.C
>>> C.sum()                              # related pairs
47144
>>> len(c.longest_chain())               # the longest chain of events
10
>>> round(c.myrheim_meyer_dimension(), 2)   # the dimension, estimated from the order alone
4.07
```

The order recovers the dimension it was sprinkled into, to within the noise of 1000 points.
[[guides/Analyzing a Causal Set|Analyzing a Causal Set]] goes through the other methods:
intervals, links, layers, past and future.

## Counting with products

The product of the causal matrix with itself counts paths of length two: entry `(i, j)` of
`C.dot(C)` is the number of events between `i` and `j`, the size of their interval.

```pycon
>>> paths = C.dot(C)
>>> paths[3, 990]
160
>>> len(c.interval(3, 990))
160
```

One product gives every interval at once. Powers of `C` count longer chains in the same way.

## Structure is kept

A matrix remembers more than its shape. The causal matrix is stored as bits in its upper
triangle, a diagonal matrix as its diagonal, a symmetric matrix as one triangle, and an
operation keeps the structure when the result has it:

```pycon
>>> D = pc.diag([1.0, 2.0, 3.0])
>>> D.dot(D)
DiagonalMatrix([[1., 0., 0.],
                [0., 4., 0.],
                [0., 0., 9.]], dtype=float64)
```

This is why a causal matrix of a million events fits on a laptop's disk: as bits in one
triangle it takes 62.5 GB, where a dense array of floats would take 8 TB.
[[guides/Matrix Guide|Matrix Guide]] describes the structure classes.

## Work is done when it is needed

Some results are not computed when you ask for them but when you first read them. A product
of two large matrices returns at once:

```pycon
>>> B = pc.ones((2000, 2000))
>>> P = B.dot(B)
>>> P.is_lazy                  # not computed yet
True
>>> P[0, 0]                    # the first read computes the product
2000.0
>>> P.is_lazy
False
```

The time is spent all the same, only later: in a print, a save or an export of the result.
And some of it is never spent: `P.dot(x)` computed as `B.dot(B.dot(x))` needs no product of
matrices at all. [[guides/Lazy Evaluation|Lazy Evaluation]] explains what is deferred and how
to time code that uses it.

## Saving

[`pc.save`](../docs/functions/pycauset.save.md) writes a matrix, a vector or a whole causal set
to a `.pycauset` file, and [`pc.load`](../docs/functions/pycauset.load.md) opens it again:

<!-- The file goes to a temporary folder when this page is run as a test. -->
<!--
```python
import os
import tempfile

os.chdir(tempfile.mkdtemp())
```
-->

```pycon
>>> pc.save(c, "diamond.pycauset")
>>> pc.load("diamond.pycauset")
<CausalSet n=1000 spacetime=MinkowskiDiamond(dimension=4) seed=1>
```

Opening a file does not read it: values are read as they are used, so a file far larger than
memory opens at once. [[guides/Storage and Memory|Storage and Memory]] covers files, memory
and matrices that do not fit in RAM.

## The spectrum

The Pauli-Jordan matrix of a causal set, `iΔ`, is built from its causal matrix, and its
eigenvalues and eigenvectors describe a quantum field living on the set.
[`c.pauli_jordan()`](../docs/functions/pycauset.pauli_jordan.md) returns it, and
[`pc.eigvalsh`](../docs/functions/pycauset.eigvalsh.md) with `k` finds the `k` eigenvalues of
largest magnitude, as it does for any symmetric or Hermitian matrix, without making a dense
copy:

```pycon
>>> iD = c.pauli_jordan()
>>> pc.eigvalsh(iD, k=4)
DenseVector([ 237.80994914, -237.80994914,  140.23922561, -140.23922561], dtype=float64)
```

They come in pairs `±λ`, as they must for `i` times a real antisymmetric matrix.
[[guides/Pauli-Jordan|The Pauli-Jordan Matrix]] explains the normalisation and works with
larger sets.

## Larger than memory

Everything above works the same on matrices too large for RAM. A matrix larger than a threshold
(1 GiB by default) is kept in a temporary file and read as it is used; nothing in your code
changes, and the file is deleted when the matrix is gone:

```pycon
>>> pc.get_memory_threshold()
1073741824
```

`eigvalsh` with `k` only multiplies the matrix by vectors, so it reads such a file in passes,
never copying it: the same call finds the largest eigenvalues for a set of a million events.
[[guides/howto/Bigger than RAM|Work with a matrix bigger than RAM]] has the script, its timings
and what works on a matrix in a file.

## Where next

- [[guides/User Guide|User Guide]]: the ideas the library is built on, in one read.
- [[guides/Causal Sets|Causal Sets]]: making and reading causal sets.
- [[guides/Linear Algebra Operations|Linear Algebra Operations]]: solving, factorisations and
  eigenproblems.
- [[guides/howto/index|How-to recipes]]: short answers to "how do I ...".
- [[docs/index|API Reference]]: every function and class.
