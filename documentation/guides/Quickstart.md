# Quickstart

A first tour of PyCauset: matrices, a causal set and some questions to ask of it, its spectrum,
and matrices far larger than memory. To install it, run `pip install pycauset`
([[guides/Installation|Installation]] has the details).

## Matrices

PyCauset's matrices and vectors behave like NumPy's arrays, with the same names for most of the
operations. PyCauset sticks to matrices and vectors: it has no n-dimensional arrays.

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

Results match NumPy's, value for value, apart from a few deliberate differences. One is that
integer arithmetic never wraps around. A sum that does not fit in `int8` comes back in a
wider type:

```pycon
>>> k = pc.vector(np.array([100, 1], dtype=np.int8))
>>> k + k
DenseVector([200,   2], dtype=int16)
```

[[guides/Differences from NumPy|Differences from NumPy]] lists the others.

## A causal set

In PyCauset there are three main ways of creating a causal set: sprinkling events into a region
of spacetime, giving its causal matrix, or writing a partially ordered set as a string. You can
also draw one by hand.

### • Sprinkling

Sprinkling scatters events at random through a region of spacetime and orders them by
causality. Here 1000 events go into a four-dimensional Minkowski diamond:

```pycon
>>> c = pc.spacetime.MinkowskiDiamond(4).sprinkle(1000, seed=1)
>>> c
<CausalSet n=1000 points in MinkowskiDiamond(dimension=4) seed=1>
```

The same seed gives the same set. [Sprinkling into Minkowski space](Causal%20Sets.md#sprinkling-into-minkowski-space)
covers the regions, dimensions and densities.

### • From a causal matrix

Give the 0/1 matrix directly, with `C[i, j] = 1` when event `i` precedes event `j`. Here a chain
of three events, 0 < 1 < 2:

```pycon
>>> m = pc.causet([[0, 1, 1],
...                [0, 0, 1],
...                [0, 0, 0]])
```

[Causal sets from an order](Causal%20Sets.md#causal-sets-from-an-order) covers matrices, links and
relabelling.

### • From a partially ordered set (poset)

Write the relations as text, one `<` per pair. The relations that follow from them are added for
you, and the names become the set's labels:

```pycon
>>> p = pc.causet("a < b, b < c, a < d")
>>> p.labels.tolist()
['a', 'b', 'c', 'd']
```

To see the rules for formatting these strings, visit
[the rules](Causal%20Sets%20from%20a%20Poset.md#the-rules).

### Drawing one

The [causal set builder](../../builder/) lets you place events and draw relations in the browser.
It exports what you draw to any of the three formats above, and lets you share causal sets with
your peers. [`pc.build()`](../docs/functions/pycauset.build.md) opens the same builder from
Python and returns the set you draw; [[guides/Drawing Causal Sets|Drawing Causal Sets]] shows
how.

### Asking questions

The sprinkled set's causal matrix `C` has `C[i, j] = 1` when event `i` precedes event `j`. You ask questions about the order through this matrix or through methods of the set:

```pycon
>>> C = c.C
>>> C.sum()                              # related pairs
48396
>>> len(c.longest_chain())               # the longest chain of events
10
>>> round(c.myrheim_meyer_dimension(), 2)   # the dimension, estimated from the order alone
4.04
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
128
>>> len(c.interval(3, 990))
128
```

One product gives every interval at once. Powers of `C` count longer chains in the same way.

## Structure is kept

A matrix remembers more than its shape. The causal matrix is stored as bits in its upper
triangle, a diagonal matrix as its diagonal, a symmetric matrix as one triangle, and an operation keeps the structure whenever its result is sure to have it:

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

Some results are computed only when you first read them, not when you ask for them. A product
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

The work is not skipped, only postponed until the result is printed, saved or exported. Some
of it is never needed at all: `P.dot(x)` is computed as `B.dot(B.dot(x))`, two matrix-vector
products, so the matrix product is never formed. [[guides/Lazy Evaluation|Lazy Evaluation]] explains what is deferred and how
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
<CausalSet n=1000 points in MinkowskiDiamond(dimension=4) seed=1>
```

`pc.save(c, path, attrs={"note": "..."})` adds notes to the file, and
[`pc.info(path)`](../docs/functions/pycauset.info.md) shows them without opening it.
Opening a file does not read it: values are read as they are used, so a file far larger than
memory opens at once. [[guides/Storage and Memory|Storage and Memory]] covers files, memory
and matrices that do not fit in RAM.

## The spectrum

Physicists use the spectrum of a causal set to describe a quantum field on it. The matrix in
question, the Pauli-Jordan matrix `iΔ`, is built from the causal matrix.
[`c.pauli_jordan()`](../docs/functions/pycauset.pauli_jordan.md) returns it, and
[`pc.eigvalsh`](../docs/functions/pycauset.eigvalsh.md) with `k` finds the `k` eigenvalues of
largest magnitude, as it does for any real symmetric matrix (and for `iΔ`, i times a real
antisymmetric one), without making a dense copy:

```pycon
>>> iD = c.pauli_jordan()
>>> pc.eigvalsh(iD, k=4)
DenseVector([ 246.83964342, -246.83964342,  133.98759832, -133.98759832], dtype=float64)
```

They come in pairs `±λ`, as they must for `i` times a real antisymmetric matrix.
[[guides/Pauli-Jordan|The Pauli-Jordan Matrix]] explains the normalisation and works with
larger sets.

## Larger than memory

Everything above works the same on matrices too large for RAM. A new matrix that does not fit
in the free RAM (less a reserve left for the rest of the machine) is kept in a temporary file and
read as it is used; nothing in your code changes, and the file is deleted when the matrix is
gone. `storage="disk"` asks for a file outright:

```pycon
>>> pc.zeros((100, 100), storage="disk").backing_file == ":memory:"
False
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
