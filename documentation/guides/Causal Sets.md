# Causal Sets

A causal set is a finite set of events with a partial order, "x precedes y", read as causality.
This guide shows how to make one, from a spacetime or from an order of your own, what it
holds, and how to save it.
[[guides/Analyzing a Causal Set|Analyzing a Causal Set]] goes on to the questions you ask of
one.

[`pc.causet`](../docs/functions/pycauset.causet.md) makes a causal set. Given a number of
events, it sprinkles them at random into a region of spacetime:

```pycon
>>> import pycauset as pc
>>> c = pc.causet(n=1000, seed=42)
>>> c
<CausalSet n=1000 spacetime=MinkowskiDiamond(dimension=2) seed=42>
>>> c.n
1000
>>> round(c.relation_fraction(), 2)
0.49
```

[`relation_fraction()`](../docs/classes/spacetime/pycauset.CausalSet.md#relation_fraction) is
the share of pairs of events that are related, about one half in this 2D region.

A causal set has these properties, described on the
[`pc.CausalSet`](../docs/classes/spacetime/pycauset.CausalSet.md) page:

| property | value |
|---|---|
| `c.n` | the number of elements |
| `c.C` | the causal matrix: the order itself (below) |
| `c.spacetime` | the region sprinkled into |
| `c.density` | the number of elements per unit of volume of that region |
| `c.seed` | the seed that makes the same set again (below) |

## Sprinkling into Minkowski space

A sprinkle places points uniformly at random in a region of spacetime (a Poisson process) and
relates two points when one lies in the causal past of the other. On average, the number of
elements in a region is its volume times the density.

The region is the causal diamond (Alexandrov interval) of Minkowski space,
[`MinkowskiDiamond`](../docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md), in
any dimension $d \ge 2$: the points between $(t, \vec x) = (0, \vec 0)$ and $(1, \vec 0)$, that
is $|\vec x| < \min(t, 1 - t)$, with $c = 1$. The 2D diamond is the default; pass
`spacetime=` for another. The region has a `volume()` and an `is_causal(u, v)` that says
whether point `u` is in the causal past of point `v`.

```pycon
>>> st = pc.spacetime.MinkowskiDiamond(4)
>>> c4 = pc.causet(n=2000, spacetime=st, seed=1)
>>> c4
<CausalSet n=2000 spacetime=MinkowskiDiamond(dimension=4) seed=1>
```

### Fixed n or fixed density

Give `n` for exactly n elements, or `density` for a random number of them (Poisson), with mean
density times volume.

```pycon
>>> pc.causet(n=500, seed=3).n
500
>>> pc.causet(density=1000.0, seed=3).n
463
```

The 2D diamond has volume 1/2, so the second set has about 500 elements.

### Seeds

A seed is an integer or a string. `c.seed` gives the set's seed, including when you gave none
and one was drawn at random, so `pc.causet(n=300, seed=a.seed)` makes the same set again:

```pycon
>>> a = pc.causet(n=300, seed="run A")
>>> b = pc.causet(n=300, seed=a.seed)
>>> a.C.sum() == b.C.sum()
True
```

### Coordinates

A sprinkle's coordinates are used once, to compute the order, and are not stored. To get
them, call [`c.coordinates()`](../docs/classes/spacetime/pycauset.CausalSet.md#coordinates):
it recomputes them from the seed and returns an (n, d) NumPy array, with columns
$(t, x_1, \dots)$ and rows in the order of the set's labels, which is time order. Pass a list
of indices for some of the elements:

```pycon
>>> c4.coordinates([0, 1]).round(3)
array([[ 0.069,  0.062,  0.003,  0.002],
       [ 0.089, -0.024,  0.022,  0.019]])
```

## The causal matrix

The order of a set of n elements is its causal matrix, the n x n matrix

$$C_{ij} = 1 \text{ if } i \prec j, \qquad C_{ij} = 0 \text{ otherwise,}$$

and `c.C` is that matrix. Here it is for a sprinkle of six elements:

```pycon
>>> small = pc.causet(6, seed=5)
>>> C = small.C
>>> C
TriangularMatrix([[0, 1, 1, 1, 1, 1],
                  [0, 0, 0, 0, 1, 1],
                  [0, 0, 0, 1, 1, 1],
                  [0, 0, 0, 0, 0, 1],
                  [0, 0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0, 0]], dtype=bool)
>>> C[0, 2], C[2, 0]
(True, False)
>>> C.sum()
11
```

Element 0 precedes 2 and not the other way round, and `C.sum()` counts the related pairs
among the 15 pairs of six elements. Elements are labelled so that $i \prec j$ only when
$i < j$ (a sprinkle sorts its points by time), so $C$ is strictly upper triangular, and it is
a [`TriangularMatrix`](../docs/classes/matrix/pycauset.TriangularMatrix.md) of `bool`. It
prints as 0 and 1, and its elements read as `True` and `False`
([`pc.set_bool_print`](../docs/functions/pycauset.set_bool_print.md) changes the printing).

PyCauset stores the strict relation $x \prec y$, so the diagonal of $C$ is 0. With it, entry
$(i, j)$ of the product $C^2$ is the number of elements strictly between $i$ and $j$, and the
links are the relations with nothing between. The product is written `C.dot(C)`
([`pc.dot`](../docs/functions/pycauset.dot.md); `C @ C` is the same thing). Arithmetic on
`bool` counts, so the result holds small integers:

```pycon
>>> C.dot(C)
TriangularMatrix([[0, 0, 0, 1, 2, 3],
                  [0, 0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0, 1],
                  [0, 0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0, 0]], dtype=int8)
```

Elements 0 and 5, for instance, have three elements between them. Sums and differences of `C`
and its transpose, such as `C + C.T`, give other matrix types; the [[guides/Matrix Guide|Matrix
Guide]] describes them.

## Causal sets from an order

Not every causal set comes from a spacetime. `pc.causet(C)` builds one from a causal matrix: a
square PyCauset matrix, NumPy array or nested list of 0 and 1, with `C[i, j] = 1` when element
i precedes element j. Each row lists what follows its element: here 0 precedes 1, 2 and 3, and
1 precedes 2.

```pycon
>>> d = pc.causet([ [0, 1, 1, 1],
...                 [0, 0, 1, 0],
...                 [0, 0, 0, 0],
...                 [0, 0, 0, 0] ])
>>> d
<CausalSet n=4>
>>> d.C.sum()
4
```

The matrix must be

- **the whole order**: transitive, so `0 < 2` is listed as well as `0 < 1` and `1 < 2`. The
  constructor raises `ValueError` naming the first missing relation.
- **naturally labelled**: relations above the diagonal only, so $i \prec j$ implies
  $i < j$. Number your elements in an order compatible with the relations first (a
  topological order).

Ones on the diagonal (a reflexive $x \preceq x$) are dropped, with a warning that says so.

| option | effect |
|---|---|
| `validate=False` | skips the check that the matrix is an order, for a matrix you trust; results on a matrix that is not an order are not defined |

A set built from a matrix was not sprinkled, so:

- its repr names no spacetime, and its `seed` is `None`;
- it has no coordinates: `coordinates()` and
  [`plot_embedding`](../docs/functions/pycauset.plot_embedding.md) raise `ValueError`;
- [`pc.plot_hasse`](../docs/functions/pycauset.plot_hasse.md) draws its Hasse diagram in
  layers.

### Synthetic orders

[`pc.synthetic`](../docs/functions/pycauset.synthetic.md) makes the standard orders
without geometry, as test cases and null models:

| generator | the order |
|---|---|
| `pc.synthetic.chain(n)` | the total order $0 < 1 < \dots < n-1$ |
| `pc.synthetic.antichain(n)` | n elements, no relations |
| `pc.synthetic.transitive_percolation(p, n, seed=...)` | each pair $i < j$ related with probability p, then transitively closed |
| `pc.synthetic.product_order(dims)` | a grid, ordered coordinate-wise |
| `pc.synthetic.poset(relations)` | your own order from a list of `(i, j)` pairs, transitively closed for you |

```pycon
>>> pc.synthetic.chain(4).C
TriangularMatrix([[0, 1, 1, 1],
                  [0, 0, 1, 1],
                  [0, 0, 0, 1],
                  [0, 0, 0, 0]], dtype=bool)
>>> pc.synthetic.poset([(0, 1), (1, 2), (0, 3)]).C
TriangularMatrix([[0, 1, 1, 1],
                  [0, 0, 1, 0],
                  [0, 0, 0, 0],
                  [0, 0, 0, 0]], dtype=bool)
```

The second order has `0 < 2` as well, which the closure added. The generators build the order
as a dense array, so keep n in the thousands; `antichain` is the exception.

## What a causal set holds

A sprinkled set holds its causal matrix, its spacetime region and its seed. Everything else,
the coordinates and the links
([`c.links()`](../docs/classes/spacetime/pycauset.CausalSet.md#links)), is computed on
request. A set built from a matrix holds only the matrix.

`c.C` is the set's own matrix, not a copy. Changing it in place clears `c.seed`, because the
seed no longer reproduces the set.

To get the causal matrix as a NumPy array, use `np.asarray(c.C)`:

```pycon
>>> import numpy as np
>>> np.asarray(d.C)
array([[False,  True,  True,  True],
       [False, False,  True, False],
       [False, False, False, False],
       [False, False, False, False]])
```

## Saving and loading

[`c.save(path)`](../docs/classes/spacetime/pycauset.CausalSet.md#save-load) (or
[`pc.save(c, path)`](../docs/functions/pycauset.save.md)) writes one `.pycauset` file holding
the causal matrix, the spacetime and the seed.
[`pc.CausalSet.load(path)`](../docs/classes/spacetime/pycauset.CausalSet.md#save-load) (or
[`pc.load(path)`](../docs/functions/pycauset.load.md)) gives the same set back, with its seed,
its spacetime and its coordinates, without sprinkling again. Loading does not read the matrix
until an operation needs it.

<!-- The saved file goes to a temporary folder when this page is run as a test. -->
<!--
```python
import os
import tempfile

os.chdir(tempfile.mkdtemp())
```
-->

```pycon
>>> c4.save("diamond.pycauset")
>>> back = pc.load("diamond.pycauset")
>>> back
<CausalSet n=2000 spacetime=MinkowskiDiamond(dimension=4) seed=1>
>>> back.C.sum() == c4.C.sum()
True
```

| option of `pc.CausalSet.load` | effect |
|---|---|
| `verify=True` | checks the file against its checksum and raises `ValueError` if it is damaged |

The file format, and what else a file can carry, are in
[[guides/Saving and Loading Data|Saving and Loading Data]] and
[[guides/The PyCauset File Format|The PyCauset File Format]].

## Large causal sets

The causal matrix takes one bit per pair above the diagonal, about $n^2/16$ bytes: 62 KB for
1,000 elements, 625 MB for 100,000, and 62.5 GB for a million.

![Memory of a causal matrix by storage](../docs/assets/figures/causal_matrix_memory.png)

Above a size limit the matrix lives in a file on disk, and the same methods run on it. The
limit is set with
[`pc.set_memory_threshold`](../docs/functions/pycauset.set_memory_threshold.md):

| setting | default |
|---|---|
| memory threshold | 1 GiB, which is about n = 130,000 |

Lowering the threshold to 1 MB makes a small set take the file route:

```python
previous = pc.get_memory_threshold()
pc.set_memory_threshold(1024**2)
```

```pycon
>>> big = pc.causet(n=8000, spacetime=pc.spacetime.MinkowskiDiamond(4), seed=1)
>>> big
<CausalSet n=8000 spacetime=MinkowskiDiamond(dimension=4) seed=1>
>>> len(big.longest_chain())
18
```

<!-- The threshold goes back to its value for the rest of the test run. -->
<!--
```python
pc.set_memory_threshold(previous)
del big
```
-->

At a million elements each pass over the file reads it once; the timings are in
[Benchmarks](https://github.com/BrorH/pycauset/blob/main/BENCHMARKS.md). [[guides/Storage and Memory|Storage and Memory]] explains
the threshold, the backing directory and the memory reserve.

## See also

- [[guides/Analyzing a Causal Set|Analyzing a Causal Set]]: links, intervals, chains, layers, dimension
- [[guides/Pauli-Jordan|The Pauli-Jordan Matrix]]: the commutator of a scalar field and its spectrum
- [[guides/Visualization|Visualization]]: embedding, Hasse diagram and causal-matrix plots
- [[guides/howto/Progress and Ctrl-C|Progress and Ctrl-C]]: the progress line of long calls
- [[guides/Examples|Examples]]: worked studies end to end
- [[docs/classes/spacetime/pycauset.CausalSet.md|pycauset.CausalSet]]: every method and property
- [[docs/functions/pycauset.causet.md|pycauset.causet]] and [[docs/functions/pycauset.causal_matrix.md|pycauset.causal_matrix]]
- [[docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md|pycauset.spacetime.MinkowskiDiamond]]
- [[docs/functions/pycauset.synthetic.md|pycauset.synthetic]]
