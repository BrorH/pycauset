# Causal Sets

A causal set is a finite collection of events in which some pairs are ordered: event x comes
before event y when x could influence y. Causal set theory uses such sets as a discrete model of spacetime, and PyCauset makes them, stores them and computes with them. This guide
shows how to make one, either by scattering events through a region of spacetime or from an
order you write down, and how to save it.
[[guides/Analyzing a Causal Set|Analyzing a Causal Set]] goes on to the questions you ask of
one.

[`pc.causet`](../docs/functions/pycauset.causet.md) makes a causal set. Given a number of
events, it scatters them at random through a region of spacetime, which is called sprinkling,
and orders each pair by whether a signal could travel from one to the other:

```pycon
>>> import pycauset as pc
>>> c = pc.causet(n=1000, seed=42)
>>> c
<CausalSet n=1000 spacetime=MinkowskiDiamond(dimension=2) seed=42>
>>> round(c.relation_fraction(), 2)
0.49
```

About half of all pairs of events are ordered
([`relation_fraction`](../docs/classes/spacetime/pycauset.CausalSet.md#relation_fraction)),
as expected for a sprinkle into two dimensions
([[guides/Analyzing a Causal Set|Analyzing a Causal Set]] shows how the fraction reveals the
dimension).

## Sprinkling into Minkowski space

Two sprinkled events are ordered when a signal no faster than light could travel from the
earlier to the later. By default the region is a square of flat spacetime standing on one corner, with time running
upwards from $t = 0$ at the bottom corner to $t = 1$ at the top: one dimension of time and one
of space. Its diagonals have length 1, so its area is 1/2. Physicists call this region a causal diamond.

That is the default. For another dimension, pass a
[`MinkowskiDiamond`](../docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md) of
that dimension, 2 or more:

```pycon
>>> st = pc.spacetime.MinkowskiDiamond(4)
>>> c4 = pc.causet(n=2000, spacetime=st, seed=1)
>>> c4
<CausalSet n=2000 spacetime=MinkowskiDiamond(dimension=4) seed=1>
```

### Fixed n or fixed density

Give `n` for exactly n events, or a `density` for a random number of them, on average the
density times the region's volume. This second kind, Poisson sprinkling, is the one causal set theory usually uses.

```pycon
>>> pc.causet(n=500, seed=3).n
500
>>> pc.causet(density=1000.0, seed=3).n
463
```

The region's volume is 1/2, so the second call gives about 500 events, here 463.

### Seeds

The same seed gives the same set. A seed is an integer or a string, and `c.seed` holds it,
even when you gave none and one was picked at random, so any set you made can be made again
(`.C` is the set's causal matrix, explained below):

```pycon
>>> a = pc.causet(n=300, seed="run A")
>>> b = pc.causet(n=300, seed=a.seed)
>>> pc.sum(a.C != b.C)
0
```

### Coordinates

[`c.coordinates()`](../docs/classes/spacetime/pycauset.CausalSet.md#coordinates) gives the
positions of the events as an (n, d) array, time first, one row per event. Events are
numbered in time order, so row 0 is the earliest. Pass a list of event numbers for some of
them:

```pycon
>>> c4.coordinates([0, 1]).round(3)
array([[ 0.069,  0.062,  0.003,  0.002],
       [ 0.089, -0.024,  0.022,  0.019]])
```

Use them to plot the set in its spacetime ([[guides/Visualization|Visualization]]), or to compare a count from the order with the value the positions predict, as
[[guides/Examples|Examples]] does for the volume of a region. A saved and reloaded set has them
too.

`c.coordinates()` with no list is live: it always shows the set's current points, and writing
to it moves them, with the order following the new positions (`X = c.coordinates()`, then
`X[5, 1] = 0.0`). The set loses its seed, and a point moved past another in time changes
index, with `c.labels` saying which element is where. The details are under [Editing](../docs/classes/spacetime/pycauset.CausalSet.md#editing).

## The causal matrix

The order of a set of n events is an n x n matrix of zeros and ones, its causal matrix:
`C[i, j]` is 1 when event `i` comes before event `j`. `c.C` is that matrix. Here it is for six
events:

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
>>> C.sum()
11
```

Event 0 comes before every other event, and 11 of the 15 pairs are ordered. Since events are
numbered in time order, every 1 sits above the diagonal, and PyCauset stores only that
triangle, one bit per pair: the matrix is a
[`TriangularMatrix`](../docs/classes/matrix/pycauset.TriangularMatrix.md) of `bool`.

Matrix products answer questions about the order. Entry `(i, j)` of `C.dot(C)` counts the
events that lie between `i` and `j`, after `i` and before `j`:

```pycon
>>> C.dot(C)
TriangularMatrix([[0, 0, 0, 1, 2, 3],
                  [0, 0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0, 1],
                  [0, 0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0, 0]], dtype=int8)
```

Events 0 and 5 have three events between them: 1, 2 and 3. The counts are stored in the smallest integer type that can hold any count for a set of this
size, so a larger set gets a wider type. A pair
that is ordered with nothing in between is a link, the direct step from one event to the next.
[[guides/Analyzing a Causal Set|Analyzing a Causal Set]] builds on these counts.

## Causal sets from an order

A causal set need not come from spacetime. To study an order of your own, give
[`pc.causet`](../docs/functions/pycauset.causet.md) its causal matrix, as a list, a NumPy array
or a PyCauset matrix. Row `i` has a 1 for each event that comes after event `i`: here event 0
comes before 1, 2 and 3, and event 1 before 2.

```pycon
>>> d = pc.causet([ [0, 1, 1, 1],
...                 [0, 0, 1, 0],
...                 [0, 0, 0, 0],
...                 [0, 0, 0, 0] ])
>>> d
<CausalSet n=4>
```

Two rules, both checked:

- **Write the whole order.** If 0 comes before 1 and 1 before 2, then 0 comes before 2, and the
  matrix must say so. A missing entry raises `ValueError`, naming it.
- **Number the events so that earlier events come first**, which puts every 1 above the
  diagonal. Renumber
  your events before building the matrix if they are not in such an order.

The checks take time on a large matrix; `validate=False` skips them for a matrix you know is
right.

Such a set has no spacetime, seed or coordinates, so `d.coordinates()` raises `ValueError`.
Everything that depends only on the order works the same.

### Writing the relations as text

For a small set you have in mind, writing a matrix is a chore. Instead, give
[`pc.causet`](../docs/functions/pycauset.causet.md) the relations as a string, a *poset
string*:

```pycon
>>> p = pc.causet("a < b, b < c, a < d")
>>> p
<CausalSet n=4>
>>> p.labels.tolist()
['a', 'b', 'c', 'd']
>>> p.C
TriangularMatrix([[0, 1, 1, 1],
                  [0, 0, 1, 0],
                  [0, 0, 0, 0],
                  [0, 0, 0, 0]], dtype=bool)
```

The rules:

1. **Spaces** are ignored.
2. **Commas** separate claims.
3. A **claim** is `A x B`. `A` and `B` name elements: any text without a comma or a relation
   symbol, and a name means the same element everywhere in the string. `x` is one of `<`,
   `>` or `=`.
4. A claim can be a **chain**, `A < B < C ...`: each pair of neighbours is a relation, here
   `A < B` and `B < C`.
5. **Elements are numbered** in the order their names first appear. If every name is an
   integer, the integers are the indices themselves, counted from 0: `"1 < 3"` has four
   elements, and 0 and 2 have no relations.
6. **`A = B`** makes them one element, named by the one that appears first (or by the lower
   number).
7. **Checking the relations is your job**, with two exceptions: the relations that follow are
   added for you (`a < b, b < c` gives `a < c` as well), and a cycle such as `a < b, b < a`
   (or `a < a`) raises `ValueError`, naming it.
8. **The relation is strict.** PyCauset uses `x < y` everywhere, so the causal matrix has
   zeros on its diagonal. If you write `<=` or `>=` (or `≤`, `≥`), they are read as `<` and
   `>`, and a `PyCausetWarning` reminds you that the module uses the strict relation.

The set is numbered so that earlier elements come first (keeping the order the names appear in
where the relations allow it), and `p.labels[k]` is the name of the element at index `k`:

```pycon
>>> q = pc.causet("top > middle > bottom, side = middle")
>>> q.labels.tolist()
['bottom', 'middle', 'top']
>>> r = pc.causet("2 < 0, 0 < 1")
>>> r.labels.tolist()
[2, 0, 1]
```

An element with no relations is written `x = x`: `pc.causet("a < b, c = c")` has three
elements. The string is read into a dense array, so keep it to a few thousand elements.

### Synthetic orders

[`pc.synthetic`](../docs/functions/pycauset.synthetic.md) makes standard orders that come
from no spacetime, useful to test an idea on a case whose answer you know, or to compare a
sprinkled set against an order with no geometry:

| generator | the order |
|---|---|
| [`pc.synthetic.chain(n)`](../docs/functions/pycauset.synthetic.md) | the total order $0 < 1 < \dots < n-1$ |
| [`pc.synthetic.antichain(n)`](../docs/functions/pycauset.synthetic.md) | n events, none ordered |
| [`pc.synthetic.transitive_percolation(p, n, seed=...)`](../docs/functions/pycauset.synthetic.md) | each pair $i < j$ ordered with probability p, plus every relation that follows from those |
| [`pc.synthetic.product_order(dims)`](../docs/functions/pycauset.synthetic.md) | a grid, ordered coordinate-wise |
| [`pc.synthetic.poset(relations)`](../docs/functions/pycauset.synthetic.md) | your own order from a list of `(i, j)` pairs, with the relations that follow added for you |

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

`poset` added `0 < 2`, which follows from `0 < 1` and `1 < 2`. Transitive percolation, the
simplest of the classical sequential growth models, takes a probability and a seed:

```pycon
>>> pc.synthetic.transitive_percolation(0.1, 200, seed=1)
<CausalSet n=200 seed=1>
```

The generators work on a dense array, so keep n in the thousands (`antichain` excepted).

## The causal matrix as a NumPy array

`np.asarray(c.C)` gives the causal matrix as a NumPy array of booleans:

```pycon
>>> import numpy as np
>>> np.asarray(d.C)
array([[False,  True,  True,  True],
       [False, False,  True, False],
       [False, False, False, False],
       [False, False, False, False]])
```

`c.C` is the set's own matrix, not a copy. If you change it in place, `c.seed` becomes `None`,
since the seed would no longer make this set.

## Saving and loading

[`c.save(path)`](../docs/classes/spacetime/pycauset.CausalSet.md#save-load) (or
[`pc.save(c, path)`](../docs/functions/pycauset.save.md)) writes the set to one `.pycauset`
file, and [`pc.load(path)`](../docs/functions/pycauset.load.md) gives it back, with its
spacetime, its seed and so its coordinates:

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
>>> pc.load("diamond.pycauset")
<CausalSet n=2000 spacetime=MinkowskiDiamond(dimension=4) seed=1>
```

Loading is quick even for a huge set, because the matrix is read from the file as it is used.
[[guides/Saving and Loading Data|Saving and Loading Data]] covers the other formats.

## Large causal sets

The causal matrix stores one bit for each of the $n(n-1)/2$ pairs, about $n^2/16$ bytes: 62 KB
for 1,000 events, 625 MB for 100,000 and 62.5 GB for a million.

![Memory of a causal matrix by storage](../docs/assets/figures/causal_matrix_memory.png)

A causal matrix larger than a memory limit (1 GiB, about 130,000 events, unless you change it)
is kept in a file on disk, and every method works on it as before, only slower.
[[guides/Storage and Memory|Storage and Memory]] explains the limit and where the files go.

## See also

- [[guides/Analyzing a Causal Set|Analyzing a Causal Set]]: links, intervals, chains, layers, dimension
- [[guides/Pauli-Jordan|The Pauli-Jordan Matrix]]: the commutator of a scalar field and its spectrum
- [[guides/Visualization|Visualization]]: embedding, Hasse diagram and causal-matrix plots
- [[guides/Examples|Examples]]: worked studies end to end
- [[docs/classes/spacetime/pycauset.CausalSet.md|pycauset.CausalSet]]: every method and property
- [[docs/functions/pycauset.causet.md|pycauset.causet]] and [[docs/functions/pycauset.causal_matrix.md|pycauset.causal_matrix]]
- [[docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md|pycauset.spacetime.MinkowskiDiamond]]
- [[docs/functions/pycauset.synthetic.md|pycauset.synthetic]]
