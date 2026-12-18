# Compute intervals, chains and layers

**Task:** the order-theoretic quantities of a causal set: an element's past and future, the
interval (causal diamond) between two elements, a longest chain, and the layering by rank.

## A small set to look at

Six elements sprinkled into the 2D diamond are few enough to check every answer by eye. Element
`i` precedes element `j` when `C[i, j]` is 1:

```pycon
>>> import pycauset as pc
>>> s = pc.spacetime.MinkowskiDiamond(2).sprinkle(6, seed=5617)
>>> s.C
TriangularMatrix([[0, 0, 1, 0, 1, 1],
                  [0, 0, 0, 0, 1, 1],
                  [0, 0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0, 1],
                  [0, 0, 0, 0, 0, 0]], dtype=bool)
```

## Past, future and intervals

[`past`](../../docs/classes/spacetime/pycauset.CausalSet.md#past-future) and
[`future`](../../docs/classes/spacetime/pycauset.CausalSet.md#past-future) return the elements
before and after one element, a column and a row of `C`.
[`interval`](../../docs/classes/spacetime/pycauset.CausalSet.md#interval) returns the elements
strictly between two:

```pycon
>>> s.past(4)
array([0, 1])
>>> s.future(0)
array([2, 4, 5])
>>> s.interval(0, 5)
array([4])
```

They are NumPy arrays of indices.

## An interval is a causal set

On a larger set, the interval between the first and the last element holds almost all of it.
Its size is also an entry of [`C.dot(C)`](../../docs/functions/pycauset.dot.md), which counts
the elements between each pair (`C @ C` is the same product):

```pycon
>>> c = pc.spacetime.MinkowskiDiamond(2).sprinkle(1000, seed=7)
>>> I = c.interval(0, 999)
>>> len(I)
936
>>> c.C.dot(c.C)[0, 999]
936
```

An interval is a causal set of its own. [`pc.causet`](../../docs/functions/pycauset.causet.md)
builds a set from a causal matrix. The
matrix must be numbered by time, that is strictly upper triangular, and `I` is sorted, so
indexing `C` with it keeps that. First the sub-matrix of the interval:

```pycon
>>> M = c.C[I][:, I]
>>> M.shape
(936, 936)
```

Then the set built from it. The interval of a sprinkle into the 2D diamond is again a 2D
diamond, so the estimated dimension should be near 2:

```pycon
>>> sub = pc.causet(M)
>>> sub
<CausalSet n=936>
>>> round(sub.myrheim_meyer_dimension(), 2)
2.0
```

## Chains

[`longest_chain`](../../docs/classes/spacetime/pycauset.CausalSet.md#longest_chain) returns a
longest chain of related elements, and
[`is_chain`](../../docs/classes/spacetime/pycauset.CausalSet.md#is_chain-is_antichain) checks
one:

```pycon
>>> s.longest_chain()
array([0, 4, 5])
>>> chain = c.longest_chain()
>>> len(chain)
57
>>> c.is_chain(chain)
True
```

The length of a longest chain is the height of the order.

## Layers

[`layers()`](../../docs/classes/spacetime/pycauset.CausalSet.md#layers) groups the elements by
rank, the levels of longest past chain: layer `k` holds the elements whose longest chain
from the past ends at them with `k + 1` elements. The first layer is the minimal elements:

```pycon
>>> s.layers()
[array([0, 1, 3]), array([2, 4]), array([5])]
```

Each layer is an antichain, and there are as many layers as the height of the order:

```pycon
>>> layers = c.layers()
>>> len(layers)
57
>>> c.is_antichain(layers[0])
True
```

All of these work unchanged on a set whose matrix is in a file ([[guides/howto/Bigger than RAM|Work with a matrix bigger than RAM]]).

## See also

- [[docs/classes/spacetime/pycauset.CausalSet.md|pycauset.CausalSet]] (`past`, `future`,
  `interval`, `longest_chain`, `layers`, `is_chain`, `is_antichain`)
- [[guides/howto/Sprinkle a Causal Set|Sprinkle a causal set and count its relations]]
- [[guides/Analyzing a Causal Set|Analyzing a Causal Set]]
- [[guides/Visualization|Visualization]] (the Hasse diagram drawn by layers)
