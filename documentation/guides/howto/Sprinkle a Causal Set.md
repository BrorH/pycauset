# Sprinkle a causal set and count its relations

**Task:** place points at random in a region of Minkowski spacetime, read off their causal order,
and count relations, links and chains, up to the Myrheim-Meyer estimate of the dimension.

## Sprinkle

The `sprinkle` method of a region of
[`pc.spacetime`](../../docs/classes/spacetime/pycauset.spacetime.md) places `n` points at random
in it and orders them by causality. Here the region is a four-dimensional
[`MinkowskiDiamond`](../../docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md).

```pycon
>>> import pycauset as pc
>>> c = pc.spacetime.MinkowskiDiamond(4).sprinkle(2000, seed=42)
>>> c
<CausalSet n=2000 points in MinkowskiDiamond(dimension=4) seed=42>
```

The seed makes the set reproducible: the same region, `n` and `seed` give the same set
again. Leave `seed` out and a random one is drawn and kept in
[`c.seed`](../../docs/classes/spacetime/pycauset.CausalSet.md#seed). The number of points is
[`c.n`](../../docs/classes/spacetime/pycauset.CausalSet.md#properties) and their
[`c.density`](../../docs/classes/spacetime/pycauset.CausalSet.md#properties) is `n` divided by
the volume of the diamond:

```pycon
>>> c.n
2000
>>> c.density
15278.87...
```

Giving `n` fixes the number of points. Giving `density=` instead draws the number from a
Poisson distribution whose mean is the density times the volume. The two-dimensional diamond has
volume 1/2, so a density of 500 gives about 250 points:

```pycon
>>> d = pc.spacetime.MinkowskiDiamond(2).sprinkle(density=500.0, seed=1)
>>> d.n
250
```

Another seed gives another count near 250.

The same region, `n` and seed give the same points on every platform. One seed with different
`n` gives independent sprinkles, not one set grown point by point, so a fixed seed is fine for a
finite-size scaling study. A saved set records the version of the sampler that drew its points,
so a later PyCauset that samples differently loads the points without claiming the seed makes
them again.

## The causal matrix

The causal matrix [`c.C`](../../docs/classes/spacetime/pycauset.CausalSet.md#properties)
(see also [`pc.causal_matrix`](../../docs/functions/pycauset.causal_matrix.md)) has a 1 at
`(i, j)` when element `i` precedes element `j`. Elements are numbered by time, so the matrix is
strictly upper triangular. Its entries are `bool`, stored one bit each. On a set of five:

```pycon
>>> c5 = pc.spacetime.MinkowskiDiamond(2).sprinkle(5, seed=3)
>>> c5.C
TriangularMatrix([[0, 0, 1, 1, 1],
                  [0, 0, 1, 0, 1],
                  [0, 0, 0, 0, 1],
                  [0, 0, 0, 0, 1],
                  [0, 0, 0, 0, 0]], dtype=bool)
```

The row sums, taken with [`sum`](../../docs/functions/pycauset.sum.md), count each element's
future, and the column sums its past:

```pycon
>>> c5.C.sum(axis=1)
DenseVector([3, 2, 1, 1, 0], dtype=int64)
>>> c5.C.sum(axis=0)
DenseVector([0, 0, 2, 1, 4], dtype=int64)
```

## Count

The number of relations is the sum of the causal matrix. The
[`relation_fraction`](../../docs/classes/spacetime/pycauset.CausalSet.md#relation_fraction) is
that number over the `n(n-1)/2` pairs, and the
[`myrheim_meyer_dimension`](../../docs/classes/spacetime/pycauset.CausalSet.md#myrheim_meyer_dimension)
turns it into a dimension:

```pycon
>>> C = c.C
>>> C.sum()
203260
>>> round(c.relation_fraction(), 4)
0.1017
>>> round(c.myrheim_meyer_dimension(), 2)
3.98
```

The estimate inverts the expected relation fraction of a sprinkle into a d-dimensional diamond,

$$f(d) = \frac{\Gamma(d+1)\,\Gamma(d/2)}{2\,\Gamma(3d/2)},$$

so a set sprinkled into four dimensions gives a dimension near 4.

[`c.links()`](../../docs/classes/spacetime/pycauset.CausalSet.md#links) gives the links, the
ordered pairs with nothing in between, as a bool matrix like `C`:

```pycon
>>> c.links().sum()
54795
```

## Count chains

The product of the causal matrix with itself counts chains of three elements: entry `(i, j)` of
[`C.dot(C)`](../../docs/functions/pycauset.dot.md) is the number of elements between `i` and
`j` (`C @ C` is the same product), so the sum of the product counts all chains of three
elements:

```pycon
>>> C.dot(C).sum()
3918229
```

## See also

- [[docs/classes/spacetime/pycauset.spacetime.md|pycauset.spacetime]],
  [[docs/classes/spacetime/pycauset.CausalSet.md|pycauset.CausalSet]],
  [[docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md|MinkowskiDiamond]]
- [[docs/functions/pycauset.causal_matrix.md|pycauset.causal_matrix]],
  [[docs/functions/pycauset.sum.md|pycauset.sum]]
- [[guides/howto/Intervals Chains and Layers|Compute intervals, chains and layers]]
- [[guides/Causal Sets|Causal Sets]]
- [[guides/Analyzing a Causal Set|Analyzing a Causal Set]]
