# Analyzing a Causal Set

This guide shows how to ask questions of a causal set: relations, past and future, links,
chains, layers, dimension. Most questions have a method on
[`CausalSet`](../docs/classes/spacetime/pycauset.CausalSet.md). A few are easier as arithmetic
on the causal matrix `c.C`, which is shown where it comes up.
[[guides/Causal Sets|Causal Sets]] shows how to make a set. The first examples use a sprinkle
of six elements, small enough to read whole:

```pycon
>>> import pycauset as pc
>>> small = pc.causet(6, seed=5)
>>> small.C
TriangularMatrix([[0, 1, 1, 1, 1, 1],
                  [0, 0, 0, 0, 1, 1],
                  [0, 0, 0, 1, 1, 1],
                  [0, 0, 0, 0, 0, 1],
                  [0, 0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0, 0]], dtype=bool)
```

Row $i$ of the matrix has a 1 for each element that follows element $i$; column $j$ has a 1
for each element that precedes $j$.

## Past, future and intervals

The past of an element is the set of elements that precede it, its future the set that follow
it. The (open) Alexandrov interval between $x$ and $y$ is the set of elements in both the
future of $x$ and the past of $y$: the discrete version of the region between two events.
[`past` and `future`](../docs/classes/spacetime/pycauset.CausalSet.md#past-future) and
[`interval`](../docs/classes/spacetime/pycauset.CausalSet.md#interval) return them as sorted
NumPy arrays of indices:

```pycon
>>> small.past(3)
array([0, 2])
>>> small.future(0)
array([1, 2, 3, 4, 5])
>>> small.interval(0, 5)
array([1, 2, 3])
```

The next examples use one 2D sprinkle of 500 elements. The figure shows these methods and
those of the next sections on a sprinkle of 120 elements.

![Links, past and future, an interval and a longest chain of a 2D sprinkle](../docs/assets/figures/causet_anatomy.png)

```pycon
>>> c = pc.causet(n=500, seed=42)
>>> len(c.past(400)), len(c.future(10)), len(c.interval(10, 400))
(224, 382, 140)
```

## Relations and the relation fraction

Count the `True` entries of the causal matrix with `C.sum()` to get the number of relations.
The relation fraction
([`relation_fraction`](../docs/classes/spacetime/pycauset.CausalSet.md#relation_fraction)) is
that number over the $\binom{n}{2}$ pairs:

```pycon
>>> C = c.C
>>> C.sum()
60317
>>> round(c.relation_fraction(), 4)
0.4835
```

A chain has fraction 1, an antichain 0. A sprinkle into the $d$-dimensional diamond has an
expected fraction that depends only on $d$: 1/2 in 2D, 1/10 in 4D. The dimension estimator
below inverts that.

For the sizes of every past and future at once, sum the columns or rows of `C` with
[`pc.sum`](../docs/functions/pycauset.sum.md) (`axis=0` sums down each column, `axis=1` along
each row). For the size of every interval at once, take the product `C.dot(C)`
([`pc.dot`](../docs/functions/pycauset.dot.md); `C @ C` is the same product): entry
$(i, j)$ is the number of elements strictly between $i$ and $j$.

```pycon
>>> pc.sum(C, axis=0)[400], pc.sum(C, axis=1)[10]
(224, 382)
>>> P = C.dot(C)
>>> P[10, 400]
140
```

## Links: the Hasse diagram

A link is a relation with no element between: $i \prec j$ and no $k$ with
$i \prec k \prec j$. Links are the edges of the Hasse diagram
([`pc.plot_hasse`](../docs/functions/pycauset.plot_hasse.md)).
[`links()`](../docs/classes/spacetime/pycauset.CausalSet.md#links) returns them as a matrix
like `C`. In the small set, 0 precedes 4 but not directly, since 1 or 2 lies between, so
`(0, 4)` is not a link, while `(0, 1)` is, and its interval is empty:

```pycon
>>> small.links()
TriangularMatrix([[0, 1, 1, 0, 0, 0],
                  [0, 0, 0, 0, 1, 1],
                  [0, 0, 0, 1, 1, 0],
                  [0, 0, 0, 0, 0, 1],
                  [0, 0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0, 0]], dtype=bool)
>>> len(small.interval(0, 1))
0
>>> c.links().sum()
2479
```

## Chains, antichains and layers

A chain is a set of mutually related elements, an antichain a set of mutually unrelated ones.
[`longest_chain()`](../docs/classes/spacetime/pycauset.CausalSet.md#longest_chain) returns one
longest chain, as indices in order; if several chains are longest, the same one is returned
every time.
[`layers()`](../docs/classes/spacetime/pycauset.CausalSet.md#layers) sorts the elements by
height: layer $k$ holds the elements whose longest chain ending there has $k + 1$ elements, so
layer 0 holds the minimal elements and each layer is an antichain.

```pycon
>>> small.longest_chain()
array([0, 2, 3, 5])
>>> small.layers()
[array([0]), array([1, 2]), array([3, 4]), array([5])]
```

[`is_chain` and `is_antichain`](../docs/classes/spacetime/pycauset.CausalSet.md#is_chain-is_antichain)
check any list of indices:

```pycon
>>> small.is_chain([0, 2, 5]), small.is_antichain([1, 2])
(True, True)
```

The number of layers is always the length of the longest chain. In the 2D diamond the longest
chain grows like $2\sqrt{n}$ for large n:

```pycon
>>> len(c.longest_chain()), len(c.layers())
(36, 36)
```

For 500 elements $2\sqrt{500} \approx 44.7$, so the 36 found here is below the large-n value.

### Counting chains

Powers of `C` count chains: `C.sum()` is the number of 2-element chains (the relations),
`C.dot(C).sum()` the number of 3-element chains, and `C.dot(C).dot(C).sum()` the number of
4-element chains.

```pycon
>>> C.sum(), P.sum(), P.dot(C).sum()
(60317, 3114191, 88341036)
```

## Interval abundances

How many intervals hold exactly $k$ elements? These counts, $N_k$, are the interval
abundances. `P == k` marks the pairs with exactly $k$ elements between them, and `& C` keeps
only the related pairs (an unrelated pair has none between it as well). $N_0$ is the number of
links:

```pycon
>>> int(((P == 0) & C).sum()), int(((P == 1) & C).sum()), int(((P == 2) & C).sum())
(2479, 1946, 1687)
```

The figure plots $N_k$ against $k$ for 2D and 4D sprinkles.

![Interval abundances of 2D and 4D sprinkles](../docs/assets/figures/interval_abundance.png)

## Estimating the dimension

The Myrheim-Meyer estimator
([`myrheim_meyer_dimension`](../docs/classes/spacetime/pycauset.CausalSet.md#myrheim_meyer_dimension))
reads the dimension of the spacetime a set was sprinkled into from the relation fraction
alone. In $d$-dimensional Minkowski space the expected fraction of related pairs in a diamond
is

$$f(d) = \frac{\Gamma(d+1)\,\Gamma(d/2)}{2\,\Gamma(3d/2)},$$

so $f(2) = 1/2$ and $f(4) = 1/10$. The estimate is the $d$ for which $f(d)$ equals the measured
fraction:

```pycon
>>> diamond = pc.spacetime.MinkowskiDiamond
>>> [round(pc.causet(n=300, spacetime=diamond(d), seed=42).myrheim_meyer_dimension(), 2) for d in (2, 3, 4)]
[2.1, 3.05, 3.97]
```

| option | effect |
|---|---|
| `dmin`, `dmax` | the range searched for $d$ (1 and 8 by default) |

![Myrheim-Meyer estimates against n for 2D, 3D and 4D sprinkles](../docs/assets/figures/myrheim_meyer.png)

The statistical error shrinks like $1/\sqrt{n}$. When the fraction corresponds to no dimension
between `dmin` and `dmax` (for example an antichain, or a chain), the method raises
`ValueError` instead of returning a bound. For an order that came from no spacetime, the
number only restates the fraction and is not a geometry.

## Checking that it is an order

[`c.validate()`](../docs/classes/spacetime/pycauset.CausalSet.md#validate) raises
`ValueError` if `c.C` is not a strict partial order, and returns nothing otherwise. A sprinkle
is an order by construction, and a matrix passed to `pc.causet` is checked when the set is
made, so `validate()` is for an order you have edited, or built with `validate=False`:

```pycon
>>> unchecked = pc.causet([ [0, 1, 0], [0, 0, 1], [0, 0, 0] ], validate=False)
>>> unchecked.validate()
Traceback (most recent call last):
    ...
ValueError: CausalSet: causal matrix is not transitive ...
```

For the speed of these calls on large sets, see the
[[guides/Performance Guide|Performance Guide]].

## See also

- [[guides/Causal Sets|Causal Sets]]: making the set, the causal matrix, storage
- [[guides/Pauli-Jordan|The Pauli-Jordan Matrix]]: the spectrum of a causal set
- [[guides/Visualization|Visualization]]: the Hasse diagram and the causal matrix as pictures
- [[guides/Examples|Examples]]: worked studies end to end
- [[docs/classes/spacetime/pycauset.CausalSet.md|pycauset.CausalSet]]: every method
- [[docs/functions/pycauset.sum.md|pycauset.sum]] and [[docs/functions/pycauset.dot.md|pycauset.dot]]
- [[docs/functions/pycauset.synthetic.md|pycauset.synthetic]]
