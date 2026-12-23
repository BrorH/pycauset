# Analyzing a Causal Set

This guide shows how to ask questions of a causal set: what comes before and after an event, links,
chains, layers, dimension. Most questions have a method on
[`CausalSet`](../docs/classes/spacetime/pycauset.CausalSet.md). A few are easier as arithmetic
on the causal matrix `c.C`, which is shown where it comes up.
[[guides/Causal Sets|Causal Sets]] shows how to make a set. The first examples use a sprinkle
of six events, small enough to read whole:

```pycon
>>> import pycauset as pc
>>> small = pc.spacetime.MinkowskiDiamond(2).sprinkle(6, seed=247)
>>> small.C
TriangularMatrix([[0, 1, 1, 1, 1, 1],
                  [0, 0, 0, 0, 1, 1],
                  [0, 0, 0, 1, 1, 1],
                  [0, 0, 0, 0, 0, 1],
                  [0, 0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0, 0]], dtype=bool)
```

Row $i$ of the matrix has a 1 for each event that follows event $i$; column $j$ has a 1
for each event that precedes $j$.

## Past, future and intervals

The past of an event is the set of events that precede it, its future the set that follow
it. The (open) Alexandrov interval between $x$ and $y$ is the set of events in both the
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

The figure draws a past, a future, an interval, the links and a longest chain on a 2D
sprinkle of 120 events.

![Links, past and future, an interval and a longest chain of a 2D sprinkle](../docs/assets/figures/causet_anatomy.png)

The rest of this guide uses a 2D sprinkle of 500 events:

```pycon
>>> c = pc.spacetime.MinkowskiDiamond(2).sprinkle(500, seed=42)
>>> len(c.past(400)), len(c.future(10)), len(c.interval(10, 400))
(224, 407, 157)
```

## Relations and the relation fraction

`C.sum()` counts the ordered pairs, the relations. The relation fraction
([`relation_fraction`](../docs/classes/spacetime/pycauset.CausalSet.md#relation_fraction)) is
that number divided by the number of pairs, $n(n-1)/2$:

```pycon
>>> C = c.C
>>> C.sum()
62391
>>> round(c.relation_fraction(), 4)
0.5001
```

In a sprinkle the fraction says something about the spacetime: in a $d$-dimensional diamond
its expected value is 1/2 for $d = 2$ and 1/10 for $d = 4$, whatever the number of events. The
dimension estimate below rests on this.

The matrix also gives every size at once:

- column sums of `C` ([`pc.sum`](../docs/functions/pycauset.sum.md) with `axis=0`) are the
  sizes of the pasts,
- row sums (`axis=1`) are the sizes of the futures,
- entry $(i, j)$ of `C.dot(C)` ([`pc.dot`](../docs/functions/pycauset.dot.md); `C @ C` is the
  same product) is the size of the interval between $i$ and $j$.

```pycon
>>> pc.sum(C, axis=0)[400], pc.sum(C, axis=1)[10]
(224, 407)
>>> P = C.dot(C)
>>> P[10, 400]
157
```

## Links: the Hasse diagram

A link is a relation with no event between: $i \prec j$ and no $k$ with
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
2376
```

## Chains, antichains and layers

A chain is a set of events each before the next, an antichain a set of events none of which
comes before another.
[`longest_chain()`](../docs/classes/spacetime/pycauset.CausalSet.md#longest_chain) returns a
longest chain, in order.
[`layers()`](../docs/classes/spacetime/pycauset.CausalSet.md#layers) sorts the events into
layers: layer 0 holds the events with nothing before them, and an event is
in layer $k$ when the longest chain leading up to it has $k$ events before it. Each layer is an
antichain.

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

The number of layers is always the length of the longest chain. That length is the discrete
counterpart of the proper time between the bottom and top of the diamond. In a 2D region of
volume $V$ sprinkled at density $\rho$ it approaches $2\sqrt{\rho V}$, here $2\sqrt{n}$, as n
grows (Brightwell and Gregory, 1991):

```pycon
>>> len(c.longest_chain()), len(c.layers())
(40, 40)
```

At 500 events it is still below $2\sqrt{500} \approx 45$: the approach is slow.

## Interval abundances

How many ordered pairs have exactly $k$ events between them? These counts, $N_k$, are the
interval abundances. They differ clearly between dimensions, as the figure shows for 2D and 4D
sprinkles, and the Benincasa-Dowker action, the causal set version of the action of general relativity, is
a weighted sum of the first few.

![Interval abundances of 2D and 4D sprinkles](../docs/assets/figures/interval_abundance.png)

They come from `P = C.dot(C)`: `P == k` marks the pairs with $k$ events between them, and
`& C` keeps those that are ordered. $N_0$ is the number of links:

```pycon
>>> int(((P == 0) & C).sum()), int(((P == 1) & C).sum()), int(((P == 2) & C).sum())
(2376, 1911, 1676)
```

Powers of `C` count longer chains in the same way: `C.sum()` is the number of 2-event chains,
`P.sum()` of 3-event chains, `P.dot(C).sum()` of 4-event chains.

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
>>> [round(diamond(d).sprinkle(300, seed=42).myrheim_meyer_dimension(), 2) for d in (2, 3, 4)]
[2.08, 3.11, 4.0]
```

![Myrheim-Meyer estimates against n for 2D, 3D and 4D sprinkles](../docs/assets/figures/myrheim_meyer.png)

The statistical error shrinks like $1/\sqrt{n}$. When the fraction corresponds to no dimension
between `dmin` and `dmax`, 1 and 8 by default, as for an antichain, the method raises
`ValueError` instead of returning a bound (a chain's fraction is exactly that of dimension 1,
so a chain gives 1, to rounding: 1.0000000000000004). For an order that came from no spacetime, the
number only restates the fraction and is not a geometry.

## Checking that it is an order

A sprinkled set is always a valid order, and a matrix given to [`pc.causet`](../docs/functions/pycauset.causet.md) is checked when the
set is made. If you edit `c.C` in place, or built the set with `validate=False`,
[`c.validate()`](../docs/classes/spacetime/pycauset.CausalSet.md#validate) checks it again and
raises `ValueError` at the first problem:

```pycon
>>> unchecked = pc.causet([ [0, 1, 0], [0, 0, 1], [0, 0, 0] ], validate=False)
>>> unchecked.validate()
Traceback (most recent call last):
    ...
ValueError: CausalSet: causal matrix is not transitive ...
```

Here 0 comes before 1 and 1 before 2, but the matrix does not say that 0 comes before 2.

## See also

- [[guides/Causal Sets|Causal Sets]]: making the set, the causal matrix, storage
- [[guides/Pauli-Jordan|The Pauli-Jordan Matrix]]: the spectrum of a causal set
- [[guides/Visualization|Visualization]]: the Hasse diagram and the causal matrix as pictures
- [[guides/Examples|Examples]]: worked studies end to end
- [[docs/classes/spacetime/pycauset.CausalSet.md|pycauset.CausalSet]]: every method
- [[docs/functions/pycauset.sum.md|pycauset.sum]] and [[docs/functions/pycauset.dot.md|pycauset.dot]]
- [[docs/functions/pycauset.synthetic.md|pycauset.synthetic]]
