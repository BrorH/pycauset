# Analyzing a Causal Set

This guide shows how to ask questions of a causal set: what comes before and after an event, links,
chains, layers, dimension. Most questions have a method on
[`CausalSet`](../docs/classes/spacetime/pycauset.CausalSet.md). A few are easier as arithmetic
on the causal matrix `c.C`, which is shown where it comes up.
[[guides/Causal Sets|Causal Sets]] shows how to make a set. The first examples use a sprinkle
of six events, small enough to read whole:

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

The next examples use one 2D sprinkle of 500 events. The figure shows these methods and
those of the next sections on a sprinkle of 120 events.

![Links, past and future, an interval and a longest chain of a 2D sprinkle](../docs/assets/figures/causet_anatomy.png)

```pycon
>>> c = pc.causet(n=500, seed=42)
>>> len(c.past(400)), len(c.future(10)), len(c.interval(10, 400))
(224, 382, 140)
```

## Relations and the relation fraction

`C.sum()` counts the ordered pairs, the relations. The relation fraction
([`relation_fraction`](../docs/classes/spacetime/pycauset.CausalSet.md#relation_fraction)) is
that number divided by the number of pairs, $n(n-1)/2$:

```pycon
>>> C = c.C
>>> C.sum()
60317
>>> round(c.relation_fraction(), 4)
0.4835
```

In a sprinkle the fraction says something about the spacetime: in a $d$-dimensional diamond
it is about 1/2 for $d = 2$ and 1/10 for $d = 4$, whatever the number of events. The
dimension estimate below rests on this.

The matrix also gives every past, future and interval size at once. Column sums of `C`
([`pc.sum`](../docs/functions/pycauset.sum.md) with `axis=0`) are the sizes of the pasts, row
sums (`axis=1`) the sizes of the futures, and entry $(i, j)$ of `C.dot(C)`
([`pc.dot`](../docs/functions/pycauset.dot.md); `C @ C` is the same product) is the size of
the interval between $i$ and $j$:

```pycon
>>> pc.sum(C, axis=0)[400], pc.sum(C, axis=1)[10]
(224, 382)
>>> P = C.dot(C)
>>> P[10, 400]
140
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
2479
```

## Chains, antichains and layers

A chain is a set of events each before the next, an antichain a set of events none of which
comes before another.
[`longest_chain()`](../docs/classes/spacetime/pycauset.CausalSet.md#longest_chain) returns a
longest chain, in order.
[`layers()`](../docs/classes/spacetime/pycauset.CausalSet.md#layers) sorts the events by how
many steps lead up to them: layer 0 holds the events with nothing before them, and an event is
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
counterpart of the proper time between the bottom and top of the diamond; in two dimensions it
approaches $2\sqrt{n}$ as n grows:

```pycon
>>> len(c.longest_chain()), len(c.layers())
(36, 36)
```

At 500 events it is still well below $2\sqrt{500} \approx 45$: the approach is slow.

### Counting chains

Powers of `C` count chains: `C.sum()` is the number of 2-event chains (the relations),
`C.dot(C).sum()` the number of 3-event chains, and `C.dot(C).dot(C).sum()` the number of
4-event chains. Like the relation fraction, these counts depend on the dimension of a
sprinkle, and higher-order dimension estimates are built from them.

```pycon
>>> C.sum(), P.sum(), P.dot(C).sum()
(60317, 3114191, 88341036)
```

## Interval abundances

How many ordered pairs have exactly $k$ events between them? These counts, $N_k$, are the
interval abundances. They describe the order at small scales, differ clearly between
dimensions, and are what discrete actions for causal sets are built from. `P == k` marks the
pairs with $k$ events between them, and `& C` keeps the ordered ones (an unordered pair has
nothing between it either). $N_0$ is the number of links:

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
