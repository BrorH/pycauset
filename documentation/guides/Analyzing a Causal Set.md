# Analyzing a Causal Set

The order is the data. Everything a causal set says about the spacetime it approximates
(dimension, volume, proper time, curvature) has to be read off its relations, and this guide is
the toolkit for doing that: the order methods of
[[docs/classes/spacetime/pycauset.CausalSet.md|CausalSet]], and the matrix algebra on the causal
matrix `C` that counts what they do not.

Every method runs in the engine on the bits of `C`, in RAM or in a file. The examples use one
2D sprinkle of 500 elements:

```python
import numpy as np
import pycauset as pc

c = pc.causet(n=500, seed=42)
C = c.C                      # strictly upper triangular, bool, one bit per pair
```

## Check that it is an order

```python
c.validate()                 # returns None, or raises ValueError naming the violation
```

`validate()` checks the three axioms of a strict partial order: no element precedes itself
(zero diagonal), never both $i \prec j$ and $j \prec i$, and transitivity (every length-2 path
$i \prec k \prec j$ has the direct relation $i \prec j$). The last one is a bit-matrix product,
$O(n^3/64)$ word operations. A sprinkle is an order by construction and a matrix you pass to
`pc.causet` is checked when the set is made, so `validate()` is for an order you have edited
or built with `validate=False`.

## Relations and the relation fraction

The number of relations is the number of set bits in `C`, and the relation fraction is that
number over the $\binom{n}{2}$ pairs:

```python
R = int(pc.sum(C))                       # 60317 relations (a popcount over the bits)
print(R, round(c.relation_fraction(), 4))   # 60317 0.4835
```

A chain has fraction 1, an antichain 0. A sprinkle into the $d$-dimensional diamond has an
expected fraction that depends only on $d$ (1/2 in 2D, 1/10 in 4D), which is what the
dimension estimator below inverts. A set of fewer than two elements has no pairs and returns
`nan`.

## Past, future and intervals

The past of $x$ is column $x$ of `C`, its future row $x$; the (open) Alexandrov interval
$I(x, y)$ is the set of elements in both the future of $x$ and the past of $y$, the discrete
version of the region between two events.

```python
x, y = 10, 400
past = c.past(y)              # indices i with i < y in the order
future = c.future(x)          # indices j with x < j
inside = c.interval(x, y)     # future(x) intersected with past(y)
print(len(past), len(future), len(inside))   # 224 382 140
```

Each returns a sorted NumPy array of indices, in $O(n)$ time. For the sizes of every past and
future at once, sum the columns or rows of `C`; for the size of every interval at once,
square it:

```python
future_sizes = pc.sum(C, axis=1)    # a DenseVector: |future(i)| for every i
past_sizes = pc.sum(C, axis=0)      # |past(j)| for every j
P = C @ C                           # P[i, j] = |I(i, j)|, the elements strictly between
print(int(future_sizes[x]), int(P[x, y]))   # 382 140
```

`C @ C` is a `TriangularMatrix` of small integers (int8, int16 or int32, by n), computed from
the packed bits. It is a lazy recipe: its entries are computed when something reads them.

## Links: the Hasse diagram

A link is a relation with nothing in between: $i \prec j$ and no $k$ with $i \prec k \prec j$.
The links are the transitive reduction of the order, the lines of its Hasse diagram, and in a
sprinkle they are the nearest neighbours along light rays.

```python
L = c.links()                        # a bool TriangularMatrix, like C
print(int(pc.sum(L)))                # 2479 links among 60317 relations
same = (P == 0) & C                  # the definition, as matrix algebra
print(bool((same != L).any()))       # False
```

`links()` is a dedicated bit kernel, far cheaper than the expression on the line below it (and
it raises `ValueError` on an order that is not transitive, where the result would be wrong).
`c.L` is the same matrix as a property; it is recomputed on each access, so keep it in a
variable.

## Chains, antichains and layers

A chain is a set of mutually related elements, an antichain a set of mutually unrelated ones.
The longest chain between two events is the discrete proper time between them; the height of
the whole set is its longest chain.

```python
chain = c.longest_chain()            # one longest chain, as indices in order
layers = c.layers()                  # layers[k]: elements whose longest chain ending there has k + 1 elements
print(len(chain), len(layers))       # 36 36
print(c.is_chain(list(chain)), c.is_antichain(list(layers[0])))   # True True
```

The layers partition the set: layer 0 holds the minimal elements, and each layer is an
antichain. The number of layers is always the length of the longest chain. In the 2D diamond
the longest chain grows like $2\sqrt{n}$ (a result of Ulam's problem on increasing
subsequences): 36 here against $2\sqrt{500} \approx 44.7$ at this small n, and 444 against 447
at n = 50,000 (seed 1).

`is_chain` and `is_antichain` check any list of indices. `longest_chain` breaks ties
deterministically (the smallest index of the highest rank, then the smallest predecessor one
rank down).

### Counting chains

Sums of powers of `C` count chains: `sum(C)` is the number of 2-element chains (relations),
`sum(C @ C)` the number of 3-element chains, `sum(C @ C @ C)` of 4-element chains. These counts
are the inputs of the Myrheim-Meyer family of dimension estimators and of the causal-set
action.

```python
print(int(pc.sum(C)), int(pc.sum(P)), int(pc.sum(C @ C @ C)))   # 60317 3114191 88341036
```

## Interval abundances

How many intervals hold exactly $k$ elements? These counts $N_k$ (the interval abundances)
separate manifold-like causal sets from the overwhelming majority of orders that are not, and
they enter the Benincasa-Dowker action. Each one is a comparison and a mask on `C @ C`:

```python
N = [int(pc.sum((P == k) & C)) for k in range(6)]
print(N)                       # [2479, 1946, 1687, 1512, 1341, 1317]: N_0 is the number of links
```

![Interval abundances of 2D and 4D sprinkles](../docs/assets/figures/interval_abundance.png)

In 2D the abundances fall off slowly; in 4D links dominate and large intervals are rare
(script: `tools/figures/interval_abundance.py`).

## Estimating the dimension

The Myrheim-Meyer estimator reads the dimension of the spacetime a set was sprinkled into from
the relation fraction alone. In $d$-dimensional Minkowski space the expected fraction of related
pairs in a diamond is

$$f(d) = \frac{\Gamma(d+1)\,\Gamma(d/2)}{2\,\Gamma(3d/2)},$$

so $f(2) = 1/2$, $f(4) = 1/10$, and the estimate is the $d$ with $f(d)$ equal to the measured
fraction (found by bisection between `dmin` and `dmax`, default 1 and 8):

```python
for d in (2, 3, 4):
    s = pc.causet(n=300, spacetime=pc.spacetime.MinkowskiDiamond(d), seed=42)
    print(d, round(s.relation_fraction(), 3), round(s.myrheim_meyer_dimension(), 2))
# 2 0.464 2.1
# 3 0.22 3.05
# 4 0.103 3.97
```

![Myrheim-Meyer estimates against n for 2D, 3D and 4D sprinkles](../docs/assets/figures/myrheim_meyer.png)

The statistical error shrinks like $1/\sqrt{n}$ (a standard deviation of about 0.24 at
n = 100 in 4D); the estimate has a small positive bias at small n, within the error by
n = 400. When the fraction corresponds to no dimension in `[dmin, dmax]` (an antichain, or a
set denser than `dmin` allows) the method raises `ValueError` instead of returning a bound.
For a random order that came from no spacetime, the number it returns describes the fraction,
not a geometry:

```python
from pycauset import synthetic

perc = synthetic.transitive_percolation(0.01, 2000, seed=1)
print(round(perc.myrheim_meyer_dimension(), 2))    # 1.83, though no spacetime is involved
```

## A full analysis at scale

The same steps on a 20,000-element sprinkle into the 4D diamond. Its causal matrix is 25 MB of
bits (NumPy's `bool` array would be 400 MB):

```python
big = pc.causet(n=20_000, spacetime=pc.spacetime.MinkowskiDiamond(4), seed=1)
print(round(big.myrheim_meyer_dimension(), 3))   # 3.989
L = big.links()
print(int(pc.sum(L)), int(pc.sum(big.C)))        # 2161987 20191970
print(len(big.longest_chain()), len(big.layers()))   # 24 24
```

On a 10-core Windows PC (i9-10850K) the whole block runs in under half a second. At
n = 50,000 (156 MB of bits) the times were: sprinkle 0.25 s, dimension 0.01 s, links 0.6 s,
longest chain and layers 0.05 s each. BENCHMARKS.md has the comparison with the best NumPy
route on the same machine at n = 20,000: sprinkling 341x faster, links 528x, `C @ C` 37x, the
longest chain and layers 214-231x, the relation count 24x. At n = 1,000,000 (a 62.5 GB file on
a 32 GB machine) each of these reads the file once, 22-29 s a pass
([[guides/Causal Sets|Causal Sets]], "Large causal sets").

## See also

- [[guides/Causal Sets|Causal Sets]]: making the set, the causal matrix, storage
- [[guides/Pauli-Jordan|The Pauli-Jordan Matrix]]: the spectrum of a causal set
- [[guides/Visualization|Visualization]]: the Hasse diagram and the causal matrix as pictures
- [[guides/Examples|Examples]]: worked studies end to end
- [[docs/classes/spacetime/pycauset.CausalSet.md|pycauset.CausalSet]]: every method
- [[docs/functions/pycauset.sum.md|pycauset.sum]] and [[docs/functions/pycauset.matmul.md|pycauset.matmul]]
- [[docs/functions/pycauset.synthetic.md|pycauset.synthetic]]
