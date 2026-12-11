# Examples

Five worked examples of questions about a causal set, each with its answer. For one-task
recipes ("how do I solve a linear system"), see the [[guides/howto/index|how-to recipes]].

## 1. Counting elements in an interval

In causal set theory, counting elements is how you measure volume: a sprinkle at density
$\rho$ puts about $\rho V$ elements in a region of spacetime volume $V$. This example checks
that rule on one interval of a 2D sprinkle, which is the first thing to test on any sprinkle you
make. Between two related events $x \prec y$ lies, in the
continuum, a diamond of volume $\tau^2/2$, with $\tau^2 = \Delta t^2 - \Delta x^2$ the squared
proper time between them, so the count should be about $\rho\tau^2/2$.

[`c.interval(x, y)`](../docs/classes/spacetime/pycauset.CausalSet.md#interval) gives the
elements between two events, and
[`c.coordinates()`](../docs/classes/spacetime/pycauset.CausalSet.md#coordinates) the position
of every element, time first. Events 511 and 2876 are one such pair (any related pair would
do):

```pycon
>>> import pycauset as pc
>>> c = pc.causet(4000, seed=3)
>>> x, y = 511, 2876
>>> len(c.interval(x, y))
510
>>> pos = c.coordinates()
>>> dt, dx = pos[y] - pos[x]
>>> round(c.density * (dt**2 - dx**2) / 2)
501
```

The count matches the continuum volume to within the Poisson fluctuation $\sqrt{\rho V}$, about
22 here.

## 2. Two estimates of the dimension

A causal set is only a list of which events come before which, with no coordinates, so its
dimension has to be read from the order itself. Two independent estimates that agree are a good
sign the set behaves like the spacetime you meant.
A sprinkle's dimension is set by the region it is sprinkled into: `spacetime=` of
[`pc.causet`](../docs/functions/pycauset.causet.md) takes a
[`MinkowskiDiamond`](../docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md) of the
dimension you want. The Myrheim-Meyer estimator,
[`c.myrheim_meyer_dimension()`](../docs/classes/spacetime/pycauset.CausalSet.md#myrheim_meyer_dimension),
reads the dimension back from the fraction of related pairs:

```pycon
>>> from pycauset.spacetime import MinkowskiDiamond
>>> c2 = pc.causet(4000, spacetime=MinkowskiDiamond(2), seed=1)
>>> c4 = pc.causet(4000, spacetime=MinkowskiDiamond(4), seed=1)
>>> round(c2.myrheim_meyer_dimension(), 2)
2.03
>>> round(c4.myrheim_meyer_dimension(), 2)
3.99
```

A second estimate comes from the height, the number of elements in the longest chain of the
set, [`c.longest_chain()`](../docs/classes/spacetime/pycauset.CausalSet.md#longest_chain). In
$d$ dimensions the longest chain grows like $n^{1/d}$, so each fourfold increase of $n$ should
double it in 2D and multiply it by $\sqrt2$ in 4D:

```pycon
>>> for d in (2, 4):
...     heights = []
...     for n in (1000, 4000, 16000):
...         s = pc.causet(n, spacetime=MinkowskiDiamond(d), seed=1)
...         heights.append(len(s.longest_chain()))
...     print(d, heights)
2 [57, 121, 251]
4 [10, 15, 22]
```

The heights grow by about 2.1 and 1.5 per step. This estimate is rough (one seed per size, and
corrections to $n^{1/d}$ that decay slowly in $n$), but it tells 2D from 4D.
[[guides/Analyzing a Causal Set|Analyzing a Causal Set]] has the error bars of the first.

## 3. The Sorkin-Johnston spectrum of a large set

The Pauli-Jordan matrix $i\Delta$ of a causal set describes a free quantum field on it, and its
positive eigenpairs build the field's vacuum state, the Sorkin-Johnston state
([[guides/Pauli-Jordan|The Pauli-Jordan Matrix]] explains it). Often only the largest few are
needed, and asking for just those is much faster than the whole spectrum of a 20,000 by 20,000
matrix.
[`pc.eigh`](../docs/functions/pycauset.eigh.md) with `k` returns the `k` largest eigenpairs of
[`c.pauli_jordan()`](../docs/functions/pycauset.pauli_jordan.md), positive and negative of each
pair, so `w[::2]` takes the positive ones:

```pycon
>>> c = pc.causet(20_000, seed=1)
>>> w, V = pc.eigh(c.pauli_jordan(), k=10)
>>> w[::2]
DenseVector([4254.92237263, 1597.91248851, 1088.27235126,  796.940088  ,
              645.39268088], dtype=float64)
>>> V.shape
(20000, 10)
```

Beyond the first, the positive eigenvalues follow $\lambda_k \approx n / (2\pi k)$: for
$k = 2, 3, 4, 5$ that is 1592, 1061, 796 and 637. The law holds from $k = 2$ on;
the first eigenvalue is not described by it and is larger than $n / 2\pi = 3183$. The full spectrum of a small set shows the same law (the figure in
[[guides/Pauli-Jordan|The Pauli-Jordan Matrix]]).

## 4. The Laplacian of the link graph

The links are the pairs with nothing in between, the skeleton from which the whole order
follows. Seen as a graph they can be studied with any graph tool; this example takes the graph
Laplacian and its spectral gap, using only matrix operations.

The links of a causal set, [`c.links()`](../docs/classes/spacetime/pycauset.CausalSet.md#links),
form an undirected graph once direction is forgotten. Its adjacency matrix is $A = L + L^T$,
and its Laplacian is $\Lambda = D - A$, with $D$ the diagonal matrix of the degrees, the number
of links at each element. [`pc.sum`](../docs/functions/pycauset.sum.md) with `axis=1` gives the
row sums of $A$, which are the degrees, and [`pc.diag`](../docs/functions/pycauset.diag.md)
makes a diagonal matrix of them:

```pycon
>>> s = pc.causet(300, seed=5)
>>> L = s.links()
>>> A = L + L.T
>>> degree = pc.sum(A, axis=1)
>>> lap = pc.diag(degree) - A
```

The Laplacian is symmetric, so it goes to the symmetric eigensolver,
[`pc.eigvalsh`](../docs/functions/pycauset.eigvalsh.md). A connected graph has exactly one zero
eigenvalue, and the next one, the spectral gap, measures how well connected it is:

```pycon
>>> w = pc.eigvalsh(lap)
>>> round(abs(w[0]), 9)
0.0
>>> round(w[1], 3)
1.19
```

## 5. Save a set and load it again

[`pc.save`](../docs/functions/pycauset.save.md) writes a causal set to one file, and
[`pc.load`](../docs/functions/pycauset.load.md) opens it again, in a later session or another
script. The loaded set has the same coordinates and the same results:

```pycon
>>> d4 = pc.causet(4000, spacetime=MinkowskiDiamond(4), seed=1)
>>> pc.save(d4, "run1.pycauset")
>>> later = pc.load("run1.pycauset")
>>> later
<CausalSet n=4000 spacetime=MinkowskiDiamond(dimension=4) seed=1>
>>> round(later.myrheim_meyer_dimension(), 2)
3.99
>>> pc.eigvalsh(later.pauli_jordan(), k=2)
DenseVector([ 1094.9435328, -1094.9435328], dtype=float64)
```

Opening a file does not read it, so the same two calls work on a set far larger than memory:
[[guides/Storage and Memory|Storage and Memory]] explains where the files go, and
[[guides/howto/Bigger than RAM|Bigger than RAM]] works a large case.

## See also

- [[guides/Causal Sets|Causal Sets]] and [[guides/Analyzing a Causal Set|Analyzing a Causal Set]]
- [[guides/Pauli-Jordan|The Pauli-Jordan Matrix]]
- [[guides/Linear Algebra Operations|Linear Algebra Operations]]: every operation of the engine
- [[guides/Matrix Guide|Matrix Guide]]: the structure classes
- [[guides/Lazy Evaluation|Lazy Evaluation]]: which results are views and recipes
- [[guides/howto/index|How-to recipes]]
