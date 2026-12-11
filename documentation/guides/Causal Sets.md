# Causal Sets

A causal set is a finite set of events with a partial order, "x precedes y", read as causality.
Causal set theory proposes that spacetime is such a set at the smallest scales: the order gives
the light cones, and counting gives volume. PyCauset was written to work with causal sets large
enough to say something about the continuum, which means large matrices, and this guide shows
how a causal set is made, stored and read.

```python
import pycauset as pc

c = pc.causet(n=1000, seed=42)      # 1000 events sprinkled into the 2D Minkowski diamond
print(c)                            # <CausalSet n=1000 spacetime=MinkowskiDiamond(dimension=2) seed=42>
                                    # followed by its causal matrix
print(type(c.C).__name__, c.C.dtype)            # TriangularMatrix bool
print(round(c.myrheim_meyer_dimension(), 2))    # 2.02: the dimension, read from the order alone
```

`pc.causet(...)` and `pc.CausalSet(...)` are the same constructor. The object is a thin handle:
the order lives in its causal matrix `c.C`, and everything else (the past of an event, the
longest chain, the dimension, the Pauli-Jordan matrix) is computed from that matrix by the
engine.

## The causal matrix

The causal matrix of a set of n elements is the n x n matrix

$$C_{ij} = 1 \text{ if } i \prec j, \qquad C_{ij} = 0 \text{ otherwise.}$$

PyCauset labels elements so that $i \prec j$ only when $i < j$ (a sprinkle sorts its points by
time), so $C$ is **strictly upper triangular**. That is the structure the library stores: a
`TriangularMatrix` of dtype `bool`, one bit per pair above the diagonal, about $n^2/16$ bytes.
The diagonal and the lower triangle are known to be zero and are not stored at all.

```python
small = pc.causet(12, seed=1)
C = small.C
print(C[0, 2], C[2, 0])          # True False: element 0 precedes element 2
print(int(pc.sum(C)))            # 43 relations among the 66 pairs
print(C.T.is_lazy)               # True: the transpose is a view, no copy
```

Because the structure is the class, operations on `C` keep what they can. `C @ C` is a
`TriangularMatrix` of path counts (its entry $(i, j)$ is the number of elements strictly
between $i$ and $j$), `C + C.T` is a `SymmetricMatrix` (the comparability relation), and
`0.5j * (C - C.T)` is the Pauli-Jordan matrix, an antisymmetric view over the same bits:

```python
P = C @ C
print(type(P).__name__, P.dtype)                 # TriangularMatrix int8 (int16, int32 as n grows)
print(type(C + C.T).__name__)                    # SymmetricMatrix
print(type(0.5j * (C - C.T)).__name__)           # AntiSymmetricMatrix
```

The bits are what make large causal sets possible. The table compares the causal matrix with
the dense arrays NumPy would hold for the same order:

| n | PyCauset causal matrix | NumPy `bool` | NumPy `float64` |
|---|---|---|---|
| 1,000 | 62 KB | 1 MB | 8 MB |
| 10,000 | 6.25 MB | 100 MB | 800 MB |
| 100,000 | 625 MB | 10 GB | 80 GB |
| 1,000,000 | 62.5 GB | 1 TB | 8 TB |

![Memory of a causal matrix by storage](../docs/assets/figures/causal_matrix_memory.png)

A million-element set fits on a laptop's disk and is analysed from a file (see "Large causal
sets" below); as a NumPy array it fits nowhere.

### The strict relation

The textbook definition of a causal set uses a reflexive order, $x \preceq x$ for every
element. PyCauset, like most computational work on causal sets, stores the strict relation
$x \prec y$: the diagonal of $C$ is always 0. The two carry the same information, but formulas
depend on the choice. With the strict relation $(C^2)_{ij}$ counts the elements strictly
between $i$ and $j$ (the size of the open interval), and the links are the relations with
nothing between. `C - C.T`, and with it the Pauli-Jordan matrix, is the same in both
conventions.

## Sprinkling into Minkowski space

A sprinkle places points uniformly at random in a region of spacetime (a Poisson process) and
relates two points when one lies in the causal past of the other. The result is the standard
model of a causal set that approximates a continuum: on average, the number of elements in a
region is its volume times the density.

The region in this release is the **causal diamond** (Alexandrov interval) of Minkowski space
in any dimension $d \ge 2$: the points between $(t, \vec x) = (0, \vec 0)$ and $(1, \vec 0)$,
that is $|\vec x| < \min(t, 1 - t)$, with $c = 1$. The 2D diamond is the default.

```python
from pycauset.spacetime import MinkowskiDiamond

st = MinkowskiDiamond(4)
c4 = pc.causet(n=2000, spacetime=st, seed=1)
print(c4)                                   # <CausalSet n=2000 spacetime=MinkowskiDiamond(dimension=4) seed=1> ...
print(round(st.volume(), 4))                # 0.1309: pi / 24, the volume of the 4D diamond
print(round(c4.density, 1))                 # 15278.9: n / volume
print(st.is_causal([0.1, 0, 0, 0], [0.5, 0.2, 0.1, 0]))   # True: inside the future light cone
```

### Fixed n or fixed density

Give `n` for exactly n elements, or `density` for a Poisson number with mean density x volume
(the physically natural choice: the number of elements is then itself random, as in the
continuum process).

```python
fixed = pc.causet(n=500, seed=3)              # exactly 500
poisson = pc.causet(density=1000.0, seed=3)   # 2D diamond, volume 1/2: about 500
print(fixed.n, poisson.n)                     # 500 463
```

`c.n` (alias `c.N`, and `len(c)`) is the number of elements; `c.density` (alias `c.rho`) is
n over the region's volume.

### Seeds and reproducibility

A seed is an integer in $[0, 2^{64})$ or a string; a string is hashed to an integer, and the
integer is what the set remembers. `c.seed` always holds the integer that makes the same set
again, including the one drawn at random when you gave none:

```python
a = pc.causet(n=300, seed="run A")
b = pc.causet(n=300, seed=a.seed)
print(bool((a.C != b.C).any()))     # False: the same order
r = pc.causet(n=300)                # no seed: a random one is drawn and kept
again = pc.causet(n=300, seed=r.seed)
print(bool((r.C != again.C).any())) # False
```

### Coordinates are regenerated, not stored

A sprinkle's coordinates are needed once, to compute the order, and are then dropped: the
seed makes them again, so the set stays a matrix plus two small facts, in RAM and in a file. `c.coordinates()` replays the same random stream from the seed and
returns a NumPy array of shape (n, d), columns $(t, x_1, \dots)$, in the same time order as the
matrix:

```python
xy = c4.coordinates([0, 1, 2])      # three elements, shape (3, 4)
print(xy.shape)                     # (3, 4)
print(bool((xy[1:, 0] >= xy[:-1, 0]).all()))   # True: labels follow time
```

Above 100,000 elements, `coordinates()` without `indices` refuses unless you pass
`force=True`, since the array is n x d floats.

The figure shows what the order methods of the next guide return, drawn at the coordinates of
a 120-element sprinkle:

![Links, past and future, an interval and a longest chain of a 2D sprinkle](../docs/assets/figures/causet_anatomy.png)

## Causal sets from an order

Not every causal set comes from a spacetime. `pc.causet(C)` builds one from a causal matrix:
a square PyCauset matrix, NumPy array or nested list of 0 and 1, with `C[i, j] = 1` when
element i precedes element j.

```python
# 0 < 1 < 2 and 0 < 3
d = pc.causet([ [0, 1, 1, 1],
                [0, 0, 1, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0] ])
print(repr(d))          # <CausalSet n=4>: no spacetime, no seed
print(d.layers())       # [array([0]), array([1, 3]), array([2])]
```

The matrix must be

- **the whole order**: transitive, so `0 < 2` is listed as well as `0 < 1` and `1 < 2`. The
  constructor checks this (`ValueError` names the first missing relation); `validate=False`
  skips the check for a matrix you trust, and then results on a matrix that is not an order
  are not defined.
- **naturally labelled**: relations above the diagonal only. Relabelling an arbitrary order is
  planned for a later release; sort your elements in an order compatible with the relations
  first (a topological order).
- **strict**: 1s on the diagonal (a reflexive $x \preceq x$) are dropped, with a
  `PyCausetWarning` that says so.

A set built this way has no coordinates (`coordinates()` and `plot_embedding` raise
`ValueError`), no seed, and no density of its own; its Hasse diagram is drawn in layers.

### Synthetic orders

[[docs/functions/pycauset.synthetic.md|pycauset.synthetic]] makes the standard orders
without geometry, useful as test cases and null models:

| generator | the order |
|---|---|
| `chain(n)` | the total order $0 < 1 < \dots < n-1$ |
| `antichain(n)` | n elements, no relations |
| `transitive_percolation(p, n, seed=...)` | each pair $i < j$ related with probability p, then transitively closed (the classical random causet; `random_dag_order` is the same model) |
| `product_order(dims)` | the grid $\{0..d_1-1\} \times \{0..d_2-1\} \times \dots$, ordered coordinate-wise |
| `poset(relations, n=None)` | your own order from a list of `(i, j)` pairs, transitively closed for you |

```python
from pycauset import synthetic

grid = synthetic.product_order((3, 3))
print(grid.relation_fraction())                 # 0.75
print([list(map(int, l)) for l in grid.layers()])   # [ [0], [1, 3], [2, 4, 6], [5, 7], [8] ]

perc = synthetic.transitive_percolation(0.3, 8, seed=2)
print(repr(perc))                               # <CausalSet n=8 seed=2>

hand = synthetic.poset([(0, 1), (1, 2), (0, 3)])
print(int(pc.sum(hand.C)))                      # 4: (0, 2) was added by the closure
```

These generators build the order as a dense NumPy array first ($n^2$ bytes), so they are meant
for orders up to some thousands of elements; `antichain` is the exception. For large sets,
sprinkle.

## What a CausalSet holds

A sprinkled set holds its causal matrix, its spacetime region and its seed; nothing else. The
coordinates are regenerated on request, the links computed on request (`c.links()`, or the
property `c.L`, which recomputes on each access: keep it in a variable). A set built from a
matrix holds only the matrix.

`c.C` is the set's own matrix, not a copy. Writing into it (`c.C[i, j] = False`) makes it
another order, which the seed no longer produces: from then on `c.seed` is `None` and
`coordinates()` raises. Copies (`copy.deepcopy`, `pickle`) keep that state.

A causal set is not an array: `pc.to_numpy(c)` and `pc.save_npy(c, path)` raise `TypeError`.
Export its causal matrix, `np.asarray(c.C)`, instead.

## Saving and loading

`c.save(path)` (or `pc.save(c, path)`) writes one `.pycauset` file holding the causal matrix's
bits, the spacetime and the seed. `pc.CausalSet.load(path)` (or `pc.load(path)`) gives the same
set back, with its seed, its spacetime and its coordinates, without sprinkling again. The file
is memory-mapped, so loading takes milliseconds at any size; bits are read when an operation
needs them.

```python
import os
import tempfile

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "diamond.pycauset")
    c4.save(path)
    back = pc.CausalSet.load(path, verify=True)    # verify: check the bits against the checksum
    print(repr(back))           # <CausalSet n=2000 spacetime=MinkowskiDiamond(dimension=4) seed=1>
    print(bool((back.C != c4.C).any()))            # False
    del back                                       # release the file before the folder goes
```

`verify=True` reads the whole matrix once and compares it with the checksum written at save
time, raising `ValueError` for a damaged file; it is off by default, so that loading a file
larger than RAM to read part of it costs nothing. The file format, and what else a file can
carry, are in [[guides/Saving and Loading Data|Saving and Loading Data]] and
[[guides/The PyCauset File Format|The PyCauset File Format]].

## Large causal sets

The causal matrix moves from RAM to a memory-mapped file when it is larger than the memory
threshold (1 GiB by default, about n = 130,000) or when free RAM is short. Nothing else
changes: the same methods run on the file, streaming through it. Here the threshold is lowered
to 1 MB so that a small set takes the file route:

```python
previous = pc.get_memory_threshold()
pc.set_memory_threshold(1024**2)                 # objects above 1 MB go to files

big = pc.causet(n=8000, spacetime=MinkowskiDiamond(4), seed=1)   # 4 MB of bits
print(big.C.backing_file.endswith(".pycauset-tmp"))   # True: the matrix is a temporary file
print(round(big.myrheim_meyer_dimension(), 2))        # 3.98, read from the file
print(len(big.longest_chain()))                       # 18

pc.set_memory_threshold(previous)
del big                                          # its temporary file is deleted with it
```

Sprinkling computes each pair's relation once, $O(n^2)$ work on every core, and writes the
bits as it goes. At a million elements in 4D the matrix is a 62.5 GB file; on a 10-core Windows
PC with 32 GB of RAM (BENCHMARKS.md, "Bigger than RAM") the sprinkle took 198-242 s, and each
analysis afterwards reads the file once: the relation count and Myrheim-Meyer dimension
(4.001) in 22-26 s, the longest chain (69 elements) and the layers in 23-29 s each, the 10
largest Pauli-Jordan eigenvalues in 344 s. Long calls show a progress line and stop cleanly on
Ctrl-C ([[docs/functions/pycauset.set_progress.md|set_progress]]).
[[guides/Storage and Memory|Storage and Memory]] explains the threshold, the backing directory
and the memory reserve.

## See also

- [[guides/Analyzing a Causal Set|Analyzing a Causal Set]]: links, intervals, chains, layers, dimension
- [[guides/Pauli-Jordan|The Pauli-Jordan Matrix]]: the commutator of a scalar field and its spectrum
- [[guides/Visualization|Visualization]]: embedding, Hasse diagram and causal-matrix plots
- [[guides/Examples|Examples]]: worked studies end to end
- [[docs/classes/spacetime/pycauset.CausalSet.md|pycauset.CausalSet]]: every method and property
- [[docs/functions/pycauset.causet.md|pycauset.causet]] and [[docs/functions/pycauset.causal_matrix.md|pycauset.causal_matrix]]
- [[docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md|pycauset.spacetime.MinkowskiDiamond]]
- [[docs/functions/pycauset.synthetic.md|pycauset.synthetic]]
