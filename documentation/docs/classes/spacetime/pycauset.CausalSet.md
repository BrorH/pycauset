# pycauset.CausalSet

```python
class pycauset.CausalSet(order=None, *, matrix=None, spacetime=None, validate=True, labels=None)
```

A causal set: n events and, for every pair, whether one comes before the other. You usually make
one by sprinkling, scattering n random events into a region of spacetime, with the region's
`sprinkle` method:
[[docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md|`st.sprinkle(n, seed=None, *, density=None)`]]
for a region `st` of [[docs/classes/spacetime/pycauset.spacetime.md|pycauset.spacetime]].
The constructor (the same as [[docs/functions/pycauset.causet.md|pycauset.causet]]) builds a set
from an order of your own: a 0/1 matrix or a poset string.

A causal set has a causal matrix `c.C`, where `C[i, j]` is `True` when event `i` comes before
event `j`. Events are numbered in time order, so `C` has entries only above the diagonal and is
a bool [[docs/classes/matrix/pycauset.TriangularMatrix.md|TriangularMatrix]], one bit per pair.
A set made from a matrix stores that matrix.

A sprinkle stores its points instead (n × d numbers), with the spacetime and the seed: `c.C` is
the causal matrix computed from them.
Products with vectors, the closures `C - C.T` and `C + C.T`, sums, links, ranks and the
eigensolvers read the points; an operation that reads every element builds the bits once and
keeps them. See [Sets of stored points](#sets-of-stored-points).

What a set was made from is what can change; everything else follows it. A set made from a matrix
can be edited through `c.C` (each write keeps it an order: [Editing](#editing)). The causal
matrix of a sprinkle or a random generator is derived from the points or the seed, so it is
read-only: writing into it raises `ValueError`; `c.C.copy()` is an ordinary writable matrix, and
`pc.causet(M)` of it makes a new set.

```pycon
>>> import pycauset as pc
>>> c = pc.spacetime.MinkowskiDiamond(2).sprinkle(500, seed=42)
>>> c
<CausalSet n=500 points in MinkowskiDiamond(dimension=2) seed=42>
>>> pc.sum(c.C)                   # ordered pairs
62391
>>> c.L.sum()                     # links: ordered pairs with nothing in between
2376
>>> len(c.longest_chain())        # events in the longest chain
40
>>> len(c.interval(0, 499))       # events between the first and the last
464
>>> round(c.myrheim_meyer_dimension(), 2)
2.0
```

## Parameters

*   **order** (*causal matrix or str*): The order: a causal matrix (the same as `matrix=`; `CausalSet(C)`, [`pc.causet(C)`](../../functions/pycauset.causet.md)) or a poset string (`"a < b, b < c"`; the rules are in [`pc.causet`](../../functions/pycauset.causet.md)). An integer raises `TypeError`: a set of `n` sprinkled elements is `st.sprinkle(n)`.
*   **matrix** (*square matrix or 2-D array of 0 / 1, optional*): The order as a matrix: a PyCauset matrix of any dtype, a NumPy array or nested lists, with 1 where element `i` comes before element `j`. The rules are under [A given matrix](#a-given-matrix). Give the order once, as `order` or as `matrix`.
*   **spacetime** (*a region from [[docs/classes/spacetime/pycauset.spacetime.md|pycauset.spacetime]], optional*): Only recorded, as `c.spacetime` (and the dimension `pauli_jordan` takes by default). Defaults to the 2D diamond. The set has no coordinates.
*   **validate** (*bool*): When `True` (default), a given `matrix` is checked to be an order (O(n³) bit operations). `False` skips the check; use it only for a matrix you know is right.
*   **labels** (*sequence of int or str, optional*): With `matrix`, the elements' labels by index (`n` distinct integers or `n` distinct strings), kept as [`c.labels`](#labels). Defaults to `range(n)`.

### A given matrix

*   Relations go above the diagonal only (number the events so that earlier comes first). A relation below the diagonal raises `ValueError`, also with `validate=False`. [`pc.natural_labelling(M)`](../../functions/pycauset.natural_labelling.md) relabels an order given in any labelling, and returns the labels to keep:

    ```pycon
    >>> M = [[0, 1, 0],
    ...      [0, 0, 0],
    ...      [1, 1, 0]]                       # 2 < 0 < 1
    >>> C, labels = pc.natural_labelling(M)
    >>> c = pc.causet(C, labels=labels)
    >>> c.labels.tolist()                    # the element at index k was element labels[k] of M
    [2, 0, 1]
    ```
*   The order is strict: diagonal entries are dropped with a `PyCausetWarning`.
*   Values other than 0 and 1 raise `ValueError` ([[docs/functions/pycauset.causal_matrix.md|pycauset.causal_matrix]] takes the non-zeros as relations); a non-square matrix raises `ValueError`, data that is not 2-D `TypeError`.
*   A strictly upper triangular bool `TriangularMatrix` is used as it is, without a copy (`c.C` shares its storage, copy on write: a write to your matrix leaves the set's order as it was, and a write to `c.C` leaves your matrix); anything else is converted.
*   With `validate=False` on a matrix that is not an order, results are not defined: `longest_chain` and `layers` assume transitivity, and `links` raises `ValueError`.

A `CausalSet` is not itself a matrix: pass `c.C` to the matrix functions ([`pc.eigvalsh(c)`](../../functions/pycauset.eigvalsh.md) raises
`TypeError` saying so).

If a sprinkle (`st.sprinkle`) needs more memory than the machine can allocate, `MemoryError`
gives the bytes the points need; so does an `n` (or a density's expected count) whose
points are past what a process can address, before anything is allocated.

## Properties

### causal_matrix / C

```py
@property
def causal_matrix(self) -> TriangularMatrix (bool)
```

The causal matrix (`C[i, j] == 1` iff `i ≺ j`). `C` is an alias.

For a set made from a matrix it is the set's source and can be written to ([Editing](#editing)).
For a set made from a sprinkle (`st.sprinkle`) or a random generator
(`pc.synthetic.transitive_percolation`, ...) it is read-only (`c.C.writeable` is `False`):
`c.C[0, 5] = False` raises `ValueError`, so the order is always the one the points or the seed
make. A sprinkled set is edited by moving its points instead
([Editing](#editing)). Views (`c.C.T`, `2 * c.C`) and copies (`c.C.copy()`) are writable and write to their own
storage. For a set of stored points, `c.C` is computed from the points (see
[Sets of stored points](#sets-of-stored-points)).

### Editing

A set made from a matrix (`pc.causet(M)`, `CausalSet(matrix=M)`, `pc.synthetic.chain(n)`, a
loaded one) changes through its matrix, and stays a strict partial order in natural labelling:

```pycon
>>> import numpy as np
>>> c = pc.causet(np.zeros((4, 4), dtype=bool))
>>> c.C[1, 3] = True
>>> c.C[0, 1] = True
Traceback (most recent call last):
    ...
ValueError: relating 0 < 1 needs 0 < 3 too (transitivity: 0, 3 follows 1); relate it first
>>> c.C[0, 3] = True; c.C[0, 1] = True
>>> c.future(0)
array([1, 3])
```

*   **One element** (`c.C[i, j] = v`) is checked on the way in, and a write that would not leave
    an order raises `ValueError`, naming a pair to change first, and changes nothing. Relating
    `i < j` needs everything before `i` (and `i`) related to everything after `j` (and `j`);
    unrelating needs nothing between them. The check reads `i`'s past and `j`'s future, not the
    whole matrix. Relations below the diagonal are refused.
*   **Any other write** (a slice, `c.C |= D`) is checked once, as `validate()` does, before the
    next calculation that needs an order (`links`, `layers`, `longest_chain`,
    `relation_fraction`, `pauli_jordan`, `save`), which raises `ValueError` naming a violation
    until the matrix is an order again.
*   Values computed on the matrix (cached sums, spectra) are dropped by the write, as for any
    matrix.

A sprinkled set (`st.sprinkle`, a loaded one) changes through its points, and
its order follows them:

```pycon
>>> c = pc.spacetime.MinkowskiDiamond(2).sprinkle(100, seed=1)
>>> X = c.coordinates()
>>> X[50, 1] = 0.0            # element 50 to the spatial centre, at the same time
>>> X[:, 1] *= 0.5            # squeeze every point towards the centre
>>> c.seed is None            # no longer the sprinkle of a seed
True
```

*   A write (any NumPy index: `X[i] = (t, x)`, `X[i, 1] = v`, `X[mask] = rows`, `X[i] += d`) is
    checked as a whole before anything changes, and refused with `ValueError` when a point
    would leave the region or is not finite.
*   `c.C` becomes the causal matrix of the new points: a new matrix (one taken before keeps the
    old order). If its bits were not built, nothing is built; if they were, only the moved
    elements' rows and columns are made again, on a copy of the bits.
*   Indices follow time order (that is what keeps `c.C` upper triangular). A point moved past
    another in time takes the index its new time gives it, and the elements in between shift
    by one; the rest keep theirs. Each element keeps its label: `c.labels[k]` is the label of
    the element now at index `k` (equal times keep their order). Such a write warns
    (`PyCausetWarning`, saying how many elements changed index), so code that holds indices
    notices. After it the bits of `c.C` are built again only when needed.

    ```pycon
    >>> c = pc.spacetime.MinkowskiDiamond(2).sprinkle(20, seed=3)
    >>> X = c.coordinates()
    >>> import warnings
    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore", pc.PyCausetWarning)   # the relabelling notice
    ...     X[2, 0] = (X[5, 0] + X[6, 0]) / 2   # element 2 to a time between elements 5 and 6
    >>> c.labels[:7].tolist()
    [0, 1, 3, 4, 5, 2, 6]
    ```
*   The seed becomes `None`, and values computed on the old matrix are not reused.
*   Write through the array in one index: `X[i][1] = v` raises, since `X[i]` is a copy and the
    write would not reach the set.

### L

```py
@property
def L(self) -> TriangularMatrix (bool)
```

The link matrix, the same as `links()`. Computed once per set and kept: a second `c.L` costs
nothing.

### n / N

```py
@property
def n(self) -> int
```

The number of elements.

### density / rho

```py
@property
def density(self) -> float
```

The sprinkling density, `n / volume`.

### spacetime

```py
@property
def spacetime(self) -> MinkowskiDiamond | DeSitter | FLRW | KOrder
```

The spacetime used for sprinkling.

A causal set built from a matrix alone ([`pc.causet(C)`](../../functions/pycauset.causet.md), `CausalSet(matrix=M)`, [`pc.synthetic`](../../functions/pycauset.synthetic.md)) was not sprinkled, but these two still answer: `spacetime` is the one given or the default 2D diamond (`MinkowskiDiamond(2)`), and `density` is `n` divided by that region's volume. Neither says anything about the order; the repr, which names no spacetime for such a set (`<CausalSet n=8>`), shows that nothing was sprinkled.

### seed

```py
@property
def seed(self) -> int | None
```

The integer seed of the sprinkle: the one given, the integer a string seed stands for, or the one drawn when none was given. `c.spacetime.sprinkle(c.n, seed=c.seed)` makes the same set again. For a random synthetic order ([`pc.synthetic.transitive_percolation`](../../functions/pycauset.synthetic.md)), the generator's seed: `transitive_percolation(p, c.n, seed=c.seed)` makes it again; `save` / `load` keep it. `None` for a set built from a matrix alone and for the other synthetic orders. The repr shows it.

### labels

```py
@property
def labels(self) -> range | np.ndarray
```

The elements' labels, by index: `labels[k]` is the label of the element at index `k` (indices
follow time order). `range(n)` for a sprinkle and for a matrix given in natural labelling. A
read-only `int64` array for a set given labels (`pc.causet(C, labels=...)`, as
[`pc.natural_labelling`](../../functions/pycauset.natural_labelling.md) returns them) and after
a move that passes an element past another in time ([Editing](#editing)); copies, `pickle` and
`save` keep it.

### drawn

```py
@property
def drawn(self) -> str | None
```

Where the set was drawn, as a note: `"Drawn with pc.build()"` for a set
[`pc.build`](../../functions/pycauset.build.md) returned (unless it was sent back unchanged: it
then keeps the note of the set given), `"Drawn in the online causal set builder"` for a file the
documentation site's builder saved, `None` for any other set. Copies, `pickle`, `save` and `load`
keep it, and [`pc.info(path)["drawn"]`](../../functions/pycauset.info.md) shows it beside your
`attrs`. A debugging aid that PyCauset never reads: `c.drawn = None` removes it (from the next
save on).

## Methods

### validate

```py
def validate(self) -> None
```

Validates that the order is a strict partial order (reflexive-free, antisymmetric, transitive). Raises `ValueError` on the first violation.

### coordinates

```py
def coordinates(self, indices=None) -> Coordinates | np.ndarray
```

The elements' spacetime coordinates, rows in label (time) order, columns `(t, x, ...)`.

Without `indices` it returns the set's coordinates as a live `Coordinates` array, `(n, d)`. The
array reads like a NumPy array (`np.asarray(X)`, `X[i]`, `X[:, 0]`, `X.shape`, arithmetic, NumPy
functions; each gives NumPy arrays and numbers) and always shows the current points. Writing to
it moves points, and the order follows: see [Editing](#editing). `np.asarray(X)` of a set of
stored points is the points themselves, read-only and not copied; `np.array(X)` or `X.copy()`
is a copy of your own.

With `indices` it returns a NumPy copy of those elements' rows, `(len(indices), d)` (`(0, d)`
for none). Indices follow the element rules below (integers, negative from the end; `TypeError`
for a float or a bool, `IndexError` out of range).

A sprinkled set (`st.sprinkle`, a loaded one) reads its stored points.

A causal set built from a matrix ([`pc.causet(C)`](../../functions/pycauset.causet.md), `CausalSet(matrix=M)`, [`pc.synthetic`](../../functions/pycauset.synthetic.md)), with or without a `spacetime`, has no coordinates: its
order was given, not sprinkled, so `coordinates()` raises `ValueError` and points to `c.C`, which
is how such a set is edited (so does `plot_embedding`; `plot_hasse` draws such a set in layers,
and `plot_causal_matrix` works). A loaded causal set keeps what it had when saved.

### pauli_jordan

```py
def pauli_jordan(self, d=None, density=None) -> AntiSymmetricMatrix
```

The Pauli-Jordan matrix iΔ of this set: `0.5j * (C - C.T)` in 2D, `1j * a * (L - L.T)` with
`a = sqrt(density) / (2 pi sqrt(6))` in 4D, a lazy complex128 view over the bits of `C` (2D) or
the lists of the links (4D: products cost one add per link, not n / 64 words per element). `d` defaults to
the spacetime's dimension (the 2D diamond for a set built from a matrix, unless `spacetime=` was
given), `density` to a sprinkle's density; a set built from a matrix needs `density=` in 4D (its
`c.density` is only n over the region's volume). A `density` given with d = 2 raises `ValueError`
(the 2D formula has none), and so does a `d` other than 2 or 4. The same as
[[docs/functions/pycauset.pauli_jordan.md|pycauset.pauli_jordan]]; the
[[guides/Pauli-Jordan|Pauli-Jordan]] guide shows its spectrum.

### links

```py
def links(self) -> TriangularMatrix
```

The link (Hasse) matrix, the transitive reduction `L = C & ~(C @ C > 0)`: a bool
[[docs/classes/matrix/pycauset.TriangularMatrix.md|TriangularMatrix]] (packed bits, as the causal
matrix itself), `L[i, j]` is `True` when `j` covers `i`. Use it like any PyCauset matrix
(`L.sum()` counts the links, `L.sum(axis=1)` each element's links to its future);
[`pc.to_numpy(L)`](../../functions/pycauset.to_numpy.md) gives a NumPy array.

Computed on the bits without forming `C @ C`, which needs a transitive order: raises
`ValueError` for a matrix that is not (passed with `validate=False`; `validate()` names a
violation). The check costs n²/64 word operations. Computed once per set and kept.

The links are held as lists of their pairs, not as n²/16 bytes of bits (a 4D sprinkle of 40,000
elements has 158 links an element: 50 MB of lists in both directions instead of 100 MB of bits,
and the top 10 eigenvalues of its Pauli-Jordan matrix take 1.1 s instead of 1.6 s; the gap grows
with n, since the bits grow as n² and the links far slower). The matrix is read-only (`L.copy()`
is yours to write). Products with vectors and blocks, `pc.sum(L)`, `L[i, j]`, the closures
`L - L.T` and `L + L.T` (the 4D Pauli-Jordan matrix, its eigenvalues included) read the lists;
anything that reads every element (`np.asarray(L)`, `L @ L`, slices) builds the bits once, with a
`PyCausetPerformanceWarning` from 64 MiB of bits, as for a set of stored points below.

A set of points (a sprinkle) builds the bits of `C` first when they fit in half the free memory:
the walk asks for each link's row, which costs n pair tests every time from the points (3-11x
slower at n = 20,000).

### past / future

```py
def past(self, x) -> np.ndarray
def future(self, x) -> np.ndarray
```

Indices `i` with `i ≺ x` (`past`) or `x ≺ i` (`future`), read from one column or row of the
causal matrix. Their results, like those of `layers` and `longest_chain`, are O(n) in size, so
they are not subject to `set_export_max_bytes`.

### interval

```py
def interval(self, x, y) -> np.ndarray
```

The Alexandrov interval `I(x, y) = future(x) ∩ past(y)`, as indices; `c.restrict(c.interval(x, y))`
makes it a causal set of its own.

### interval_abundances

```py
def interval_abundances(self, kmax=None) -> np.ndarray (int64)
```

`N[k]`, the number of related pairs `x ≺ y` whose interval holds exactly `k` elements, for
`k = 0 .. kmax` (`N[0]` counts the links; `kmax` at most `n - 2`, all sizes by default). The
dimension estimators and the Benincasa-Dowker action are sums over these. A small `kmax` is
faster: a pair stops counting once it holds more (4D, n = 30,000: about 1.5 s for `kmax=0`, 2.7 s
for `kmax=4`, 7 s for all; 4 cores). Exact integers; computed once per set and `kmax`.

Every pair's interval is counted from a row and a column of the bits (`C` and its transpose:
`n²/8` bytes in all), so a set of points builds its bits first when they fit.

### interval_layers

```py
def interval_layers(self, count) -> list[TriangularMatrix]
```

The first `count` layer relations: `layers[k][x, y]` is `True` when `x ≺ y` and the interval
holds exactly `k` elements (`layers[0]` is `L`; at most `n - 1` are non-empty, and a larger `count` gives empty ones). Each is a read-only bool matrix held as lists of
its pairs, like `links()`. The Benincasa-Dowker d'Alembertians are fixed combinations of these, for
example in 4D `B = (4 / sqrt(6)) sqrt(density) (-I + L0 - 9 L1 + 16 L2 - 8 L3)` (up to the sign and
transposition convention for acting on the past).

### restrict

```py
def restrict(self, elements) -> CausalSet
```

The causal set on `elements` (indices, in any order; repeats ignored), with this set's order
between them. Its elements come in increasing index order (it stays naturally labelled) and keep
their labels: `s.labels[k]` is the label here of its k-th element. A set with coordinates keeps
them: the new set holds the chosen points, in the same spacetime and at this set's density (which
`density` and the 4D `pauli_jordan` read), with no bits built. Any other set gets the bits of the
sub-order. `c.restrict(c.interval(x, y))` is an Alexandrov interval, `c.restrict(c.past(x))` a
past.

### is_chain / is_antichain

```py
def is_chain(self, elements) -> bool
def is_antichain(self, elements) -> bool
```

Whether the given elements are pairwise comparable / pairwise incomparable. The elements are a
set: a repeated one counts once (`is_chain([2, 2])` and `is_antichain([2, 2])` are both `True`, as
for `[2]`).

Elements are integer indices in `0 .. n - 1` (negative ones count from the end), here and in `past`, `future`, `interval` and `coordinates`; anything else (a float, a bool) raises `TypeError`, an index out of range `IndexError`.

### longest_chain

```py
def longest_chain(self) -> np.ndarray
```

A longest causal chain (indices, in order); its length is the poset's height. Of several, the
one ending at the first element (by index) of the largest rank, each step back taking the first
predecessor one rank below. Computed on the bits, on every core.

### layers

```py
def layers(self) -> list[np.ndarray]
```

The events sorted into generations: `layers[k]` holds the elements whose longest past-chain has length `k+1`
(sorted).

### relation_fraction

```py
def relation_fraction(self) -> float
```

The fraction of element pairs that are causally related (`R / C(n, 2)`): 1 for a chain, 0 for an
antichain of two or more elements, nan for a set of fewer than two elements (it has no pairs).

### myrheim_meyer_dimension

```py
def myrheim_meyer_dimension(self, dmin=1.0, dmax=8.0) -> float
```

Estimates the dimension of the spacetime the set looks like, from the fraction of related
pairs: the Myrheim-Meyer estimate (searched for between `dmin` and `dmax`), inverting the relation fraction `f(d) = Γ(d+1)Γ(d/2)/(2Γ(3d/2))`. For a sprinkled Minkowski diamond the relation fraction is an unbiased estimate of `f(d)`; the dimension, `f` inverted, has a small positive bias at small `n` (`f` is convex: `d = 4` gives 4.03 on average at `n = 100`, a bias within the statistical error by `n = 400`). The statistical error shrinks like `1/sqrt(n)` (`d = 4`: a standard deviation of 0.24 at `n = 100`). Raises `ValueError` when the relation fraction corresponds to no dimension between `dmin` and `dmax` (a set with no relations, a set denser than `dmin` allows) or the set has fewer than two elements. A chain's fraction, 1, is f(1): with the default `dmin=1` it gives 1 (to rounding: 1.0000000000000004).

### save / load

```py
def save(self, path, *, keep_matrix=False, attrs=None) -> None
@staticmethod
def load(path, *, verify=False) -> CausalSet
```

Save/load to/from the single-file `.pycauset` container. `load` maps the file without reading
it; `verify=True` also checks the payload (the causal matrix, or a set's points) against the
checksum saved with it and raises `ValueError` for a file changed or damaged since (one flipped
bit is another order), as [[docs/functions/pycauset.load.md|pycauset.load]]. `attrs` keeps your
own notes in the file, as [`pc.save`](../../functions/pycauset.save.md) does.

A set of stored points saves its points, spacetime and seed, and the values computed so far on
its causal matrix (a full spectrum, sums, extremes, the link lists: a few bytes per link), which `load` gives back without recomputing.
Its bits are not saved, even when built: they take n / (8 d) times the points' bytes (62.5 GB
against 32 MB for a million 4D points), and are rebuilt only by an operation that needs them.
`keep_matrix=True` saves them too, building them first if needed.

### build

```py
def build(self, *, open_browser=True) -> CausalSet | None
```

Opens the set in the causal set builder in the browser, the same as
[`pc.build(c)`](../../functions/pycauset.build.md): a sprinkle into the 2D `MinkowskiDiamond` at its
points (the order from the light cones), any other as its Hasse diagram. Returns the set sent back from the
page (a new set), or `None` when cancelled. At most 500 elements. See
[[guides/Drawing Causal Sets|Drawing Causal Sets]].

### plot_embedding, plot_hasse, plot_causal_matrix

```py
def plot_embedding(self, **kwargs)
def plot_hasse(self, **kwargs)
def plot_causal_matrix(self, **kwargs)
```

The plots of [[docs/pycauset.vis/index.md|pycauset.vis]] for this causal set (Plotly figures; plotly is installed with PyCauset).
`plot_embedding` needs coordinates (see `coordinates`). `plot_hasse` places the elements at their
coordinates, or, for a set built from a matrix alone, in layers (each element at the height of the
longest chain ending at it). `plot_causal_matrix` works for every set.

## Sets of stored points

```pycon
>>> st = pc.spacetime.MinkowskiDiamond(2)
>>> c = st.sprinkle(100_000, seed=1)
>>> c
<CausalSet n=100000 points in MinkowskiDiamond(dimension=2) seed=1>
>>> ev = pc.eigvalsh(1j * (c.C - c.C.T), k=10)   # from the points: the bits (625 MB) never built
>>> len(ev)
10
```

`c.C` of such a set is the causal matrix of its points. What reads it:

| | |
|---|---|
| from the points, bits never built | `C @ x`, `x @ C`, `C.T @ x`, the closures `C - C.T` / `C + C.T` (and their multiples) times vectors and blocks, `pc.sum(C)`, `C[i, j]`, `layers()`, `longest_chain()`, `past` / `future` / `interval`, `restrict`, `relation_fraction()`, `myrheim_meyer_dimension()` |
| bits built as planned, no notice | `links()`, `interval_abundances()` and `interval_layers()` when the bits fit in half the free memory (they ask for rows many times); the iterative eigensolvers (`k=`) where the spacetime has no dominance chart (3D, 4D): from four passes the bits pay for themselves, and they are built when they take at most half the free memory; the dense eigensolvers (their dense input takes 64-128 times the bits' memory); `save(..., keep_matrix=True)` |
| bits built once and kept, with a notice | everything else that reads every element (`np.asarray(C)`, `C @ C`, `C & D`, slices, comparisons) |

The notice is a `PyCausetPerformanceWarning` naming the bits' size, once per set, from 64 MiB of
bits (about 32,000 elements). `warnings.simplefilter("error", pc.PyCausetPerformanceWarning)`
makes it an error, which stops the build: the set stays on its points.

In 2D the points answer through a dominance chart, faster than the bits (an eigensolver block
product about 8 times faster at 50,000 points); in 3D and 4D rows are made from the points on
demand, 2-3 times slower than reading bits, which is why the eigensolvers build them there.

To see which route a traced call took (`pc.matmul`, `pc.eigvalsh`, `pc.eigh`, ...: the
`pycauset.<op>` functions, not operators or `CausalSet` methods), turn on the IO trace: with `pc.set_io_trace(True)`,
`pc.last_io_trace()["kernels"]` lists `"order.route: points, dominance chart"` or
`"order.route: points, rows"` where a call read the points (`"order.route: edges, lists"` where it
read the lists of `L` or a layer relation), `"order.plan: ..."` where the
planner chose to build the bits, and `"order.build: ..."` where they were built.
[`pc.set_order_route`](../../functions/pycauset.set_order_route.md) forces a route (`"points"`,
`"points-rows"`, `"bits"`) for tests and benchmarks; every route gives the same values, bit for
bit.

## Printing, length and copies

`len(c)` is `c.n`. `repr(c)` is a summary line (`<CausalSet n=500 points in MinkowskiDiamond(dimension=2) seed=42>`);
`str(c)` (and `print(c)`) adds the causal matrix, printed as bool matrices print: 1 and 0, or a
grid of blocks after [`pc.set_bool_print("blocks")`](../../functions/pycauset.set_bool_print.md)
([[docs/functions/pycauset.set_bool_print.md|pycauset.set_bool_print]]).
Causal sets can be pickled and copied (`copy.deepcopy`).

## NumPy

A causal set is not an array: [`pc.to_numpy(c)`](../../functions/pycauset.to_numpy.md), [`pc.save_npy(c, path)`](../../functions/pycauset.save_npy.md), [`pc.save_npz(c, path)`](../../functions/pycauset.save_npz.md)
and [`pc.convert_file`](../../functions/pycauset.convert_file.md) of a causal-set file to `.npy` / `.npz` raise `TypeError`. Export the
causal matrix, `c.C` (`np.asarray(c.C)`, [`pc.save_npy(c.C, path)`](../../functions/pycauset.save_npy.md)). `np.asarray(c)` is NumPy's
0-d object array, as for any Python object (so causal sets can sit in object arrays and pandas
columns).

## See also

- [[docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md|MinkowskiDiamond.sprinkle]]: a set of stored points
- [[docs/functions/pycauset.causet.md|pycauset.causet]]: a set from a matrix (or a sprinkle of bits)
- [[docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md|MinkowskiDiamond]]: the region it is sprinkled into
- [[docs/functions/pycauset.synthetic.md|pycauset.synthetic]]: orders built without a spacetime
- [[docs/functions/pycauset.pauli_jordan.md|pycauset.pauli_jordan]]: its Pauli-Jordan matrix
- [[docs/classes/matrix/pycauset.TriangularMatrix.md|TriangularMatrix]]: the class of `C` and `L`
- [[docs/pycauset.vis/index.md|pycauset.vis]]: plots
- [[guides/Causal Sets.md|Causal Sets guide]], [[guides/Analyzing a Causal Set.md|Analyzing a Causal Set]]
