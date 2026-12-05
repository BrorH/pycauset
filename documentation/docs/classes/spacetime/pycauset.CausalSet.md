# pycauset.CausalSet

```py
class CausalSet(n=None, density=None, spacetime=None, seed=None, matrix=None, validate=True)
```

The `CausalSet` class represents a causal set, a discrete partial order. It is the primary object of PyCauset: a `TriangularMatrix` of dtype `bool` (the causal relations, one bit each) plus provenance (the spacetime and seed it was sprinkled from). Elements are labelled by time, so the matrix is strictly upper triangular.

## Parameters

*   **n** (*int, optional*): The number of elements to sprinkle. Either `n` or `density` is required, unless `matrix` is given.
*   **density** (*float, optional*): The sprinkling density; `n` is drawn as `Poisson(density × volume)`.
*   **spacetime** (*[[docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md|MinkowskiDiamond]], optional*): the region to sprinkle into. Defaults to the 2D diamond.
*   **seed** (*int | str, optional*): The random seed. Defaults to a random seed.
*   **matrix** (*TriangularMatrix (bool), optional*): A pre-existing causal matrix (used by `load()`). If provided, sprinkling is skipped.
*   **validate** (*bool*): When `True` (default), a supplied `matrix` is validated as a strict partial order.

## Properties

### causal_matrix / C

```py
@property
def causal_matrix(self) -> TriangularMatrix (bool)
```

The causal matrix (`C[i, j] == 1` iff `i ≺ j`). `C` is an alias.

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
def spacetime(self) -> MinkowskiDiamond
```

The spacetime used for sprinkling.

### seed

```py
@property
def seed(self) -> int | None
```

The integer seed of the sprinkle: the one given, the integer a string seed stands for, or the one drawn when none was given. `pc.causet(n=c.n, spacetime=c.spacetime, seed=c.seed)` makes the same set again. `None` for a set built from a matrix alone. The repr shows it.

## Methods

### validate

```py
def validate(self) -> None
```

Validates that the order is a strict partial order (reflexive-free, antisymmetric, transitive). Raises `ValueError` on the first violation.

### coordinates

```py
def coordinates(self, indices=None, force=False) -> np.ndarray
```

Returns the spacetime coordinates of the elements, `(n, d)`, regenerated from `(spacetime, seed)` (the sprinkle's RNG stream) and time-labelled like the matrix. Raises `ValueError` above 100,000 elements unless `force=True`.

A causal set built from a matrix (`CausalSet(n, matrix=M)`, `pc.synthetic`) without both a `spacetime` and a `seed` has no coordinates:
there is no sprinkling to regenerate them from, so this raises `ValueError` (and so do
`plot_embedding` and `plot_hasse`; `plot_causal_matrix` works). A loaded causal set keeps what it
had when saved.

### links

```py
def links(self) -> TriangularMatrix
```

The link (Hasse) matrix, the transitive reduction `L = C & ~(C@C)`: a bool
[[docs/classes/matrix/pycauset.TriangularMatrix.md|TriangularMatrix]] (packed bits, as the causal
matrix itself), `L[i, j]` is `True` when `j` covers `i`. Use it like any PyCauset matrix
(`L.sum()` counts the links, `L.sum(axis=1)` each element's links to its future);
`pc.to_numpy(L)` gives a NumPy array.

### past / future

```py
def past(self, x) -> np.ndarray
def future(self, x) -> np.ndarray
```

Indices `i` with `i ≺ x` (`past`) or `x ≺ i` (`future`).

### interval

```py
def interval(self, x, y) -> np.ndarray
```

The Alexandrov interval `I(x, y) = future(x) ∩ past(y)`.

### is_chain / is_antichain

```py
def is_chain(self, elements) -> bool
def is_antichain(self, elements) -> bool
```

Whether the given elements are pairwise comparable / pairwise incomparable.

Elements are integer indices in `0 .. n - 1` (negative ones count from the end), here and in `past`, `future` and `interval`; anything else raises `TypeError`, an index out of range `IndexError`.

### longest_chain

```py
def longest_chain(self) -> np.ndarray
```

A longest causal chain (indices, in order); its length is the poset's height. Of several, the
one ending at the first element (by index) of the largest rank, each step back taking the first
predecessor one rank below. Any labelling of the order (a matrix you pass need not be
time-labelled); computed on the bits, on every core for a causal matrix.

### layers

```py
def layers(self) -> list[np.ndarray]
```

Ranked layering: `layers[k]` holds the elements whose longest past-chain has length `k+1`
(sorted). Any labelling of the order; raises `ValueError` if the matrix has a cycle (a matrix
passed with `validate=False`).

### relation_fraction

```py
def relation_fraction(self) -> float
```

The fraction of element pairs that are causally related (`R / C(n, 2)`).

### myrheim_meyer_dimension

```py
def myrheim_meyer_dimension(self, dmin=1.0, dmax=8.0) -> float
```

The Myrheim–Meyer dimension estimate (searched for between `dmin` and `dmax`), inverting the relation fraction `f(d) = Γ(d+1)Γ(d/2)/(2Γ(3d/2))`. Unbiased for a sprinkled Minkowski diamond in any dimension; the statistical error shrinks like `1/sqrt(n)`. Raises `ValueError` when the relation fraction corresponds to no dimension between `dmin` and `dmax` (a set with no relations, a set denser than `dmin` allows) or the set has fewer than two elements: a search bound is never returned as an estimate.

### save / load

```py
def save(self, path) -> None
@staticmethod
def load(path) -> CausalSet
```

Save/load to/from the single-file `.pycauset` container.

### plot_embedding, plot_hasse, plot_causal_matrix

```python
def plot_embedding(self, **kwargs)
def plot_hasse(self, **kwargs)
def plot_causal_matrix(self, **kwargs)
```

The plots of [[docs/pycauset.vis/index.md|pycauset.vis]] for this causal set (Plotly figures;
`pip install "pycauset[plot]"`).

## Example

```python
import pycauset as pc

c = pc.causet(n=500, spacetime=pc.spacetime.MinkowskiDiamond(2), seed=42)
c.validate()
links = c.links()
d = c.myrheim_meyer_dimension()
```

## See also

- [[docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md|MinkowskiDiamond]]
- [[guides/Causal Sets.md|Causal Sets guide]]
- [[docs/functions/pycauset.causet.md|pc.causet]]
