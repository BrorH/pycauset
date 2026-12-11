# pycauset.CausalSet

```py
class CausalSet(n=None, density=None, spacetime=None, seed=None, matrix=None, validate=True)
```

The `CausalSet` class represents a causal set, a discrete partial order. It is the primary object of PyCauset: a `TriangularMatrix` of dtype `bool` (the causal relations, one bit each) plus provenance (the spacetime and seed it was sprinkled from). Elements are labelled by time, so the matrix is strictly upper triangular.

## Parameters

*   **n** (*int, optional*): The number of elements to sprinkle. Either `n` or `density` is required, unless `matrix` is given.
*   **density** (*float, optional*): The sprinkling density; `n` is drawn as `Poisson(density × volume)`.
*   **spacetime** (*[[docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md|MinkowskiDiamond]], optional*): the region to sprinkle into. Defaults to the 2D diamond.
*   **seed** (*int | str, optional*): The random seed: an integer in `[0, 2**64)` (NumPy integers too) or a string. Defaults to a random seed. A float or a bool raises `TypeError`.
*   **matrix** (*PyCauset matrix of dtype bool, optional*): A pre-existing order (`True` is related), normally a causal matrix (`pc.causal_matrix(data)` makes one; `load()` passes one). If provided, sprinkling is skipped and its size is the set's. A matrix of another dtype raises `TypeError` (its values would be counted as relations: `pc.causal_matrix(M)` takes its non-zeros), and so does anything that is not a PyCauset matrix. `density` does not apply (`ValueError`); a `seed` needs the `spacetime` the matrix was sprinkled into (`ValueError` alone).
*   **validate** (*bool*): When `True` (default), a supplied `matrix` is validated as a strict partial order (O(n³) bit operations); given with a `spacetime` and a `seed`, it must be their sprinkle instead (`ValueError` otherwise: `coordinates()` would contradict the order), an O(n²) compare. `False` trusts it.

A `CausalSet` is not itself a matrix: pass `c.C` to the matrix functions (`pc.eigvalsh(c)` raises
`TypeError` saying so).

If a sprinkle needs more memory than the machine can allocate, `MemoryError` gives the bytes the
coordinates and the causal matrix need; so does an `n` (or a density's expected count) whose
coordinates are past what a process can address, before anything is allocated.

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

A causal set built from a matrix alone (`pc.causet(matrix=M)`, `CausalSet(n, matrix=M)`, `pc.synthetic`) was not sprinkled, but these two still answer: `spacetime` is the one given or the default 2D diamond (`MinkowskiDiamond(2)`, also in the repr), and `density` is `n` divided by that region's volume. Neither says anything about the order; only `seed` (`None`) shows that nothing was sprinkled.

### seed

```py
@property
def seed(self) -> int | None
```

The integer seed of the sprinkle: the one given, the integer a string seed stands for, or the one drawn when none was given. `pc.causet(n=c.n, spacetime=c.spacetime, seed=c.seed)` makes the same set again. For a random synthetic order (`pc.synthetic.transitive_percolation`, `random_dag_order`), the generator's seed: `transitive_percolation(p, c.n, seed=c.seed)` makes it again; `save` / `load` keep it while the matrix is unwritten. `None` for a set built from a matrix alone and for the other synthetic orders. The repr shows it.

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

Returns the spacetime coordinates of the elements, `(n, d)`, regenerated from `(spacetime, seed)` (the sprinkle's RNG stream) and time-labelled like the matrix; with `indices`, those elements' rows, `(len(indices), d)` (`(0, d)` for none). Indices follow the element rules below (integers, negative from the end; `TypeError` for a float or a bool, `IndexError` out of range). Raises `ValueError` above 100,000 elements unless `force=True`.

A causal set built from a matrix (`CausalSet(n, matrix=M)`, `pc.synthetic`) without both a `spacetime` and a `seed` has no coordinates:
there is no sprinkling to regenerate them from, so this raises `ValueError` (and so do
`plot_embedding` and `plot_hasse`; `plot_causal_matrix` works). A loaded causal set keeps what it
had when saved.

### pauli_jordan

```py
def pauli_jordan(self, d=None, density=None) -> AntiSymmetricMatrix
```

The Pauli-Jordan matrix iΔ of this set: `0.5j * (C - C.T)` in 2D, `1j * a * (L - L.T)` with
`a = sqrt(density) / (2 pi sqrt(6))` in 4D, a lazy complex128 view over the bits. `d` defaults to
the spacetime's dimension, `density` to the set's. The same as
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
`pc.to_numpy(L)` gives a NumPy array. Needs the causal matrix in time order (a strictly upper
triangular `TriangularMatrix` of dtype bool): a set built from another bool matrix (a dense one,
or an order in another labelling) raises `TypeError`.

Computed on the bits without forming `C @ C`, which needs a transitive order: raises
`ValueError` for a matrix that is not (passed with `validate=False`, or changed by writes into
`c.C`; `validate()` names a violation). The check costs n²/64 word operations.

### past / future

```py
def past(self, x) -> np.ndarray
def future(self, x) -> np.ndarray
```

Indices `i` with `i ≺ x` (`past`) or `x ≺ i` (`future`). O(n), like `layers` and
`longest_chain`: not subject to `set_export_max_bytes`.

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

The fraction of element pairs that are causally related (`R / C(n, 2)`): 1 for a chain, 0 for an
antichain of two or more elements, nan for a set of fewer than two elements (it has no pairs).

### myrheim_meyer_dimension

```py
def myrheim_meyer_dimension(self, dmin=1.0, dmax=8.0) -> float
```

The Myrheim–Meyer dimension estimate (searched for between `dmin` and `dmax`), inverting the relation fraction `f(d) = Γ(d+1)Γ(d/2)/(2Γ(3d/2))`. For a sprinkled Minkowski diamond the relation fraction is an unbiased estimate of `f(d)`; the dimension, `f` inverted, has a small positive bias at small `n` (`f` is convex: `d = 4` gives 4.03 on average at `n = 100`, a bias within the statistical error by `n = 400`). The statistical error shrinks like `1/sqrt(n)` (`d = 4`: a standard deviation of 0.24 at `n = 100`). Raises `ValueError` when the relation fraction corresponds to no dimension between `dmin` and `dmax` (a set with no relations, a set denser than `dmin` allows) or the set has fewer than two elements: a search bound is never returned as an estimate.

### save / load

```py
def save(self, path) -> None
@staticmethod
def load(path, *, verify=True) -> CausalSet
```

Save/load to/from the single-file `.pycauset` container. `load` checks the causal matrix
against the checksum saved with it and raises `ValueError` for a file changed or damaged since
(one flipped bit is another order); `verify=False` skips that read of the file, as
[[docs/functions/pycauset.load.md|pycauset.load]].

### plot_embedding, plot_hasse, plot_causal_matrix

```python
def plot_embedding(self, **kwargs)
def plot_hasse(self, **kwargs)
def plot_causal_matrix(self, **kwargs)
```

The plots of [[docs/pycauset.vis/index.md|pycauset.vis]] for this causal set (Plotly figures; plotly is installed with PyCauset).

## NumPy

A causal set is not an array: `pc.to_numpy(c)`, `pc.save_npy(c, path)`, `pc.save_npz(c, path)`
and `pc.convert_file` of a causal-set file to `.npy` / `.npz` raise `TypeError`. Export the
causal matrix, `c.C` (`np.asarray(c.C)`, `pc.save_npy(c.C, path)`). `np.asarray(c)` is NumPy's
0-d object array, as for any Python object (so causal sets can sit in object arrays and pandas
columns).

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
