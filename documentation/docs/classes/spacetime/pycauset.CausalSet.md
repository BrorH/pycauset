# pycauset.CausalSet

```python
class pycauset.CausalSet(n=None, density=None, spacetime=None, seed=None, matrix=None, validate=True)
```

The `CausalSet` class represents a causal set, a discrete partial order. It is the primary object of PyCauset: a `TriangularMatrix` of dtype `bool` (the causal relations, one bit each) plus provenance (the spacetime and seed it was sprinkled from). Elements are labelled by time, so the matrix is strictly upper triangular.
[[docs/functions/pycauset.causet.md|pycauset.causet]] builds the same object (its arguments after
`n` are keyword-only).

## Parameters

*   **n** (*int or causal matrix, optional*): The number of elements to sprinkle. Either `n` or `density` is required, unless a matrix is given. A causal matrix as the first argument is the same as `matrix=` (`CausalSet(C)`, `pc.causet(C)`).
*   **density** (*float, optional*): The sprinkling density; `n` is drawn as `Poisson(density × volume)`.
*   **spacetime** (*[[docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md|MinkowskiDiamond]], optional*): the region to sprinkle into. Defaults to the 2D diamond.
*   **seed** (*int | str, optional*): The random seed: an integer in `[0, 2**64)` (NumPy integers too) or a string. Defaults to a random seed. A float or a bool raises `TypeError`.
*   **matrix** (*square matrix or 2-D array of 0 / 1, optional*): A pre-existing order instead of a sprinkle: a PyCauset matrix of any dtype, a NumPy array or nested lists, 1 where element `i` precedes element `j`. It must be naturally labelled: relations above the diagonal only (relabelling comes in a later release); relations below the diagonal raise `ValueError`, also with `validate=False`. PyCauset uses the strict relation (x ≺ y): set diagonal entries (the reflexive x ⪯ x) are dropped with a `PyCausetWarning`. Values other than 0 and 1 raise `ValueError` (`pc.causal_matrix(M)` takes the non-zeros as relations); a non-square matrix raises `ValueError`, data that is not 2-D `TypeError`. The set's causal matrix is a bool `TriangularMatrix`: a strictly upper triangular bool `TriangularMatrix` is used as it is (`c.C` is that object), anything else is converted. Its size is the set's; `density` does not apply (`ValueError`); a `seed` needs the `spacetime` the matrix was sprinkled into (`ValueError` alone).
*   **validate** (*bool*): When `True` (default), a supplied `matrix` is validated as a strict partial order (O(n³) bit operations); given with a `spacetime` and a `seed`, it must be their sprinkle instead (`ValueError` otherwise: `coordinates()` would contradict the order), an O(n²) compare. `False` trusts it: on a matrix that is not an order the results are not defined (`longest_chain` and `layers` assume transitivity, and `longest_chain` can return a chain that `is_chain` rejects; `links` raises `ValueError`).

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

Writing into it (`c.C[0, 5] = False`) makes the set another order. A write below the diagonal
raises `ValueError` (the matrix stays strictly upper triangular), and `validate()` checks that the
order is still transitive. A sprinkled set written to is no longer its sprinkle: from then on
`seed` is `None`, the repr shows no seed, and `coordinates()` raises `ValueError` (the sprinkle's
coordinates would contradict the order), as do `plot_embedding` and `plot_hasse`;
`plot_causal_matrix` still works. A pickled or copied set (`copy.deepcopy`) keeps this.

### L

```py
@property
def L(self) -> TriangularMatrix (bool)
```

The link matrix, the same as `links()`. It is computed on each access (bit work on `C`: about
5 s at n = 100,000), so keep it in a variable (`L = c.L`) to use it more than once.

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

A causal set built from a matrix alone (`pc.causet(C)`, `CausalSet(matrix=M)`, `pc.synthetic`) was not sprinkled, but these two still answer: `spacetime` is the one given or the default 2D diamond (`MinkowskiDiamond(2)`), and `density` is `n` divided by that region's volume. Neither says anything about the order; the repr, which names no spacetime for such a set (`<CausalSet n=8>`), shows that nothing was sprinkled.

### seed

```py
@property
def seed(self) -> int | None
```

The integer seed of the sprinkle: the one given, the integer a string seed stands for, or the one drawn when none was given. `pc.causet(n=c.n, spacetime=c.spacetime, seed=c.seed)` makes the same set again. For a random synthetic order (`pc.synthetic.transitive_percolation`, `random_dag_order`), the generator's seed: `transitive_percolation(p, c.n, seed=c.seed)` makes it again; `save` / `load` keep it while the matrix is unwritten. `None` for a set built from a matrix alone, for the other synthetic orders, and once the causal matrix has been written to (see `causal_matrix`). The repr shows it.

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

Returns the spacetime coordinates of the elements, `(n, d)`, regenerated from `(spacetime, seed)` (the sprinkle's RNG stream) and time-labelled like the matrix; with `indices`, those elements' rows, `(len(indices), d)` (`(0, d)` for none). Indices follow the element rules below (integers, negative from the end; `TypeError` for a float or a bool, `IndexError` out of range). Without `indices`, it raises `ValueError` above 100,000 elements unless `force=True`; with `indices` there is no limit.

A causal set built from a matrix (`pc.causet(C)`, `CausalSet(matrix=M)`, `pc.synthetic`) without both a `spacetime` and a `seed` has no coordinates:
there is no sprinkling to regenerate them from, so this raises `ValueError` (and so does
`plot_embedding`; `plot_hasse` draws such a set in layers, and `plot_causal_matrix` works). So
does a sprinkled set whose causal matrix was written to (see `causal_matrix`). A loaded causal
set keeps what it had when saved.

### pauli_jordan

```py
def pauli_jordan(self, d=None, density=None) -> AntiSymmetricMatrix
```

The Pauli-Jordan matrix iΔ of this set: `0.5j * (C - C.T)` in 2D, `1j * a * (L - L.T)` with
`a = sqrt(density) / (2 pi sqrt(6))` in 4D, a lazy complex128 view over the bits. `d` defaults to
the spacetime's dimension, `density` to the set's; a `d` other than 2 or 4 raises `ValueError`. The same as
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
`pc.to_numpy(L)` gives a NumPy array.

Computed on the bits without forming `C @ C`, which needs a transitive order: raises
`ValueError` for a matrix that is not (passed with `validate=False`, or changed by writes into
`c.C`; `validate()` names a violation). The check costs n²/64 word operations.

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
predecessor one rank below. Computed on the bits, on every core.

### layers

```py
def layers(self) -> list[np.ndarray]
```

Ranked layering: `layers[k]` holds the elements whose longest past-chain has length `k+1`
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

The Myrheim-Meyer dimension estimate (searched for between `dmin` and `dmax`), inverting the relation fraction `f(d) = Γ(d+1)Γ(d/2)/(2Γ(3d/2))`. For a sprinkled Minkowski diamond the relation fraction is an unbiased estimate of `f(d)`; the dimension, `f` inverted, has a small positive bias at small `n` (`f` is convex: `d = 4` gives 4.03 on average at `n = 100`, a bias within the statistical error by `n = 400`). The statistical error shrinks like `1/sqrt(n)` (`d = 4`: a standard deviation of 0.24 at `n = 100`). Raises `ValueError` when the relation fraction corresponds to no dimension between `dmin` and `dmax` (a set with no relations, a set denser than `dmin` allows) or the set has fewer than two elements: a search bound is never returned as an estimate.

### save / load

```py
def save(self, path) -> None
@staticmethod
def load(path, *, verify=False) -> CausalSet
```

Save/load to/from the single-file `.pycauset` container. `load` maps the file without reading
it; `verify=True` also checks the causal matrix against the checksum saved with it and raises
`ValueError` for a file changed or damaged since (one flipped bit is another order), as
[[docs/functions/pycauset.load.md|pycauset.load]].

### plot_embedding, plot_hasse, plot_causal_matrix

```python
def plot_embedding(self, **kwargs)
def plot_hasse(self, **kwargs)
def plot_causal_matrix(self, **kwargs)
```

The plots of [[docs/pycauset.vis/index.md|pycauset.vis]] for this causal set (Plotly figures; plotly is installed with PyCauset).
`plot_embedding` needs coordinates (see `coordinates`). `plot_hasse` places the elements at their
coordinates, or, for a set built from a matrix alone, in layers (each element at the height of the
longest chain ending at it). `plot_causal_matrix` works for every set.

## Printing, length and copies

`len(c)` is `c.n`. `repr(c)` is a summary line (`<CausalSet n=500 spacetime=MinkowskiDiamond(dimension=2) seed=42>`);
`str(c)` (and `print(c)`) adds the causal matrix, printed as bool matrices print: 1 and 0, or a
grid of blocks after `pc.set_bool_print("blocks")`
([[docs/functions/pycauset.set_bool_print.md|pycauset.set_bool_print]]).
Causal sets can be pickled and copied (`copy.deepcopy`).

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
print(repr(c))           # <CausalSet n=500 spacetime=MinkowskiDiamond(dimension=2) seed=42>
c.validate()             # a strict partial order: no exception
print(pc.sum(c.C))       # 60317 relations
L = c.L
print(type(L).__name__, L.sum())          # TriangularMatrix 2479 links
print(len(c.longest_chain()), len(c.layers()))   # 36 36
print(len(c.interval(0, 499)))            # 417 elements between the first and the last
print(round(c.myrheim_meyer_dimension(), 2))     # 2.04
```

## See also

- [[docs/functions/pycauset.causet.md|pycauset.causet]]: the usual way to make one
- [[docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md|MinkowskiDiamond]]: the region it is sprinkled into
- [[docs/functions/pycauset.synthetic.md|pycauset.synthetic]]: orders built without a spacetime
- [[docs/functions/pycauset.pauli_jordan.md|pycauset.pauli_jordan]]: its Pauli-Jordan matrix
- [[docs/classes/matrix/pycauset.TriangularMatrix.md|TriangularMatrix]]: the class of `C` and `L`
- [[docs/pycauset.vis/index.md|pycauset.vis]]: plots
- [[guides/Causal Sets.md|Causal Sets guide]], [[guides/Analyzing a Causal Set.md|Analyzing a Causal Set]]
