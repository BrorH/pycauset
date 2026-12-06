"""CausalSet: a finite causal order (a causal set), for R1 the sprinkled Minkowski diamond.

A `CausalSet` is a bit (dtype "bool") `TriangularMatrix` of causal relations plus provenance
(a spacetime and a seed). It carries the order methods (`links`, `past` / `future`,
`interval`, chains / antichains, layers), the Myrheim-Meyer dimension estimate and three
lightweight plots. Fields and the rest of the spacetime library are parked in
`experimental/physics`.

**Natural ordering (a core invariant).** Elements are labelled by time (ascending coordinate
0), so the causal matrix is strictly upper triangular: ``i < j`` whenever ``i`` precedes
``j``. That is the storage invariant the bit-packed engine relies on; `sprinkle` and the
`synthetic` generators obey it.
"""


import operator
import os
import random
from collections.abc import Sequence
from pathlib import Path

import numpy as _np  # a dependency (pyproject)

from ._internal.context import native as _native
from .spacetime import MinkowskiDiamond as _DefaultDiamond


def validate_causal_matrix(matrix, *, context: str = "causal matrix") -> None:
    """Validate that a causal matrix is a strict partial order.

    A causal set's order must be:
    * **reflexive-free**, no element is its own cause (zero diagonal);
    * **antisymmetric**, never both ``i ≺ j`` and ``j ≺ i``;
    * **transitive**, the matrix is the *closure*, not just the links (every
      length-2 path must be a direct relation).

    Raises ``ValueError`` with an actionable message on the first violation.
    """
    # In the engine: the matrix was exported to NumPy for the diagonal and antisymmetry tests
    # (NumPy behind a PyCauset call). Only a violation's position is exported.
    import warnings

    import pycauset as _pc

    M = matrix if isinstance(matrix, _native.MatrixBase) else _pc.matrix(_np.asarray(matrix, dtype=bool))
    if M.dtype != "bool":
        M = M != 0
    if len(M.shape) != 2 or M.shape[0] != M.shape[1]:
        raise ValueError(f"{context}: causal matrix must be square, got shape {M.shape}")

    if _pc.trace(M) != 0:
        raise ValueError(
            f"{context}: causal matrix must be reflexive-free (zero diagonal)"
        )

    if _pc.sum(M & M.T) != 0:
        raise ValueError(
            f"{context}: causal matrix must be antisymmetric "
            "(never both i \u227a j and j \u227a i)"
        )

    # Transitivity: a length-2 path (i -> k -> j) requires the direct relation i -> j. The
    # engine counts paths exactly (bit matrices multiply in int32, the intended promotion: its
    # notice is not for the caller); a uint8 NumPy product wrapped 256 paths to 0 and passed
    # intransitive orders.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", _pc.PyCausetDTypeWarning)
        bad = ((M @ M) > 0) & ~M
    if _pc.sum(bad) != 0:
        i, j = _np.argwhere(_np.asarray(bad))[0]
        raise ValueError(
            f"{context}: causal matrix is not transitive "
            f"(a length-2 path {int(i)} \u2192 \u22ef \u2192 {int(j)} has no direct relation)"
        )


class CausalSet:
    def __init__(
        self,
        n: int = None,
        density: float = None,
        spacetime=None,
        seed: int | str = None,
        matrix=None,
        validate: bool = True,
    ):
        """
        Initialize a CausalSet.

        Two ways:
        1. Sprinkling: provide 'n' (or 'density') and optionally 'spacetime' and 'seed'.
        2. From an order: provide 'matrix' (a causal matrix) with 'n' (load() does this).

        Natural ordering (core invariant): elements are labelled by time (ascending
        coordinate 0), so the causal matrix is strictly upper-triangular — ``i ≺ j``
        only when ``i < j``. Every causet produced here obeys this; a manually
        supplied ``matrix`` must already be in that form (only the upper triangle is
        stored).

        Args:
            n (int, optional): Number of elements.
            density (float, optional): Density of sprinkling. If provided, n is calculated as Poisson(density * volume).
            spacetime (pycauset.spacetime.MinkowskiDiamond, optional): the region to
                sprinkle into. Defaults to the 2D diamond.
            seed (int | str, optional): Random seed. Defaults to random.
            matrix (TriangularMatrix of dtype "bool", optional): Pre-existing matrix. If provided,
                sprinkling is skipped.
            validate (bool): When True (default), a supplied `matrix` is validated as a
                strict partial order (reflexive-free, antisymmetric, transitive).
        """
        # An embedding (coordinates) exists for a sprinkled causet, or for an order given with
        # the spacetime and seed it was sprinkled with (load passes them). A causet made from a
        # matrix alone has none: its coordinates were regenerated from a random seed and the
        # default diamond, unrelated to the order.
        self._embedded = matrix is None or (spacetime is not None and seed is not None)

        # Arguments are checked here, in words: a float n was truncated, a string converted, a
        # density next to n ignored, and a negative n or seed surfaced as the binding's
        # "incompatible function arguments".
        if spacetime is not None and not hasattr(spacetime, "volume"):
            raise TypeError(
                f"spacetime must be a region from pycauset.spacetime (for example MinkowskiDiamond(4)), "
                f"not {type(spacetime).__name__}")
        if n is not None:
            try:
                n = operator.index(n)
            except TypeError:
                raise TypeError(f"n must be an integer, not {type(n).__name__} ({n!r})") from None
            if n < 0:
                raise ValueError(f"n must not be negative, got {n}")
            if density is not None:
                raise ValueError("give n or density, not both (density draws n from a Poisson distribution)")
        if density is not None and not (isinstance(density, (int, float)) and 0 < density < float("inf")):
            raise ValueError(f"density must be a positive finite number, got {density!r}")
        if isinstance(seed, int) and not isinstance(seed, bool) and not 0 <= seed < 2**64:
            raise ValueError(f"an integer seed must be between 0 and 2**64 - 1, got {seed}")

        # --- Spacetime Setup ---
        self._spacetime = _DefaultDiamond(2) if spacetime is None else spacetime

        # --- Seed Setup ---
        if seed is None and matrix is not None:
            self._seed = 0  # nothing to seed (and the user's `random` stream stays untouched)
        elif seed is None:
            self._seed = random.randint(0, 2**63 - 1)
        elif isinstance(seed, int):
            self._seed = seed
        else:
            rng = random.Random(seed)
            self._seed = rng.randint(0, 2**63 - 1)

        # --- N / Density Setup ---
        if n is None and density is None and matrix is not None and hasattr(matrix, "rows"):
            n = matrix.rows()  # the order's size (it raised "Must provide either 'n' or 'density'")
        if n is not None:
            self._n = int(n)
        elif density is not None:
            rng = _np.random.default_rng(self._seed)
            volume = self._spacetime.volume()
            self._n = rng.poisson(density * volume)
        else:
            raise ValueError("Must provide either 'n' or 'density'.")

        # --- Matrix Generation / Assignment ---
        if matrix is not None:
            if hasattr(matrix, "rows") and hasattr(matrix, "cols"):
                if matrix.rows() != self._n or matrix.cols() != self._n:
                    raise ValueError(
                        f"Provided matrix shape ({matrix.rows()}, {matrix.cols()}) does not match n ({self._n})."
                    )
            else:
                raise TypeError(
                    f"matrix must be a PyCauset matrix (a strictly upper triangular bool matrix, "
                    f"e.g. pc.TriangularMatrix), not {type(matrix).__name__}; convert an array with pc.matrix first")
            self._matrix = matrix
            if validate:
                validate_causal_matrix(matrix, context="CausalSet(matrix=...)")
        else:
            self._matrix = _native._sprinkle(self._spacetime._native_spacetime(), self._n, self._seed)

    @property
    def causal_matrix(self):
        """The causal matrix (bit TriangularMatrix) representing the causal relations."""
        return self._matrix

    @property
    def C(self):
        """Alias for causal_matrix."""
        return self._matrix

    @property
    def n(self):
        """The number of elements in the causal set."""
        return self._n

    @property
    def N(self):
        """Alias for n."""
        return self._n

    @property
    def density(self):
        """The density of the sprinkling, calculated as N / Volume."""
        return self._n / self._spacetime.volume()

    @property
    def rho(self):
        """Alias for density."""
        return self.density

    @property
    def spacetime(self):
        return self._spacetime

    @property
    def seed(self):
        """The integer seed of the sprinkle (the one given, the one a string seed stands for,
        or the one drawn when none was given): `pc.causet(n=..., spacetime=..., seed=c.seed)`
        makes the same set again. None for a set built from a matrix alone."""
        return self._seed if self._embedded else None

    def validate(self) -> None:
        """Validate that the causal order is a strict partial order.

        Raises ``ValueError`` if the matrix is not reflexive-free, antisymmetric,
        and transitive.
        """
        validate_causal_matrix(self._matrix, context="CausalSet")

    # --- causal structure ---

    def links(self):
        """Transitive reduction (Hasse / link matrix): ``L = C & ~(C@C)``, a bool
        ``TriangularMatrix`` (packed bits, like the causal matrix)."""
        # Native bit kernel on the (validated, transitively closed) causal matrix. The former
        # NumPy uint8 product wrapped path counts of 256 to 0 and reported false links.
        # The engine's packed triangle itself (it was exported to a dense NumPy array: 8x the
        # memory of the bits, n^2 bytes).
        return _native._transitive_reduction(self._matrix)

    def _element(self, x) -> int:
        """`x` as an element's index: an integer in 0 .. n - 1 (negative counts from the end)."""
        try:
            i = operator.index(x)
        except TypeError:
            raise TypeError(f"an element is an integer index, not {type(x).__name__} ({x!r})") from None
        if not -self._n <= i < self._n:
            raise IndexError(f"element {i} is out of range for a causal set of {self._n} elements")
        return i % self._n if self._n else i

    def past(self, x):
        """Indices ``i`` with ``i \u227a x`` (column x of the causal matrix, O(n))."""
        return _np.flatnonzero(_np.asarray(self._matrix[:, self._element(x)]))

    def future(self, x):
        """Indices ``j`` with ``x \u227a j`` (row x of the causal matrix, O(n))."""
        return _np.flatnonzero(_np.asarray(self._matrix[self._element(x), :]))

    def interval(self, x, y):
        """Alexandrov interval ``I(x, y) = future(x) \u2229 past(y)``."""
        return _np.intersect1d(self.future(x), self.past(y))

    def is_chain(self, elements) -> bool:
        """True if every pair in `elements` is comparable."""
        elements = [self._element(e) for e in elements]
        C = self._matrix  # either direction (a matrix given by the user need not be time-labelled)
        for a in range(len(elements)):
            for b in range(a + 1, len(elements)):
                i, j = elements[a], elements[b]
                if not (C[i, j] or C[j, i]):
                    return False
        return True

    def is_antichain(self, elements) -> bool:
        """True if no pair in `elements` is comparable."""
        elements = [self._element(e) for e in elements]
        C = self._matrix  # either direction (a matrix given by the user need not be time-labelled)
        for a in range(len(elements)):
            for b in range(a + 1, len(elements)):
                i, j = elements[a], elements[b]
                if C[i, j] or C[j, i]:
                    return False
        return True

    def _bool_matrix(self):
        """The causal matrix as bool (a matrix given with another dtype: its nonzeros)."""
        C = self._matrix
        if not isinstance(C, _native.MatrixBase):
            import pycauset as _pc

            C = _pc.matrix(_np.asarray(C, dtype=bool))
        return C if C.dtype == "bool" else C != 0

    def longest_chain(self):
        """A longest causal chain (indices, in order); its length is the poset's height.

        Ties: the first element (by index) of the largest rank ends it, and each step back takes
        the first predecessor one rank below.
        """
        if self._n == 0:
            return _np.array([], dtype=int)
        # Native, on the bits (a Python loop over a dense NumPy copy assumed the elements were
        # time-labelled).
        return _native._longest_chain(self._bool_matrix()).astype(int, copy=False)

    def layers(self):
        """Ranked layering: ``layers[k]`` = elements whose longest past-chain has length ``k+1``."""
        if self._n == 0:
            return []
        rank = _native._chain_ranks(self._bool_matrix())
        order = _np.argsort(rank, kind="stable")
        counts = _np.bincount(rank)[1:]
        return [layer.astype(int, copy=False) for layer in _np.split(order, _np.cumsum(counts)[:-1])]

    # --- dimension estimators ---

    def relation_fraction(self) -> float:
        """Fraction of element pairs that are causally related: ``R / C(n, 2)``.

        This is a dimension-dependent statistic (1 in 0+1, 1/2 in 1+1, 1/10 in
        3+1, smaller in higher dimensions) and the basis of the Myrheim\u2013Meyer
        dimension estimator.
        """
        if self._n < 2:
            return 0.0
        R = int(_native.sum(self._matrix))  # popcount over the packed bits
        return R / (self._n * (self._n - 1) / 2)

    def myrheim_meyer_dimension(self, dmin: float = 1.0, dmax: float = 8.0) -> float:
        """Myrheim\u2013Meyer dimension estimate (inverts the relation fraction).

        Uses ``f(d) = \u0393(d+1) \u0393(d/2) / (2 \u0393(3d/2))``, the fraction of
        comparable pairs in d-dimensional Minkowski (f(1)=1, f(2)=1/2, f(4)=1/10) -
        and bisects on the measured relation fraction. Unbiased for a sprinkled Minkowski
        diamond in any dimension (statistical error ~ 1/sqrt(n)).

        The estimate is searched for between ``dmin`` and ``dmax``. When the measured fraction
        corresponds to no dimension in that range (a set with no relations at all, a set
        denser than ``dmin`` allows), this raises ``ValueError``: a search bound is never
        returned as if it were an estimate.
        """
        import math

        def fraction(d):
            return math.gamma(d + 1) * math.gamma(d / 2) / (2.0 * math.gamma(3 * d / 2))

        lo, hi = float(dmin), float(dmax)
        if not 0.0 < lo < hi:
            raise ValueError(f"myrheim_meyer_dimension: need 0 < dmin < dmax, got dmin={dmin}, dmax={dmax}")
        if self._n < 2:
            raise ValueError("myrheim_meyer_dimension: a set of fewer than two elements has no relation fraction")
        f = self.relation_fraction()
        if not fraction(hi) * (1 - 1e-12) <= f <= fraction(lo) * (1 + 1e-12):  # a chain is exactly dmin = 1
            raise ValueError(
                f"myrheim_meyer_dimension: the relation fraction {f:.6g} corresponds to no dimension between "
                f"dmin={dmin} (fraction {fraction(lo):.6g}) and dmax={dmax} (fraction {fraction(hi):.6g})")
        for _ in range(200):
            mid = (lo + hi) / 2.0
            fmid = math.gamma(mid + 1) * math.gamma(mid / 2) / (2.0 * math.gamma(3 * mid / 2))
            if fmid > f:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2.0

    # --- plots (pycauset.vis; lightweight, lazy Plotly import) ---

    def plot_embedding(self, **kwargs):
        """Scatter plot of the elements at their coordinates. Returns a Plotly Figure."""
        from .vis import plot_embedding
        return plot_embedding(self, **kwargs)

    def plot_hasse(self, **kwargs):
        """The Hasse diagram: elements at their coordinates, lines along the links."""
        from .vis import plot_hasse
        return plot_hasse(self, **kwargs)

    def plot_causal_matrix(self, **kwargs):
        """The causal matrix as a heatmap."""
        from .vis import plot_causal_matrix
        return plot_causal_matrix(self, **kwargs)

    def __repr__(self):
        seed = f" seed={self._seed}" if self._embedded else ""
        return f"<CausalSet n={self._n} spacetime={self._spacetime}{seed}>"

    def __len__(self):
        return self._n

    def coordinates(self, indices: Sequence[int] | None = None, force: bool = False):
        """
        Retrieve spacetime coordinates for specific elements.

        Coordinates are regenerated from the ``(spacetime, seed)`` provenance (the same RNG
        stream as the sprinkle), time-labelled like the matrix.

        Args:
            indices: List of element indices to retrieve, by the rules of `past` (integers,
                negative ones from the end; anything else TypeError, out of range IndexError).
                If None, retrieves all (subject to safety limits).
            force: If True, bypasses safety limits for large sets.

        Returns:
            numpy.ndarray: Array of shape (K, D) where K is number of indices (K = 0 too).
        """
        if not self._embedded:
            raise ValueError(
                "this causal set was built from a matrix: it has no coordinates (no sprinkling "
                "to regenerate them from). Plot its matrix (plot_causal_matrix) instead."
            )
        if indices is None and self.n > 100000 and not force:
            # (ValueError: it raised UserWarning, a Warning class, as an exception.)
            raise ValueError(
                f"CausalSet has {self.n} elements. Retrieving all coordinates is expensive. "
                "Use 'indices' to select a subset or set 'force=True' to proceed anyway."
            )

        # Each index is an element (int(i) truncated 0.9 to 0 and read a bool mask as 0 / 1; the
        # engine dropped an index out of range and a negative one raised the binding's message).
        indices = list(range(self.n)) if indices is None else [self._element(i) for i in indices]
        coords = _native._make_coordinates(self._spacetime._native_spacetime(), self._n, self._seed, indices)

        # (K, d) for K = 0 too (np.array of no rows has shape (0,)).
        return _np.array(coords, dtype=float).reshape(len(indices), self._spacetime.dimension())

    def save(self, path: str | os.PathLike):
        """Save the CausalSet to the single-file `.pycauset` container."""
        import pycauset as _pycauset
        _pycauset.save(self, Path(path))

    @staticmethod
    def load(path: str | os.PathLike) -> 'CausalSet':
        """Load a CausalSet from the single-file `.pycauset` container."""
        import pycauset as _pycauset
        obj = _pycauset.load(Path(path))
        if not isinstance(obj, CausalSet):
            raise ValueError("file did not contain a CausalSet")
        return obj
