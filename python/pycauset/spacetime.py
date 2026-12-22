"""Spacetimes (and other spaces) to sprinkle causal sets into.

`MinkowskiDiamond(d)`, the Minkowski causal diamond in any dimension; `DeSitter` (the flat
patch) and `FLRW` (flat slices, a = t^p) on a diamond of their conformal chart; `KOrder(k)`, the
unit cube under the dominance order (its sprinkles are random k-orders). The rest of the
spacetime library (cylinders, global de Sitter, anti-de Sitter, ...) is parked in
`experimental/physics` while it is ported (issue #14). Sampling and causality are one native implementation each
(`include/pycauset/causet/Spacetime.hpp`); these classes only describe them.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from importlib import import_module
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .causet import CausalSet

_native = import_module("._pycauset", package=__package__)


_SPACES: dict = {}  # a saved set's space by its class name (persistence)

# The sampler: what turns (space, n, seed) into points. Any change to the points a seed gives
# (the seed derivation, causet._stream_seed; Sprinkler.cpp's blocks; the uniform mapping,
# Spacetime.hpp uniform01; a space's generate_point) is a new version. Files record it
# ("sampler"); tests/engine/test_sampler.py holds the points of version 2 and fails on any change.
# 1: std::uniform_real_distribution, one stream for every n (to 2026-12); 2: n and the space in
# the seed, PyCauset's own uniform mapping, MinkowskiDiamond sampled directly from d = 7.
# A change to one space's generate_point alone is that space's version (its _SAMPLER, the
# larger of the two counts): 3 for DeSitter and FLRW, whose eta is drawn from its density by
# slabs, not by one rejection over the diamond (2026-12-18).
_SAMPLER_VERSION = 2


def _sampler_version(space) -> int:
    """The sampler version of `space`'s points: the shared one, or the space's own if newer."""
    return max(_SAMPLER_VERSION, type(space)._SAMPLER)


def _rebuild(name: str, args: dict):
    """A space from its class name and constructor arguments (pickles and files)."""
    return _SPACES[name](**args)


class _Space:
    """What every space shares: a native implementation (`_native`), its arguments (`_args`,
    for equality, pickling and files), sprinkling and the pair test."""

    _native = None
    _SAMPLER = 0  # this space's own sampler version (_sampler_version), when newer than the shared one

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        _SPACES[cls.__name__] = cls

    def _args(self) -> tuple:
        return (self.dimension(),)

    def _file_args(self) -> dict:
        """The constructor's keyword arguments, for a file (persistence)."""
        return {"dimension": self.dimension()}

    def dimension(self) -> int:
        return self._native.dimension()

    # Equal when the same region (a loaded set's `spacetime` equals the original's), not by identity.
    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return self._args() == other._args()

    def __hash__(self) -> int:
        return hash((type(self).__name__,) + self._args())

    def volume(self) -> float:
        return self._native.volume()

    def log_volume(self) -> float:
        """The natural log of `volume()`, finite where the volume leaves the double range."""
        return math.log(self.volume())

    def sprinkle(self, n: int | None = None, seed: int | str | None = None, *,
                 density: float | None = None) -> CausalSet:
        """A causal set of `n` points sprinkled uniformly into the region (a Poisson sprinkling
        conditioned on n), or of a Poisson number of points at `density` (mean density times
        the volume), labelled in time order.

        The set stores its points (n x d float64), not its causal matrix: `c.C` is computed from
        them. Products with vectors, the closures `C - C.T` and `C + C.T`, sums, links, ranks
        and the eigensolvers read the points; in 2D through a dominance chart, faster than the
        matrix's bits. An operation that reads every element builds the bits once and keeps
        them (with a `PyCausetPerformanceWarning` from 64 MiB of bits); the iterative
        eigensolvers build them themselves in 3D and 4D, where they pay for themselves within a
        few passes and fit in half the free memory. The points are the set's source, so `c.C` is
        read-only: `c.C[i, j] = ...` raises, `c.C.copy()` is writable.

        Args:
            n: the number of points (or give `density`).
            seed: an integer in [0, 2**64), a string, or None (a fresh random seed, kept as
                `c.seed`). The same space, n and seed give the same points on every platform;
                sprinkles of different sizes (or into different spaces) with one seed are
                independent, not one contained in the other.
            density: the mean number of points per unit volume, instead of `n`: the number is
                drawn from a Poisson distribution with mean density * volume().
        """
        from .causet import CausalSet

        return CausalSet._sprinkled(self, n, seed, density)

    def is_causal(self, u: Sequence[float], v: Sequence[float]) -> bool:
        """True when point `u` precedes point `v`. Both are points of the region: `dimension()`
        coordinates each; ValueError otherwise."""
        pu, pv = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
        if pu.ndim != 1 or pv.ndim != 1:  # 2-D input is refused here, not by NumPy's scalar conversion
            raise ValueError(f"is_causal: a point is a sequence of coordinates (1-D), got {pu.ndim}-D and {pv.ndim}-D")
        pu, pv = pu.tolist(), pv.tolist()
        d = self.dimension()
        if len(pu) != d or len(pv) != d:  # 2-vectors in a 3D diamond were compared
            raise ValueError(
                f"is_causal: points of this {d}-dimensional region have {d} coordinates, "
                f"got {len(pu)} and {len(pv)}")
        return bool(self._native.causality(pu, pv))

    def _native_spacetime(self):
        return self._native

    def __reduce__(self):
        # Pickling (a CausalSet holds its spacetime): rebuilt from its arguments.
        return (_rebuild, (type(self).__name__, self._file_args()))


class MinkowskiDiamond(_Space):
    """The causal diamond between (t, x) = (0, 0) and (1, 0) in d-dimensional Minkowski space
    (c = 1): the points with |x| < min(t, 1 - t). Coordinates are (t, x_1, ..., x_{d-1}).

    Sprinkling is uniform in the diamond; `u` precedes `v` when
    (t_v - t_u)^2 > |x_v - x_u|^2 and t_v > t_u.
    """

    def __init__(self, dimension: int = 2):
        # An integer (NumPy's too, or a float holding one): int() made 2.5 a 2 and '3' a 3.
        from ._internal.coercion import as_count

        dimension = as_count(dimension, "MinkowskiDiamond: dimension")
        if dimension >= 2**31:  # past the engine's int: not pybind11's signature dump
            raise ValueError(f"MinkowskiDiamond: dimension {dimension} is too large")
        self._native = _native._MinkowskiDiamond(dimension)

    def volume(self) -> float:
        """Spacetime volume of the diamond (1/2 in d = 2); 0.0 past d ~ 400, where it is below
        the smallest double (`log_volume()` is finite there)."""
        return self._native.volume()

    def log_volume(self) -> float:
        """The natural log of the volume, finite in every dimension (the volume underflows past
        d ~ 400)."""
        return self._native.log_volume()

    def _inside(self, points) -> np.ndarray:
        """Whether each row of `points` (k x d) lies inside the diamond: |x| < min(t, 1 - t)."""
        t, x = points[:, 0], points[:, 1:]
        return np.sqrt(np.sum(x * x, axis=1)) < np.minimum(t, 1.0 - t)

    # Plot hooks (pycauset.vis): the outline of the region and the axis names. Coordinates
    # are already (t, x, ...), so no embedding transform.
    def boundary(self):
        """Outline paths, columns (t, x[, y]): the diamond in 2D; in 3D its rim circle and
        lines from the rim to both tips. None drawn above 3D."""
        d = self.dimension()
        if d == 2:
            return [np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 0.0], [0.5, -0.5], [0.0, 0.0]])]
        if d == 3:
            a = np.linspace(0.0, 2 * math.pi, 65)
            rim = np.column_stack((np.full_like(a, 0.5), 0.5 * np.cos(a), 0.5 * np.sin(a)))
            spokes = []
            for k in range(4):
                x, y = 0.5 * math.cos(k * math.pi / 2), 0.5 * math.sin(k * math.pi / 2)
                spokes.append(np.array([[0.0, 0.0, 0.0], [0.5, x, y], [1.0, 0.0, 0.0]]))
            return [rim] + spokes
        return []

    def display_axes(self):
        return ["t", "x", "y", "z"][: self.dimension()] if self.dimension() <= 4 else None

    def __repr__(self) -> str:
        return f"MinkowskiDiamond(dimension={self.dimension()})"


class _ConformalDiamond(_Space):
    """A conformally flat spacetime on the causal diamond of its conformal chart (the native
    ConformalDiamond): the order is Minkowski's in (eta, x), the volume element Omega(eta)^d."""

    _SAMPLER = 3  # eta from its density by slabs (Spacetime.cpp)

    def _make(self, dimension, q, c, eta0, eta1, name):
        from ._internal.coercion import as_count

        dimension = as_count(dimension, f"{name}: dimension")
        if dimension < 2 or dimension >= 2**31:
            raise ValueError(f"{name}: dimension must be at least 2, got {dimension}")
        self._eta = (float(eta0), float(eta1))
        self._native = _native._ConformalDiamond(dimension, float(q), float(c), *self._eta)

    def volume(self) -> float:
        """The spacetime volume of the region (the integral of Omega(eta)^d over the conformal
        diamond)."""
        return self._native.volume()

    def conformal_factor(self, eta):
        """Omega(eta), the conformal factor at conformal time `eta` (NumPy arrays too)."""
        return np.vectorize(self._native.omega, otypes=[float])(eta)

    def _inside(self, points) -> np.ndarray:
        t, x = points[:, 0], points[:, 1:]
        e0, e1 = self._eta
        return np.sqrt(np.sum(x * x, axis=1)) < np.minimum(t - e0, e1 - t)

    def boundary(self):
        """The conformal diamond's outline, as MinkowskiDiamond's, in (eta, x)."""
        e0, e1 = self._eta
        h = e1 - e0
        d = self.dimension()
        if d == 2:
            return [np.array([[e0, 0.0], [e0 + h / 2, h / 2], [e1, 0.0], [e0 + h / 2, -h / 2], [e0, 0.0]])]
        if d == 3:
            a = np.linspace(0.0, 2 * math.pi, 65)
            m = e0 + h / 2
            rim = np.column_stack((np.full_like(a, m), h / 2 * np.cos(a), h / 2 * np.sin(a)))
            spokes = []
            for k in range(4):
                x, y = h / 2 * math.cos(k * math.pi / 2), h / 2 * math.sin(k * math.pi / 2)
                spokes.append(np.array([[e0, 0.0, 0.0], [m, x, y], [e1, 0.0, 0.0]]))
            return [rim] + spokes
        return []

    def display_axes(self):
        return ["eta", "x", "y", "z"][: self.dimension()] if self.dimension() <= 4 else None


class DeSitter(_ConformalDiamond):
    """de Sitter spacetime's flat (Poincare, cosmological) patch,
    ds^2 = (ell / eta)^2 (-d eta^2 + dx^2) with conformal time eta < 0, on the causal diamond of the
    conformal chart between (eta0, 0) and (eta1, 0), eta0 < eta1 < 0. Coordinates are the
    conformal ones (eta, x_1, ..., x_{d-1}).

    The causal order is Minkowski's in (eta, x), so the pair test, the 2D dominance sweeps and
    everything else the diamond has apply unchanged; sprinkling is uniform in the de Sitter volume
    (ell / |eta|)^d d eta d^(d-1) x, so points crowd towards eta1 (later times).
    """

    def __init__(self, dimension: int = 2, eta0: float = -2.0, eta1: float = -1.0, ell: float = 1.0):
        if not (float(eta0) < float(eta1) < 0.0):
            raise ValueError(f"DeSitter: needs eta0 < eta1 < 0, got eta0={eta0}, eta1={eta1}")
        if not float(ell) > 0.0:
            raise ValueError(f"DeSitter: ell must be positive, got {ell}")
        self._ell = float(ell)
        self._make(dimension, -1.0, self._ell, eta0, eta1, "DeSitter")

    def _args(self) -> tuple:
        return (self.dimension(),) + self._eta + (self._ell,)

    def _file_args(self) -> dict:
        return {"dimension": self.dimension(), "eta0": self._eta[0], "eta1": self._eta[1], "ell": self._ell}

    def __repr__(self) -> str:
        return f"DeSitter(dimension={self.dimension()}, eta0={self._eta[0]}, eta1={self._eta[1]}, ell={self._ell})"


class FLRW(_ConformalDiamond):
    """A spatially flat FLRW universe with scale factor a(t) = t^p, 0 <= p < 1 (p = 1/2
    radiation, p = 2/3 matter, p = 0 Minkowski), in conformal time eta = t^(1-p) / (1-p) > 0:
    ds^2 = a(eta)^2 (-d eta^2 + dx^2), a(eta) = ((1-p) eta)^(p / (1-p)); on the causal diamond of
    the conformal chart between (eta0, 0) and (eta1, 0), 0 < eta0 < eta1. Coordinates are the
    conformal ones (eta, x_1, ..., x_{d-1}).

    The causal order is Minkowski's in (eta, x), as for `DeSitter`; sprinkling is uniform in the
    FLRW volume a(eta)^d d eta d^(d-1) x.
    """

    def __init__(self, dimension: int = 2, p: float = 2.0 / 3.0, eta0: float = 1.0, eta1: float = 2.0):
        p = float(p)
        if not 0.0 <= p < 1.0:
            raise ValueError(f"FLRW: p must be in [0, 1), got {p}")
        if not (0.0 < float(eta0) < float(eta1)):
            raise ValueError(f"FLRW: needs 0 < eta0 < eta1, got eta0={eta0}, eta1={eta1}")
        self._p = p
        q = p / (1.0 - p)
        self._make(dimension, q, (1.0 - p) ** q, eta0, eta1, "FLRW")

    def _args(self) -> tuple:
        return (self.dimension(), self._p) + self._eta

    def _file_args(self) -> dict:
        return {"dimension": self.dimension(), "p": self._p, "eta0": self._eta[0], "eta1": self._eta[1]}

    def __repr__(self) -> str:
        return f"FLRW(dimension={self.dimension()}, p={self._p}, eta0={self._eta[0]}, eta1={self._eta[1]})"


class KOrder(_Space):
    """The unit cube [0, 1)^k under the dominance order: `u` precedes `v` when every coordinate
    of `v` is larger than `u`'s. A sprinkle is a random k-order (the intersection of k random
    linear orders): `KOrder(2).sprinkle(n)` the random 2-orders (2D Minkowski in light-cone
    coordinates, without the diamond's shape), `KOrder(1)` a chain. Volume 1; labels in order of
    the first coordinate.

    Comparisons only, so the order is exact: no rounding near a light cone. In 2D the points
    answer products, sums and ranks through the same dominance sweeps as the 2D diamond.
    """

    def __init__(self, k: int = 2):
        from ._internal.coercion import as_count

        k = as_count(k, "KOrder: k")
        if k < 1:
            raise ValueError(f"KOrder: k must be at least 1, got {k}")
        if k >= 2**31:
            raise ValueError(f"KOrder: k {k} is too large")
        self._native = _native._DominanceCube(k)

    def volume(self) -> float:
        """1 (the unit cube)."""
        return 1.0

    def _inside(self, points) -> np.ndarray:
        """Whether each row of `points` lies in the cube [0, 1)^k."""
        return np.all((points >= 0.0) & (points < 1.0), axis=1)

    def boundary(self):
        """The square (k = 2) or the cube's edges (k = 3); none above."""
        k = self.dimension()
        if k == 2:
            return [np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]])]
        if k == 3:
            c = np.array([[a, b, d] for a in (0.0, 1.0) for b in (0.0, 1.0) for d in (0.0, 1.0)])
            return [np.array([c[i], c[j]]) for i in range(8) for j in range(i + 1, 8)
                    if np.sum(c[i] != c[j]) == 1]
        return []

    def display_axes(self):
        return [f"x{c}" for c in range(self.dimension())] if self.dimension() <= 4 else None

    def _file_args(self) -> dict:
        return {"k": self.dimension()}

    def __repr__(self) -> str:
        return f"KOrder(k={self.dimension()})"


def __dir__():
    # The public names only (the module's imports cluttered tab completion: math, np, operator, ...).
    return ["DeSitter", "FLRW", "KOrder", "MinkowskiDiamond"]
