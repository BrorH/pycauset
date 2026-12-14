"""Spacetimes to sprinkle causal sets into.

R1 offers the Minkowski causal diamond in any dimension; the rest of the spacetime library
(cylinders, boxes, de Sitter, FLRW, Schwarzschild, custom spacetimes) is parked in
`experimental/physics`. Sampling and causality are one native implementation
(`include/pycauset/causet/Spacetime.hpp`); this class only describes it.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from importlib import import_module

import numpy as np

_native = import_module("._pycauset", package=__package__)


class MinkowskiDiamond:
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

    def dimension(self) -> int:
        return self._native.dimension()

    # Equal when the same region (a loaded set's `spacetime` equals the original's), not by identity.
    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return self.dimension() == other.dimension()

    def __hash__(self) -> int:
        return hash((type(self).__name__, self.dimension()))

    def volume(self) -> float:
        """Spacetime volume of the diamond (1/2 in d = 2)."""
        return self._native.volume()

    def sprinkle(self, n: int, seed: int | str | None = None):
        """A causal set of `n` points sprinkled uniformly into the diamond (a Poisson sprinkling
        conditioned on n), labelled in time order.

        The set stores its points (n x d float64), not its causal matrix: `c.C` is computed from
        them. Products with vectors, the closures `C - C.T` and `C + C.T`, sums, links, ranks
        and the eigensolvers read the points; in 2D through a dominance chart, faster than the
        matrix's bits. An operation that reads every element builds the bits once and keeps
        them (with a `PyCausetPerformanceWarning` from 64 MiB of bits); the iterative
        eigensolvers build them themselves in 3D and 4D, where they pay for themselves within a
        few passes and fit in half the free memory. The points are the set's source, so `c.C` is
        read-only: `c.C[i, j] = ...` raises, `c.C.copy()` is writable.

        Args:
            n: the number of points.
            seed: an integer in [0, 2**64), a string, or None (a fresh random seed, kept as
                `c.seed`). The same spacetime, n and seed give the same points on every
                platform.
        """
        from .causet import CausalSet

        return CausalSet._sprinkled(self, n, seed)

    def is_causal(self, u: Sequence[float], v: Sequence[float]) -> bool:
        """True when point `u` is in the causal past of point `v`. Both are points of the region:
        `dimension()` coordinates each (t first); ValueError otherwise."""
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

    def _native_spacetime(self):
        return self._native

    def __reduce__(self):
        # Pickling (a CausalSet holds its spacetime): rebuilt from the dimension.
        return (type(self), (self.dimension(),))

    def __repr__(self) -> str:
        return f"MinkowskiDiamond(dimension={self.dimension()})"


def __dir__():
    # The public names only (the module's imports cluttered tab completion: math, np, operator, ...).
    return ["MinkowskiDiamond"]
