"""Synthetic poset generators: "a causet is just a poset".

These build valid causal orders directly (no continuum geometry), for testing,
pedagogy, and null models. Every generator returns a `CausalSet` whose order passes
`validate()` (reflexive-free, antisymmetric, transitive).

Cost: the engine builds each order as its bits (n^2 / 16 bytes), closing the direct
relations transitively (about links x n / 64 word operations; Order Layer.md, the closure
family); no dense n x n array is made.
"""

from __future__ import annotations

import math
import numbers
import operator

import numpy as np

from ._internal.context import native as _native
from .causet import CausalSet, _check_seed, _resolve_seed, _stream_key

# The version of transitive percolation's draws (pair (i, j)'s from the stream key: Closure.cpp).
# A change to the draws or the key changes the sets a seed gives: bump it.
_PERCOLATION_VERSION = 1


def _size(n, what: str = "n") -> int:
    """A size argument: a non-negative integer, checked here so the message names the argument
    (NumPy's would be "negative dimensions are not allowed")."""
    from ._internal.coercion import as_count

    n = as_count(n, what)  # 1e3 is 1000; 2.8 and True raise
    if n < 0:
        raise ValueError(f"{what} must not be negative, got {n}")
    return n


def _probability(p) -> float:
    """A probability: a real number in [0, 1] (unchecked, p = 2 would relate every pair and
    p = -1 or nan none)."""
    if isinstance(p, (bool, np.bool_)) or not isinstance(p, numbers.Real):
        raise TypeError(f"p must be a real number, not {type(p).__name__} ({p!r})")
    if not 0.0 <= p <= 1.0:  # nan fails both comparisons
        raise ValueError(f"p must be a probability between 0 and 1, got {p!r}")
    return float(p)


def _causet(matrix, seed: int | None = None) -> CausalSet:
    """Wrap a closed causal matrix the engine made in a CausalSet (transitive by construction: not
    validated again); a random order keeps its generator's seed (`CausalSet.seed`)."""
    c = CausalSet(matrix=matrix, validate=False)
    if seed is not None:
        c._seed, c._seed_kept = seed, True
        c._matrix = c._matrix._read_only_view()  # its source is the generator and the seed
    return c


def _closed(n: int, src, dst) -> CausalSet:
    """The transitive closure of the direct relations src[k] < dst[k] (every src < dst, in
    0 .. n - 1), as a CausalSet: the pairs as edge lists, closed by the engine."""
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    key = np.unique(src * n + dst)  # sorted by row, then column; repeats once
    ptr = np.zeros(n + 1, dtype=np.uint64)
    np.cumsum(np.bincount(key // n, minlength=n), out=ptr[1:])
    edges = _native._Edges(n, ptr, (key % n).astype(np.uint32))
    return _causet(_native._closure(edges._matrix()))


def chain(n: int) -> CausalSet:
    """The total order ``0 < 1 < ... < n-1``."""
    n = _size(n)
    return _closed(n, np.arange(n - 1), np.arange(1, n))


def antichain(n: int) -> CausalSet:
    """The empty order (no relations)."""
    import pycauset as pc

    n = _size(n)
    # The empty bit triangle (n^2 / 8 bytes; no NumPy array), an order by definition.
    return CausalSet(matrix=pc.causal_matrix(n, populate=False), validate=False)


def transitive_percolation(p: float, n: int, seed=None) -> CausalSet:
    """Random causet from bond percolation on a total order (the classical model).

    Every pair ``i < j`` of ``0 .. n - 1`` is related with probability ``p`` (rounded down to a
    multiple of 2^-64), independently, then the order is transitively closed. ``seed`` is an
    integer (0 .. 2**64 - 1, Python's or NumPy's), a string (hashed, as `pycauset.causet` does) or
    None (a fresh one); the set keeps it as ``seed``, so
    ``transitive_percolation(p, n, seed=c.seed)`` makes ``c`` again.

    The pairs' draws are the engine's (integer arithmetic: the same set on every machine), from a
    key hashed from the seed, n and p, so sets of different sizes are independent.
    """
    p, n, seed = _probability(p), _size(n), _resolve_seed(_check_seed(seed))
    key = _stream_key(f"percolation v{_PERCOLATION_VERSION}", seed, n, repr(p))
    return _causet(_native._percolation(n, p, key), seed=seed)


def random_dag_order(p: float, n: int, seed=None) -> CausalSet:
    """Random acyclic upper-triangular edges + transitive closure (the raw random causet).

    The same model as `transitive_percolation` (also called the random graph order): the same
    arguments give the same set.
    """
    return transitive_percolation(p, n, seed)


def product_order(dims) -> CausalSet:
    """The grid poset (product of chains): one element per point of the grid
    ``range(dims[0]) x range(dims[1]) x ...``, labelled in row-major order, and ``a < b`` when
    every coordinate of ``a`` is ``<=`` that of ``b`` (and ``a != b``). ``product_order(())`` is
    the one-element set (the empty product). Its matrices (the Pauli-Jordan iD included) have
    exactly repeated eigenvalues, which the top-k eigen functions (``k=``) can return fewer
    times than they occur: use the full ``eigh`` / ``eigvalsh`` for them."""
    dims = tuple(_size(d, "a chain length in dims") for d in dims)
    n = math.prod(dims)
    if n == 0 or not dims:  # a chain of length 0; the empty product, one element
        return _closed(n, [], [])
    # The covers: a point and the point one step up in one coordinate (row-major labels: label
    # + stride), closed by the engine.
    label = np.arange(n)
    x = np.unravel_index(label, dims)
    src, dst = [], []
    for axis, stride in enumerate(np.cumprod((dims + (1,))[::-1])[-2::-1]):
        up = x[axis] + 1 < dims[axis]
        src.append(label[up])
        dst.append(label[up] + stride)
    return _closed(n, np.concatenate(src), np.concatenate(dst))


def _label(x) -> int:
    """An element index in a relation: an integer, not a bool (operator.index takes True as 1)."""
    if isinstance(x, (bool, np.bool_)):
        raise TypeError(f"poset: an element is an integer index, not bool ({x!r})")
    return operator.index(x)


def poset(relations, n=None) -> CausalSet:
    """An explicit user order from a list of ``(i, j)`` pairs (transitively closed).

    A pair ``(i, j)`` says element ``i`` precedes element ``j``. The labels must already be in
    an order compatible with the relations: ``i < j`` in every pair (a causal matrix is
    strictly upper triangular). A pair with ``i >= j``, or an index outside ``0 .. n - 1``,
    raises ``ValueError``; nothing is dropped. An index that is not an integer (a bool
    included) raises ``TypeError``.
    """
    try:
        pairs = [tuple(p) for p in relations]
    except TypeError:  # an int or a flat list is not a list of pairs
        raise TypeError("poset: relations must be a list of (i, j) pairs") from None
    for p in pairs:
        if len(p) != 2:
            raise ValueError(f"poset: each relation is a pair (i, j), got {p!r}")
    relations = [(_label(i), _label(j)) for i, j in pairs]
    if n is None:
        n = max((max(pair) for pair in relations), default=-1) + 1
    n = _size(n)
    for i, j in relations:
        if not (0 <= i < n and 0 <= j < n):
            raise ValueError(f"poset: the pair ({i}, {j}) names an element outside 0 .. {n - 1}")
        if i >= j:
            raise ValueError(
                f"poset: the pair ({i}, {j}) has i >= j. Elements are labelled so that every relation "
                "goes from a smaller to a larger label (relabel the elements in an order compatible "
                "with the relations, for example a topological order)")
    return _closed(n, [i for i, _ in relations], [j for _, j in relations])


__all__ = [
    "chain",
    "antichain",
    "transitive_percolation",
    "random_dag_order",
    "product_order",
    "poset",
]
