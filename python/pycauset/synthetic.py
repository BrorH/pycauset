"""Synthetic poset generators: "a causet is just a poset".

These build valid causal orders directly (no continuum geometry), for testing,
pedagogy, and null models. Every generator returns a `CausalSet` whose order passes
`validate()` (reflexive-free, antisymmetric, transitive).

Cost: every generator but `antichain` builds its order as a dense n x n NumPy bool array
(n^2 bytes: 100 MB at n = 10,000, 10 GB at n = 100,000) before the engine stores it as bits,
and the order is validated (its length-2 paths counted). They are meant for orders of up to
some thousands of elements; sprinkle (`pycauset.causet`) for larger sets.
"""

from __future__ import annotations

import math
import numbers
import operator

import numpy as np

from .causet import CausalSet, _check_seed, _resolve_seed


def _size(n, what: str = "n") -> int:
    """A size argument: a non-negative integer, checked here so the message names the argument
    (NumPy's would be "negative dimensions are not allowed")."""
    if isinstance(n, (bool, np.bool_)):
        raise TypeError(f"{what} must be an integer, not bool ({n!r})")
    try:
        n = operator.index(n)
    except TypeError:
        raise TypeError(f"{what} must be an integer, not {type(n).__name__} ({n!r})") from None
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


def _transitive_closure(C: np.ndarray) -> np.ndarray:
    """Transitive closure of a strictly upper-triangular boolean matrix of direct relations.

    Rows from the last up: row i's closure is its direct successors and their (already closed)
    rows, O(n * relations) where Floyd-Warshall takes O(n^3).
    """
    C = np.asarray(C, dtype=bool)
    out = C.copy()
    for i in range(C.shape[0] - 2, -1, -1):
        succ = np.flatnonzero(C[i])
        if succ.size:
            out[i] |= out[succ].any(axis=0)
    return out


def _causet(C: np.ndarray, seed: int | None = None) -> CausalSet:
    """Wrap a dense (n, n) upper-triangular boolean order in a validated CausalSet; a random
    order keeps its generator's seed (`CausalSet.seed`)."""
    import pycauset as pc

    C = np.asarray(C, dtype=bool)
    n = C.shape[0]
    c = CausalSet(n=n, matrix=pc.causal_matrix(C), validate=True)
    if seed is not None:
        c._seed, c._seed_kept = seed, True
    return c


def chain(n: int) -> CausalSet:
    """The total order ``0 < 1 < ... < n-1``."""
    n = _size(n)
    return _causet(np.triu(np.ones((n, n), dtype=bool), 1))


def antichain(n: int) -> CausalSet:
    """The empty order (no relations)."""
    import pycauset as pc

    n = _size(n)
    # The empty bit triangle (n^2 / 8 bytes; no NumPy array), an order by definition.
    return CausalSet(n=n, matrix=pc.causal_matrix(n, populate=False), validate=False)


def transitive_percolation(p: float, n: int, seed=None) -> CausalSet:
    """Random causet from bond percolation on a total order (the classical model).

    Every pair ``i < j`` of ``0 .. n - 1`` is related with probability ``p``, independently,
    then the order is transitively closed. ``seed`` is an integer (0 .. 2**64 - 1, Python's or
    NumPy's), a string (hashed, as `pycauset.causet` does) or None (a fresh one); the set keeps
    it as ``seed``, so ``transitive_percolation(p, n, seed=c.seed)`` makes ``c`` again.
    """
    p, n, seed = _probability(p), _size(n), _resolve_seed(_check_seed(seed))
    rng = np.random.default_rng(seed)
    C = np.zeros((n, n), dtype=bool)
    for i in range(n):  # row by row: the same draws, in the same order, as pair by pair
        C[i, i + 1:] = rng.random(n - i - 1) < p
    return _causet(_transitive_closure(C), seed=seed)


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
    C = np.ones((n, n), dtype=bool)
    if dims:
        for x in np.unravel_index(np.arange(n), dims):  # one coordinate at a time
            C &= x[:, None] <= x[None, :]
    np.fill_diagonal(C, False)  # row-major labels: a < b implies label a < label b
    return _causet(C)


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
    except TypeError:  # an int or a flat list: "'int' object is not iterable" (VERIFY 205)
        raise TypeError("poset: relations must be a list of (i, j) pairs") from None
    for p in pairs:
        if len(p) != 2:
            raise ValueError(f"poset: each relation is a pair (i, j), got {p!r}")
    relations = [(_label(i), _label(j)) for i, j in pairs]
    if n is None:
        n = max((max(pair) for pair in relations), default=-1) + 1
    n = _size(n)
    C = np.zeros((n, n), dtype=bool)
    for i, j in relations:
        if not (0 <= i < n and 0 <= j < n):
            raise ValueError(f"poset: the pair ({i}, {j}) names an element outside 0 .. {n - 1}")
        if i >= j:
            raise ValueError(
                f"poset: the pair ({i}, {j}) has i >= j. Elements are labelled so that every relation "
                "goes from a smaller to a larger label (relabel the elements in an order compatible "
                "with the relations, for example a topological order)")
        C[i, j] = True
    return _causet(_transitive_closure(C))


__all__ = [
    "chain",
    "antichain",
    "transitive_percolation",
    "random_dag_order",
    "product_order",
    "poset",
]
