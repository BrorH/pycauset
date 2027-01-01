"""CausalSet: a finite causal order (a causal set): sprinkled points of a spacetime
(`spacetime.sprinkle`), or an order given as a causal matrix or a poset string.

A `CausalSet` is its causal matrix (a bit `TriangularMatrix`, built from the points of a
sprinkle when an operation needs its bits) plus provenance (a spacetime and a seed). It
carries the order methods (`links`, `past` / `future`,
`interval`, chains / antichains, layers), the Myrheim-Meyer dimension estimate and three
lightweight plots. Fields and the rest of the spacetime library are parked in
`experimental/physics`.

**Natural ordering (a core invariant).** Elements are labelled by time (ascending coordinate
0), so the causal matrix is strictly upper triangular: ``i < j`` whenever ``i`` precedes
``j``. That is the storage invariant the bit-packed engine relies on; `sprinkle` and the
`synthetic` generators obey it.
"""


import math
import numbers
import operator
import os
import random
import re
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as _np  # a dependency (pyproject)

from ._internal.context import native as _native
from .spacetime import MinkowskiDiamond as _DefaultDiamond
from .spacetime import _Space


def validate_causal_matrix(matrix, *, context: str = "causal matrix") -> None:
    """Validate that a causal matrix is a strict partial order.

    A causal set's order must be:
    * **reflexive-free**, no element is its own cause (zero diagonal);
    * **antisymmetric**, never both ``i ≺ j`` and ``j ≺ i``;
    * **transitive**, the matrix is the *closure*, not just the links (every
      length-2 path must be a direct relation).

    Raises ``ValueError`` with an actionable message on the first violation.
    """
    # The tests run in the engine; only one row of the violation's matrix is exported, to name
    # the position of the first violation.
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

    # The messages are ASCII: a Windows console in cp1252 could not print the arrows and the
    # precedes sign (UnicodeEncodeError in place of the error).
    if _pc.sum(M & M.T) != 0:
        raise ValueError(
            f"{context}: causal matrix must be antisymmetric "
            "(never both i -> j and j -> i)"
        )

    # Transitivity: a length-2 path (i -> k -> j) requires the direct relation i -> j. The
    # engine counts paths exactly (bit matrices multiply in int32, the intended promotion: its
    # notice is not for the caller); a uint8 NumPy product wrapped 256 paths to 0 and passed
    # intransitive orders.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", _pc.PyCausetDTypeWarning)
        bad = ((M @ M) > 0) & ~M
    if _pc.sum(bad) != 0:
        # The first row with a violation, by bisection over the engine's row sums.
        lo, hi = 0, M.shape[0] - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if _pc.sum(bad[lo : mid + 1, :]) != 0:
                hi = mid
            else:
                lo = mid + 1
        i = lo
        j = int(_np.flatnonzero(_np.asarray(bad[i : i + 1, :]))[0])
        raise ValueError(
            f"{context}: causal matrix is not transitive "
            f"(a length-2 path {int(i)} -> ... -> {int(j)} has no direct relation): list every relation "
            f"the order implies (its transitive closure)"
        )


def _order_bits(data, context: str):
    """`data` as given for a causal matrix (`pc.causet(C)`, `CausalSet(matrix=...)`,
    `pc.natural_labelling`): a square matrix or 2-D array of 0 / 1 (1: related), as a bool
    matrix of the strict relation, and whether it is `data` itself.

    PyCauset uses the strict relation (x < y; the computational standard: `C @ C` counts the
    elements strictly between two). A set diagonal entry (the reflexive x <= x of the
    definition of a causal set, or any other) is dropped with a warning that says so."""
    import pycauset as _pc

    if isinstance(data, _native.MatrixBase):
        M = data
    else:
        try:
            M = _pc.matrix(data)
        except (TypeError, ValueError) as e:
            raise TypeError(f"{context}: the causal matrix must be a square 2-D matrix or array of 0 / 1, "
                            f"not {type(data).__name__} ({e})") from None
    if len(M.shape) != 2 or M.shape[0] != M.shape[1]:
        raise ValueError(f"{context}: a causal matrix must be square, got shape {tuple(M.shape)}")
    n = int(M.shape[0])
    nonbinary, lower = _native._causal_input_check(M)
    if nonbinary:
        raise ValueError(f"{context}: a causal matrix holds 0 and 1 only (1: related), this one other values "
                         f"(pc.causal_matrix(data) takes the non-zeros as relations)")
    B = M if M.dtype == "bool" else (M != 0)
    diagonal = int(_pc.trace(B)) if lower else 0  # (lower: an entry set on or below the diagonal)
    if diagonal:
        from ._internal.warnings import PyCausetWarning, warn

        warn(f"{context}: PyCauset uses the strict causal relation (x < y, a zero diagonal); the "
             f"{diagonal} diagonal entr{'y' if diagonal == 1 else 'ies'} set in this matrix "
             f"{'is' if diagonal == 1 else 'are'} dropped", PyCausetWarning)
        B = B ^ (B & _pc.identity(n, dtype=bool))  # the set diagonal entries cleared
    return B


def _order_matrix(data, context: str):
    """The causal matrix of `data` as given to `pc.causet(C)` / `CausalSet(matrix=...)`
    (`_order_bits`), naturally labelled (relations above the diagonal only): relations below it
    are refused, pointing to `pc.natural_labelling`. A strictly upper triangular bool matrix is
    used as it is (no copy)."""
    import warnings

    import pycauset as _pc

    B = _order_bits(data, context)
    if _native._causal_input_check(B)[1]:
        raise ValueError(
            f"{context}: the matrix has relations below the diagonal, so its labelling is not natural "
            f"(i < j in the order only when i < j as labels); relabel it first: "
            f"C, labels = pc.natural_labelling(M), then pc.causet(C, labels=labels)")
    if B is data and isinstance(data, _pc.TriangularMatrix):
        return data
    with warnings.catch_warnings():  # the diagonal and the lower triangle are checked above
        warnings.simplefilter("ignore", _pc.PyCausetWarning)
        return _pc.causal_matrix(B)


def _labels_array(labels, n: int, context: str):
    """`labels` as the read-only array a set keeps (n distinct integers, int64, or n distinct
    strings, the names a poset string gives), or None."""
    if labels is None:
        return None
    try:
        a = _np.array(labels)
    except Exception as e:  # noqa: BLE001 (any object: the message names it)
        raise TypeError(f"{context}: labels must be a sequence of integers or strings ({e})") from None
    if a.ndim != 1 or len(a) != n:
        raise ValueError(f"{context}: labels must be {n} integers or strings, one per element, got shape {a.shape}")
    if n and a.dtype.kind == "U":
        a = a.astype(str)
    elif a.dtype == bool or not _np.issubdtype(a.dtype, _np.integer):
        raise TypeError(f"{context}: labels must be integers or strings, not {a.dtype}")
    else:
        a = a.astype(_np.int64)
    if len(_np.unique(a)) != n:
        raise ValueError(f"{context}: labels must be distinct")
    a.flags.writeable = False
    return a


_POSET_SYMBOLS = re.compile(r"(<=|>=|≤|≥|<|>|=)")


def _poset_string(text: str):
    """The order a poset string writes, as `(C, labels)`: `C` its causal matrix (closed and
    naturally labelled), `labels[k]` the identifier of the element at index `k` (strings, or
    the integers themselves when every identifier is one).

    The rules (the maintainer's, documentation/guides/Causal Sets.md states them for users):
    spaces are ignored; commas separate claims; a claim is `A x B` or a chain `A x B x C ...`
    (each adjacent pair a relation), x one of `<`, `>`, `=`; identifiers are numbered by first
    appearance, or are the indices themselves when all are integers (0, 1, ...: the numbers
    not named are elements with no relations); `A = B` makes the one named first (the lower
    number) the name of both. PyCauset uses the strict relation: `<=`, `>=`, `≤`, `≥` are read
    as `<` and `>` (their reflexive part, `x <= x`, dropped) with a warning that says so. The
    relations that follow are added (the transitive closure); a cycle, `a < a` included, is
    not an order and raises."""
    import pycauset as _pc

    claims = "".join(text.split()).split(",")  # rule 1: spaces are invisible; rule 2: commas
    chains = []  # per claim, its identifiers and the symbols between them
    for k, claim in enumerate(claims):
        parts = _POSET_SYMBOLS.split(claim)
        names, symbols = parts[0::2], parts[1::2]
        if len(names) < 2 or not all(names):
            what = f"claim {k + 1}, {claim!r}" if claim else f"claim {k + 1} is empty"
            raise ValueError(
                f"poset string: {what}: a claim is A < B (or a chain A < B < C ...), with a name on each "
                f"side of every <, > or =; write A = A to name an element with no relations")
        chains.append((names, symbols))

    order = list(dict.fromkeys(name for names, _ in chains for name in names))  # first appearance
    integers = all(name.isdecimal() and name.isascii() for name in order)
    key = {name: int(name) if integers else i for i, name in enumerate(order)}

    # Rule 6: A = B names both by the one named first (the lower number), everywhere.
    parent = {name: name for name in order}

    def find(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    for names, symbols in chains:
        for a, x, b in zip(names, symbols, names[1:]):
            if x == "=":
                a, b = find(a), find(b)
                if key[b] < key[a]:
                    a, b = b, a
                parent[b] = a

    if integers:  # rule 5's exception: the integers are the indices
        # A number merged into another by = is no element of its own (rule 7: one element);
        # the numbers not named at all are elements with no relations.
        merged = {key[name] for name in order if find(name) != name}
        kept = [i for i in range(max(key.values()) + 1) if i not in merged]
        position = {i: k for k, i in enumerate(kept)}
        n = len(kept)
        index = {name: position[key[find(name)]] for name in order}
        labels = None if not merged else _np.array(kept, dtype=_np.int64)
    else:
        kept = [name for name in order if find(name) == name]
        position = {name: i for i, name in enumerate(kept)}
        n = len(kept)
        index = {name: position[find(name)] for name in order}
        labels = _np.array(kept, dtype=str)
    M = _np.zeros((n, n), dtype=bool)
    loose = []  # the non-strict symbols written
    for names, symbols in chains:
        for a, x, b in zip(names, symbols, names[1:]):
            if x == "=":
                continue
            strict = x in ("<", ">")
            if not strict:
                loose.append(x)
            if x in (">", ">=", "≥"):
                a, b = b, a
            if index[a] == index[b]:
                if strict:  # x < x: a cycle of one
                    raise ValueError(f"poset string: {a} < {b} says an element precedes itself"
                                     + (f" ({a} and {b} are one element by =)" if a != b else "")
                                     + ", so it is not an order")
                continue  # x <= x: the reflexive part, not stored
            M[index[a], index[b]] = True
    if loose:
        from ._internal.warnings import PyCausetWarning, warn

        used = ", ".join(dict.fromkeys(loose))
        warn(f"poset string: PyCauset uses the strict relation (x < y) everywhere, so {used} "
             f"{'was' if len(set(loose)) == 1 else 'were'} read as < or > (x <= x is not stored); "
             f"write < and > to silence this", PyCausetWarning)

    try:
        C, perm = _pc.natural_labelling(M)
    except ValueError as e:  # a cycle, in indices: name it in the user's identifiers
        if labels is None:
            raise ValueError(f"poset string: {e}".replace("natural_labelling: ", "")) from None
        message = re.sub(r"\(([\d <]+)\)", lambda m: "(" + " < ".join(
            labels[int(i)] for i in m.group(1).split(" < ")) + ")", str(e), count=1)
        raise ValueError(f"poset string: {message}".replace("natural_labelling: ", "")) from None
    perm = _np.asarray(perm)
    closed = _native._closure(C)  # natural_labelling relabels; the relations implied are added here
    if labels is not None:
        labels = labels[perm]
    elif not _np.array_equal(perm, _np.arange(n)):
        labels = perm
    return closed, labels


def _check_seed(seed):
    """A user's seed as an int or a str (None as it is): TypeError for any other type. NumPy
    integers were refused by random.Random, 1.0 seeded another set than 1, and True was kept as
    the seed."""
    if seed is None or isinstance(seed, str):
        return seed
    if isinstance(seed, (bool, _np.bool_)):
        raise TypeError(f"seed must be an integer or a string, not {type(seed).__name__} ({seed!r})")
    try:
        return operator.index(seed)
    except TypeError:
        raise TypeError(f"seed must be an integer or a string, not {type(seed).__name__} ({seed!r})") from None


def _resolve_seed(seed) -> int:
    """The integer a seed stands for (one rule for sprinkling and the random synthetic orders):
    an integer as it is (0 .. 2**64 - 1; a NumPy integer too), None a fresh one from `random`,
    anything else `random` takes (a string, bytes, a float) hashed to one."""
    if isinstance(seed, _np.integer):
        seed = int(seed)  # `random` refuses NumPy integers (the synthetic orders took them)
    if isinstance(seed, int):
        if not isinstance(seed, bool) and not 0 <= seed < 2**64:
            raise ValueError(f"an integer seed must be between 0 and 2**64 - 1, got {seed}")
        return seed
    if seed is None:
        return random.randint(0, 2**63 - 1)
    return random.Random(seed).randint(0, 2**63 - 1)


def _stream_key(what: str, seed: int, n: int, args: str) -> int:
    """A generator's stream key from the user's seed: SHA-256 of a fixed text naming the generator
    and its version (`what`), the seed, n and the generator's other arguments (`args`, a fixed
    text), so sets of different sizes or arguments are independent; the same on every platform."""
    import hashlib

    text = f"pycauset {what}|{int(seed)}|{int(n)}|{args}"
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


def _stream_seed(seed: int, n: int, spacetime) -> int:
    """The sampler's seed for sprinkling `n` points into `spacetime` with the user's `seed`: a
    hash of all three and the sampler version, so sprinkles of different sizes (or into
    different spaces) are independent; with one stream for every n, `sprinkle(1000, seed=1)`
    was the first 1000 points of `sprinkle(4000, seed=1)`. The space is its class and arguments,
    floats as Python's shortest repr."""
    import json

    from .spacetime import _sampler_version

    args = json.dumps(spacetime._file_args(), sort_keys=True)
    return _stream_key(f"sprinkle v{_sampler_version(spacetime)}", seed, n, f"{type(spacetime).__name__}|{args}")


class CausalSet:
    def __init__(self, order=None, *, matrix=None, spacetime=None, validate: bool = True, labels=None):
        """
        A causal set built from a given order. A sprinkle is `spacetime.sprinkle(n)` (a set of
        stored points); this builds a set from:

        1. a causal matrix, as the first argument or as `matrix`;
        2. a poset string, as the first argument (`"a < b, b < c"`; the rules are in
           the Notes of the function `pc.causet`).

        Natural ordering (core invariant): elements are labelled by time, so the causal matrix
        is strictly upper-triangular (``i < j`` only when ``i < j``); a supplied matrix must
        already be in that form (only the upper triangle is stored).

        Args:
            order (causal matrix or str): the order (see `matrix`), or a poset string.
            matrix (square matrix or 2-D array of 0 / 1): the order (1 is related), naturally
                labelled (relations above the diagonal); the strict relation (a set diagonal
                entry is dropped with a warning).
            spacetime (a region from pycauset.spacetime, optional): only recorded
                (`c.spacetime`, and the dimension `pauli_jordan` takes by default); the set has
                no coordinates.
            validate (bool): When True (default), the matrix is checked to be a strict partial
                order (reflexive-free, antisymmetric, transitive).
            labels (sequence of int or str, optional): the elements' labels by index (n
                distinct integers or strings; `c.labels`), such as the labels
                `pc.natural_labelling` returns. Defaults to range(n).
        """
        self._seed_kept = False  # True for a random synthetic order (its generator's seed)
        self._seed = 0
        self._points = None  # the stored points (st.sprinkle, load): coordinates and the order's relation
        self._labels = None  # the elements' labels after a relabelling move (None: range(n))

        if isinstance(order, numbers.Real) and not isinstance(order, (bool, _np.bool_)):  # 1000, 1e3
            raise TypeError(
                "a causal set of n sprinkled elements is spacetime.sprinkle(n) (for example "
                "pycauset.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=1)); CausalSet and causet "
                "build a set from a causal matrix or a poset string")
        if isinstance(spacetime, type):  # the class: "missing 1 required positional argument: 'self'"
            raise TypeError(f"spacetime must be a spacetime, such as {spacetime.__name__}(4), not the class")
        if spacetime is not None and not isinstance(spacetime, _Space):
            raise TypeError(
                f"spacetime must be a region from pycauset.spacetime (for example MinkowskiDiamond(4)), "
                f"not {type(spacetime).__name__}")
        if order is not None and matrix is not None:
            raise ValueError("give the order once: as the first argument or as matrix=, not both")
        if isinstance(order, str) and _POSET_SYMBOLS.search(order):  # pc.causet("a < b, b < c")
            if labels is not None:
                raise ValueError("a poset string gives the order and its labels: pass it alone (no labels)")
            matrix, labels = _poset_string(order)
            validate = False  # closed and naturally labelled by construction
        elif order is not None:
            matrix = order  # pc.causet(C): a causal matrix as the first argument
        if matrix is None:
            raise ValueError(
                "a causal set needs its order: a causal matrix or a poset string (a sprinkle is "
                "spacetime.sprinkle(n))")
        # A matrix of other values (3 * C, -C) is refused: the methods computed on its values.
        matrix = _order_matrix(matrix, "CausalSet(matrix)")
        if matrix.rows() != matrix.cols():
            raise ValueError(f"a causal matrix must be square, got shape ({matrix.rows()}, {matrix.cols()})")
        self._spacetime = _DefaultDiamond(2) if spacetime is None else spacetime
        self._n = int(matrix.rows())
        # The set's source: the matrix itself (editable, kept an order: `_require_order`).
        self._matrix = matrix._order_view()
        if validate:
            validate_causal_matrix(matrix, context="CausalSet(matrix=...)")
        self._labels = _labels_array(labels, self._n, "CausalSet(labels=...)")

    @classmethod
    def _from_points(cls, spacetime, points, seed, matrix=None):
        """A set of stored points (`st.sprinkle`, `load`): `points` an `_EmbeddedPoints` of
        `spacetime` in natural labelling, `seed` the sprinkle's (None when the points were not
        sprinkled), `matrix` their causal matrix's stored bits when kept (a file saved with
        `keep_matrix=True`). Otherwise `c.C` is the causal matrix of the points: its bits are
        built only by an operation that needs them (documentation/internals/Order Layer.md)."""
        self = cls.__new__(cls)
        self._spacetime = spacetime
        self._points = points
        self._labels = None
        self._n = len(points)
        self._seed_kept = seed is not None
        self._seed = 0 if seed is None else int(seed)
        self._matrix = (_native._relation_matrix(points) if matrix is None else matrix._read_only_view())
        return self

    @classmethod
    def _sprinkled(cls, spacetime, n, seed=None, density=None):
        """`spacetime.sprinkle(n, seed, density=)`: n points (or a Poisson number at `density`)
        drawn uniformly in the region, stored."""
        from ._internal.coercion import as_count

        seed = _resolve_seed(_check_seed(seed))
        d = spacetime.dimension()
        if density is not None:
            if n is not None:
                raise ValueError("give n or density, not both (density draws n from a Poisson distribution)")
            # NumPy's scalars (np.float32(50.0), np.int64(50)) were refused as "not positive".
            if isinstance(density, (bool, _np.bool_)) or not isinstance(density, numbers.Real):
                raise TypeError(f"density must be a real number, not {type(density).__name__} ({density!r})")
            if not 0 < float(density) < float("inf"):
                raise ValueError(f"density must be a positive finite number, got {density!r}")
            volume = spacetime.volume()
            # In log space where the volume underflows (past d ~ 400 a density sprinkle gave n = 0).
            mean = float(density) * volume if volume > 0.0 else math.exp(math.log(float(density)) +
                                                                           spacetime.log_volume())
            # A mean past what a process can address: the documented MemoryError, not NumPy's
            # "lam value too large".
            if mean * d * 8 > sys.maxsize:
                raise MemoryError(f"sprinkling {mean:.3g} elements needs {mean * d * 8:.3g} bytes for the "
                                  f"points, more than a process can address")
            n = int(_np.random.default_rng(seed).poisson(mean))
        elif n is None:
            raise TypeError("sprinkle: give the number of points n, or density=")
        if isinstance(n, (bool, _np.bool_)) or isinstance(n, (str, bytes)):
            raise TypeError(f"n must be an integer, not {type(n).__name__} ({n!r})")
        n = as_count(n, "n")  # 1e3 is 1000; 2.8 raises
        if n < 0:
            raise ValueError(f"n must not be negative, got {n}")
        if n * d * 8 > sys.maxsize:
            raise MemoryError(f"sprinkling {n:.0f} elements needs {n * d * 8:.3g} bytes "
                              f"for the points, more than a process can address")
        try:
            points = _native._sprinkle_points(spacetime._native_spacetime(), n, _stream_seed(seed, n, spacetime))
        except MemoryError as e:
            raise MemoryError(f"sprinkling {n} elements needs {n * d * 8:.3g} bytes for "
                              f"the points, more than this machine could allocate ({e})") from None
        return cls._from_points(spacetime, points, seed)

    @property
    def causal_matrix(self):
        """The causal matrix (bit TriangularMatrix) representing the causal relations."""
        return self._matrix

    @property
    def C(self):
        """Alias for causal_matrix."""
        return self._matrix

    @property
    def L(self):
        """The link matrix, `links()`: computed on the first access (bit work on C) and kept with
        the set, so later accesses return it at once."""
        return self.links()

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
        """The density of the sprinkling, n / the spacetime's volume. A set built from a matrix
        alone was not sprinkled: it reports n / the volume of its `spacetime` (the default 2D
        diamond unless one was given), a number that says nothing about the order. A set made by
        `restrict` keeps the density of the set it came from."""
        density = getattr(self, "_density", None)
        if density is not None:
            return density
        volume = self._spacetime.volume()
        if volume > 0.0 or self._n == 0:
            return self._n / volume if volume > 0.0 else 0.0
        # In log space: the volume underflows past d ~ 400 (n / 0 raised ZeroDivisionError);
        # inf where the density itself is past the double range.
        log_density = math.log(self._n) - self._spacetime.log_volume()
        return math.exp(log_density) if log_density < 709.0 else math.inf

    @property
    def rho(self):
        """Alias for density."""
        return self.density

    @property
    def spacetime(self):
        """The region the set was sprinkled into. A set built from a matrix (every
        `pc.synthetic` set too) was not sprinkled: it reports the spacetime it was given, or the
        default 2D diamond, which says nothing about the order."""
        return self._spacetime

    @property
    def seed(self):
        """The integer seed of the sprinkle (the one given, the one a string seed stands for,
        or the one drawn when none was given): `c.spacetime.sprinkle(c.n, seed=c.seed)` makes
        the same set again, on every platform. A file saved by a PyCauset whose sampler drew
        other points from the seed loads without it (None, with a warning). For a random
        synthetic order (`pycauset.synthetic`), its generator's seed
        (`transitive_percolation(p, n, seed=c.seed)` makes it again). None for a set built from
        a matrix alone and for the other synthetic orders."""
        return self._seed if self._seed_kept else None

    _drawn = None  # where the set was drawn (`drawn`): None unless the builder made it

    @property
    def drawn(self):
        """Where the set was drawn, as a note: "Drawn with pc.build()" for a set `pc.build`
        returned (one drawn or changed in the page), "Drawn in the online causal set builder"
        for a file the documentation site's builder saved; None for any other set. It travels
        with the set: through `pc.save` and `pc.load` (`pc.info(path)["drawn"]`), copies and
        pickles. It is a debugging aid, never read by PyCauset: ``c.drawn = None`` removes it
        (from the next save on)."""
        return self._drawn

    @drawn.setter
    def drawn(self, note):
        if note is not None and not isinstance(note, str):
            raise TypeError(f"drawn: a str or None, not {type(note).__name__}")
        self._drawn = note or None

    @property
    def labels(self):
        """The elements' labels, by index: ``labels[k]`` is the label of the element at index
        ``k`` (indices follow time order: ``i < j`` whenever ``i`` precedes ``j``). ``range(n)``
        unless labels were given (`pc.causet(C, labels=...)`, as `pc.natural_labelling` returns
        them), the set was written as a poset string (`pc.causet("a < b")`: its names), or a
        move through `coordinates()` passed an element past another in time (the set is then
        re-sorted by time, and each element keeps its label): then a read-only array, int64, or
        str for names."""
        if self._labels is None:
            return range(self._n)
        out = self._labels.view()
        out.flags.writeable = False
        return out

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_order_checked"] = self._matrix._order_checked
        if self._points is not None:
            # The points travel (and the bits, when they are built: a copy keeps the work done).
            state["_points"] = _np.array(self._points.coordinates)
            state["_matrix"] = None if self._matrix._pending else self._matrix
        return state

    def __setstate__(self, state):
        state = dict(state)
        checked = state.pop("_order_checked", True)
        points = state.get("_points")
        if points is not None:
            space = state["_spacetime"]._native_spacetime()
            state["_points"] = _native._EmbeddedPoints(space, points)
            matrix = state["_matrix"]
            state["_matrix"] = _native._relation_matrix(state["_points"]) if matrix is None else matrix
        self.__dict__.update(state)
        self.__dict__.setdefault("_labels", None)
        # A copied matrix is a new object: the copy's write policy is the set's (its source).
        if self._points is not None or self._seed_kept:
            self._matrix = self._matrix._read_only_view()
        else:
            self._matrix = self._matrix._order_view()
            self._matrix._set_order_checked(checked)

    def validate(self) -> None:
        """Validate that the causal order is a strict partial order.

        Raises ``ValueError`` if the matrix is not reflexive-free, antisymmetric,
        and transitive.
        """
        validate_causal_matrix(self._matrix, context="CausalSet")
        if self._matrix.writeable:
            self._matrix._set_order_checked()

    def _require_order(self) -> None:
        """The causal matrix of a set made from a matrix is its source and can be written to. A
        single element written (`c.C[i, j] = v`) is checked on the way in; any other write (a
        slice, an in-place operation) is checked here, once, before the next calculation that
        needs an order: ValueError naming the violation (the matrix stays as written)."""
        if not self._matrix._order_checked:
            validate_causal_matrix(self._matrix, context="CausalSet (its matrix was written to)")
            self._matrix._set_order_checked()

    # --- causal structure ---

    def pauli_jordan(self, d: int | None = None, density: float | None = None):
        """The Pauli-Jordan matrix iΔ of this set, a lazy complex128 view over the bits of C (2D) or
        of the links (4D); `pycauset.pauli_jordan` has the details. `d` defaults to the
        spacetime's dimension, `density` to this set's."""
        from ._internal.api.construct import _pauli_jordan_of

        d = self._spacetime.dimension() if d is None else d  # (checked by _pauli_jordan_of)
        # A set built from a matrix has no density of its own (n over a placeholder region's
        # volume): d = 4 then needs density= (it used that number without a word).
        own = self.density if (self._points is not None and d == 4) else None
        self._require_order()
        return _pauli_jordan_of(self._matrix, d, own if density is None else density, self.links)

    def links(self):
        """Transitive reduction (Hasse / link matrix): ``L = C & ~(C @ C > 0)``, the pairs
        ``i \u227a j`` with nothing between them, a bool ``TriangularMatrix`` (packed bits, like
        the causal matrix).

        Raises ``ValueError`` if the order is not transitive (a matrix passed with
        ``validate=False``, or changed by writes into ``c.C``); ``validate()`` names a violation.
        """
        # Native bit kernel on the transitively closed causal matrix: it ORs the futures of the
        # links only (~ #links * n / 64 words a row, not the n^3 / 64 of C @ C), which is the
        # formula for a transitive order only, so it checks transitivity on the way (n / 64
        # words a row) and raises for an order that is not (wrong links otherwise; a NumPy uint8 product would wrap
        # path counts of 256 to 0 and report false links).
        # The engine's packed triangle itself (no export to a dense NumPy array: 8x the
        # memory of the bits, n^2 bytes).
        self._require_order()
        try:
            return _native._transitive_reduction(self._matrix)
        except TypeError:  # the kernel's own refusal named an internal function
            raise TypeError(
                f"links() needs the causal matrix in time order (a strictly upper triangular "
                f"TriangularMatrix of dtype bool, as pc.causal_matrix makes); this set's matrix is a "
                f"{type(self._matrix).__name__}: label the elements in time order and build the set "
                f"from pc.causal_matrix(...)") from None

    def interval_abundances(self, kmax: int | None = None):
        """The interval abundances: ``N[k]``, the number of related pairs ``x \u227a y`` whose
        interval ``I(x, y)`` holds exactly ``k`` elements, for ``k = 0 .. kmax`` (``N[0]`` is the
        number of links). An int64 NumPy array of ``kmax + 1`` counts (``kmax`` at most ``n - 2``,
        the most an interval can hold; all of them by default).

        A small `kmax` is faster on a dense order (2D, 3D): each row's future is walked counting
        only the elements that hold at most `kmax`, and a pair stops counting once it holds more
        (2D n = 80,000: 1.3 s for `kmax=0`, 10 s for all of them). Computed once per set
        (kept with the causal matrix's derived values); rows and columns of the bits are read, so a
        set of points builds its bits first when they fit in memory.
        """
        n = self._n
        top = max(n - 2, 0)
        if kmax is None:
            kmax = top
        else:
            kmax = operator.index(kmax)
            if kmax < 0:
                raise ValueError(f"interval_abundances: kmax must be >= 0, got {kmax}")
        if n < 2:
            return _np.zeros(min(kmax, top) + 1, dtype=_np.int64)
        self._require_order()
        counts, _ = _native._interval_counts(self._matrix, min(kmax, top), 0)
        return counts

    def interval_layers(self, count: int):
        """The first `count` layer relations: ``layers[k]`` holds the pairs ``x \u227a y`` whose
        interval has exactly ``k`` elements (``layers[0]`` is the links), each a read-only bool
        ``TriangularMatrix`` held as lists of its pairs, like `links()`: products, sums and
        closures (``Lk - Lk.T``) read the lists. The Benincasa-Dowker operators are sums of
        these with fixed coefficients. Computed once per set, with the abundances up to
        ``count - 1``.
        """
        count = operator.index(count)
        if count < 0:
            raise ValueError(f"interval_layers: count must be >= 0, got {count}")
        if count == 0:
            return []
        self._require_order()
        _, mats = _native._interval_counts(self._matrix, count - 1, count)
        return list(mats)

    def _element(self, x) -> int:
        """`x` as an element's index: an integer in 0 .. n - 1 (negative counts from the end)."""
        if isinstance(x, (bool, _np.bool_)):  # True was element 1
            raise TypeError(f"an element is an integer index, not {type(x).__name__} ({x!r})")
        try:
            i = operator.index(x)
        except TypeError:
            raise TypeError(f"an element is an integer index, not {type(x).__name__} ({x!r})") from None
        if not -self._n <= i < self._n:
            raise IndexError(f"element {i} is out of range for a causal set of {self._n} elements")
        return i % self._n if self._n else i

    def _line(self, i, column):
        """Row i (column False) or column i (True) of the causal matrix as NumPy bools: O(n) by
        contract, like layers() and longest_chain(), so not subject to set_export_max_bytes. From
        the order's relation: the points of a set whose bits are not built answer without them."""
        if _native._is_order_matrix(self._matrix):
            return _native._order_line(self._matrix, i, column)
        from ._internal.export_guard import own_values  # a matrix given in another form (validated, not time-labelled)

        return own_values(self._matrix[:, i] if column else self._matrix[i, :])

    def past(self, x):
        """Indices ``i`` with ``i \u227a x`` (column x of the causal matrix, O(n))."""
        return _np.flatnonzero(self._line(self._element(x), True))

    def future(self, x):
        """Indices ``j`` with ``x \u227a j`` (row x of the causal matrix, O(n))."""
        return _np.flatnonzero(self._line(self._element(x), False))

    def interval(self, x, y):
        """Alexandrov interval ``I(x, y) = future(x) \u2229 past(y)``."""
        # One pass over row x and column y (intersect1d of the two index lists sorted them:
        # 15-23x NumPy's `C[x] & C[:, y]`).
        x, y = self._element(x), self._element(y)
        return _np.flatnonzero(self._line(x, False) & self._line(y, True))

    def restrict(self, elements) -> 'CausalSet':
        """The sub-causal set on `elements`: a new `CausalSet` whose order is this one's between
        those elements (``x \u227a y`` in it exactly when ``x \u227a y`` here). For example
        ``c.restrict(c.interval(x, y))``, an Alexandrov interval as a set of its own, or
        ``c.restrict(c.past(x))``.

        `elements` are indices (any order, repeats ignored); the new set lists them in increasing
        order, so it stays naturally labelled, and keeps their labels (``new.labels[k]`` is the
        label of its k-th element here). A set with coordinates keeps them: the new set holds the
        chosen points (its bits are not built), in the same spacetime, at this set's density
        (``density`` and the 4D `pauli_jordan` use it). Any other set gets the bits of the
        sub-order (m^2 / 2 bit reads for m elements).
        """
        idx = _np.array(sorted({self._element(e) for e in elements}), dtype=_np.int64)
        m = len(idx)
        labels = _np.asarray(self._labels if self._labels is not None else _np.arange(self._n))[idx]
        if self._points is not None:
            coords = _np.ascontiguousarray(self._coordinate_array()[idx]) if m else _np.zeros(
                (0, self._spacetime.dimension()))
            points = _native._EmbeddedPoints(self._spacetime._native_spacetime(), coords)
            out = CausalSet._from_points(self._spacetime, points, None)
            out._density = self.density
        else:
            self._require_order()
            bits = _native._restrict_bits(self._matrix, idx)
            out = CausalSet(matrix=bits, spacetime=self._spacetime, validate=False)
            out._matrix._set_order_checked()  # a sub-order of an order is one
        out._labels = None if _np.array_equal(labels, _np.arange(m)) else labels
        return out

    def _distinct(self, elements) -> list:
        """The elements as distinct indices: a set of elements (a repeated one made
        is_chain([2, 2]) False, as if 2 were not comparable with itself)."""
        return list(dict.fromkeys(self._element(e) for e in elements))

    def is_chain(self, elements) -> bool:
        """True if every pair of the (distinct) `elements` is comparable."""
        elements = self._distinct(elements)
        C = self._matrix  # either direction (a matrix given by the user need not be time-labelled)
        for a in range(len(elements)):
            for b in range(a + 1, len(elements)):
                i, j = elements[a], elements[b]
                if not (C[i, j] or C[j, i]):
                    return False
        return True

    def is_antichain(self, elements) -> bool:
        """True if no pair of the (distinct) `elements` is comparable."""
        elements = self._distinct(elements)
        C = self._matrix  # either direction (a matrix given by the user need not be time-labelled)
        for a in range(len(elements)):
            for b in range(a + 1, len(elements)):
                i, j = elements[a], elements[b]
                if C[i, j] or C[j, i]:
                    return False
        return True

    def longest_chain(self):
        """A longest causal chain (indices, in order); its length is the poset's height.

        Ties: the first element (by index) of the largest rank ends it, and each step back takes
        the first predecessor one rank below.
        """
        if self._n == 0:
            return _np.array([], dtype=int)
        # Native, on the bits (a Python loop over a dense NumPy copy assumed the elements were
        # time-labelled).
        self._require_order()
        return _native._longest_chain(self._matrix).astype(int, copy=False)

    def layers(self):
        """Ranked layering: ``layers[k]`` = elements whose longest past-chain has length ``k+1``."""
        if self._n == 0:
            return []
        self._require_order()
        rank = _native._chain_ranks(self._matrix)
        order = _np.argsort(rank, kind="stable")
        counts = _np.bincount(rank)[1:]
        return [layer.astype(int, copy=False) for layer in _np.split(order, _np.cumsum(counts)[:-1])]

    # --- dimension estimators ---

    def relation_fraction(self) -> float:
        """Fraction of element pairs that are causally related: ``R / C(n, 2)``.

        This is a dimension-dependent statistic (1 in 0+1, 1/2 in 1+1, 1/10 in
        3+1, smaller in higher dimensions) and the basis of the Myrheim\u2013Meyer
        dimension estimator. A set of fewer than two elements has no pairs: nan (0 / 0, as NumPy
        divides).
        """
        if self._n < 2:
            return float("nan")  # it was 0.0, the fraction of an antichain
        self._require_order()
        R = int(_native.sum(self._matrix))  # popcount over the packed bits
        return R / (self._n * (self._n - 1) / 2)

    def myrheim_meyer_dimension(self, dmin: float = 1.0, dmax: float = 8.0) -> float:
        """Myrheim\u2013Meyer dimension estimate (inverts the relation fraction).

        Uses ``f(d) = \u0393(d+1) \u0393(d/2) / (2 \u0393(3d/2))``, the fraction of
        comparable pairs in d-dimensional Minkowski (f(1)=1, f(2)=1/2, f(4)=1/10) -
        and bisects on the measured relation fraction. For a sprinkled Minkowski diamond the
        relation fraction is an unbiased estimate of f(d); the dimension, f inverted, has a small
        positive bias at small n (f is convex: d = 4 gives 4.03 on average at n = 100, a bias
        within the statistical error by n = 400). The statistical error shrinks like 1/sqrt(n)
        (d = 4: a standard deviation of 0.24 at n = 100).

        The estimate is searched for between ``dmin`` and ``dmax``. When the measured fraction
        corresponds to no dimension in that range (a set with no relations at all, a set
        denser than ``dmin`` allows), this raises ``ValueError``: a search bound is never
        returned as if it were an estimate.
        """
        import math

        def fraction(d):
            # In logarithms: gamma(3d/2) overflowed from d = 115 ("math range error"; f -> 0, so a
            # large dmax is a fair call).
            return math.exp(math.lgamma(d + 1) + math.lgamma(d / 2) - math.lgamma(3 * d / 2)) / 2.0

        for name, b in (("dmin", dmin), ("dmax", dmax)):  # float('1') took a string
            if isinstance(b, (bool, _np.bool_)) or not isinstance(b, numbers.Real):
                raise TypeError(
                    f"myrheim_meyer_dimension: {name} must be a real number, not {type(b).__name__} ({b!r})")
        lo, hi = float(dmin), float(dmax)
        if not (math.isfinite(lo) and math.isfinite(hi)):  # inf gave "fraction nan"
            raise ValueError(f"myrheim_meyer_dimension: dmin and dmax must be finite, got dmin={dmin}, dmax={dmax}")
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
            fmid = fraction(mid)
            if fmid > f:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2.0

    # --- plots (pycauset.vis; lightweight, lazy Plotly import) ---

    def build(self, *, open_browser: bool = True):
        """Open this set in the causal set builder (`pc.build(c)`); returns the set sent back
        from the page (a new set), or None when cancelled."""
        from ._internal.api.build import build

        return build(self, open_browser=open_browser)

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

    def __str__(self):
        """The summary line, then the causal matrix's values as NumPy prints them."""
        return f"{self!r}\n{self._matrix}"

    def __repr__(self):
        seed = f" seed={self._seed}" if self._seed_kept else ""
        # A set built from a causal matrix alone came from no spacetime: none is named.
        where = f" points in {self._spacetime}" if self._points is not None else ""
        return f"<CausalSet n={self._n}{where}{seed}>"

    def __len__(self):
        return self._n

    def coordinates(self, indices: Sequence[int] | None = None):
        """
        The elements' spacetime coordinates, rows in label (time) order, columns (t, x, ...).

        Without `indices`: the set's coordinates as a live `Coordinates` array (n x d). It reads
        like a NumPy array (`np.asarray`, indexing, arithmetic) and always shows the current
        points; writing to it moves points, and the order follows (`Coordinates`). With
        `indices`: a NumPy copy of those elements' rows, (len(indices), d).

        Args:
            indices: element indices, by the rules of `past` (integers, negative ones from the
                end; anything else TypeError, out of range IndexError).

        Raises:
            ValueError: a set built from a matrix alone has no coordinates (its source is the
                matrix: edit `c.C`).
        """
        if self._points is None:
            raise ValueError(
                "this causal set was built from a matrix: it has no coordinates (its order was given, "
                "not sprinkled). Plot its matrix (plot_causal_matrix) or edit its order through c.C instead."
            )
        if indices is None:
            return Coordinates(self)
        rows = [self._element(i) for i in indices]
        if not rows:
            return _np.empty((0, self._spacetime.dimension()))
        return _np.array(self._points.coordinates[rows])  # a copy of the rows asked for

    def _coordinate_array(self):
        """All coordinates, n x d: a read-only view of the stored points (no copy)."""
        return self._points.coordinates

    def _move(self, coords, changed) -> None:
        """Make `coords` (all n x d, a new array) the set's points, `changed` the elements whose
        rows differ (sorted): the write behind `Coordinates.__setitem__`. The points are the
        set's source, so the order follows them: `c.C` becomes the causal matrix of the new
        points (a new matrix; one taken before keeps the old order). Without a relabelling,
        nothing is built while its bits are not built, otherwise the changed rows and columns
        are made again on a copy of them (`_moved_matrix`). A point moved past another in time
        re-sorts the set by time (stable: equal times keep their order), each element keeping
        its label (`labels`); the bits are then built again only when needed. The seed is
        dropped: the points are not its sprinkle."""
        if not len(changed):
            return
        new = coords[changed]
        if not _np.isfinite(new).all():
            raise ValueError("coordinates must be finite")
        outside = ~self._spacetime._inside(new)
        if outside.any():
            k = int(_np.flatnonzero(outside)[0])
            raise ValueError(f"the point {new[k].tolist()} for element {changed[k]} is not inside {self._spacetime!r}")
        t = coords[:, 0]
        space = self._spacetime._native_spacetime()
        if (t[1:] < t[:-1]).any():  # out of time order: relabel
            order = _np.argsort(t, kind="stable")
            labels = _np.arange(self._n, dtype=_np.int64) if self._labels is None else self._labels
            points = _native._EmbeddedPoints(space, _np.ascontiguousarray(coords[order]))
            matrix = _native._relation_matrix(points)
            self._labels = _np.array(labels[order])
            from ._internal.warnings import PyCausetWarning, warn

            shifted = _np.flatnonzero(order != _np.arange(self._n))
            k = int(changed[0])
            now = int(_np.flatnonzero(order == k)[0])
            warn(f"this write moved points past others in time, so the set was relabelled to keep "
                 f"indices in time order: {shifted.size} elements changed index (element {k} is now "
                 f"{now}); c.labels[i] is the label of the element at index i", PyCausetWarning)
        else:
            points = _native._EmbeddedPoints(space, coords)
            matrix = _native._moved_matrix(self._matrix, points, [int(i) for i in changed])
        self._matrix = matrix
        self._points = points
        self._seed_kept = False

    def save(self, path: str | os.PathLike, *, keep_matrix: bool = False, attrs: dict | None = None):
        """Save the CausalSet to the single-file `.pycauset` container (`keep_matrix`: as
        `pycauset.save`, the bits of a set of stored points too; `attrs`: your notes, as
        `pycauset.save`)."""
        import pycauset as _pycauset
        _pycauset.save(self, Path(path), keep_matrix=keep_matrix, attrs=attrs)

    @staticmethod
    def load(path: str | os.PathLike, *, verify: bool = False) -> 'CausalSet':
        """Load a CausalSet from the single-file `.pycauset` container (`verify`: as
        `pycauset.load`; True checks the causal matrix against the checksum saved with it, off
        by default)."""
        import pycauset as _pycauset
        obj = _pycauset.load(Path(path), verify=verify)
        if not isinstance(obj, CausalSet):
            raise ValueError("file did not contain a CausalSet")
        return obj


class Coordinates:
    """The coordinates of a sprinkled causal set, live: `c.coordinates()`.

    An n x d array of float64 (rows by index, in time order; columns (t, x, ...)) that always shows the
    set's current points: `np.asarray(X)` (no copy: read-only), `X[i]`, `X[:, 0]`, `X.shape`,
    arithmetic (`X + 1`) and NumPy functions give NumPy arrays and numbers.

    Writing to it moves points, and the set's order follows: `X[i] = (t, x)`, `X[i, 1] = 0.1`,
    `X[:, 1] *= 0.5`, `X[mask] = rows`. `c.C` becomes the causal matrix of the new points (a new
    matrix; one taken before keeps the old order). If the bits of `c.C` were built, only the
    moved elements' rows and columns are made again; otherwise nothing is built. The seed
    becomes None. Each write is checked first and refused as a whole (ValueError) when a point
    would leave the region or is not finite.

    A point moved past another in time re-sorts the set by time: indices follow time order, so
    the elements between change index, and each keeps its label (`c.labels[k]` is the label of
    the element now at index k). Such a write warns (`PyCausetWarning`, saying how many
    elements changed index). The bits of `c.C` are then built again only when needed.

    Reads give copies: write through the array in one index (`X[i, 1] = v`), not through a row
    read from it (`X[i][1] = v` raises, since it would change a copy).
    """

    __slots__ = ("_set",)
    __array_priority__ = 1.0

    def __init__(self, causet):
        self._set = causet

    def __array__(self, dtype=None, copy=None):
        a = self._set._coordinate_array()
        if copy or (dtype is not None and _np.dtype(dtype) != a.dtype):
            return _np.array(a, dtype=dtype)
        return a

    @property
    def shape(self):
        return (self._set._n, self._set._spacetime.dimension())

    @property
    def ndim(self):
        return 2

    @property
    def size(self):
        return self.shape[0] * self.shape[1]

    @property
    def dtype(self):
        return _np.dtype(_np.float64)

    @property
    def T(self):
        return _np.asarray(self).T

    def __len__(self):
        return self._set._n

    def __iter__(self):
        return iter(_np.asarray(self))

    def __getitem__(self, key):
        r = _np.asarray(self)[key]
        return _CoordinateCopy._of(r) if isinstance(r, _np.ndarray) else r

    def __setitem__(self, key, value):
        old = _np.asarray(self)
        new = _np.array(old)
        new[key] = value  # NumPy's indexing and broadcasting rules
        changed = _np.flatnonzero(~(new == old).all(axis=1)) if new.size else _np.empty(0, dtype=_np.intp)
        self._set._move(new, changed)

    # Arithmetic and NumPy functions see the array (an in-place operator on the whole array,
    # X *= 0.5, is a write: X[...] = X * 0.5).
    def __array_ufunc__(self, ufunc, method, *inputs, out=None, **kwargs):
        inputs = tuple(_np.asarray(a) if isinstance(a, Coordinates) else a for a in inputs)
        if out is not None:
            if any(isinstance(o, Coordinates) for o in out):
                if len(out) != 1 or method != "__call__":
                    return NotImplemented
                self[...] = getattr(ufunc, method)(*inputs, **kwargs)
                return self
            kwargs["out"] = out
        return getattr(ufunc, method)(*inputs, **kwargs)

    def __array_function__(self, func, types, args, kwargs):
        conv = lambda a: _np.asarray(a) if isinstance(a, Coordinates) else a  # noqa: E731
        args = tuple(conv(a) for a in args)
        kwargs = {k: conv(v) for k, v in kwargs.items()}
        return func(*args, **kwargs)

    def _binary(op, reflected=False):  # noqa: N805
        def f(self, other):
            other = _np.asarray(other) if isinstance(other, Coordinates) else other
            return op(other, _np.asarray(self)) if reflected else op(_np.asarray(self), other)
        return f

    __add__, __radd__ = _binary(operator.add), _binary(operator.add, True)
    __sub__, __rsub__ = _binary(operator.sub), _binary(operator.sub, True)
    __mul__, __rmul__ = _binary(operator.mul), _binary(operator.mul, True)
    __truediv__, __rtruediv__ = _binary(operator.truediv), _binary(operator.truediv, True)
    __pow__ = _binary(operator.pow)
    __matmul__, __rmatmul__ = _binary(operator.matmul), _binary(operator.matmul, True)
    __eq__, __ne__ = _binary(operator.eq), _binary(operator.ne)
    __lt__, __le__ = _binary(operator.lt), _binary(operator.le)
    __gt__, __ge__ = _binary(operator.gt), _binary(operator.ge)
    del _binary
    __hash__ = None

    def __neg__(self):
        return -_np.asarray(self)

    def __iadd__(self, other):
        self[...] = _np.asarray(self) + other
        return self

    def __isub__(self, other):
        self[...] = _np.asarray(self) - other
        return self

    def __imul__(self, other):
        self[...] = _np.asarray(self) * other
        return self

    def __itruediv__(self, other):
        self[...] = _np.asarray(self) / other
        return self

    def tolist(self):
        return _np.asarray(self).tolist()

    def copy(self):
        """The current coordinates as a NumPy array of their own (writable; not live)."""
        return _np.array(self)

    def __repr__(self):
        return f"Coordinates({_np.array2string(_np.asarray(self), prefix='Coordinates(')})"


class _CoordinateCopy(_np.ndarray):
    """A part of `Coordinates` read out (`X[i]`, `X[:, 0]`): a NumPy array of its own, except that
    an item write raises. `X[i][1] = v` would change the copy and leave the set as it was; the
    write goes through the coordinates, `X[i, 1] = v`. Arithmetic on it (`X[i] + 1`) gives
    ordinary arrays, and an in-place operator works, so `X[i] += d` moves element i."""

    @classmethod
    def _of(cls, a):
        return _np.array(a).view(cls)

    def __setitem__(self, key, value):
        raise ValueError(
            "this is a copy read from a causal set's coordinates: writing to it would not move the "
            "points. Write through the coordinates in one index (X[i, k] = value, not X[i][k] = value), "
            "or take a NumPy copy of your own (np.array(...)) to change freely")

    def __array_ufunc__(self, ufunc, method, *inputs, out=None, **kwargs):
        base = lambda a: a.view(_np.ndarray) if isinstance(a, _CoordinateCopy) else a  # noqa: E731
        inputs = tuple(base(a) for a in inputs)
        if out is not None:
            kwargs["out"] = tuple(base(o) for o in out)
        r = getattr(ufunc, method)(*inputs, **kwargs)
        if out is not None:
            return out[0] if len(out) == 1 else out
        return r

    def copy(self, order="C"):
        return _np.array(self, order=order)

    def __repr__(self):
        return repr(self.view(_np.ndarray))
