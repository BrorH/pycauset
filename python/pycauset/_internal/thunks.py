from __future__ import annotations

import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any


class StaleThunkError(RuntimeError):
    """A lazy block result whose inputs were written after the operation was created
    (snapshot-at-creation): recompute the operation. Public as `pycauset.StaleThunkError`."""


def _get_version(obj: Any) -> int | None:
    """The source's version: the storage version of an engine matrix (process-unique, changed
    by every write), or a Python object's own `version`. Native matrices have no `version`
    attribute, so writes to them went unnoticed and stale results were served and saved
   ."""
    from .. import _native

    if isinstance(obj, (_native.MatrixBase, _native.VectorBase)):
        return int(_native._storage_version(obj))
    v = getattr(obj, "version", None)
    if v is None:
        return None
    return int(v() if callable(v) else v)


@dataclass(frozen=True)
class _VersionPin:
    obj: Any
    version: int


def _evaluated(block: Any) -> Any:
    """The unpickled form of a ThunkBlock: its evaluated block."""
    return block


class ThunkBlock:
    """Lazy block that evaluates to a concrete matrix-like object.

    - Its shape is known at construction; its dtype too, except that an integer result can
      evaluate wider (`dtype`).
    - It evaluates once (under a lock) and keeps the result.
    - Staleness: the versions of its sources (engine storage versions, a grid's set_block count)
      are pinned at construction; a changed one raises StaleThunkError.

    Evaluation triggers:
    - element access (`get` / `__getitem__`)
    - any explicit materialize

    Non-triggers:
    - repr/str
    """

    def __init__(
        self,
        *,
        rows: int,
        cols: int,
        compute: Callable[[], Any],
        sources_for_staleness: Iterable[Any] = (),
        label: str = "thunk",
        dtype: str | None = None,
    ):
        self._rows = int(rows)
        self._cols = int(cols)
        self._compute = compute
        self._label = str(label)
        self._dtype = dtype  # the dtype resolved from the operands' dtypes, before evaluation

        pins: list[_VersionPin] = []
        for src in sources_for_staleness:
            if isinstance(src, ThunkBlock):
                # A thunk operand: this result depends on its inputs too (a write to them made
                # the outer cached result stale unnoticed).
                pins.extend(src._pins)
                continue
            v = _get_version(src)
            if v is not None:
                pins.append(_VersionPin(obj=src, version=v))
        self._pins = tuple(pins)

        self._cache: Any | None = None
        self._lock = threading.Lock()

    def rows(self) -> int:
        return self._rows

    def cols(self) -> int:
        return self._cols

    @property
    def shape(self) -> tuple[int, int]:
        return (self.rows(), self.cols())

    @property
    def dtype(self) -> str:
        """The result's dtype once evaluated; before, the dtype the operation resolves from its
        operands' dtypes. They differ for an integer result the engine widens by its values
        (DType System §5.1: int8 100 + 100 is int16); the block layer cast and exported such a
        result in the narrower dtype, so it wrapped."""
        if self._cache is not None:
            d = getattr(self._cache, "dtype", None)
            if d is not None and not callable(d):
                return str(d)
        return self._dtype if self._dtype is not None else self._label

    def _check_stale(self) -> None:
        for pin in self._pins:
            cur = _get_version(pin.obj)
            if cur is None:
                continue
            if cur != pin.version:
                raise StaleThunkError(
                    f"stale block result: an input {type(pin.obj).__name__} was written after the operation "
                    f"was created (version {pin.version} -> {cur}); recompute the operation"
                )

    def __reduce__(self) -> Any:
        """Pickling and deep copies: the evaluated block (its closure and lock are not data; a
        result grid raised `Can't get local object` / `cannot pickle '_thread.lock'`, VERIFY 166)."""
        return (_evaluated, (self.materialize(),))

    def materialize(self) -> Any:
        # Staleness is checked on every access (including cache hits).
        self._check_stale()
        if self._cache is not None:
            return self._cache

        # Ensure single-eval under concurrency.
        with self._lock:
            self._check_stale()
            if self._cache is None:
                self._cache = self._compute()
            return self._cache

    def __array__(self, dtype: Any = None, copy: Any = None) -> Any:
        """The evaluated block's values, under the export guard (`export_to_numpy`)."""
        from . import export_guard

        return export_guard.export_to_numpy(self, allow_huge=False, dtype=dtype, copy=copy is not False)

    def _export_numpy(self) -> Any:
        from . import export_guard

        return export_guard.export_part(self.materialize())

    def get(self, i: int, j: int) -> Any:
        m = self.materialize()
        get_fn = getattr(m, "get", None)
        if callable(get_fn):
            return get_fn(i, j)
        return m[i, j]

    def __getitem__(self, key: Any) -> Any:
        if not (isinstance(key, tuple) and len(key) == 2):
            raise TypeError("matrix indices must be provided as [row, col]")
        i, j = key
        return self.get(int(i), int(j))

    def __repr__(self) -> str:
        return f"ThunkBlock(shape={self.shape}, label={self._label})"

    def __str__(self) -> str:
        return self.__repr__()
