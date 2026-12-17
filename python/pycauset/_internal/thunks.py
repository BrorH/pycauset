from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any


def _evaluated(block: Any) -> Any:
    """The unpickled form of a ThunkBlock: its evaluated block."""
    return block


class ThunkBlock:
    """Lazy block that evaluates to a concrete matrix-like object.

    - Its shape is known at construction; its dtype too, except that an integer result can
      evaluate wider (`dtype`).
    - It evaluates once (under a lock) and keeps the result.
    - Value semantics: its compute reads snapshots of its operands taken at creation
      (`blockmatrix._snapshot`), so a later write to an operand does not change it.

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
        label: str = "thunk",
        dtype: str | None = None,
    ):
        self._rows = int(rows)
        self._cols = int(cols)
        self._compute = compute
        self._label = str(label)
        self._dtype = dtype  # the dtype resolved from the operands' dtypes, before evaluation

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

    def __reduce__(self) -> Any:
        """Pickling and deep copies: the evaluated block (its closure and lock are not data, and a
        result grid would fail to pickle with `Can't get local object` / `cannot pickle '_thread.lock'`)."""
        return (_evaluated, (self.materialize(),))

    def materialize(self) -> Any:
        if self._cache is not None:
            return self._cache

        # Ensure single-eval under concurrency.
        with self._lock:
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
