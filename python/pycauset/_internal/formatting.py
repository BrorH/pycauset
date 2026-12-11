"""How matrices and vectors print: NumPy's own printer on the values NumPy would show.

`str(x)` is what `print(np.asarray(x))` prints and `repr(x)` reads like NumPy's array repr with
the class in front (`DiagonalMatrix([[1., 0.], [0., 2.]])`), under NumPy's print options
(`np.set_printoptions`: threshold, edgeitems, precision). A large object is not exported: only
the elements NumPy's summary shows (`edgeitems` at each end of each axis) are read, so printing
a file-backed matrix of any size reads a few dozen elements. A lazy float or complex product not
computed yet (`A @ B`) is never computed by printing: its shown columns come from one product
with a thin selector matrix (two thin products, Lazy Evaluation), as reading an element of it
would compute the whole product.

One deliberate difference: bool values print as 1 and 0, not True and False (the maintainer's
choice: causal matrices read as 0 / 1 matrices; Differences from NumPy). `pc.set_bool_print`
switches bool objects to a grid of block characters instead (`blocks`: one cell per element,
like a heat map in the terminal).
"""
from __future__ import annotations

from typing import Any

_np: Any | None = None

# NumPy dtypes that show PyCauset's half-precision complex values.
# How bool objects print (pycauset.set_bool_print): "digits" (1 / 0 in NumPy's layout) or
# "blocks" (a grid of the two cell strings).
_BOOL_PRINT = {"style": "digits", "one": "\u2588\u2588", "zero": "\u00b7 "}
BOOL_BLOCKS = ("\u2588\u2588", "\u00b7 ")  # the default cells: a full block, a middle dot

_DISPLAY_DTYPE = {"complex_float16": "complex64", "complex_float32": "complex64", "complex_float64": "complex128"}


def configure(*, np_module: Any | None) -> None:
    global _np
    _np = np_module


def _display_dtype(x: Any) -> str:
    d = str(x.dtype)
    return _DISPLAY_DTYPE.get(d, d)


def _picks(length: int, edge: int) -> list[int]:
    """The indices NumPy's summary shows on one axis, with one stand-in for the hidden middle
    (NumPy summarises an axis longer than 2 * edgeitems and never shows its middle)."""
    if length > 2 * edge:
        return list(range(edge)) + [edge] + list(range(length - edge, length))
    return list(range(length))


def _shown_values(x: Any) -> tuple[Any, bool]:
    """A small NumPy array holding the elements NumPy would show of x, and whether NumPy's summary
    applies (x has more elements than the print threshold)."""
    np = _np
    opts = np.get_printoptions()
    shape = tuple(int(s) for s in x.shape)
    size = 1
    for s in shape:
        size *= s
    if size <= opts["threshold"]:
        return np.asarray(x), False
    edge = int(opts["edgeitems"])
    dt = _display_dtype(x)
    if len(shape) == 1:
        idx = _picks(shape[0], edge)
        return np.array([x[i] for i in idx], dtype=dt), True
    if not hasattr(x, "_pending") and hasattr(x, "is_transposed") and x.is_transposed():  # a vector's (1, n)
        return np.array([[x[0, j] for j in _picks(shape[1], edge)]], dtype=dt), True
    rows, cols = _picks(shape[0], edge), _picks(shape[1], edge)
    if getattr(x, "_pending", False) and np.dtype(dt).kind in "fc":
        # The shown columns as one product with a selector: A @ (B @ S), never the n x n product.
        from .. import matrix as _matrix

        sel = np.zeros((shape[1], len(cols)), dtype=dt)
        sel[cols, range(len(cols))] = 1
        part = np.asarray(x @ _matrix(sel))
        return np.asarray(part[rows, :], dtype=dt), True
    return np.array([[x[i, j] for j in cols] for i in rows], dtype=dt), True


def bool_print() -> dict:
    return dict(_BOOL_PRINT)


def set_bool_print(style: str, one: str, zero: str) -> None:
    _BOOL_PRINT.update(style=style, one=one, zero=zero)


def summary_marks(one: str, zero: str) -> tuple:
    """The cells standing for a summarised middle (a hidden column, row, both): Unicode ellipses,
    or ASCII ones with ASCII cells (a console that shows only ASCII, cp1252, shows those)."""
    if (one + zero).isascii():
        return ("~", ":", "+")
    return ("\u2026", "\u22ee", "\u22f1")


def _blocks(values: Any, shape: tuple, summarised: bool) -> str:
    """The bool values as a grid: `one` / `zero` per element, a row per line, no brackets. A
    summarised axis has a stand-in for its hidden middle (`_picks`): an ellipsis cell."""
    np = _np
    edge = int(np.get_printoptions()["edgeitems"])
    one, zero = _BOOL_PRINT["one"], _BOOL_PRINT["zero"]
    col_mark, row_mark, corner = summary_marks(one, zero)
    width = max(len(one), len(zero), 1)
    rows = values.reshape(1, -1) if values.ndim == 1 else values
    shape2 = (1, shape[0]) if len(shape) == 1 else shape
    mid_row = edge if summarised and shape2[0] > 2 * edge else -1
    mid_col = edge if summarised and shape2[1] > 2 * edge else -1
    lines = []
    for i, row in enumerate(rows):
        cells = []
        for j, v in enumerate(row):
            if i == mid_row:
                cell = corner if j == mid_col else row_mark
            elif j == mid_col:
                cell = col_mark
            else:
                cell = one if v else zero
            cells.append(cell.ljust(width))
        lines.append("".join(cells).rstrip())
    return "\n".join(lines)


def _formatted(x: Any, separator: str, prefix: str) -> str:
    np = _np
    values, summarised = _shown_values(x)
    if values.dtype == bool and _BOOL_PRINT["style"] == "blocks":
        return _blocks(values, tuple(int(s) for s in x.shape), summarised)
    if values.dtype == bool:
        values = values.astype(np.uint8)
    opts = {"threshold": values.size - 1} if summarised else {}
    with np.printoptions(**opts):
        return np.array2string(values, separator=separator, prefix=prefix)


def array_str(x: Any) -> str:
    """What NumPy prints for the same values: print(x) == print(np.asarray(x))."""
    return _formatted(x, " ", "")


def array_repr(x: Any) -> str:
    """NumPy's array repr with the class: DenseVector([1., 2.], dtype=float32)."""
    name = type(x).__name__
    body = _formatted(x, ", ", name + "(")
    if str(x.dtype) == "bool" and _BOOL_PRINT["style"] == "blocks":
        shape = tuple(int(s) for s in x.shape)
        return f"{name}(shape={shape}, dtype=bool)\n{body}"
    return f"{name}({body}, dtype={x.dtype})"


class MatrixMixin:
    def __str__(self) -> str:
        return array_str(self)

    def __repr__(self) -> str:
        return array_repr(self)
