---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.set_bool_print

```python
pycauset.set_bool_print(style=None, *, one=None, zero=None)
```

How bool matrices and vectors print: 1 / 0, or a grid of block characters.

`"digits"` (the default) prints 1 and 0 in NumPy's layout. `"blocks"` prints a grid with one
cell per element, a filled cell for 1 and a dot for 0, like a heat map in the terminal:
`print(c.C)` of a causal set shows the shape of its order at a glance. Each cell is two
characters wide by default, so cells come out about square in a terminal. Large objects are
summarised as usual (`np.set_printoptions`: the edge rows and columns, an ellipsis cell for
the hidden middle). The setting applies to `print` / `str` and `repr` of every bool object
(a causal set prints its matrix with it) until it is changed again. The block characters
need a terminal that shows Unicode (VS Code's, Windows Terminal, any Linux terminal).

## Parameters

* **style** (*str or None*): `"digits"` or `"blocks"`. None: `"blocks"` when `one` or `zero` is given, else `"digits"` (so `pc.set_bool_print()` restores the default).
* **one** (*str or None*): With `"blocks"`: the cell for a 1 (default `"██"`); any string, padded to the wider of the two cells. Ignored with `"digits"`.
* **zero** (*str or None*): With `"blocks"`: the cell for a 0 (default `"· "`).

## Returns

* **dict**: The previous setting (`style`, `one`, `zero`): `pc.set_bool_print(**previous)` restores it.

## Raises

* **ValueError**: `style` is neither `"digits"` nor `"blocks"`, or the cells cannot be written to this console (a Windows console in the cp1252 code page cannot show `"██"`: pass `one="#", zero="."`, or set `PYTHONIOENCODING=utf-8`).
* **TypeError**: `one` or `zero` is not a string.

## Examples

```python
import pycauset as pc

previous = pc.set_bool_print("blocks")
print(pc.spacetime.MinkowskiDiamond(2).sprinkle(12, seed=1).C)        # a grid of blocks and dots
pc.set_bool_print("blocks", one="#", zero=".")
pc.set_bool_print(**previous)          # back to 1 / 0
```

## See also

* [[docs/functions/pycauset.get_bool_print.md|pycauset.get_bool_print]]: the current bool print setting
* [[docs/functions/pycauset.causal_matrix.md|pycauset.causal_matrix]]: a bit-packed strictly upper triangular matrix
