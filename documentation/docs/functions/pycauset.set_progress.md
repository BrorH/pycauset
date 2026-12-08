---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.set_progress

```python
pycauset.set_progress(enabled)
```

Show progress for long calls: one updating line on stderr with the time left.

A call whose main loop runs longer than 5 seconds prints `pycauset: 37% after 1 min 10 s,
about 2 min 00 s left` and, when it ends, `pycauset: done in 3 min 10 s`. The fraction is of
the loop's items (rows, blocks), so the estimate is rough when they differ in cost. On by
default. Ctrl-C stops long calls either way (a LAPACK decomposition when its LAPACK step
ends).

## Parameters

* **enabled** (*bool*): True to show progress lines, False for none.

## Returns

* **bool**: The previous setting.

## Raises

* **TypeError**: `enabled` is not a bool.

## Examples

```python
import pycauset as pc

previous = pc.set_progress(False)   # quiet
pc.set_progress(previous)
```

## See also

* [[docs/functions/pycauset.set_memory_reserve.md|pycauset.set_memory_reserve]]: how much RAM long calls leave free
