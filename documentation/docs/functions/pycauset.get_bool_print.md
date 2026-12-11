---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.get_bool_print

```python
pycauset.get_bool_print()
```

The current print setting of bool objects (`set_bool_print`).

## Returns

* **dict**: `{"style": "digits" or "blocks", "one": ..., "zero": ...}`.

## Examples

```python
import pycauset as pc

assert pc.get_bool_print()["style"] in ("digits", "blocks")
```

## See also

* [[docs/functions/pycauset.set_bool_print.md|pycauset.set_bool_print]]: how bool matrices print
