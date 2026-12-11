---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.show

```python
pycauset.show(causet)
```

Plot a causal set and open it in the browser: its embedding (`causet.plot_embedding().show()`)
for a sprinkled set, its Hasse diagram in layers (`pc.plot(causet).show()`) for a set without
coordinates (one built from a causal matrix).

## Parameters

* **causet** (*CausalSet*): The causal set.

## Examples

```python
import pycauset as pc

pc.show(pc.causet(n=3000, seed=42))
```

## See also

* [[docs/functions/pycauset.plot_embedding.md|pycauset.plot_embedding]]: the figure without showing it
* [[docs/functions/pycauset.plot.md|pycauset.plot]]: the Hasse diagram (a set built from a matrix), without showing it
