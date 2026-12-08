---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.show

```python
pycauset.show(causet)
```

Plot a causal set's embedding and open it in the browser: `causet.plot_embedding().show()`.

## Parameters

* **causet** (*CausalSet*): The causal set.

## Examples

```python
import pycauset as pc

pc.show(pc.causet(n=3000, seed=42))
```

## See also

* [[docs/functions/pycauset.plot_embedding.md|pycauset.plot_embedding]]: the figure without showing it
