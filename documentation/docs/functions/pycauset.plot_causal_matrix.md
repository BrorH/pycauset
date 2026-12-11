---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.plot_causal_matrix

```python
pycauset.plot_causal_matrix(causet, **kwargs)
```

Plot a causal set's causal matrix as a heatmap (Plotly).

The same as `CausalSet.plot_causal_matrix` (Plotly is imported on first use).

## Parameters

* **causet** (*CausalSet*): The causal set; further keyword arguments (`max_points`, `force`, `title`, `color_scale`) go to `pycauset.vis.plot_causal_matrix`.

## Returns

* **plotly.graph_objects.Figure**: The figure.

## Examples

```python
import pycauset as pc

fig = pc.plot_causal_matrix(pc.causet(n=200, seed=1))
```

## See also

* [[docs/functions/pycauset.show.md|pycauset.show]]: plot the set and open it
* [[docs/pycauset.vis/plot_causal_matrix.md|pycauset.vis.plot_causal_matrix]]: the keyword arguments
* [[guides/Visualization.md|Visualization]]
