---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.plot_embedding

```python
pycauset.plot_embedding(causet, **kwargs)
```

Plot a causal set's elements at their spacetime coordinates (Plotly).

The same as `CausalSet.plot_embedding` (Plotly is imported on first use).

## Parameters

* **causet** (*CausalSet*): The causal set (a sprinkled one: a set built from a matrix has no coordinates, `ValueError`); further keyword arguments (`max_points`, `force`, `title`, `marker_size`, `show_relations`, `max_relations`) go to `pycauset.vis.plot_embedding`.

## Returns

* **plotly.graph_objects.Figure**: The figure.

## Examples

```python
import pycauset as pc

fig = pc.plot_embedding(pc.spacetime.MinkowskiDiamond(2).sprinkle(200, seed=1))
```

## See also

* [[docs/functions/pycauset.plot_hasse.md|pycauset.plot_hasse]]: the Hasse diagram
* [[docs/functions/pycauset.plot_causal_matrix.md|pycauset.plot_causal_matrix]]: the causal matrix as a heatmap
* [[docs/functions/pycauset.show.md|pycauset.show]]: plot and open in the browser
* [[guides/Visualization.md|Visualization]]
