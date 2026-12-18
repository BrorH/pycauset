---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.plot_hasse

```python
pycauset.plot_hasse(causet, **kwargs)
```

Plot a causal set's Hasse diagram: its elements at their coordinates, lines between links.

A set built from a causal matrix (no coordinates) is drawn in layers, as by `plot`.

The same as `CausalSet.plot_hasse` (Plotly is imported on first use).

## Parameters

* **causet** (*CausalSet*): The causal set; further keyword arguments (`max_points`, `force`, `title`, `marker_size`, `line_width`, `line_color`) go to `pycauset.vis.plot_hasse`.

## Returns

* **plotly.graph_objects.Figure**: The figure.

## Examples

```python
import pycauset as pc

fig = pc.plot_hasse(pc.spacetime.MinkowskiDiamond(2).sprinkle(200, seed=1))
```

## See also

* [[docs/functions/pycauset.plot.md|pycauset.plot]]: a causal set's Hasse diagram
* [[docs/functions/pycauset.plot_embedding.md|pycauset.plot_embedding]]: the elements at their coordinates
* [[docs/functions/pycauset.plot_causal_matrix.md|pycauset.plot_causal_matrix]]: the causal matrix as a heatmap
* [[docs/functions/pycauset.show.md|pycauset.show]]: plot and open in the browser
* [[guides/Visualization.md|Visualization]]
