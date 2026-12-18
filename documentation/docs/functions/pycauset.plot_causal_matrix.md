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

fig = pc.plot_causal_matrix(pc.spacetime.MinkowskiDiamond(2).sprinkle(200, seed=1))
```

## See also

* [[docs/functions/pycauset.plot_hasse.md|pycauset.plot_hasse]]: the Hasse diagram
* [[docs/functions/pycauset.plot_embedding.md|pycauset.plot_embedding]]: the elements at their coordinates
* [[docs/functions/pycauset.causal_matrix.md|pycauset.causal_matrix]]: a bit-packed strictly upper triangular matrix
* [[docs/functions/pycauset.set_bool_print.md|pycauset.set_bool_print]]: how bool matrices print
* [[guides/Visualization.md|Visualization]]
