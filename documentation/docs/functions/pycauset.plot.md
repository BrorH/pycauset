---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.plot

```python
pycauset.plot(causet, **kwargs)
```

Plot a causal set: its Hasse diagram (the same as `plot_hasse`).

A sprinkled set is drawn at its spacetime coordinates; a set built from a causal matrix in
layers (each element at the height of the longest chain ending at it).

## Parameters

* **causet** (*CausalSet*): The causal set; further keyword arguments (`max_points`, `force`, `title`, `marker_size`, `line_width`, `line_color`) go to `plot_hasse`.

## Returns

* **plotly.graph_objects.Figure**: The figure (`fig.show()` opens it, `fig.write_html(path)` saves it).

## Examples

```python
import pycauset as pc

fig = pc.plot(pc.causet(n=200, seed=1))
fig = pc.plot(pc.causet([ [0, 1, 1], [0, 0, 1], [0, 0, 0] ]))  # a chain of three, in layers
```

## See also

* [[docs/functions/pycauset.plot_hasse.md|pycauset.plot_hasse]]: the same plot, by its name
* [[docs/functions/pycauset.plot_causal_matrix.md|pycauset.plot_causal_matrix]]: the causal matrix as a heatmap
* [[docs/pycauset.vis/plot_hasse.md|pycauset.vis.plot_hasse]]: the keyword arguments
* [[guides/Visualization.md|Visualization]]
