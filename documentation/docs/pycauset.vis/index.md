# pycauset.vis

The `pycauset.vis` module provides tools for visualizing Causal Sets.

## Functions

*   [[docs/pycauset.vis/plot_embedding.md|pycauset.vis.plot_embedding]]: Plot the spacetime embedding of a causal set.
*   [[docs/pycauset.vis/plot_hasse.md|pycauset.vis.plot_hasse]]: Generate a Hasse diagram of a causal set.
*   [[docs/pycauset.vis/plot_causal_matrix.md|pycauset.vis.plot_causal_matrix]]: Visualize a causal matrix as a heatmap.

## Call surface

The same plotters are also reachable as `CausalSet` methods (`c.plot_embedding()`,
`c.plot_hasse()`, `c.plot_causal_matrix()`) and as lazy top-level aliases
(`pc.plot_embedding`, `pc.plot_hasse`, `pc.plot_causal_matrix`) plus the one-verb
[[docs/functions/pycauset.show.md|pc.show]]. Above `max_points` they draw a seeded
subset and emit a `PyCausetPerformanceWarning`; `force=True` renders everything.

## Description

This module uses [Plotly](https://plotly.com/python/) for interactive plots (2D for a 2-D spacetime, 3D above). Large causal sets are handled by sampling and by generating coordinates on demand.

## Examples

```python
import os
import tempfile
from pycauset.spacetime import MinkowskiDiamond
from pycauset.vis import plot_embedding

c = MinkowskiDiamond(2).sprinkle(1000, seed=1)
fig = plot_embedding(c)
with tempfile.TemporaryDirectory() as d:
    fig.write_html(os.path.join(d, "embedding.html"))   # or fig.show() to open it in the browser
```

## See also

* [[docs/functions/pycauset.plot.md|pycauset.plot]], [[docs/functions/pycauset.show.md|pycauset.show]]: the top-level names
* [[docs/classes/spacetime/pycauset.CausalSet.md|CausalSet]]: the same plots as methods
* [[guides/Visualization.md|Visualization]]
