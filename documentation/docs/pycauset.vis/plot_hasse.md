# pycauset.vis.plot_hasse

```python
pycauset.vis.plot_hasse(
    causet: CausalSet,
    max_points: int | None = 500,
    force: bool = False,
    title: str = None,
    marker_size: int = 5,
    line_width: int = 1,
    line_color: str = 'rgba(255, 255, 255, 0.3)'
) -> plotly.graph_objects.Figure
```

Generates a Hasse diagram of the Causal Set.

## Parameters

*   **causet** (*CausalSet*): The causal set to visualize. A sprinkled set is drawn at its
    coordinates; one built from a causal matrix (no coordinates) in layers, each element at the
    height of the longest chain ending at it.
*   **max_points** (*int or None*, optional): Draw at most this many elements (`None`: all). Above it, a seeded random
    subset is drawn with a `PyCausetPerformanceWarning`, and its lines are the links of that
    sub-order (two sampled elements with no *sampled* element between them), not all links of
    the causal set; the title says so. Defaults to 500.
*   **force** (*bool*, optional): Draw every element, ignoring `max_points`.
*   **title** (*str*, optional): The title of the plot.
*   **marker_size** (*int*, optional): Size of the element markers. Defaults to 5.
*   **line_width** (*int*, optional): Width of the link lines. Defaults to 1.
*   **line_color** (*str*, optional): Color of the link lines. Defaults to 'rgba(255, 255, 255, 0.3)'.

## Returns

*   **plotly.graph_objects.Figure**: A Plotly figure object containing the Hasse diagram.

## Raises

*   **TypeError**: `causet` is not a `CausalSet` (a causal matrix `C` becomes one with
    `pycauset.causet(matrix=C)`).
*   **ImportError**: Plotly is not installed (it is a dependency of PyCauset: `pip install plotly`).

## Description

A Hasse diagram displays the transitive reduction of the partial order. Elements are placed at their spacetime coordinates (or in layers, for a set built from a matrix), and lines are drawn only between immediate causal neighbors (links). This reveals the "skeleton" of the causal structure.

Elements are drawn at their coordinates. Embeddings beyond 3 dimensions are shown as their
first three axes, with a `PyCausetWarning`.

## See Also

*   [[guides/Visualization|Visualization Guide]]: For a guide on visualizing causal sets.
*   [[docs/pycauset.vis/plot_embedding.md|pycauset.vis.plot_embedding]]: For visualizing the embedding without links.
