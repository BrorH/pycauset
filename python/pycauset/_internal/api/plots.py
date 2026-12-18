"""Plots (pycauset.vis): lightweight, lazy Plotly import."""


def plot(causet, **kwargs):
    """Plot a causal set: its Hasse diagram (the same as `plot_hasse`).

    A sprinkled set is drawn at its spacetime coordinates; a set built from a causal matrix in
    layers (each element at the height of the longest chain ending at it).

    Parameters
    ----------
    causet : CausalSet
        The causal set; further keyword arguments (`max_points`, `force`, `title`, `marker_size`,
        `line_width`, `line_color`) go to `plot_hasse`.

    Returns
    -------
    plotly.graph_objects.Figure
        The figure (`fig.show()` opens it, `fig.write_html(path)` saves it).

    Examples
    --------
    import pycauset as pc

    fig = pc.plot(pc.spacetime.MinkowskiDiamond(2).sprinkle(200, seed=1))
    fig = pc.plot(pc.causet([ [0, 1, 1], [0, 0, 1], [0, 0, 0] ]))  # a chain of three, in layers

    See Also
    --------
    plot_hasse : the Hasse diagram
    plot_embedding : the elements at their coordinates
    plot_causal_matrix : the causal matrix as a heatmap
    show : plot and open in the browser
    [[guides/Visualization.md|Visualization]]
    """
    from ...vis import plot_hasse as _f
    return _f(causet, **kwargs)


def plot_embedding(causet, **kwargs):
    """Plot a causal set's elements at their spacetime coordinates (Plotly).

    The same as `CausalSet.plot_embedding` (Plotly is imported on first use).

    Parameters
    ----------
    causet : CausalSet
        The causal set (a sprinkled one: a set built from a matrix has no coordinates,
        `ValueError`); further keyword arguments (`max_points`, `force`, `title`, `marker_size`,
        `show_relations`, `max_relations`) go to `pycauset.vis.plot_embedding`.

    Returns
    -------
    plotly.graph_objects.Figure
        The figure.

    Examples
    --------
    import pycauset as pc

    fig = pc.plot_embedding(pc.spacetime.MinkowskiDiamond(2).sprinkle(200, seed=1))

    See Also
    --------
    plot_hasse : the Hasse diagram
    plot_causal_matrix : the causal matrix as a heatmap
    show : plot and open in the browser
    [[guides/Visualization.md|Visualization]]
    """
    from ...vis import plot_embedding as _f
    return _f(causet, **kwargs)


def plot_hasse(causet, **kwargs):
    """Plot a causal set's Hasse diagram: its elements at their coordinates, lines between links.

    A set built from a causal matrix (no coordinates) is drawn in layers, as by `plot`.

    The same as `CausalSet.plot_hasse` (Plotly is imported on first use).

    Parameters
    ----------
    causet : CausalSet
        The causal set; further keyword arguments (`max_points`, `force`, `title`, `marker_size`,
        `line_width`, `line_color`) go to `pycauset.vis.plot_hasse`.

    Returns
    -------
    plotly.graph_objects.Figure
        The figure.

    Examples
    --------
    import pycauset as pc

    fig = pc.plot_hasse(pc.spacetime.MinkowskiDiamond(2).sprinkle(200, seed=1))

    See Also
    --------
    plot : a causal set's Hasse diagram
    plot_embedding : the elements at their coordinates
    plot_causal_matrix : the causal matrix as a heatmap
    show : plot and open in the browser
    [[guides/Visualization.md|Visualization]]
    """
    from ...vis import plot_hasse as _f
    return _f(causet, **kwargs)


def plot_causal_matrix(causet, **kwargs):
    """Plot a causal set's causal matrix as a heatmap (Plotly).

    The same as `CausalSet.plot_causal_matrix` (Plotly is imported on first use).

    Parameters
    ----------
    causet : CausalSet
        The causal set; further keyword arguments (`max_points`, `force`, `title`, `color_scale`) go to
        `pycauset.vis.plot_causal_matrix`.

    Returns
    -------
    plotly.graph_objects.Figure
        The figure.

    Examples
    --------
    import pycauset as pc

    fig = pc.plot_causal_matrix(pc.spacetime.MinkowskiDiamond(2).sprinkle(200, seed=1))

    See Also
    --------
    plot_hasse : the Hasse diagram
    plot_embedding : the elements at their coordinates
    causal_matrix : a bit-packed strictly upper triangular matrix
    set_bool_print : how bool matrices print
    [[guides/Visualization.md|Visualization]]
    """
    from ...vis import plot_causal_matrix as _f
    return _f(causet, **kwargs)


def show(causet):
    """Plot a causal set and open it in the browser: its embedding (`causet.plot_embedding().show()`)
    for a sprinkled set, its Hasse diagram in layers (`pc.plot(causet).show()`) for a set without
    coordinates (one built from a causal matrix).

    Parameters
    ----------
    causet : CausalSet
        The causal set.

    Examples
    --------
    import pycauset as pc

    pc.show(pc.spacetime.MinkowskiDiamond(2).sprinkle(3000, seed=42))

    See Also
    --------
    plot : a causal set's Hasse diagram
    plot_embedding : the elements at their coordinates
    plot_hasse : the Hasse diagram
    [[guides/Visualization.md|Visualization]]
    """
    if getattr(causet, "_points", None) is None:
        return plot(causet).show()
    return causet.plot_embedding().show()

