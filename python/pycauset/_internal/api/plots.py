"""Plots (pycauset.vis): lightweight, lazy Plotly import."""


def plot_embedding(causet, **kwargs):
    """Plot a causal set's elements at their spacetime coordinates (Plotly).

    The same as `CausalSet.plot_embedding` (Plotly is imported on first use).

    Parameters
    ----------
    causet : CausalSet
        The causal set; further keyword arguments go to `CausalSet.plot_embedding`.

    Returns
    -------
    plotly.graph_objects.Figure
        The figure.

    Examples
    --------
    import pycauset as pc

    fig = pc.plot_embedding(pc.causet(n=200, seed=1))

    See Also
    --------
    show : plot the embedding and open it
    [[guides/Visualization.md|Visualization]]
    """
    from ...vis import plot_embedding as _f
    return _f(causet, **kwargs)


def plot_hasse(causet, **kwargs):
    """Plot a causal set's Hasse diagram: its elements at their coordinates, lines between links.

    The same as `CausalSet.plot_hasse` (Plotly is imported on first use).

    Parameters
    ----------
    causet : CausalSet
        The causal set; further keyword arguments go to `CausalSet.plot_hasse`.

    Returns
    -------
    plotly.graph_objects.Figure
        The figure.

    Examples
    --------
    import pycauset as pc

    fig = pc.plot_hasse(pc.causet(n=200, seed=1))

    See Also
    --------
    show : plot the embedding and open it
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
        The causal set; further keyword arguments go to `CausalSet.plot_causal_matrix`.

    Returns
    -------
    plotly.graph_objects.Figure
        The figure.

    Examples
    --------
    import pycauset as pc

    fig = pc.plot_causal_matrix(pc.causet(n=200, seed=1))

    See Also
    --------
    show : plot the embedding and open it
    [[guides/Visualization.md|Visualization]]
    """
    from ...vis import plot_causal_matrix as _f
    return _f(causet, **kwargs)


def show(causet):
    """Plot a causal set's embedding and open it in the browser: `causet.plot_embedding().show()`.

    Parameters
    ----------
    causet : CausalSet
        The causal set.

    Examples
    --------
    import pycauset as pc

    pc.show(pc.causet(n=3000, seed=42))

    See Also
    --------
    plot_embedding : the figure without showing it
    """
    return causet.plot_embedding().show()

