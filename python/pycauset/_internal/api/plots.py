"""Plots (pycauset.vis): lightweight, lazy Plotly import."""


def plot_embedding(causet, **kwargs):
    from ...vis import plot_embedding as _f
    return _f(causet, **kwargs)


def plot_hasse(causet, **kwargs):
    from ...vis import plot_hasse as _f
    return _f(causet, **kwargs)


def plot_causal_matrix(causet, **kwargs):
    from ...vis import plot_causal_matrix as _f
    return _f(causet, **kwargs)


def show(causet):
    """Plot a causal set's embedding and open it in the browser."""
    return causet.plot_embedding().show()

