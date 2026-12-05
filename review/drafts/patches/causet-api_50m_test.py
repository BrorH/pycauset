

def test_plots_of_an_empty_set():
    # plot_embedding of a set of no elements (or with max_points=0) raised IndexError ("tuple
    # index out of range": coordinates() had shape (0,)).
    pytest.importorskip("plotly")
    empty, c = pc.causet(n=0, seed=1), pc.causet(n=10, seed=3)
    for fig in (empty.plot_embedding(), empty.plot_hasse(), empty.plot_causal_matrix()):
        assert type(fig).__name__ == "Figure"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pc.PyCausetPerformanceWarning)  # "a subset of 0 elements"
        for fig in (c.plot_embedding(max_points=0), c.plot_hasse(max_points=0)):
            assert type(fig).__name__ == "Figure"
