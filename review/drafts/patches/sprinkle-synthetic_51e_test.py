

def test_poset_refuses_bool_elements():
    # poset([(True, 2)]) took True as element 1.
    import pycauset.synthetic as synthetic

    for bad in ([(True, 2)], [(0, np.True_)]):
        with pytest.raises(TypeError, match="bool"):
            synthetic.poset(bad)
    assert synthetic.poset([(1, 2)]).n == 3
